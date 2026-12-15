"""Explicit 2D test protocol; see PUBLIC_TEST_PROTOCOL.md for adaptations."""

from collections import deque
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree, distance
from skimage.measure import euler_number
from skimage.morphology import skeletonize, disk


CONNECTIVITY = np.ones((3, 3), dtype=bool)
CENTERLINE_TOLERANCE_PX = 1


def components(binary):
    return ndi.label(binary, structure=CONNECTIVITY)


def dice_iou(pred, truth):
    intersection = np.count_nonzero(pred & truth)
    total = np.count_nonzero(pred) + np.count_nonzero(truth)
    union = np.count_nonzero(pred | truth)
    return (2 * intersection / total if total else 1.0,
            intersection / union if union else 1.0)


def tolerance_f1(pred, truth, tolerance=CENTERLINE_TOLERANCE_PX):
    if not pred.any() or not truth.any():
        return float(not pred.any() and not truth.any())
    precision = np.mean(ndi.distance_transform_edt(~truth)[pred] <= tolerance)
    recall = np.mean(ndi.distance_transform_edt(~pred)[truth] <= tolerance)
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def skeleton_labels(labels):
    result = np.zeros(labels.shape, dtype=np.int32)
    for identity in np.unique(labels):
        if identity:
            result[skeletonize(labels == identity)] = identity
    return result


def separate_components(labels):
    result = np.zeros(labels.shape, dtype=np.int32)
    offset = 0
    for identity in np.unique(labels):
        if identity:
            labeled, count = components(labels == identity)
            selected = labeled > 0
            result[selected] = labeled[selected] + offset
            offset += count
    return result


def betti(binary):
    beta0 = components(binary)[1]
    return beta0, beta0 - int(euler_number(binary, connectivity=2))


def instance_betti(labels):
    """Sum Betti numbers after skeletonizing each labeled centerline separately."""
    beta0 = beta1 = 0
    for identity in np.unique(labels):
        if not identity:
            continue
        current_beta0, current_beta1 = betti(skeletonize(labels == identity))
        beta0 += current_beta0
        beta1 += current_beta1
    return beta0, beta1


def terminals(labeled):
    points, identities = [], []
    border = np.zeros(labeled.shape, dtype=bool)
    border[[0, -1], :] = True
    border[:, [0, -1]] = True
    for identity in np.unique(labeled):
        if not identity:
            continue
        selected = labeled == identity
        degree = ndi.convolve(selected.astype(np.int16), np.ones((3, 3), dtype=np.int16), mode="constant") - selected
        coordinates = np.argwhere(selected & ((degree <= 1) | border))
        points.extend(coordinates.tolist())
        identities.extend([identity] * len(coordinates))
    return np.asarray(points, dtype=float).reshape(-1, 2), np.asarray(identities, dtype=int)


def connectivity_errors(pred_labels, gt_labels, match_radius=CENTERLINE_TOLERANCE_PX):
    pred_points, pred_ids = terminals(separate_components(skeleton_labels(pred_labels)))
    gt_points, gt_ids = terminals(separate_components(skeleton_labels(gt_labels)))
    pairs = []
    if len(pred_points) and len(gt_points):
        distances = distance.cdist(gt_points, pred_points)
        choices = np.argwhere(distances <= match_radius)
        used_gt, used_pred = set(), set()
        for row, col in sorted(choices.tolist(), key=lambda pair: (distances[tuple(pair)], *pair)):
            if row not in used_gt and col not in used_pred:
                used_gt.add(row)
                used_pred.add(col)
                pairs.append((int(gt_ids[row]), int(pred_ids[col])))
    gt_to_pred, pred_to_gt = {}, {}
    for gt_id, pred_id in pairs:
        gt_to_pred.setdefault(gt_id, set()).add(pred_id)
        pred_to_gt.setdefault(pred_id, set()).add(gt_id)
    return {
        "Disconnection_2D": sum(len(values) > 1 for values in gt_to_pred.values()),
        "Over_connection_2D": sum(len(values) > 1 for values in pred_to_gt.values()),
        "terminal_matches": len(pairs), "gt_terminals": len(gt_points),
        "pred_terminals": len(pred_points), "unmatched_gt_terminals": len(gt_points) - len(pairs),
        "unmatched_pred_terminals": len(pred_points) - len(pairs),
    }


def branch_stubs(gt_labels, stub_length=8):
    all_stubs = []
    for identity in np.unique(gt_labels):
        if not identity:
            continue
        skel = skeletonize(gt_labels == identity)
        degree = ndi.convolve(skel.astype(np.int16), np.ones((3, 3), dtype=np.int16), mode="constant") - skel
        junctions, junction_count = components(skel & (degree >= 3))
        branches, _ = components(skel & (junctions == 0))
        for junction_id in range(1, junction_count + 1):
            adjacent = ndi.binary_dilation(junctions == junction_id, structure=CONNECTIVITY) & (branches > 0)
            branch_ids = np.unique(branches[adjacent])
            if len(branch_ids) < 3:
                continue
            stubs = []
            for branch_id in branch_ids:
                starts = [tuple(point) for point in np.argwhere(adjacent & (branches == branch_id))]
                queue = deque((point, 1) for point in starts)
                visited = set(starts)
                while queue:
                    (row, col), depth = queue.popleft()
                    if depth >= stub_length:
                        continue
                    for delta_row in (-1, 0, 1):
                        for delta_col in (-1, 0, 1):
                            neighbor = row + delta_row, col + delta_col
                            if (neighbor in visited or not 0 <= neighbor[0] < skel.shape[0]
                                    or not 0 <= neighbor[1] < skel.shape[1]):
                                continue
                            if branches[neighbor] == branch_id:
                                visited.add(neighbor)
                                queue.append((neighbor, depth + 1))
                stubs.append(np.asarray(sorted(visited), dtype=int))
            all_stubs.append(stubs)
    return all_stubs


def bifurcation_score(pred_labels, gt_labels, dilation_radius=CENTERLINE_TOLERANCE_PX, stub_length=8):
    """Instance-aware 2-D BCS.

    A GT junction is preserved only when one predicted centerline instance covers
    every outgoing branch stub after dilation.  Different predicted identities
    may not jointly satisfy a junction.
    """
    junction_stubs = branch_stubs(gt_labels, stub_length)
    if pred_labels.dtype == bool:
        pred_labels = components(pred_labels)[0]
    dilated_instances = []
    for identity in np.unique(pred_labels):
        if identity:
            dilated_instances.append(ndi.binary_dilation(
                skeletonize(pred_labels == identity), structure=disk(dilation_radius)))
    preserved = 0
    for stubs in junction_stubs:
        points = np.concatenate(stubs)
        preserved += int(any(instance[points[:, 0], points[:, 1]].all()
                             for instance in dilated_instances))
    return {"BCS_2D": preserved / len(junction_stubs) if junction_stubs else float("nan"),
            "bcs_preserved": preserved, "bcs_junctions": len(junction_stubs)}


def instance_centerline_f1(pred_labels, gt_labels, tolerance=CENTERLINE_TOLERANCE_PX):
    pred_ids = np.unique(pred_labels)
    gt_ids = np.unique(gt_labels)
    pred_ids, gt_ids = pred_ids[pred_ids > 0], gt_ids[gt_ids > 0]
    if not len(pred_ids) or not len(gt_ids):
        return float(not len(pred_ids) and not len(gt_ids))
    pred_masks = [pred_labels == identity for identity in pred_ids]
    gt_masks = [gt_labels == identity for identity in gt_ids]
    pred_distances = [ndi.distance_transform_edt(~mask) for mask in pred_masks]
    gt_distances = [ndi.distance_transform_edt(~mask) for mask in gt_masks]
    scores = np.zeros((len(gt_ids), len(pred_ids)))
    for gt_index, gt_mask in enumerate(gt_masks):
        for pred_index, pred_mask in enumerate(pred_masks):
            precision = np.mean(gt_distances[gt_index][pred_mask] <= tolerance)
            recall = np.mean(pred_distances[pred_index][gt_mask] <= tolerance)
            if precision + recall:
                scores[gt_index, pred_index] = 2 * precision * recall / (precision + recall)
    row_indices, col_indices = linear_sum_assignment(-scores)
    return float(2 * scores[row_indices, col_indices].sum() / (len(gt_ids) + len(pred_ids)))


def mask_scores(pred, truth):
    gt_ids, gt_inverse = np.unique(truth, return_inverse=True)
    pred_ids, pred_inverse = np.unique(pred, return_inverse=True)
    # NumPy 2.x may reshape inverse indices to the input dimensions; bincount
    # requires a one-dimensional index array. Explicit raveling is version-safe.
    gt_inverse = np.asarray(gt_inverse).ravel()
    pred_inverse = np.asarray(pred_inverse).ravel()
    contingency = np.bincount(gt_inverse * len(pred_ids) + pred_inverse,
                              minlength=len(gt_ids) * len(pred_ids)).reshape(len(gt_ids), len(pred_ids))
    intersections = contingency[np.ix_(gt_ids > 0, pred_ids > 0)]
    gt_areas = contingency.sum(axis=1)[gt_ids > 0]
    pred_areas = contingency.sum(axis=0)[pred_ids > 0]
    unions = gt_areas[:, None] + pred_areas[None, :] - intersections
    ious = intersections / np.maximum(unions, 1)
    matched = ious[ious > 0.5]
    denominator = (len(gt_areas) + len(pred_areas)) / 2
    dice, iou = dice_iou(pred > 0, truth > 0)
    best = np.max(ious, axis=1).mean() if ious.size else (0.0 if len(gt_areas) else float("nan"))
    return {"Dice": dice, "IoU": iou, "Best_IoU_GT": float(best),
            "PQ": float(matched.sum() / denominator) if denominator else 1.0,
            "pq_sum_iou": float(matched.sum()), "pq_denominator": denominator,
            "gt_instances": len(gt_areas), "pred_instances": len(pred_areas)}


def evaluate(pred_cl_labels, gt_cl_labels, pred_masks=None, gt_masks=None):
    """Evaluate the finalized instance-labeled centerline representation.

    All centerline metrics are derived from ``pred_cl_labels`` rather than a
    pre-instance raw network threshold.  Binary overlap and distance metrics use
    its foreground union; identity-sensitive metrics retain the labels.
    """
    pred_cl_labels = np.asarray(pred_cl_labels)
    gt_cl_labels = np.asarray(gt_cl_labels)
    if pred_cl_labels.shape != gt_cl_labels.shape:
        raise ValueError("Predicted and ground-truth instance centerlines must have the same shape")
    pred = pred_cl_labels > 0
    truth = gt_cl_labels > 0
    pred_skeleton, gt_skeleton = skeletonize(pred), skeletonize(truth)
    pred_length, gt_length = pred_skeleton.sum(), gt_skeleton.sum()
    pred_width = pred.sum() / pred_length if pred_length else 0.0
    gt_width = truth.sum() / gt_length if gt_length else 0.0
    row = {"Dice_c": dice_iou(pred, truth)[0], "F1_delta1": tolerance_f1(pred, truth),
           "E_LR": float(abs(pred_length - gt_length) / gt_length) if gt_length else float("nan"),
           "E_WR": float(abs(pred_width - gt_width) / gt_width) if gt_width else float("nan"),
           "pred_length_px": int(pred_length), "gt_length_px": int(gt_length),
           "pred_width_px": float(pred_width), "gt_width_px": float(gt_width),
           "gt_empty": int(not truth.any()), "pred_empty": int(not pred.any()),
           "HD95_px": float("nan"), "ASSD_px": float("nan")}
    if pred_skeleton.any() and gt_skeleton.any():
        pred_points, gt_points = np.argwhere(pred_skeleton), np.argwhere(gt_skeleton)
        forward = cKDTree(gt_points).query(pred_points)[0]
        backward = cKDTree(pred_points).query(gt_points)[0]
        row["HD95_px"] = float(max(np.percentile(forward, 95), np.percentile(backward, 95)))
        row["ASSD_px"] = float((forward.mean() + backward.mean()) / 2)
    penalized = np.hypot(*pred.shape) if pred.any() != truth.any() else 0.0
    row["HD95_empty_penalized_px"] = row["HD95_px"] if np.isfinite(row["HD95_px"]) else float(penalized)
    row["ASSD_empty_penalized_px"] = row["ASSD_px"] if np.isfinite(row["ASSD_px"]) else float(penalized)
    pred_beta, gt_beta = instance_betti(pred_cl_labels), instance_betti(gt_cl_labels)
    row.update(E_beta0=abs(pred_beta[0] - gt_beta[0]), E_beta1=abs(pred_beta[1] - gt_beta[1]),
               beta0_pred=pred_beta[0], beta0_gt=gt_beta[0], beta1_pred=pred_beta[1], beta1_gt=gt_beta[1])
    row.update(connectivity_errors(pred_cl_labels, gt_cl_labels))
    row.update(bifurcation_score(pred_cl_labels, gt_cl_labels))
    row["F1_inst_cl"] = instance_centerline_f1(pred_cl_labels, gt_cl_labels)
    row.update({key: float("nan") for key in ("Dice", "IoU", "Best_IoU_GT", "PQ", "pq_sum_iou", "pq_denominator", "gt_instances", "pred_instances")})
    if pred_masks is not None:
        row.update(mask_scores(pred_masks, gt_masks))
    return row
