import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from skimage.morphology import skeletonize


_EPS = 1e-8


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    dice = (2 * inter + _EPS) / (pred.sum() + gt.sum() + _EPS)
    iou = (inter + _EPS) / (union + _EPS)
    return float(dice), float(iou)


def skeletonized_dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred_skel = skeletonize(np.asarray(pred).astype(bool))
    gt_skel = skeletonize(np.asarray(gt).astype(bool))
    return dice_iou(pred_skel, gt_skel)


def centerline_width_ratio(binary: np.ndarray) -> float:
    mask = np.asarray(binary).astype(bool)
    raw_len = float(np.count_nonzero(mask))
    if raw_len == 0.0:
        return 0.0
    skel_len = float(np.count_nonzero(skeletonize(mask)))
    if skel_len == 0.0:
        return float("nan")
    return raw_len / skel_len


def centerline_f1_with_tolerance(pred: np.ndarray, gt: np.ndarray, tolerance: int = 3) -> tuple[float, float, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0, 1.0, 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0, 0.0, 0.0
    dist_to_gt = distance_transform_edt(~gt)
    dist_to_pred = distance_transform_edt(~pred)
    precision = (dist_to_gt[pred] <= tolerance).sum() / (pred.sum() + _EPS)
    recall = (dist_to_pred[gt] <= tolerance).sum() / (gt.sum() + _EPS)
    f1 = 2 * precision * recall / (precision + recall + _EPS)
    return float(precision), float(recall), float(f1)


def instance_centerline_scores(pred_label: np.ndarray, gt_label: np.ndarray, tolerance: int = 3) -> dict[str, float]:
    scores = []
    for instance_id in np.unique(gt_label):
        if instance_id == 0:
            continue
        _, _, f1 = centerline_f1_with_tolerance(pred_label == instance_id, gt_label == instance_id, tolerance)
        scores.append(f1)
    return {
        "mean_instance_centerline_f1": float(np.mean(scores)) if scores else 0.0,
        "num_instances": float(len(scores)),
    }


def centerline_length_error(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_len = float(np.count_nonzero(pred))
    gt_len = float(np.count_nonzero(gt))
    if pred_len == 0.0 and gt_len == 0.0:
        return 0.0
    if gt_len == 0.0:
        return float("nan")
    return abs(pred_len - gt_len) / (gt_len + _EPS)


def endpoints(binary: np.ndarray) -> np.ndarray:
    mask = np.asarray(binary).astype(bool)
    coords = np.argwhere(mask)
    if coords.size == 0:
        return coords.reshape(0, 2)
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant")
    neighbor_count = np.zeros(mask.shape, dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor_count += padded[1 + dy : 1 + dy + mask.shape[0], 1 + dx : 1 + dx + mask.shape[1]]
    return np.argwhere(mask & (neighbor_count == 1))


def endpoint_error(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_ep = endpoints(pred)
    gt_ep = endpoints(gt)
    if len(pred_ep) == 0 and len(gt_ep) == 0:
        return 0.0
    if len(pred_ep) == 0 or len(gt_ep) == 0:
        return float("nan")
    gt_tree = cKDTree(gt_ep)
    pred_tree = cKDTree(pred_ep)
    pred_to_gt = gt_tree.query(pred_ep, k=1)[0]
    gt_to_pred = pred_tree.query(gt_ep, k=1)[0]
    return float((np.mean(pred_to_gt) + np.mean(gt_to_pred)) * 0.5)


def _bidirectional_point_distances(pred: np.ndarray, gt: np.ndarray, skeletonize_input: bool = True):
    """Return nearest-neighbour distances in both directions.

    Distances are in pixels. For centerline evaluation, skeletonization is enabled
    by default so that line thickness does not dominate the geometric distances.
    """
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    if skeletonize_input:
        pred = skeletonize(pred)
        gt = skeletonize(gt)

    pred_pts = np.argwhere(pred)
    gt_pts = np.argwhere(gt)
    if len(pred_pts) == 0 and len(gt_pts) == 0:
        return np.array([0.0]), np.array([0.0])
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return None, None

    gt_tree = cKDTree(gt_pts)
    pred_tree = cKDTree(pred_pts)
    pred_to_gt = gt_tree.query(pred_pts, k=1)[0]
    gt_to_pred = pred_tree.query(gt_pts, k=1)[0]
    return pred_to_gt.astype(np.float64), gt_to_pred.astype(np.float64)


def hausdorff_distance_95(pred: np.ndarray, gt: np.ndarray, skeletonize_input: bool = True) -> float:
    """Symmetric 95th-percentile Hausdorff distance (HD95), in pixels."""
    pred_to_gt, gt_to_pred = _bidirectional_point_distances(pred, gt, skeletonize_input)
    if pred_to_gt is None:
        return float("nan")
    return float(max(np.percentile(pred_to_gt, 95), np.percentile(gt_to_pred, 95)))


def average_symmetric_surface_distance(pred: np.ndarray, gt: np.ndarray, skeletonize_input: bool = True) -> float:
    """Average symmetric nearest-neighbour distance (ASSD), in pixels."""
    pred_to_gt, gt_to_pred = _bidirectional_point_distances(pred, gt, skeletonize_input)
    if pred_to_gt is None:
        return float("nan")
    return float((pred_to_gt.mean() + gt_to_pred.mean()) * 0.5)


def instance_iou_matrix(pred_label: np.ndarray, gt_label: np.ndarray):
    """Return IoU matrix with rows=GT instances and cols=predicted instances."""
    gt_ids = np.asarray([int(v) for v in np.unique(gt_label) if v != 0], dtype=np.int32)
    pred_ids = np.asarray([int(v) for v in np.unique(pred_label) if v != 0], dtype=np.int32)
    ious = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)

    pred_masks = {pid: pred_label == pid for pid in pred_ids}
    for i, gid in enumerate(gt_ids):
        g = gt_label == gid
        for j, pid in enumerate(pred_ids):
            p = pred_masks[pid]
            inter = np.logical_and(g, p).sum()
            if inter == 0:
                continue
            union = g.sum() + p.sum() - inter
            ious[i, j] = inter / (union + _EPS)
    return ious, gt_ids, pred_ids


def match_instances_at_iou(pred_label: np.ndarray, gt_label: np.ndarray, threshold: float = 0.5):
    """One-to-one GT/pred matching maximizing total IoU, then applying threshold."""
    ious, gt_ids, pred_ids = instance_iou_matrix(pred_label, gt_label)
    if ious.size == 0:
        return [], len(gt_ids), len(pred_ids), ious

    row_ind, col_ind = linear_sum_assignment(-ious)
    matches = []
    for r, c in zip(row_ind, col_ind):
        if ious[r, c] >= threshold:
            matches.append((int(gt_ids[r]), int(pred_ids[c]), float(ious[r, c])))
    return matches, len(gt_ids), len(pred_ids), ious


def instance_precision_recall_at_iou(pred_label: np.ndarray, gt_label: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Score-free instance precision/recall at a fixed IoU threshold.

    IMPORTANT: Label PNGs do not contain per-instance confidence scores. Therefore
    a true COCO-style AP (area under a confidence-ranked precision-recall curve)
    cannot be recovered. `ap_like` below is the precision at this single operating
    point and is kept for compatibility with AP@0.5/AP@0.75 reporting requests.
    """
    matches, n_gt, n_pred, _ = match_instances_at_iou(pred_label, gt_label, threshold)
    tp = len(matches)
    fp = n_pred - tp
    fn = n_gt - tp
    precision = tp / (tp + fp + _EPS)
    recall = tp / (tp + fn + _EPS)
    f1 = 2 * precision * recall / (precision + recall + _EPS)
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "ap_like": float(precision),
    }


def panoptic_quality(pred_label: np.ndarray, gt_label: np.ndarray, iou_threshold: float = 0.5) -> dict[str, float]:
    """Compute class-agnostic PQ, SQ, and RQ using one-to-one IoU matching."""
    matches, n_gt, n_pred, _ = match_instances_at_iou(pred_label, gt_label, iou_threshold)
    tp = len(matches)
    fp = n_pred - tp
    fn = n_gt - tp
    sum_iou = float(sum(m[2] for m in matches))
    denom = tp + 0.5 * fp + 0.5 * fn
    pq = sum_iou / (denom + _EPS) if denom > 0 else 1.0
    sq = sum_iou / (tp + _EPS) if tp > 0 else 0.0
    rq = tp / (denom + _EPS) if denom > 0 else 1.0
    return {
        "pq": float(pq),
        "sq": float(sq),
        "rq": float(rq),
        "pq_tp": float(tp),
        "pq_fp": float(fp),
        "pq_fn": float(fn),
        "pq_sum_iou": float(sum_iou),
    }
