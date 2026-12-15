import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    dice = (2 * inter + 1e-8) / (pred.sum() + gt.sum() + 1e-8)
    iou = (inter + 1e-8) / (union + 1e-8)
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
    precision = (dist_to_gt[pred] <= tolerance).sum() / (pred.sum() + 1e-8)
    recall = (dist_to_pred[gt] <= tolerance).sum() / (gt.sum() + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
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
    return abs(pred_len - gt_len) / (gt_len + 1e-8)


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

