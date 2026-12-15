import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from loss import CenterlineFullLoss, Loss4Segmentation, SegCenterlineConsistencyLoss, CenterlineTopologyRefineLoss, CenterlineCrossEntropyLoss, MarkerPeakSuppressionLoss, CenterlineAxisAlignmentLoss, SegCenterlineBridgeLoss, CenterlineJunctionSuppressionLoss, CenterlineCorridorContinuityLoss, InstanceAxisRepulsionLoss, CenterlineEndpointConnectionLoss, CenterlineSingleRouteLoss, CenterlineAxisContrastLoss, SegBoundaryClearanceLoss
from model.unet_att_twostreamseg_birefine import UnetAttentionTwoStreamBiRefine


def skeleton_f_measure(pred_prob: np.ndarray, gt_binary: np.ndarray, tolerance: int = 3, num_thresh: int = 100) -> float:
    gt = gt_binary > 0
    total_g = gt.sum()
    if total_g == 0:
        return 0.0
    gt_dist = distance_transform_edt(~gt)
    gt_tol = (gt_dist <= tolerance).ravel()
    pred_flat = np.clip(pred_prob, 0.0, 1.0).ravel()
    thresholds = np.linspace(0.0, 1.0, num_thresh).reshape(num_thresh, 1)
    pred_bin = pred_flat > thresholds
    total_p = pred_bin.sum(axis=1)
    tp = (pred_bin & gt_tol).sum(axis=1)
    precision = tp / (total_p + 1e-8)
    recall = np.minimum(tp / (total_g + 1e-8), 1.0)
    f = 2 * precision * recall / (precision + recall + 1e-8)
    return float(np.max(f))


def seg_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray):
    pred = pred_bin.astype(bool)
    gt = gt_bin.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    smooth = 1e-8
    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    prec = (tp + smooth) / (tp + fp + smooth)
    rec = (tp + smooth) / (tp + fn + smooth)
    f1 = (2 * prec * rec + smooth) / (prec + rec + smooth)
    return dice, iou, prec, rec, f1


def random_aug(arrays: list[np.ndarray], continuous_indices: set[int] | None = None) -> list[np.ndarray]:
    continuous_indices = continuous_indices or set()
    if np.random.rand() > 0.5:
        arrays = [cv2.flip(a, 1) for a in arrays]
    if np.random.rand() > 0.5:
        arrays = [cv2.flip(a, 0) for a in arrays]
    rot = int(np.random.randint(-15, 16))
    out = []
    for index, arr in enumerate(arrays):
        h, w = arr.shape
        mat = cv2.getRotationMatrix2D((w // 2, h // 2), rot, 1.0)
        interpolation = cv2.INTER_LINEAR if index in continuous_indices else cv2.INTER_NEAREST
        out.append(cv2.warpAffine(arr, mat, (w, h), flags=interpolation))
    return out


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    mask_u8 = (mask > 0).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    dil = cv2.dilate(mask_u8, kernel, iterations=1)
    ero = cv2.erode(mask_u8, kernel, iterations=1)
    return ((dil - ero) > 0).astype(np.float32)


def instance_touching_boundary(label_img: np.ndarray) -> np.ndarray:
    labels = label_img.astype(np.int32)
    touching = np.zeros(labels.shape, dtype=bool)
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        shifted = np.roll(labels, shift=(dy, dx), axis=(0, 1))
        valid = (labels > 0) & (shifted > 0) & (labels != shifted)
        touching |= valid
        touching |= np.roll(valid, shift=(-dy, -dx), axis=(0, 1))
    touching = cv2.dilate(touching.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    return touching.astype(np.float32)


def seed_map(label_img: np.ndarray) -> np.ndarray:
    out = np.zeros(label_img.shape, dtype=np.float32)
    kernel = np.ones((5, 5), np.uint8)
    for instance_id in np.unique(label_img):
        if instance_id == 0:
            continue
        comp = (label_img == instance_id).astype(np.uint8)
        eroded = cv2.erode(comp, kernel, iterations=1)
        if eroded.sum() == 0:
            eroded = comp
        out[eroded > 0] = 1.0
    return out


def instance_center_prior(label_img: np.ndarray) -> np.ndarray:
    labels = label_img.astype(np.int32)
    out = np.zeros(labels.shape, dtype=np.float32)
    for instance_id in np.unique(labels):
        if instance_id == 0:
            continue
        comp = labels == instance_id
        if not np.any(comp):
            continue
        dist = distance_transform_edt(comp)
        max_dist = float(dist[comp].max())
        if max_dist <= 0:
            out[comp] = np.maximum(out[comp], comp[comp].astype(np.float32))
            continue
        norm = np.zeros_like(dist, dtype=np.float32)
        norm[comp] = (dist[comp] / max_dist).astype(np.float32)
        out = np.maximum(out, norm)
    return np.clip(out, 0.0, 1.0)


def centerline_interior_map(centerline_binary: np.ndarray) -> np.ndarray:
    cl = (centerline_binary > 0).astype(np.uint8)
    neighbor_kernel = np.ones((3, 3), np.uint8)
    neighbor_kernel[1, 1] = 0
    neighbors = cv2.filter2D(cl, -1, neighbor_kernel, borderType=cv2.BORDER_CONSTANT)
    return ((cl > 0) & (neighbors >= 2)).astype(np.float32)


def endpoint_map(centerline_label: np.ndarray) -> np.ndarray:
    cl = (centerline_label > 0).astype(np.uint8)
    neighbor_kernel = np.ones((3, 3), np.uint8)
    neighbor_kernel[1, 1] = 0
    neighbors = cv2.filter2D(cl, -1, neighbor_kernel, borderType=cv2.BORDER_CONSTANT)
    endpoints = ((cl > 0) & (neighbors == 1)).astype(np.uint8)
    endpoints = cv2.dilate(endpoints, np.ones((5, 5), np.uint8), iterations=1)
    return endpoints.astype(np.float32)


def read_gray(path: str) -> np.ndarray:
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(path)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return arr


def distance_map_from_labels(mask_label: np.ndarray, centerline_label: np.ndarray) -> np.ndarray:
    """Build a normalized centerline-proximity map when maps/ is unavailable."""
    result = np.zeros(mask_label.shape, dtype=np.float32)
    for instance_id in np.unique(mask_label):
        if instance_id == 0:
            continue
        instance = mask_label == instance_id
        axis = centerline_label == instance_id
        if not np.any(instance) or not np.any(axis):
            continue
        ys, xs = np.nonzero(instance)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        local_instance = instance[y0:y1, x0:x1]
        distance = distance_transform_edt(~axis[y0:y1, x0:x1]).astype(np.float32)
        maximum = float(distance[local_instance].max())
        proximity = np.ones_like(distance) if maximum <= 0 else 1.0 - distance / maximum
        view = result[y0:y1, x0:x1]
        view[local_instance] = np.clip(proximity[local_instance], 0.0, 1.0)
    return result


class E5AuxDataset(Dataset):
    def __init__(self, root: str, is_train: bool = True, limit: int | None = None):
        self.root = root
        self.is_train = is_train
        self.img_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")
        self.cl_dir = os.path.join(root, "centerlines")
        self.map_dir = os.path.join(root, "maps")
        self.names = sorted(os.listdir(self.img_dir))
        if limit is not None and limit > 0:
            self.names = self.names[:limit]
        self.eps = 1e-6

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        img = read_gray(os.path.join(self.img_dir, name)).astype(np.float32)
        mask_label = read_gray(os.path.join(self.mask_dir, name)).astype(np.int32)
        cl_label = read_gray(os.path.join(self.cl_dir, name)).astype(np.int32)
        map_path = os.path.join(self.map_dir, name)
        if os.path.isfile(map_path):
            distance_map = read_gray(map_path).astype(np.float32)
        else:
            distance_map = distance_map_from_labels(mask_label, cl_label)
        if self.is_train:
            img, mask_label, cl_label, distance_map = random_aug(
                [img, mask_label, cl_label, distance_map], continuous_indices={0, 3}
            )
        img = img.astype(np.float32) / (float(img.max()) + self.eps)
        seg = (mask_label > 0).astype(np.float32)
        cl = (cl_label > 0).astype(np.float32)
        cl_dist = distance_transform_edt(cl <= 0).astype(np.float32)
        cl_interior = centerline_interior_map(cl).astype(np.float32)
        seg_center_prior = instance_center_prior(mask_label).astype(np.float32)
        boundary = np.maximum(binary_boundary(seg), instance_touching_boundary(mask_label))
        endpoint = endpoint_map(cl_label)
        seed = seed_map(mask_label)
        # Dataset maps are float32 in [0, 1]. Keep compatibility with exported
        # 8/16-bit maps without changing the already-normalized labels.
        map_max = float(distance_map.max())
        if map_max > 1.0:
            distance_map = distance_map / (65535.0 if map_max > 255.0 else 255.0)
        distance_map = np.clip(distance_map, 0.0, 1.0) * seg

        def tensor(x: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(x.astype(np.float32)).unsqueeze(0)

        targets = {
            "name": name,
            "image": tensor(img),
            "seg": tensor(seg),
            "cl": tensor(cl),
            "cl_dist": tensor(cl_dist),
            "cl_interior": tensor(cl_interior),
            "seg_center_prior": tensor(seg_center_prior),
            "boundary": tensor(boundary),
            "endpoint": tensor(endpoint),
            "seed": tensor(seed),
            "distance_map": tensor(distance_map),
        }
        return targets




def centerline_width_area_loss(logits: torch.Tensor, gt: torch.Tensor, target_ratio: float = 1.0) -> torch.Tensor:
    prob = torch.sigmoid(torch.clamp(logits, -15, 15))
    pred_area = prob.flatten(1).sum(dim=1).clamp_min(1.0)
    gt_area = gt.flatten(1).sum(dim=1).clamp_min(1.0)
    log_ratio = torch.log(pred_area / gt_area)
    target = torch.full_like(log_ratio, float(np.log(max(target_ratio, 1e-6))))
    return F.smooth_l1_loss(log_ratio, target)


def soft_erode2d(x: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-x, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-x, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.minimum(p1, p2)


def soft_dilate2d(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)


def soft_open2d(x: torch.Tensor) -> torch.Tensor:
    return soft_dilate2d(soft_erode2d(x))


def soft_skeletonize2d(x: torch.Tensor, iterations: int = 12) -> torch.Tensor:
    x = torch.clamp(x, 0.0, 1.0)
    skeleton = F.relu(x - soft_open2d(x))
    for _ in range(max(0, int(iterations))):
        x = soft_erode2d(x)
        delta = F.relu(x - soft_open2d(x))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return torch.clamp(skeleton, 0.0, 1.0)


class SoftCenterlineClDiceLoss(torch.nn.Module):
    def __init__(self, iterations: int = 12, eps: float = 1e-6):
        super().__init__()
        self.iterations = iterations
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(torch.clamp(logits, -15, 15))
        target = target.float()
        skel_pred = soft_skeletonize2d(prob, self.iterations)
        skel_target = soft_skeletonize2d(target, self.iterations)
        dims = tuple(range(1, prob.ndim))
        tprec = (skel_pred * target).sum(dim=dims) / (skel_pred.sum(dim=dims) + self.eps)
        tsens = (skel_target * prob).sum(dim=dims) / (skel_target.sum(dim=dims) + self.eps)
        cldice = (2.0 * tprec * tsens + self.eps) / (tprec + tsens + self.eps)
        return 1.0 - cldice.mean()


class CenterlineSkeletonRecallLoss(torch.nn.Module):
    def __init__(self, iterations: int = 4, eps: float = 1e-6):
        super().__init__()
        self.iterations = iterations
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(torch.clamp(logits, -15, 15))
        skel_target = soft_skeletonize2d(target.float(), self.iterations)
        dims = tuple(range(1, prob.ndim))
        recall = (prob * skel_target).sum(dim=dims) / (skel_target.sum(dim=dims) + self.eps)
        return 1.0 - recall.mean()




class CenterlineTverskyLoss(torch.nn.Module):
    def __init__(self, alpha: float = 0.7, beta: float = 0.3, eps: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(torch.clamp(logits, -15, 15))
        target = target.float()
        dims = tuple(range(1, prob.ndim))
        tp = (prob * target).sum(dim=dims)
        fp = (prob * (1.0 - target)).sum(dim=dims)
        fn = ((1.0 - prob) * target).sum(dim=dims)
        score = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return 1.0 - score.mean()



class CenterlineDistanceHeatmapLoss(torch.nn.Module):
    def __init__(self, sigma: float = 1.5, max_distance: float = 6.0):
        super().__init__()
        self.sigma = sigma
        self.max_distance = max_distance

    def forward(self, logits: torch.Tensor, gt_dist: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(torch.clamp(logits, -15, 15))
        sigma = max(float(self.sigma), 1e-6)
        target = torch.exp(-0.5 * torch.square(gt_dist.float() / sigma))
        support = (gt_dist.float() <= float(self.max_distance)).float()
        near_loss = F.smooth_l1_loss(prob * support, target * support, reduction="sum") / support.sum().clamp_min(1.0)
        far = 1.0 - support
        far_loss = (prob * far).sum() / far.sum().clamp_min(1.0)
        return near_loss + 0.25 * far_loss

def hard_negative_band_loss(logits: torch.Tensor, gt: torch.Tensor, gt_dist: torch.Tensor, band_radius: float = 2.0) -> torch.Tensor:
    prob = torch.sigmoid(torch.clamp(logits, -15, 15))
    near_off_center = ((gt <= 0) & (gt_dist > 0) & (gt_dist <= band_radius)).float()
    denom = near_off_center.sum().clamp_min(1.0)
    return (prob * near_off_center).sum() / denom


def interior_connectivity_loss(logits: torch.Tensor, interior: torch.Tensor, min_neighbor_response: float = 1.25) -> torch.Tensor:
    prob = torch.sigmoid(torch.clamp(logits, -15, 15))
    kernel = torch.ones((1, 1, 3, 3), dtype=prob.dtype, device=prob.device)
    kernel[:, :, 1, 1] = 0
    neighbor_response = F.conv2d(prob, kernel, padding=1)
    denom = interior.sum().clamp_min(1.0)
    return (F.relu(min_neighbor_response - neighbor_response) * interior).sum() / denom


def centerline_width_ratio_np(pred_binary: np.ndarray) -> float:
    pred = pred_binary.astype(bool)
    if pred.sum() == 0:
        return 0.0
    skel = skeletonize(pred)
    skel_area = float(skel.sum())
    if skel_area <= 0:
        return 0.0
    return float(pred.sum()) / skel_area

def soft_boundary_from_logits(logits: torch.Tensor) -> torch.Tensor:
    prob = torch.sigmoid(torch.clamp(logits, -15, 15))
    high = F.max_pool2d(prob, kernel_size=3, stride=1, padding=1)
    low = -F.max_pool2d(-prob, kernel_size=3, stride=1, padding=1)
    return torch.clamp(high - low, 0.0, 1.0)


def soft_endpoint_from_centerline(logits: torch.Tensor) -> torch.Tensor:
    prob = torch.sigmoid(torch.clamp(logits, -15, 15))
    kernel = torch.ones((1, 1, 3, 3), dtype=prob.dtype, device=prob.device)
    kernel[:, :, 1, 1] = 0
    neigh = F.conv2d(prob, kernel, padding=1)
    endpointness = torch.relu(1.5 - neigh) / 1.5
    return prob * endpointness


def make_optimizer(model: torch.nn.Module, lr: float):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)


def load_training_state(model: torch.nn.Module, optimizer: torch.optim.Optimizer | None, checkpoint_path: str, device: torch.device, resume_optimizer: bool = False) -> dict:
    payload = torch.load(checkpoint_path, map_location=device)
    meta = {"epoch": None, "best_score": None, "has_optimizer": False, "checkpoint_type": "state_dict"}
    if isinstance(payload, dict) and "model" in payload:
        load_info = model.load_state_dict(payload["model"], strict=True)
        meta["epoch"] = payload.get("epoch")
        meta["best_score"] = payload.get("best_score")
        meta["has_optimizer"] = "optimizer" in payload
        meta["checkpoint_type"] = "checkpoint"
        if resume_optimizer and optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        meta["load_info"] = str(load_info)
        return meta
    load_info = model.load_state_dict(payload, strict=True)
    meta["load_info"] = str(load_info)
    return meta


def save_training_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_score: float) -> None:
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
    }, path)


def downsample_centerline_target(target: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if target.shape[-2:] == size:
        return target
    pooled = F.adaptive_max_pool2d(target.float(), output_size=size)
    return (pooled > 0).float()


def multiscale_centerline_loss(outputs: tuple[torch.Tensor, ...], target: torch.Tensor, loss_cl) -> torch.Tensor:
    total = target.new_tensor(0.0)
    scales = (0.5, 0.3, 0.2)
    for logits, weight in zip(outputs, scales):
        scaled_target = downsample_centerline_target(target, logits.shape[-2:])
        dl, bl = loss_cl(logits, scaled_target)
        total = total + weight * (dl + bl)
    return total


def distance_field_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    foreground: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked value/gradient regression plus background suppression."""
    pred = torch.sigmoid(torch.clamp(logits, -15, 15))
    fg = foreground.float()
    value = F.smooth_l1_loss(pred * fg, target * fg, reduction="sum") / fg.sum().clamp_min(1.0)
    background = 1.0 - fg
    outside = (pred * background).sum() / background.sum().clamp_min(1.0)
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    valid_x = fg[..., :, 1:] * fg[..., :, :-1]
    valid_y = fg[..., 1:, :] * fg[..., :-1, :]
    grad_x = (torch.abs(pred_dx - target_dx) * valid_x).sum() / valid_x.sum().clamp_min(1.0)
    grad_y = (torch.abs(pred_dy - target_dy) * valid_y).sum() / valid_y.sum().clamp_min(1.0)
    return value + 0.25 * outside, 0.5 * (grad_x + grad_y)


def centerline_distance_consistency_loss(
    centerline_logits: torch.Tensor,
    distance_logits: torch.Tensor,
    foreground: torch.Tensor,
) -> torch.Tensor:
    """Make centerline probability concentrate on high distance-field ridges."""
    cl_prob = torch.sigmoid(torch.clamp(centerline_logits, -15, 15))
    dist_prob = torch.sigmoid(torch.clamp(distance_logits, -15, 15))
    fg = foreground.float()
    cl_on_low_distance = (cl_prob * (1.0 - dist_prob) * fg).sum() / (cl_prob * fg).sum().clamp_min(1.0)
    dist_peak_without_cl = (F.relu(dist_prob - 0.75) * (1.0 - F.max_pool2d(cl_prob, 5, 1, 2)) * fg).sum()
    dist_peak_without_cl = dist_peak_without_cl / (F.relu(dist_prob - 0.75) * fg).sum().clamp_min(1.0)
    return cl_on_low_distance + 0.5 * dist_peak_without_cl

def train_epoch(model, loader, optimizer, device, loss_cl, loss_seg, consistency_loss_fn, topology_refine_loss_fn, centerline_ce_loss_fn, marker_peak_loss_fn, axis_alignment_loss_fn, seg_bridge_loss_fn, junction_loss_fn, corridor_loss_fn, axis_repulsion_loss_fn, endpoint_connection_loss_fn, single_route_loss_fn, axis_contrast_loss_fn, boundary_clearance_loss_fn, centerline_cldice_loss_fn, skeleton_recall_loss_fn, centerline_tversky_loss_fn, centerline_heatmap_loss_fn, weights):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="E5 train"):
        img = batch["image"].to(device)
        seg = batch["seg"].to(device)
        cl = batch["cl"].to(device)
        cl_dist = batch["cl_dist"].to(device)
        cl_interior = batch["cl_interior"].to(device)
        boundary = batch["boundary"].to(device)
        endpoint = batch["endpoint"].to(device)
        seed = batch["seed"].to(device)
        seg_center_prior = batch["seg_center_prior"].to(device)
        distance_target = batch["distance_map"].to(device)
        optimizer.zero_grad()
        outputs = model(img)
        pred_seg, _, _, _, pred_cl, cl128, cl64, cl32 = outputs[:8]
        pred_distance = outputs[8] if len(outputs) > 8 else None
        dc, bc = loss_cl(pred_cl, cl)
        deep_cl_loss = multiscale_centerline_loss((cl128, cl64, cl32), cl, loss_cl)
        ds, bs = loss_seg(pred_seg, seg)
        pred_boundary = soft_boundary_from_logits(pred_seg)
        pred_endpoint = soft_endpoint_from_centerline(pred_cl)
        seg_prob = torch.sigmoid(torch.clamp(pred_seg, -15, 15))
        boundary_loss = F.binary_cross_entropy(pred_boundary, boundary)
        endpoint_loss = F.binary_cross_entropy(torch.clamp(pred_endpoint, 1e-6, 1 - 1e-6), endpoint)
        seed_loss = F.binary_cross_entropy(torch.clamp(seg_prob, 1e-6, 1 - 1e-6), seed)
        width_loss = centerline_width_area_loss(pred_cl, cl, weights["width_target_ratio"])
        band_loss = hard_negative_band_loss(pred_cl, cl, cl_dist, weights["band_radius"])
        connectivity_loss = interior_connectivity_loss(pred_cl, cl_interior, weights["min_neighbor_response"])
        consistency_loss = consistency_loss_fn(pred_seg, pred_cl, cl, cl_dist)
        topology_refine_loss = topology_refine_loss_fn(pred_cl, cl, cl_dist, cl_interior, endpoint)
        centerline_ce_loss = centerline_ce_loss_fn(pred_cl, cl, cl_dist)
        marker_peak_loss = marker_peak_loss_fn(pred_cl, cl, cl_interior, endpoint)
        axis_alignment_loss = axis_alignment_loss_fn(pred_cl, seg, seg_center_prior, cl)
        seg_bridge_loss = seg_bridge_loss_fn(pred_seg, cl, seg_center_prior)
        junction_loss = junction_loss_fn(pred_cl, seg, seg_center_prior, cl)
        corridor_loss = corridor_loss_fn(pred_cl, cl, cl_dist, seg)
        axis_repulsion_loss = axis_repulsion_loss_fn(pred_cl, seg, seg_center_prior)
        endpoint_connection_loss = endpoint_connection_loss_fn(pred_cl, cl, cl_interior, endpoint)
        single_route_loss = single_route_loss_fn(pred_cl, seg, seg_center_prior, cl_dist)
        axis_contrast_loss = axis_contrast_loss_fn(pred_cl, seg, seg_center_prior, cl)
        boundary_clearance_loss = boundary_clearance_loss_fn(pred_seg, seg, cl, cl_dist)
        centerline_cldice_loss = centerline_cldice_loss_fn(pred_cl, cl)
        skeleton_recall_loss = skeleton_recall_loss_fn(pred_cl, cl)
        centerline_tversky_loss = centerline_tversky_loss_fn(pred_cl, cl)
        centerline_heatmap_loss = centerline_heatmap_loss_fn(pred_cl, cl_dist)
        if pred_distance is not None:
            distance_loss, distance_grad_loss = distance_field_loss(pred_distance, distance_target, seg)
            distance_consistency_loss = centerline_distance_consistency_loss(pred_cl, pred_distance, seg)
        else:
            distance_loss = pred_cl.new_tensor(0.0)
            distance_grad_loss = pred_cl.new_tensor(0.0)
            distance_consistency_loss = pred_cl.new_tensor(0.0)
        loss = (
            weights["cl"] * (dc + bc)
            + weights["seg"] * (ds + bs)
            + weights["boundary"] * boundary_loss
            + weights["endpoint"] * endpoint_loss
            + weights["seed"] * seed_loss
            + weights["width"] * width_loss
            + weights["band"] * band_loss
            + weights["connectivity"] * connectivity_loss
            + weights["deep_cl"] * deep_cl_loss
            + weights["consistency"] * consistency_loss
            + weights["topology_refine"] * topology_refine_loss
            + weights["centerline_ce"] * centerline_ce_loss
            + weights["marker_peak"] * marker_peak_loss
            + weights["axis_alignment"] * axis_alignment_loss
            + weights["seg_bridge"] * seg_bridge_loss
            + weights["junction"] * junction_loss
            + weights["corridor"] * corridor_loss
            + weights["axis_repulsion"] * axis_repulsion_loss
            + weights["endpoint_connection"] * endpoint_connection_loss
            + weights["single_route"] * single_route_loss
            + weights["axis_contrast"] * axis_contrast_loss
            + weights["boundary_clearance"] * boundary_clearance_loss
            + weights["centerline_cldice"] * centerline_cldice_loss
            + weights["skeleton_recall"] * skeleton_recall_loss
            + weights["centerline_tversky"] * centerline_tversky_loss
            + weights["centerline_heatmap"] * centerline_heatmap_loss
            + weights["distance"] * distance_loss
            + weights["distance_gradient"] * distance_grad_loss
            + weights["distance_consistency"] * distance_consistency_loss
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
        optimizer.step()
        total_loss += float(loss.item())
    return total_loss / max(1, len(loader))


def validate(model, loader, device):
    model.eval()
    cl_f, cl_dice, width_ratio, width_err, seg_dice, seg_iou, distance_mae = [], [], [], [], [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="E5 val"):
            img = batch["image"].to(device)
            seg = batch["seg"].numpy()
            cl = batch["cl"].numpy()
            outputs = model(img)
            pred_seg, _, _, _, pred_cl, cl128, cl64, cl32 = outputs[:8]
            seg_prob = torch.sigmoid(pred_seg).squeeze(1).cpu().numpy()
            cl_prob = torch.sigmoid(pred_cl).squeeze(1).cpu().numpy()
            for i in range(seg_prob.shape[0]):
                dice, iou, _, _, _ = seg_metrics(seg_prob[i] > 0.5, seg[i, 0] > 0)
                seg_dice.append(dice)
                seg_iou.append(iou)
                gt_cl = cl[i, 0] > 0
                pred_cl_bin = cl_prob[i] > 0.5
                cl_dice.append(seg_metrics(pred_cl_bin, gt_cl)[0])
                pred_wr = centerline_width_ratio_np(pred_cl_bin)
                gt_wr = centerline_width_ratio_np(gt_cl)
                width_ratio.append(pred_wr)
                width_err.append(abs(pred_wr - gt_wr))
                cl_f.append(skeleton_f_measure(cl_prob[i], cl[i, 0]))
            if len(outputs) > 8:
                pred_distance = torch.sigmoid(outputs[8]).cpu().numpy()
                target_distance = batch["distance_map"].numpy()
                fg = batch["seg"].numpy() > 0
                for i in range(pred_distance.shape[0]):
                    valid = fg[i, 0]
                    if np.any(valid):
                        distance_mae.append(float(np.mean(np.abs(pred_distance[i, 0][valid] - target_distance[i, 0][valid]))))
    return {
        "seg_dice": float(np.mean(seg_dice)) if seg_dice else 0.0,
        "seg_iou": float(np.mean(seg_iou)) if seg_iou else 0.0,
        "cl_dice": float(np.mean(cl_dice)) if cl_dice else 0.0,
        "cl_f": float(np.mean(cl_f)) if cl_f else 0.0,
        "cl_width_ratio": float(np.mean(width_ratio)) if width_ratio else 0.0,
        "cl_width_err": float(np.mean(width_err)) if width_err else 0.0,
        "distance_mae": float(np.mean(distance_mae)) if distance_mae else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train E5 BiRefine with boundary, endpoint, and seed auxiliary supervision.")
    parser.add_argument("--train-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/train")
    parser.add_argument("--val-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid")
    parser.add_argument("--out-dir", default="experiments/runs/E5_birefine_boundary_endpoint_aux")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model-variant", default="birefine", choices=["birefine"])
    parser.add_argument(
        "--interaction-mode",
        default="full",
        choices=[
            "full",
            "none",
            "s2c_only",
            "c2s_only",
            "residual_gate_no_cgmr",
            "direct_gate",
            "additive",
            "concat",
            "mask_refine_logits",
            "mask_refine_support",
        ],
        help="BiRefine task-interaction ablation mode. Default keeps the original full model.",
    )
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--width-weight", type=float, default=0.08)
    parser.add_argument("--band-weight", type=float, default=0.08)
    parser.add_argument("--connectivity-weight", type=float, default=0.04)
    parser.add_argument("--width-target-ratio", type=float, default=1.0)
    parser.add_argument("--band-radius", type=float, default=2.0)
    parser.add_argument("--min-neighbor-response", type=float, default=1.25)
    parser.add_argument("--deep-cl-weight", type=float, default=0.15)
    parser.add_argument("--consistency-weight", type=float, default=0.10)
    parser.add_argument("--consistency-support-radius", type=int, default=2)
    parser.add_argument("--consistency-min-seg-support", type=float, default=0.75)
    parser.add_argument("--consistency-outside-margin", type=float, default=0.50)
    parser.add_argument("--consistency-boundary-band-radius", type=float, default=2.5)
    parser.add_argument("--topology-refine-weight", type=float, default=0.0)
    parser.add_argument("--topology-ridge-band-radius", type=float, default=2.5)
    parser.add_argument("--topology-ridge-margin", type=float, default=0.35)
    parser.add_argument("--centerline-ce-weight", type=float, default=0.0)
    parser.add_argument("--centerline-ce-offband-radius", type=float, default=2.5)
    parser.add_argument("--marker-peak-weight", type=float, default=0.0)
    parser.add_argument("--marker-peak-margin", type=float, default=0.10)
    parser.add_argument("--marker-endpoint-boost", type=float, default=0.05)
    parser.add_argument("--axis-alignment-weight", type=float, default=0.0)
    parser.add_argument("--axis-target-power", type=float, default=2.0)
    parser.add_argument("--axis-outside-weight", type=float, default=1.0)
    parser.add_argument("--axis-offaxis-weight", type=float, default=1.0)
    parser.add_argument("--seg-bridge-weight", type=float, default=0.0)
    parser.add_argument("--seg-bridge-support-radius", type=int, default=2)
    parser.add_argument("--seg-bridge-min-center-support", type=float, default=0.85)
    parser.add_argument("--seg-bridge-center-prior-threshold", type=float, default=0.6)
    parser.add_argument("--junction-weight", type=float, default=0.0)
    parser.add_argument("--junction-allowed-neighbors", type=float, default=2.2)
    parser.add_argument("--junction-support-prior-threshold", type=float, default=0.5)
    parser.add_argument("--junction-margin", type=float, default=0.15)
    parser.add_argument("--corridor-weight", type=float, default=0.0)
    parser.add_argument("--corridor-radius", type=float, default=2.5)
    parser.add_argument("--corridor-min-response", type=float, default=0.65)
    parser.add_argument("--corridor-gap-power", type=float, default=2.0)
    parser.add_argument("--corridor-outside-penalty", type=float, default=0.35)
    parser.add_argument("--axis-repulsion-weight", type=float, default=0.0)
    parser.add_argument("--axis-repulsion-prior-threshold", type=float, default=0.55)
    parser.add_argument("--axis-repulsion-local-max-margin", type=float, default=0.12)
    parser.add_argument("--axis-repulsion-support-radius", type=int, default=1)
    parser.add_argument("--endpoint-connection-weight", type=float, default=0.0)
    parser.add_argument("--endpoint-interior-margin", type=float, default=0.12)
    parser.add_argument("--endpoint-min-response", type=float, default=0.55)
    parser.add_argument("--endpoint-max-response", type=float, default=0.92)
    parser.add_argument("--single-route-weight", type=float, default=0.0)
    parser.add_argument("--single-route-radius", type=float, default=2.5)
    parser.add_argument("--single-route-dominance-margin", type=float, default=0.08)
    parser.add_argument("--single-route-support-threshold", type=float, default=0.55)
    parser.add_argument("--axis-contrast-weight", type=float, default=0.0)
    parser.add_argument("--axis-contrast-core-threshold", type=float, default=0.72)
    parser.add_argument("--axis-contrast-ring-threshold", type=float, default=0.35)
    parser.add_argument("--axis-contrast-min-gap", type=float, default=0.28)
    parser.add_argument("--axis-contrast-ring-penalty", type=float, default=0.6)
    parser.add_argument("--boundary-clearance-weight", type=float, default=0.0)
    parser.add_argument("--boundary-clearance-radius", type=float, default=2.5)
    parser.add_argument("--boundary-clearance-max-axis-boundary", type=float, default=0.12)
    parser.add_argument("--boundary-clearance-min-boundary", type=float, default=0.30)
    parser.add_argument("--centerline-cldice-weight", type=float, default=0.0)
    parser.add_argument("--centerline-cldice-iters", type=int, default=12)
    parser.add_argument("--skeleton-recall-weight", type=float, default=0.0)
    parser.add_argument("--skeleton-recall-iters", type=int, default=4)
    parser.add_argument("--centerline-tversky-weight", type=float, default=0.0)
    parser.add_argument("--centerline-tversky-alpha", type=float, default=0.7)
    parser.add_argument("--centerline-tversky-beta", type=float, default=0.3)
    parser.add_argument("--centerline-heatmap-weight", type=float, default=0.0)
    parser.add_argument("--centerline-heatmap-sigma", type=float, default=1.5)
    parser.add_argument("--centerline-heatmap-max-distance", type=float, default=6.0)
    parser.add_argument("--distance-weight", type=float, default=0.0, help="Supervise the explicit maps/ distance-field output.")
    parser.add_argument("--distance-gradient-weight", type=float, default=0.0, help="Preserve distance-field slopes and valleys.")
    parser.add_argument("--distance-consistency-weight", type=float, default=0.0, help="Bidirectional centerline-distance ridge consistency.")
    parser.add_argument("--resume-from", default=None, help="Path to a saved model/checkpoint to continue training from.")
    parser.add_argument("--resume-optimizer", action="store_true", help="Also restore optimizer state when loading a full checkpoint.")
    parser.add_argument("--resume-epoch", type=int, default=-1, help="Manual starting epoch override. Use -1 to infer from checkpoint.")
    parser.add_argument("--append-metrics", action="store_true", help="Append to existing metrics.csv instead of overwriting it.")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds = E5AuxDataset(args.train_root, is_train=True, limit=args.limit_train or None)
    val_ds = E5AuxDataset(args.val_root, is_train=False, limit=args.limit_val or None)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    model = UnetAttentionTwoStreamBiRefine(interaction_mode=args.interaction_mode).to(device).float()
    optimizer = make_optimizer(model, args.lr)
    start_epoch = 0
    loss_cl = CenterlineFullLoss()
    loss_seg = Loss4Segmentation()
    consistency_loss_fn = SegCenterlineConsistencyLoss(
        support_radius=args.consistency_support_radius,
        min_seg_support=args.consistency_min_seg_support,
        outside_margin=args.consistency_outside_margin,
        boundary_band_radius=args.consistency_boundary_band_radius,
    )
    topology_refine_loss_fn = CenterlineTopologyRefineLoss(
        ridge_band_radius=args.topology_ridge_band_radius,
        ridge_margin=args.topology_ridge_margin,
    )
    centerline_ce_loss_fn = CenterlineCrossEntropyLoss(
        offband_radius=args.centerline_ce_offband_radius,
    )
    marker_peak_loss_fn = MarkerPeakSuppressionLoss(
        interior_peak_margin=args.marker_peak_margin,
        endpoint_peak_boost=args.marker_endpoint_boost,
    )
    axis_alignment_loss_fn = CenterlineAxisAlignmentLoss(
        target_power=args.axis_target_power,
        outside_weight=args.axis_outside_weight,
        offaxis_weight=args.axis_offaxis_weight,
    )
    seg_bridge_loss_fn = SegCenterlineBridgeLoss(
        support_radius=args.seg_bridge_support_radius,
        min_center_support=args.seg_bridge_min_center_support,
        center_prior_threshold=args.seg_bridge_center_prior_threshold,
    )
    junction_loss_fn = CenterlineJunctionSuppressionLoss(
        allowed_neighbors=args.junction_allowed_neighbors,
        support_prior_threshold=args.junction_support_prior_threshold,
        junction_margin=args.junction_margin,
    )
    corridor_loss_fn = CenterlineCorridorContinuityLoss(
        corridor_radius=args.corridor_radius,
        min_corridor_response=args.corridor_min_response,
        gap_power=args.corridor_gap_power,
        outside_penalty=args.corridor_outside_penalty,
    )
    axis_repulsion_loss_fn = InstanceAxisRepulsionLoss(
        prior_threshold=args.axis_repulsion_prior_threshold,
        local_max_margin=args.axis_repulsion_local_max_margin,
        support_radius=args.axis_repulsion_support_radius,
    )
    endpoint_connection_loss_fn = CenterlineEndpointConnectionLoss(
        interior_margin=args.endpoint_interior_margin,
        endpoint_min_response=args.endpoint_min_response,
        endpoint_max_response=args.endpoint_max_response,
    )
    single_route_loss_fn = CenterlineSingleRouteLoss(
        route_radius=args.single_route_radius,
        local_dominance_margin=args.single_route_dominance_margin,
        support_threshold=args.single_route_support_threshold,
    )
    axis_contrast_loss_fn = CenterlineAxisContrastLoss(
        core_threshold=args.axis_contrast_core_threshold,
        ring_threshold=args.axis_contrast_ring_threshold,
        min_contrast=args.axis_contrast_min_gap,
        ring_penalty=args.axis_contrast_ring_penalty,
    )
    boundary_clearance_loss_fn = SegBoundaryClearanceLoss(
        center_radius=args.boundary_clearance_radius,
        min_boundary_response=args.boundary_clearance_min_boundary,
        axis_clearance=args.boundary_clearance_max_axis_boundary,
    )
    centerline_cldice_loss_fn = SoftCenterlineClDiceLoss(iterations=args.centerline_cldice_iters)
    skeleton_recall_loss_fn = CenterlineSkeletonRecallLoss(iterations=args.skeleton_recall_iters)
    centerline_tversky_loss_fn = CenterlineTverskyLoss(alpha=args.centerline_tversky_alpha, beta=args.centerline_tversky_beta)
    centerline_heatmap_loss_fn = CenterlineDistanceHeatmapLoss(sigma=args.centerline_heatmap_sigma, max_distance=args.centerline_heatmap_max_distance)
    if args.resume_from:
        resume_meta = load_training_state(model, optimizer, args.resume_from, device, resume_optimizer=args.resume_optimizer)
        if args.resume_epoch >= 0:
            start_epoch = args.resume_epoch
        elif resume_meta.get("epoch") is not None:
            start_epoch = int(resume_meta["epoch"]) + 1
        print({
            "resume_from": args.resume_from,
            "resume_optimizer": args.resume_optimizer,
            "resume_epoch": start_epoch,
            "checkpoint_type": resume_meta.get("checkpoint_type"),
            "has_optimizer": resume_meta.get("has_optimizer"),
            "load_info": resume_meta.get("load_info"),
        }, flush=True)
    elif args.resume_epoch >= 0:
        start_epoch = args.resume_epoch

    weights = {
        "cl": 0.6,
        "seg": 0.4,
        "boundary": 0.08,
        "endpoint": 0.04,
        "seed": 0.04,
        "width": args.width_weight,
        "band": args.band_weight,
        "connectivity": args.connectivity_weight,
        "deep_cl": args.deep_cl_weight,
        "consistency": args.consistency_weight,
        "topology_refine": args.topology_refine_weight,
        "centerline_ce": args.centerline_ce_weight,
        "marker_peak": args.marker_peak_weight,
        "axis_alignment": args.axis_alignment_weight,
        "seg_bridge": args.seg_bridge_weight,
        "junction": args.junction_weight,
        "corridor": args.corridor_weight,
        "axis_repulsion": args.axis_repulsion_weight,
        "endpoint_connection": args.endpoint_connection_weight,
        "single_route": args.single_route_weight,
        "axis_contrast": args.axis_contrast_weight,
        "boundary_clearance": args.boundary_clearance_weight,
        "centerline_cldice": args.centerline_cldice_weight,
        "skeleton_recall": args.skeleton_recall_weight,
        "centerline_tversky": args.centerline_tversky_weight,
        "centerline_heatmap": args.centerline_heatmap_weight,
        "distance": args.distance_weight,
        "distance_gradient": args.distance_gradient_weight,
        "distance_consistency": args.distance_consistency_weight,
        "width_target_ratio": args.width_target_ratio,
        "band_radius": args.band_radius,
        "min_neighbor_response": args.min_neighbor_response,
    }
    best_score = -1.0
    if args.resume_from:
        resume_score = resume_meta.get("best_score")
        if resume_score is not None:
            best_score = float(resume_score)

    log_path = out_dir / "metrics.csv"
    fieldnames = ["epoch", "train_loss", "seg_dice", "seg_iou", "cl_dice", "cl_f", "cl_width_ratio", "cl_width_err", "distance_mae", "score"]
    write_header = True
    mode = "w"
    if args.append_metrics and log_path.exists():
        mode = "a"
        write_header = False

    with open(log_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for epoch in range(start_epoch, start_epoch + args.epochs):
            train_loss = train_epoch(model, train_loader, optimizer, device, loss_cl, loss_seg, consistency_loss_fn, topology_refine_loss_fn, centerline_ce_loss_fn, marker_peak_loss_fn, axis_alignment_loss_fn, seg_bridge_loss_fn, junction_loss_fn, corridor_loss_fn, axis_repulsion_loss_fn, endpoint_connection_loss_fn, single_route_loss_fn, axis_contrast_loss_fn, boundary_clearance_loss_fn, centerline_cldice_loss_fn, skeleton_recall_loss_fn, centerline_tversky_loss_fn, centerline_heatmap_loss_fn, weights)
            metrics = validate(model, val_loader, device)
            width_penalty = min(metrics["cl_width_err"], 1.0)
            distance_penalty = 0.0
            score = 0.25 * metrics["seg_dice"] + 0.35 * metrics["cl_f"] + 0.30 * metrics["cl_dice"] - 0.10 * width_penalty - 0.05 * distance_penalty
            row = {"epoch": epoch, "train_loss": train_loss, **metrics, "score": score}
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
            if score > best_score:
                best_score = score
                torch.save(model.state_dict(), out_dir / "best_model.pth")
                save_training_checkpoint(out_dir / "best_checkpoint.pth", model, optimizer, epoch, best_score)
            if (epoch + 1) % 5 == 0:
                torch.save(model.state_dict(), out_dir / f"epoch_{epoch}_model.pth")
                save_training_checkpoint(out_dir / f"epoch_{epoch}_checkpoint.pth", model, optimizer, epoch, best_score)


if __name__ == "__main__":
    main()












