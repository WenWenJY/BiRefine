import torch
import torch.nn as nn
import torch.nn.functional as F

class ClDiceLoss(nn.Module):
    def __init__(self, tolerance=1, smooth=1e-8):
        super().__init__()
        self.tol = tolerance
        self.smooth = smooth
        self.dilate_kernel = torch.ones((2*self.tol+1, 2*self.tol+1), dtype=torch.float32)

    def forward(self, logits, gt, gt_dist=None):
        pred = torch.sigmoid(torch.clamp(logits, -15, 15))
        gt_skeleton = gt
        B, C, H, W = gt.shape
        kernel = self.dilate_kernel.to(logits.device).unsqueeze(0).unsqueeze(0)
        dilated_gt = F.conv2d(gt, kernel, padding=self.tol) > 0
        dilated_gt = dilated_gt.float()
        skel_inter = torch.sum(pred * gt_skeleton)
        sum_pred = torch.sum(pred)
        sum_gt = torch.sum(gt_skeleton)
        cl_dice = (2 * skel_inter + self.smooth) / (sum_pred + sum_gt + self.smooth)
        return 1 - cl_dice

class SkeletonRecallLoss(nn.Module):
    def __init__(self, tolerance=2):
        super().__init__()
        self.tol = tolerance
        self.eps = 1e-8

    def forward(self, logits, gt, gt_dist):
        pred = torch.sigmoid(torch.clamp(logits, -15, 15))
        valid_region = (gt_dist <= self.tol).float()
        tp = torch.sum(pred * gt * valid_region)
        total_gt = torch.sum(gt) + self.eps
        recall = tp / total_gt
        return 1 - recall

class NeighborhoodThinLoss(nn.Module):
    def __init__(self, allowed_neighbors=2.0):
        super().__init__()
        self.allowed_neighbors = allowed_neighbors

    def forward(self, logits):
        pred = torch.sigmoid(torch.clamp(logits, -15, 15))
        kernel = torch.ones((1, 1, 3, 3), dtype=pred.dtype, device=pred.device)
        kernel[:, :, 1, 1] = 0
        neighbor_sum = F.conv2d(pred, kernel, padding=1)
        over_dense = F.relu(neighbor_sum - self.allowed_neighbors)
        return (pred * over_dense).mean()


class CenterlineCrossEntropyLoss(nn.Module):
    def __init__(self, offband_radius=2.5, center_weight=2.0, offband_weight=1.0):
        super().__init__()
        self.offband_radius = float(offband_radius)
        self.center_weight = float(center_weight)
        self.offband_weight = float(offband_weight)

    def forward(self, cl_logits, gt_cl, gt_cl_dist=None):
        logits = torch.clamp(cl_logits, -15, 15)
        gt_cl = (gt_cl > 0).float()
        weight = torch.ones_like(gt_cl)
        weight = weight + gt_cl * (self.center_weight - 1.0)
        if gt_cl_dist is not None:
            offband = ((gt_cl <= 0) * (gt_cl_dist > 0) * (gt_cl_dist <= self.offband_radius)).float()
            weight = weight + offband * self.offband_weight
        return F.binary_cross_entropy_with_logits(logits, gt_cl, weight=weight)


class MarkerPeakSuppressionLoss(nn.Module):
    def __init__(self, interior_peak_margin=0.10, endpoint_peak_boost=0.05):
        super().__init__()
        self.interior_peak_margin = float(interior_peak_margin)
        self.endpoint_peak_boost = float(endpoint_peak_boost)

    def _local_peakness(self, cl_prob: torch.Tensor) -> torch.Tensor:
        pooled = F.max_pool2d(cl_prob, kernel_size=5, stride=1, padding=2)
        return torch.relu(cl_prob - (pooled - self.interior_peak_margin))

    def forward(self, cl_logits, gt_cl, gt_interior=None, gt_endpoint=None):
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))
        gt_cl = (gt_cl > 0).float()
        interior = gt_cl if gt_interior is None else (gt_interior > 0).float()
        endpoint = torch.zeros_like(gt_cl) if gt_endpoint is None else (gt_endpoint > 0).float()
        peakness = self._local_peakness(cl_prob)

        # Suppress multiple strong interior maxima inside a single worm centerline.
        interior_denom = interior.sum().clamp_min(1.0)
        interior_peak_penalty = (peakness * interior).sum() / interior_denom

        # Encourage actual endpoints to stay slightly more prominent than the interior background.
        endpoint_denom = endpoint.sum().clamp_min(1.0)
        endpoint_reward = (cl_prob * endpoint).sum() / endpoint_denom if torch.count_nonzero(endpoint) > 0 else 0.0
        interior_mean = (cl_prob * interior).sum() / interior_denom
        endpoint_margin_penalty = F.relu((interior_mean + self.endpoint_peak_boost) - endpoint_reward) if torch.count_nonzero(endpoint) > 0 else cl_prob.new_tensor(0.0)
        return interior_peak_penalty + endpoint_margin_penalty


class CenterlineAxisAlignmentLoss(nn.Module):
    def __init__(self, target_power=2.0, outside_weight=1.0, offaxis_weight=1.0):
        super().__init__()
        self.target_power = float(target_power)
        self.outside_weight = float(outside_weight)
        self.offaxis_weight = float(offaxis_weight)

    def forward(self, cl_logits, gt_seg, gt_center_prior, gt_cl=None):
        logits = torch.clamp(cl_logits, -15, 15)
        cl_prob = torch.sigmoid(logits)
        gt_seg = (gt_seg > 0).float()
        gt_center_prior = torch.clamp(gt_center_prior.float(), 0.0, 1.0)
        center_target = torch.pow(gt_center_prior, self.target_power)
        if gt_cl is not None:
            center_target = torch.maximum(center_target, (gt_cl > 0).float())
        weight = 1.0 + gt_seg * (1.0 + gt_center_prior)
        axis_bce = F.binary_cross_entropy_with_logits(logits, center_target, weight=weight)

        outside_loss = (cl_prob * (1.0 - gt_seg)).mean()
        inside_mask = gt_seg.sum().clamp_min(1.0)
        offaxis_loss = (cl_prob * gt_seg * (1.0 - gt_center_prior)).sum() / inside_mask
        return axis_bce + self.outside_weight * outside_loss + self.offaxis_weight * offaxis_loss


class SegCenterlineBridgeLoss(nn.Module):
    def __init__(self, support_radius=2, min_center_support=0.85, center_prior_threshold=0.6):
        super().__init__()
        self.support_radius = int(support_radius)
        self.min_center_support = float(min_center_support)
        self.center_prior_threshold = float(center_prior_threshold)

    def forward(self, seg_logits, gt_cl, gt_center_prior):
        seg_prob = torch.sigmoid(torch.clamp(seg_logits, -15, 15))
        gt_cl = (gt_cl > 0).float()
        gt_center_prior = torch.clamp(gt_center_prior.float(), 0.0, 1.0)
        axis_mask = torch.maximum(gt_cl, (gt_center_prior >= self.center_prior_threshold).float())
        kernel = 2 * self.support_radius + 1
        support = F.avg_pool2d(seg_prob, kernel_size=kernel, stride=1, padding=self.support_radius)
        denom = axis_mask.sum().clamp_min(1.0)
        return (F.relu(self.min_center_support - support) * axis_mask).sum() / denom


class CenterlineJunctionSuppressionLoss(nn.Module):
    def __init__(self, allowed_neighbors=2.2, support_prior_threshold=0.5, junction_margin=0.15):
        super().__init__()
        self.allowed_neighbors = float(allowed_neighbors)
        self.support_prior_threshold = float(support_prior_threshold)
        self.junction_margin = float(junction_margin)

    def forward(self, cl_logits, gt_seg=None, gt_center_prior=None, gt_cl=None):
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))
        kernel = torch.ones((1, 1, 3, 3), dtype=cl_prob.dtype, device=cl_prob.device)
        kernel[:, :, 1, 1] = 0
        neighbor_sum = F.conv2d(cl_prob, kernel, padding=1)

        if gt_center_prior is not None:
            support = (gt_center_prior >= self.support_prior_threshold).float()
        elif gt_cl is not None:
            support = (gt_cl > 0).float()
        elif gt_seg is not None:
            support = (gt_seg > 0).float()
        else:
            support = torch.ones_like(cl_prob)

        over_branch = F.relu(neighbor_sum - self.allowed_neighbors)
        junction_penalty = (cl_prob * over_branch * support).sum() / support.sum().clamp_min(1.0)

        endpoint_bonus = cl_prob.new_tensor(0.0)
        if gt_cl is not None:
            gt_cl_bin = (gt_cl > 0).float()
            interior = torch.clamp(gt_cl_bin - F.max_pool2d(gt_cl_bin, kernel_size=3, stride=1, padding=1) + gt_cl_bin, 0.0, 1.0)
            endpoint_bonus = ((neighbor_sum * cl_prob) * interior).sum() / interior.sum().clamp_min(1.0)
            endpoint_bonus = self.junction_margin * endpoint_bonus

        return junction_penalty + endpoint_bonus


class CenterlineCorridorContinuityLoss(nn.Module):
    def __init__(self, corridor_radius=2.5, min_corridor_response=0.65, gap_power=2.0, outside_penalty=0.35):
        super().__init__()
        self.corridor_radius = float(corridor_radius)
        self.min_corridor_response = float(min_corridor_response)
        self.gap_power = float(gap_power)
        self.outside_penalty = float(outside_penalty)

    def forward(self, cl_logits, gt_cl, gt_cl_dist=None, gt_seg=None):
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))
        gt_cl = (gt_cl > 0).float()
        if gt_cl_dist is not None:
            corridor = ((gt_cl_dist >= 0) & (gt_cl_dist <= self.corridor_radius)).float()
            corridor = torch.maximum(corridor, gt_cl)
        else:
            kernel = torch.ones((1, 1, 5, 5), dtype=cl_prob.dtype, device=cl_prob.device)
            corridor = (F.conv2d(gt_cl, kernel, padding=2) > 0).float()

        kernel_len = torch.tensor(
            [
                [[0.0, 0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0, 0.0, 0.0]],
            ],
            dtype=cl_prob.dtype,
            device=cl_prob.device,
        ).view(1, 1, 5, 5)
        kernel_wid = torch.tensor(
            [
                [[0.0, 0.0, 0.0, 0.0, 0.0],
                 [0.0, 0.0, 0.0, 0.0, 0.0],
                 [1.0, 1.0, 1.0, 1.0, 1.0],
                 [0.0, 0.0, 0.0, 0.0, 0.0],
                 [0.0, 0.0, 0.0, 0.0, 0.0]],
            ],
            dtype=cl_prob.dtype,
            device=cl_prob.device,
        ).view(1, 1, 5, 5)

        resp_len = F.conv2d(cl_prob, kernel_len, padding=2) / 5.0
        resp_wid = F.conv2d(cl_prob, kernel_wid, padding=2) / 5.0
        best_resp = torch.maximum(resp_len, resp_wid)

        gap_penalty = torch.pow(F.relu(self.min_corridor_response - best_resp), self.gap_power)
        corridor_loss = (gap_penalty * corridor).sum() / corridor.sum().clamp_min(1.0)

        if gt_seg is not None:
            gt_seg = (gt_seg > 0).float()
            outside = cl_prob * (1.0 - gt_seg)
            outside_loss = outside.mean()
        else:
            outside_loss = cl_prob.new_tensor(0.0)

        return corridor_loss + self.outside_penalty * outside_loss


class InstanceAxisRepulsionLoss(nn.Module):
    def __init__(self, prior_threshold=0.55, local_max_margin=0.12, support_radius=1):
        super().__init__()
        self.prior_threshold = float(prior_threshold)
        self.local_max_margin = float(local_max_margin)
        self.support_radius = int(support_radius)

    def forward(self, cl_logits, gt_seg, gt_center_prior):
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))
        gt_seg = (gt_seg > 0).float()
        gt_center_prior = torch.clamp(gt_center_prior.float(), 0.0, 1.0)
        axis_region = ((gt_center_prior >= self.prior_threshold).float() * gt_seg)
        if self.support_radius > 0:
            kernel = 2 * self.support_radius + 1
            axis_region = (F.max_pool2d(axis_region, kernel_size=kernel, stride=1, padding=self.support_radius) > 0).float() * gt_seg

        pooled = F.max_pool2d(cl_prob, kernel_size=5, stride=1, padding=2)
        surplus = F.relu(cl_prob - (pooled - self.local_max_margin))
        repulsion = (surplus * axis_region).sum() / axis_region.sum().clamp_min(1.0)

        off_axis = gt_seg * (1.0 - axis_region)
        off_axis_loss = (cl_prob * off_axis).sum() / off_axis.sum().clamp_min(1.0)
        return repulsion + 0.5 * off_axis_loss


class CenterlineEndpointConnectionLoss(nn.Module):
    def __init__(self, interior_margin=0.12, endpoint_min_response=0.55, endpoint_max_response=0.92):
        super().__init__()
        self.interior_margin = float(interior_margin)
        self.endpoint_min_response = float(endpoint_min_response)
        self.endpoint_max_response = float(endpoint_max_response)

    def forward(self, cl_logits, gt_cl, gt_interior=None, gt_endpoint=None):
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))
        gt_cl = (gt_cl > 0).float()
        interior = gt_cl if gt_interior is None else (gt_interior > 0).float()
        endpoint = torch.zeros_like(gt_cl) if gt_endpoint is None else (gt_endpoint > 0).float()

        interior_mean = (cl_prob * interior).sum() / interior.sum().clamp_min(1.0)
        endpoint_mean = (cl_prob * endpoint).sum() / endpoint.sum().clamp_min(1.0) if torch.count_nonzero(endpoint) > 0 else interior_mean

        endpoint_floor = F.relu(self.endpoint_min_response - endpoint_mean)
        endpoint_ceiling = F.relu(endpoint_mean - self.endpoint_max_response)
        endpoint_balance = F.relu((interior_mean - endpoint_mean) - self.interior_margin)
        return endpoint_floor + 0.5 * endpoint_ceiling + endpoint_balance


class CenterlineSingleRouteLoss(nn.Module):
    def __init__(self, route_radius=2.5, local_dominance_margin=0.08, support_threshold=0.55):
        super().__init__()
        self.route_radius = float(route_radius)
        self.local_dominance_margin = float(local_dominance_margin)
        self.support_threshold = float(support_threshold)

    def forward(self, cl_logits, gt_seg, gt_center_prior, gt_cl_dist=None):
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))
        gt_seg = (gt_seg > 0).float()
        gt_center_prior = torch.clamp(gt_center_prior.float(), 0.0, 1.0)

        if gt_cl_dist is not None:
            route_band = ((gt_cl_dist >= 0) & (gt_cl_dist <= self.route_radius)).float() * gt_seg
        else:
            route_band = ((gt_center_prior >= self.support_threshold).float() * gt_seg)

        axis_core = ((gt_center_prior >= self.support_threshold).float() * gt_seg)
        if torch.count_nonzero(axis_core) == 0:
            axis_core = route_band

        pooled_3 = F.max_pool2d(cl_prob, kernel_size=3, stride=1, padding=1)
        pooled_5 = F.max_pool2d(cl_prob, kernel_size=5, stride=1, padding=2)
        dominance_gap = F.relu((pooled_5 - pooled_3) - self.local_dominance_margin)
        route_split_loss = (dominance_gap * route_band).sum() / route_band.sum().clamp_min(1.0)

        route_support = (cl_prob * axis_core).sum() / axis_core.sum().clamp_min(1.0)
        route_floor_loss = F.relu(self.support_threshold - route_support)
        return route_split_loss + route_floor_loss




class CenterlineAxisContrastLoss(nn.Module):
    def __init__(self, core_threshold=0.72, ring_threshold=0.35, min_contrast=0.28, ring_penalty=0.6):
        super().__init__()
        self.core_threshold = float(core_threshold)
        self.ring_threshold = float(ring_threshold)
        self.min_contrast = float(min_contrast)
        self.ring_penalty = float(ring_penalty)

    def forward(self, cl_logits, gt_seg, gt_center_prior, gt_cl=None):
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))
        gt_seg = (gt_seg > 0).float()
        gt_center_prior = torch.clamp(gt_center_prior.float(), 0.0, 1.0)

        axis_core = ((gt_center_prior >= self.core_threshold).float() * gt_seg)
        if gt_cl is not None:
            axis_core = torch.maximum(axis_core, (gt_cl > 0).float()) * gt_seg

        lateral_ring = ((gt_center_prior >= self.ring_threshold).float() * (gt_center_prior < self.core_threshold).float() * gt_seg)
        if torch.count_nonzero(axis_core) == 0:
            axis_core = ((gt_center_prior >= self.ring_threshold).float() * gt_seg)
        if torch.count_nonzero(lateral_ring) == 0:
            lateral_ring = (gt_seg * (1.0 - axis_core))

        core_mean = (cl_prob * axis_core).sum() / axis_core.sum().clamp_min(1.0)
        ring_mean = (cl_prob * lateral_ring).sum() / lateral_ring.sum().clamp_min(1.0)
        contrast_loss = F.relu(self.min_contrast - (core_mean - ring_mean))
        ring_suppress = ring_mean
        return contrast_loss + self.ring_penalty * ring_suppress


class SegBoundaryClearanceLoss(nn.Module):
    def __init__(self, center_radius=2.5, min_boundary_response=0.30, axis_clearance=0.12):
        super().__init__()
        self.center_radius = float(center_radius)
        self.min_boundary_response = float(min_boundary_response)
        self.axis_clearance = float(axis_clearance)

    def _soft_boundary(self, seg_prob: torch.Tensor) -> torch.Tensor:
        high = F.max_pool2d(seg_prob, kernel_size=3, stride=1, padding=1)
        low = -F.max_pool2d(-seg_prob, kernel_size=3, stride=1, padding=1)
        return torch.clamp(high - low, 0.0, 1.0)

    def forward(self, seg_logits, gt_seg, gt_cl=None, gt_cl_dist=None):
        seg_prob = torch.sigmoid(torch.clamp(seg_logits, -15, 15))
        gt_seg = (gt_seg > 0).float()
        pred_boundary = self._soft_boundary(seg_prob)

        if gt_cl_dist is not None:
            center_band = ((gt_cl_dist >= 0) & (gt_cl_dist <= self.center_radius)).float() * gt_seg
        elif gt_cl is not None:
            kernel = torch.ones((1, 1, 5, 5), dtype=seg_prob.dtype, device=seg_prob.device)
            center_band = (F.conv2d((gt_cl > 0).float(), kernel, padding=2) > 0).float() * gt_seg
        else:
            center_band = gt_seg

        boundary_clearance = (pred_boundary * center_band).sum() / center_band.sum().clamp_min(1.0)
        clearance_loss = F.relu(boundary_clearance - self.axis_clearance)

        gt_boundary = torch.clamp(F.max_pool2d(gt_seg, kernel_size=3, stride=1, padding=1) - F.max_pool2d(-gt_seg, kernel_size=3, stride=1, padding=1), 0.0, 1.0)
        gt_boundary = (gt_boundary > 0).float()
        support_loss = F.relu(self.min_boundary_response - (pred_boundary * gt_boundary).sum() / gt_boundary.sum().clamp_min(1.0)) if torch.count_nonzero(gt_boundary) > 0 else pred_boundary.new_tensor(0.0)
        return clearance_loss + 0.5 * support_loss

class CenterlineTopologyRefineLoss(nn.Module):
    def __init__(
        self,
        ridge_band_radius=2.5,
        ridge_margin=0.35,
        endpoint_interior_weight=1.0,
        ridge_weight=1.0,
    ):
        super().__init__()
        self.ridge_band_radius = float(ridge_band_radius)
        self.ridge_margin = float(ridge_margin)
        self.endpoint_interior_weight = float(endpoint_interior_weight)
        self.ridge_weight = float(ridge_weight)

    def _soft_endpointness(self, cl_prob: torch.Tensor) -> torch.Tensor:
        kernel = torch.ones((1, 1, 3, 3), dtype=cl_prob.dtype, device=cl_prob.device)
        kernel[:, :, 1, 1] = 0
        neigh = F.conv2d(cl_prob, kernel, padding=1)
        endpointness = torch.relu(1.5 - neigh) / 1.5
        return cl_prob * endpointness

    def forward(self, cl_logits, gt_cl, gt_cl_dist=None, gt_cl_interior=None, gt_endpoint=None):
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))
        gt_cl = (gt_cl > 0).float()
        gt_cl_interior = gt_cl if gt_cl_interior is None else (gt_cl_interior > 0).float()
        gt_endpoint = torch.zeros_like(gt_cl) if gt_endpoint is None else (gt_endpoint > 0).float()

        endpointness = self._soft_endpointness(cl_prob)
        interior_denom = gt_cl_interior.sum().clamp_min(1.0)
        interior_endpoint_loss = (endpointness * gt_cl_interior).sum() / interior_denom

        center_denom = gt_cl.sum().clamp_min(1.0)
        center_score = (cl_prob * gt_cl).sum() / center_denom
        if gt_cl_dist is not None:
            off_band = ((gt_cl <= 0) & (gt_cl_dist > 0) & (gt_cl_dist <= self.ridge_band_radius)).float()
        else:
            off_band = (gt_cl <= 0).float()
        off_denom = off_band.sum().clamp_min(1.0)
        off_score = (cl_prob * off_band).sum() / off_denom
        ridge_loss = F.relu(self.ridge_margin - (center_score - off_score))

        endpoint_target_loss = 0.0
        if torch.count_nonzero(gt_endpoint) > 0:
            endpoint_target_denom = gt_endpoint.sum().clamp_min(1.0)
            endpoint_target_loss = ((1.0 - endpointness) * gt_endpoint).sum() / endpoint_target_denom

        return (
            self.endpoint_interior_weight * interior_endpoint_loss
            + self.ridge_weight * ridge_loss
            + 0.5 * endpoint_target_loss
        )

class SegCenterlineConsistencyLoss(nn.Module):
    def __init__(
        self,
        support_radius=2,
        min_seg_support=0.75,
        outside_margin=0.5,
        boundary_band_radius=2.5,
    ):
        super().__init__()
        self.support_radius = int(support_radius)
        self.min_seg_support = float(min_seg_support)
        self.outside_margin = float(outside_margin)
        self.boundary_band_radius = float(boundary_band_radius)

    def _soft_boundary(self, seg_prob):
        high = F.max_pool2d(seg_prob, kernel_size=3, stride=1, padding=1)
        low = -F.max_pool2d(-seg_prob, kernel_size=3, stride=1, padding=1)
        return torch.clamp(high - low, 0.0, 1.0)

    def forward(self, seg_logits, cl_logits, gt_cl=None, gt_cl_dist=None):
        seg_prob = torch.sigmoid(torch.clamp(seg_logits, -15, 15))
        cl_prob = torch.sigmoid(torch.clamp(cl_logits, -15, 15))

        # Centerline must stay inside a confident segmentation region.
        outside_loss = (cl_prob * F.relu(self.outside_margin - seg_prob)).mean()

        kernel = 2 * self.support_radius + 1
        seg_support = F.avg_pool2d(seg_prob, kernel_size=kernel, stride=1, padding=self.support_radius)
        if gt_cl is not None:
            support_mask = (gt_cl > 0).float()
        else:
            support_mask = (cl_prob > 0.5).float().detach()
        support_denom = support_mask.sum().clamp_min(1.0)
        support_loss = (F.relu(self.min_seg_support - seg_support) * support_mask).sum() / support_denom

        boundary_prob = self._soft_boundary(seg_prob)
        if gt_cl_dist is not None:
            center_band = (gt_cl_dist <= self.boundary_band_radius).float()
        elif gt_cl is not None:
            center_band = (gt_cl > 0).float()
        else:
            center_band = cl_prob.detach()
        band_denom = center_band.sum().clamp_min(1.0)
        boundary_cross_loss = (boundary_prob * center_band).sum() / band_denom

        return outside_loss + support_loss + boundary_cross_loss

class DiceLoss2(nn.Module):
    def __init__(self, smooth=1.):
        super().__init__()
        self.smooth = smooth
    def forward(self, preds_logits, targets):
        preds_logits = torch.clamp(preds_logits, min=-15.0, max=15.0)
        pred = torch.sigmoid(preds_logits)
        m1 = pred.flatten(1)
        m2 = targets.flatten(1)
        inter = (m1 * m2).sum()
        sum1 = m1.sum()
        sum2 = m2.sum()
        denom = torch.clamp(sum1 + sum2, min=self.smooth)
        return 1 - (2.0 * inter + self.smooth) / denom

class FocalBCE(nn.Module):
    def __init__(self, pos_w=15, gamma=2):
        super().__init__()
        self.pos_w = pos_w
        self.gamma = gamma
    def forward(self, logits, targets):
        device = logits.device
        logits = torch.clamp(logits, min=-15.0, max=15.0)
        bce = F.binary_cross_entropy_with_logits(
            logits, targets.float(),
            pos_weight=torch.tensor([self.pos_w], device=device),
            reduction='none'
        )
        p = torch.exp(-bce)
        focal = ((1 - p) ** self.gamma) * bce
        return focal.mean()

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1.):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    def forward(self, preds_logits, targets):
        preds_logits = torch.clamp(preds_logits, min=-15.0, max=15.0)
        pred = torch.sigmoid(preds_logits)
        m1 = pred.flatten(1)
        m2 = targets.flatten(1)
        tp = (m1 * m2).sum()
        fp = (m1 * (1 - m2)).sum()
        fn = ((1 - m1) * m2).sum()
        denom = tp + self.alpha * fp + self.beta * fn
        denom = torch.clamp(denom, min=self.smooth)
        tv = (tp + self.smooth) / denom
        return 1 - tv

class SmoothContinuityLoss(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, logits):
        logits = torch.clamp(logits, min=-15.0, max=15.0)
        pred = torch.sigmoid(logits)
        # 鍨傜洿骞虫粦鎹熷け锛氱浉閭昏
        loss_y = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
        # 姘村钩骞虫粦鎹熷け锛氱浉閭诲垪
        loss_x = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
        return (loss_x.mean() + loss_y.mean()) / 2

class SoftSkeletonFLoss(nn.Module):
    def __init__(self, tolerance=1, eps=1e-8):
        super().__init__()
        self.sigma = tolerance / 3.0
        self.eps = eps
    def forward(self, logits, gt, gt_dist):
        logits = torch.clamp(logits, min=-15.0, max=15.0)
        pred = torch.sigmoid(logits)
        weight = torch.exp(-(gt_dist ** 2) / (2 * self.sigma ** 2))
        tp = (pred * weight).sum()
        total_p = pred.sum()
        total_g = gt.sum()
        if total_p < self.eps or total_g < self.eps:
            return torch.tensor(0.0, device=logits.device)
        prec = tp / total_p
        rec = tp / total_g
        f = 2 * prec * rec / (prec + rec + self.eps)
        return 1 - f

# seg鈥憈wostream鎹熷け
class CenterlineBaseLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_dice = 0.6
        self.w_bce = 0.8
        self.dice = DiceLoss2()
        self.bce = FocalBCE(pos_w=15, gamma=0)
    def forward(self, logits, targets, gt_dist=None):
        dl = self.dice(logits, targets) * self.w_dice
        bl = self.bce(logits, targets) * self.w_bce
        return dl, bl

class CenterlineAdvLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_dice = 0.4
        self.w_focal = 0.6
        self.w_tv = 0.3
        self.w_recall = 0.2
        self.dice = DiceLoss2()
        self.focal = FocalBCE(pos_w=15, gamma=2)
        self.tv = TverskyLoss()
        self.skel_recall = SkeletonRecallLoss(tolerance=1)
    def forward(self, logits, targets, gt_dist=None):
        dl = self.dice(logits, targets) * self.w_dice
        fl = self.focal(logits, targets) * self.w_focal
        tvl = self.tv(logits, targets) * self.w_tv
        extra = 0
        if gt_dist is not None:
            extra += self.skel_recall(logits, targets, gt_dist) * self.w_recall
        return dl, fl + tvl + extra

class CenterlineFullLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_dice = 0.4
        self.w_focal = 0.4
        self.w_smooth = 0.1
        self.w_thin = 0.2
        self.dice = DiceLoss2()
        self.focal = FocalBCE(15, 2)
        self.smooth = SmoothContinuityLoss()
        self.thin_loss = NeighborhoodThinLoss()

    def forward(self, logits, targets, gt_dist=None):
        dl = self.dice(logits, targets) * self.w_dice
        fl = self.focal(logits, targets) * self.w_focal
        extra_loss = 0.0
        extra_loss += self.smooth(logits) * self.w_smooth
        extra_loss += self.thin_loss(logits) * self.w_thin
        return dl, fl + extra_loss

# dist鈥憈wostream鎹熷け
class CenterlineDistBaseLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_dice = 0.6
        self.w_bce = 0.8
        self.tol = 1.0
        self.dice = DiceLoss2()
    def forward(self, logits, targets, gt_dist=None):
        device = logits.device
        logits = torch.clamp(logits, min=-15.0, max=15.0)
        dl = self.dice(logits, targets) * self.w_dice
        if gt_dist is not None:
            mask = (gt_dist < self.tol).float()
            bce = F.binary_cross_entropy_with_logits(logits, targets.float(), weight=mask)
        else:
            pos_w = torch.tensor([15.0], device=device)
            bce = F.binary_cross_entropy_with_logits(logits, targets.float(), pos_weight=pos_w)
        bl = bce * self.w_bce
        return dl, bl

class CenterlineDistAdvLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_dice = 0.4
        self.w_focal = 0.6
        self.w_recall = 0.2
        self.dice = DiceLoss2()
        self.focal = FocalBCE(15, 2)
        self.skel_recall = SkeletonRecallLoss(1)
    def forward(self, logits, targets, gt_dist):
        dl = self.dice(logits, targets) * self.w_dice
        fl = self.focal(logits, targets) * self.w_focal
        rec_loss = self.skel_recall(logits, targets, gt_dist) * self.w_recall
        return dl, fl + rec_loss

class CenterlineDistFullLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_dice = 0.4
        self.w_focal = 0.4
        self.w_cldice = 0.3
        self.w_softf = 0.2
        self.w_thin = 0.2
        self.dice = DiceLoss2()
        self.focal = FocalBCE(15, 2)
        self.cldice = ClDiceLoss(1)
        self.soft_f = SoftSkeletonFLoss(1)
        self.thin_loss = NeighborhoodThinLoss()
    def forward(self, logits, targets, gt_dist):
        dl = self.dice(logits, targets) * self.w_dice
        fl = self.focal(logits, targets) * self.w_focal
        cld = self.cldice(logits, targets, gt_dist) * self.w_cldice
        sf = self.soft_f(logits, targets, gt_dist) * self.w_softf
        thin = self.thin_loss(logits) * self.w_thin
        return dl, fl + cld + sf + thin

class Loss4DistanceMatrix(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_mse = 1.0
        self.mse = nn.MSELoss()
    def forward(self, pred_logits, gt_dist):
        pred_logits = torch.clamp(pred_logits, min=-15.0, max=15.0)
        pred = torch.sigmoid(pred_logits)
        return self.mse(pred, gt_dist) * self.w_mse

class Loss4Segmentation(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_dice = 0.5
        self.w_bce = 0.5
        self.dice = DiceLoss2()
        self.bce = nn.BCEWithLogitsLoss()
    def forward(self, logits, seg_gt):
        logits = torch.clamp(logits, min=-15.0, max=15.0)
        d = self.dice(logits, seg_gt) * self.w_dice
        b = self.bce(logits, seg_gt.float()) * self.w_bce
        return d, b

class DistillMSELoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = torch.nn.MSELoss()
    def forward(self, stu_list, tea_list):
        loss = 0.0
        for s, t in zip(stu_list, tea_list):
            s_clamp = torch.clamp(s, min=-15, max=15)
            t_clamp = torch.clamp(t, min=-15, max=15)
            loss += self.mse(torch.sigmoid(s_clamp), torch.sigmoid(t_clamp))
        return loss / len(stu_list)
