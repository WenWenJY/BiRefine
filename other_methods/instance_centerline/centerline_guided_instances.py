import argparse
import os

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

from centerlineProcess import connect_centerline_fast
from other_methods.common.png_instance import list_image_names, read_gray, read_label, write_label_png

def remove_small_labels(label_img: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0:
        return label_img
    out = label_img.copy()
    for instance_id in np.unique(label_img):
        if instance_id == 0:
            continue
        if np.count_nonzero(label_img == instance_id) < min_size:
            out[label_img == instance_id] = 0
    return relabel_sequential(out)


def relabel_sequential(label_img: np.ndarray) -> np.ndarray:
    out = np.zeros_like(label_img, dtype=np.int32)
    next_id = 1
    for instance_id in np.unique(label_img):
        if instance_id == 0:
            continue
        out[label_img == instance_id] = next_id
        next_id += 1
    return out


def filter_instances_and_centerlines(
    inst: np.ndarray,
    inst_centerline: np.ndarray,
    min_instance_size: int = 0,
    min_centerline_size: int = 0,
    max_centerline_length: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove invalid output instances and keep mask/centerline labels synced."""
    inst = np.asarray(inst, dtype=np.int32)
    inst_centerline = np.asarray(inst_centerline, dtype=np.int32)
    out_inst = np.zeros_like(inst, dtype=np.int32)
    out_cl = np.zeros_like(inst_centerline, dtype=np.int32)
    next_id = 1
    for instance_id in [int(v) for v in np.unique(inst) if v != 0]:
        mask = inst == instance_id
        area = int(np.count_nonzero(mask))
        if min_instance_size > 0 and area < int(min_instance_size):
            continue
        cl = np.logical_and(inst_centerline == instance_id, mask)
        cl_len = int(np.count_nonzero(cl))
        if min_centerline_size > 0 and cl_len < int(min_centerline_size):
            continue
        if max_centerline_length > 0 and cl_len > int(max_centerline_length):
            # A long component with a junction may be a self-crossing worm;
            # a long simple component is more likely an erroneous merge.
            if not np.any(detect_junction_pixels(cl)):
                continue
        out_inst[mask] = next_id
        out_cl[cl] = next_id
        next_id += 1
    return out_inst, out_cl

def skeletonize_label_image(label_img: np.ndarray) -> np.ndarray:
    """Skeletonize binary or instance-labeled centerlines while preserving labels."""
    label_img = np.asarray(label_img)
    out = np.zeros_like(label_img, dtype=np.int32)
    for instance_id in np.unique(label_img):
        instance_id = int(instance_id)
        if instance_id == 0:
            continue
        skel = skeletonize(label_img == instance_id)
        out[skel] = instance_id
    return out


def detect_junction_pixels(skeleton: np.ndarray, min_degree: int = 3) -> np.ndarray:
    """Detect likely junction pixels on a 1-pixel skeleton."""
    skeleton = np.asarray(skeleton) > 0
    if not np.any(skeleton):
        return np.zeros_like(skeleton, dtype=bool)
    kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_count = ndi.convolve(skeleton.astype(np.uint8), kernel, mode="constant", cval=0) - skeleton.astype(np.uint8)
    return np.logical_and(skeleton, neighbor_count >= int(min_degree))


def suppress_junction_regions(
    skeleton: np.ndarray,
    radius: int = 1,
    min_degree: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Temporarily cut junction neighborhoods before marker generation."""
    skeleton = np.asarray(skeleton) > 0
    junction = detect_junction_pixels(skeleton, min_degree=min_degree)
    if radius > 0 and np.any(junction):
        structure = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
        junction = ndi.binary_dilation(junction, structure=structure)
    split = np.logical_and(skeleton, ~junction)
    if np.any(skeleton) and not np.any(split):
        split = skeleton.copy()
        junction = np.zeros_like(skeleton, dtype=bool)
    return split, junction



def bresenham_line(y0: int, x0: int, y1: int, x1: int) -> tuple[np.ndarray, np.ndarray]:
    points_y = []
    points_x = []
    dy = abs(y1 - y0)
    dx = abs(x1 - x0)
    sy = 1 if y0 < y1 else -1
    sx = 1 if x0 < x1 else -1
    err = dx - dy
    y, x = y0, x0
    while True:
        points_y.append(y)
        points_x.append(x)
        if y == y1 and x == x1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return np.asarray(points_y, dtype=np.int32), np.asarray(points_x, dtype=np.int32)


def endpoint_tangent(component: np.ndarray, endpoint: tuple[int, int], radius: int = 12) -> np.ndarray | None:
    y, x = endpoint
    ys, xs = np.where(component > 0)
    if ys.size < 2:
        return None
    d2 = (ys - y) * (ys - y) + (xs - x) * (xs - x)
    near = d2 <= radius * radius
    if int(np.count_nonzero(near)) < 2:
        order = np.argsort(d2)[: min(8, ys.size)]
        pts = np.column_stack([ys[order], xs[order]]).astype(np.float32)
    else:
        pts = np.column_stack([ys[near], xs[near]]).astype(np.float32)
    center = np.asarray([y, x], dtype=np.float32)
    far = pts[np.argmax(np.sum((pts - center) ** 2, axis=1))]
    vec = center - far
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return vec / norm


def component_endpoints(component: np.ndarray) -> list[tuple[int, int]]:
    component = np.asarray(component) > 0
    if not np.any(component):
        return []
    kernel = np.ones((3, 3), dtype=np.uint8)
    degree = ndi.convolve(component.astype(np.uint8), kernel, mode="constant", cval=0) - component.astype(np.uint8)
    ys, xs = np.where(np.logical_and(component, degree <= 1))
    if ys.size == 0:
        ys, xs = np.where(component)
        if ys.size == 0:
            return []
        pts = np.column_stack([ys, xs])
        a = pts[0]
        b = pts[np.argmax(np.sum((pts - a) ** 2, axis=1))]
        c = pts[np.argmax(np.sum((pts - b) ** 2, axis=1))]
        return [(int(b[0]), int(b[1])), (int(c[0]), int(c[1]))]
    return [(int(y), int(x)) for y, x in zip(ys, xs)]


def graph_reconnect_centerline(
    centerline: np.ndarray,
    foreground: np.ndarray,
    centerline_prob: np.ndarray | None = None,
    seg_prob: np.ndarray | None = None,
    max_endpoint_distance: float = 25.0,
    max_angle_degrees: float = 45.0,
    min_path_foreground_fraction: float = 0.90,
    min_path_centerline_prob: float = 0.10,
    min_path_seg_prob: float = 0.40,
    max_centerline_length: int = 250,
    tangent_radius: int = 12,
) -> np.ndarray:
    """Reconnect broken skeleton fragments with evidence-aware graph matching.

    Candidate endpoint pairs are accepted only when the straight bridge stays in
    foreground/probability support, has compatible local tangents, and does not
    create an over-length centerline. Each endpoint can be used once.
    """
    centerline = np.logical_and(np.asarray(centerline) > 0, np.asarray(foreground) > 0)
    foreground = np.asarray(foreground) > 0
    if max_endpoint_distance <= 0 or not np.any(centerline):
        return centerline.astype(np.uint8)
    if centerline_prob is None:
        centerline_prob = centerline.astype(np.float32)
    else:
        centerline_prob = np.asarray(centerline_prob, dtype=np.float32)
    if seg_prob is None:
        seg_prob = foreground.astype(np.float32)
    else:
        seg_prob = np.asarray(seg_prob, dtype=np.float32)

    fg_components = label(foreground, connectivity=2)
    out = centerline.astype(np.uint8, copy=True)
    cos_limit = float(np.cos(np.deg2rad(max_angle_degrees)))

    for fg_id in [int(v) for v in np.unique(fg_components) if v != 0]:
        fg_mask = fg_components == fg_id
        cl_mask = np.logical_and(out > 0, fg_mask)
        comp_labels = label(cl_mask, connectivity=2).astype(np.int32)
        comp_ids = [int(v) for v in np.unique(comp_labels) if v != 0]
        if len(comp_ids) < 2:
            continue
        comp_len = {cid: int(np.count_nonzero(comp_labels == cid)) for cid in comp_ids}
        endpoints = []
        for cid in comp_ids:
            comp = comp_labels == cid
            for ep in component_endpoints(comp):
                tangent = endpoint_tangent(comp, ep, radius=tangent_radius)
                if tangent is None:
                    continue
                endpoints.append({"cid": cid, "pt": ep, "tan": tangent})
        if len(endpoints) < 2:
            continue

        candidates = []
        for i, a in enumerate(endpoints):
            ay, ax = a["pt"]
            for j in range(i + 1, len(endpoints)):
                b = endpoints[j]
                if a["cid"] == b["cid"]:
                    continue
                by, bx = b["pt"]
                dist = float(np.hypot(ay - by, ax - bx))
                if dist > max_endpoint_distance:
                    continue
                if max_centerline_length > 0 and comp_len[a["cid"]] + comp_len[b["cid"]] + dist > max_centerline_length:
                    continue
                bridge_vec = np.asarray([by - ay, bx - ax], dtype=np.float32)
                bridge_norm = float(np.linalg.norm(bridge_vec))
                if bridge_norm < 1e-6:
                    continue
                bridge_vec /= bridge_norm
                dir_a = float(np.dot(a["tan"], bridge_vec))
                dir_b = float(np.dot(b["tan"], -bridge_vec))
                if dir_a < cos_limit or dir_b < cos_limit:
                    continue
                yy, xx = bresenham_line(ay, ax, by, bx)
                in_bounds = (yy >= 0) & (yy < out.shape[0]) & (xx >= 0) & (xx < out.shape[1])
                yy, xx = yy[in_bounds], xx[in_bounds]
                if yy.size == 0:
                    continue
                fg_fraction = float(np.mean(foreground[yy, xx]))
                if fg_fraction < min_path_foreground_fraction:
                    continue
                path_cl_prob = float(np.mean(centerline_prob[yy, xx]))
                path_seg_prob = float(np.mean(seg_prob[yy, xx]))
                if path_cl_prob < min_path_centerline_prob or path_seg_prob < min_path_seg_prob:
                    continue
                bridge_len = int(len(yy))
                cost = dist + 30.0 * (1.0 - min(dir_a, dir_b)) + 20.0 * (1.0 - path_cl_prob) + 10.0 * (1.0 - path_seg_prob)
                candidates.append((cost, i, j, yy, xx, bridge_len))

        used = set()
        parent = {cid: cid for cid in comp_ids}
        group_len = {cid: int(comp_len[cid]) for cid in comp_ids}

        def find_root(cid):
            while parent[cid] != cid:
                parent[cid] = parent[parent[cid]]
                cid = parent[cid]
            return cid

        for _, i, j, yy, xx, bridge_len in sorted(candidates, key=lambda x: x[0]):
            if i in used or j in used:
                continue
            root_i = find_root(int(endpoints[i]["cid"]))
            root_j = find_root(int(endpoints[j]["cid"]))
            if root_i == root_j:
                continue
            merged_len = group_len[root_i] + group_len[root_j] + int(bridge_len)
            if max_centerline_length > 0 and merged_len > int(max_centerline_length):
                continue
            out[yy, xx] = 1
            parent[root_j] = root_i
            group_len[root_i] = merged_len
            used.add(i)
            used.add(j)
    return np.logical_and(out > 0, foreground).astype(np.uint8)
def maybe_connect_broken_centerline(
    centerline: np.ndarray,
    foreground: np.ndarray,
    connect_threshold: int = 0,
    skeletonize_before_connect: bool = False,
    connect_maximum_length: int = 250,
    centerline_prob: np.ndarray | None = None,
    seg_prob: np.ndarray | None = None,
    graph_reconnect: bool = False,
    graph_reconnect_max_distance: float = 25.0,
    graph_reconnect_max_angle: float = 45.0,
    graph_reconnect_min_cl_prob: float = 0.10,
    graph_reconnect_min_seg_prob: float = 0.40,
) -> np.ndarray:
    """Repair likely broken centerlines inside each foreground component.

    A foreground component is treated as broken when it contains more than one
    disconnected centerline fragment. Only then do we run the connection step.
    """
    centerline = np.asarray(centerline)
    foreground = np.asarray(foreground) > 0
    if connect_threshold <= 0:
        return np.where(foreground, centerline, 0).astype(np.int32, copy=False)

    binary = np.logical_and(centerline > 0, foreground)
    if skeletonize_before_connect:
        binary = skeletonize(binary)

    fg_components = label(foreground, connectivity=2)
    repaired = np.zeros_like(binary, dtype=np.uint8)

    for comp_id in np.unique(fg_components):
        if comp_id == 0:
            continue
        comp_mask = fg_components == comp_id
        comp_cl = np.logical_and(binary, comp_mask).astype(np.uint8)
        if comp_cl.sum() == 0:
            continue
        num_fragments = int(label(comp_cl, connectivity=2).max())
        if num_fragments <= 1:
            repaired[comp_mask] = np.maximum(repaired[comp_mask], comp_cl[comp_mask])
            continue
        if graph_reconnect:
            connected = graph_reconnect_centerline(
                comp_cl,
                comp_mask,
                centerline_prob=centerline_prob,
                seg_prob=seg_prob,
                max_endpoint_distance=graph_reconnect_max_distance,
                max_angle_degrees=graph_reconnect_max_angle,
                min_path_centerline_prob=graph_reconnect_min_cl_prob,
                min_path_seg_prob=graph_reconnect_min_seg_prob,
                max_centerline_length=connect_maximum_length,
            )
        else:
            connected = connect_centerline_fast(
                comp_cl,
                centerline_filter_threshold=connect_threshold,
                centerline_maximum=connect_maximum_length,
            )
        repaired[comp_mask] = np.maximum(repaired[comp_mask], connected[comp_mask])

    return repaired.astype(np.int32, copy=False)


def merge_nearby_markers(
    markers: np.ndarray,
    foreground: np.ndarray,
    max_distance: float,
    adaptive: bool = False,
    adaptive_min_distance: float = 8.0,
    adaptive_scale: float = 0.75,
) -> np.ndarray:
    """Merge marker components with nearby centroids inside the same foreground component."""
    if max_distance <= 0 or markers.max() <= 1:
        return markers.astype(np.int32, copy=False)
    markers = markers.astype(np.int32, copy=True)
    fg_components = label(foreground, connectivity=2)
    out = np.zeros_like(markers, dtype=np.int32)
    next_id = 1
    for comp_id in np.unique(fg_components):
        if comp_id == 0:
            continue
        comp = fg_components == comp_id
        ids = [int(v) for v in np.unique(markers[comp]) if v != 0]
        if not ids:
            continue
        distance_limit = float(max_distance)
        if adaptive and len(ids) > 1:
            # Estimate the expected marker spacing inside this component from
            # area per marker, then clamp it to avoid extreme merge behavior.
            area_per_marker = float(np.count_nonzero(comp)) / float(len(ids))
            local_limit = adaptive_scale * np.sqrt(area_per_marker)
            distance_limit = float(np.clip(local_limit, adaptive_min_distance, max_distance))
        centroids = {}
        for marker_id in ids:
            ys, xs = np.where(np.logical_and(comp, markers == marker_id))
            if ys.size:
                centroids[marker_id] = np.array([ys.mean(), xs.mean()], dtype=np.float32)
        parent = {marker_id: marker_id for marker_id in ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        ids_with_centroids = list(centroids)
        for i, a in enumerate(ids_with_centroids):
            for b in ids_with_centroids[i + 1:]:
                if float(np.linalg.norm(centroids[a] - centroids[b])) <= distance_limit:
                    union(a, b)
        root_to_new = {}
        for marker_id in ids:
            root = find(marker_id)
            if root not in root_to_new:
                root_to_new[root] = next_id
                next_id += 1
            out[np.logical_and(comp, markers == marker_id)] = root_to_new[root]
    return out


def add_fallback_markers(markers: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    """Ensure every foreground component has at least one marker."""
    markers = markers.astype(np.int32, copy=True)
    next_id = int(markers.max()) + 1
    fg_components = label(foreground, connectivity=2)
    for comp_id in np.unique(fg_components):
        if comp_id == 0:
            continue
        comp = fg_components == comp_id
        if np.any(markers[comp] > 0):
            continue
        ys, xs = np.where(comp)
        if ys.size == 0:
            continue
        cy = int(np.round(np.mean(ys)))
        cx = int(np.round(np.mean(xs)))
        markers[cy, cx] = next_id
        next_id += 1
    return markers


def read_prob(path: str) -> np.ndarray:
    return read_gray(path).astype(np.float32) / 255.0


def distance_ridge_centerline(
    distance_map: np.ndarray,
    foreground: np.ndarray,
    threshold: float = 0.60,
    local_max_radius: int = 2,
) -> np.ndarray:
    """Extract a thin axis proposal from a predicted 1-to-0 distance field."""
    distance_map = np.clip(np.asarray(distance_map, dtype=np.float32), 0.0, 1.0)
    fg = np.asarray(foreground) > 0
    radius = max(1, int(local_max_radius))
    local_max = ndi.maximum_filter(distance_map, size=2 * radius + 1)
    # A tolerance retains gently sloped/flat ridges before thinning.
    ridge_band = fg & (distance_map >= float(threshold)) & (distance_map >= local_max - 0.08)
    return skeletonize(ridge_band).astype(np.uint8)


def repair_centerline_with_distance_ridge(
    centerline: np.ndarray,
    distance_map: np.ndarray | None,
    foreground: np.ndarray,
    threshold: float = 0.60,
    local_max_radius: int = 2,
) -> np.ndarray:
    if distance_map is None:
        return np.logical_and(np.asarray(centerline) > 0, np.asarray(foreground) > 0).astype(np.uint8)
    ridge = distance_ridge_centerline(distance_map, foreground, threshold, local_max_radius)
    combined = np.logical_or(np.asarray(centerline) > 0, ridge)
    return skeletonize(np.logical_and(combined, np.asarray(foreground) > 0)).astype(np.uint8)


def build_shape_refined_foreground(
    foreground: np.ndarray,
    seg_prob: np.ndarray | None,
    centerline_prob: np.ndarray | None,
    seg_low_threshold: float = 0.55,
    center_support_threshold: float = 0.25,
    center_support_radius: int = 5,
    edge_band_radius: float = 3.0,
    min_bridge_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    fg = np.asarray(foreground) > 0
    if seg_prob is None or centerline_prob is None:
        return fg.astype(bool, copy=False), np.zeros_like(fg, dtype=bool)

    seg_prob = np.asarray(seg_prob, dtype=np.float32)
    centerline_prob = np.asarray(centerline_prob, dtype=np.float32)
    center_support = ndi.maximum_filter(centerline_prob, size=2 * center_support_radius + 1)
    bg_dist = ndi.distance_transform_edt(fg)
    bridge_candidates = (
        fg
        & (seg_prob <= seg_low_threshold)
        & (center_support <= center_support_threshold)
        & (bg_dist <= edge_band_radius)
    )
    if min_bridge_size > 1:
        comp = label(bridge_candidates, connectivity=2)
        filtered = np.zeros_like(bridge_candidates, dtype=bool)
        for comp_id in np.unique(comp):
            if comp_id == 0:
                continue
            cur = comp == comp_id
            if int(cur.sum()) >= min_bridge_size:
                filtered |= cur
        bridge_candidates = filtered
    core_fg = np.logical_and(fg, ~bridge_candidates)
    return core_fg.astype(bool, copy=False), bridge_candidates.astype(bool, copy=False)


def expand_instances_to_foreground(inst: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    fg = np.asarray(foreground) > 0
    inst = inst.astype(np.int32, copy=True)
    residual = np.logical_and(fg, inst == 0)
    if not np.any(residual):
        return inst
    if inst.max() == 0:
        return np.zeros_like(inst, dtype=np.int32)

    nearest_dist = np.full(inst.shape, np.inf, dtype=np.float32)
    nearest_label = np.zeros(inst.shape, dtype=np.int32)
    for instance_id in np.unique(inst):
        if instance_id == 0:
            continue
        comp = inst == instance_id
        if not np.any(comp):
            continue
        dist = ndi.distance_transform_edt(~comp)
        update = dist < nearest_dist
        nearest_dist[update] = dist[update]
        nearest_label[update] = int(instance_id)
    inst[residual] = nearest_label[residual]
    return inst


def split_instances_by_centerline_components(
    inst: np.ndarray,
    inst_centerline: np.ndarray,
    foreground: np.ndarray,
    min_centerline_size: int = 3,
    max_centerline_length: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Use centerline connectivity to repair instance labels and masks.

    The watershed mask may assign one instance id to several disconnected
    centerline fragments. This function makes each disconnected centerline
    component a separate instance and reassigns the original mask pixels to the
    nearest centerline component inside the same original instance.
    """
    inst = np.asarray(inst, dtype=np.int32)
    inst_centerline = np.asarray(inst_centerline, dtype=np.int32)
    foreground = np.asarray(foreground) > 0

    def is_valid_component(component: np.ndarray) -> bool:
        length = int(np.count_nonzero(component))
        if length < int(min_centerline_size):
            return False
        if max_centerline_length > 0 and length > int(max_centerline_length):
            # Allow long components only when they contain a junction. This
            # keeps self-crossing/topologically complex worms available for
            # later junction-aware handling, while rejecting simple over-long
            # components that are usually two worms merged head-to-tail.
            return bool(np.any(detect_junction_pixels(component)))
        return True

    repaired_inst = np.zeros_like(inst, dtype=np.int32)
    repaired_centerline = np.zeros_like(inst_centerline, dtype=np.int32)
    next_id = 1

    for old_id in [int(v) for v in np.unique(inst) if v != 0]:
        inst_mask = inst == old_id
        ys, xs = np.where(inst_mask)
        if ys.size == 0:
            continue

        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        inst_roi = inst_mask[y0:y1, x0:x1]
        cl_roi = np.logical_and(inst_centerline[y0:y1, x0:x1] == old_id, inst_roi)
        components = label(cl_roi, connectivity=2).astype(np.int32)

        component_ids = []
        for component_id in [int(v) for v in np.unique(components) if v != 0]:
            if is_valid_component(components == component_id):
                component_ids.append(component_id)

        if not component_ids:
            continue

        if len(component_ids) == 1:
            component_id = component_ids[0]
            repaired_inst[y0:y1, x0:x1][inst_roi] = next_id
            repaired_centerline[y0:y1, x0:x1][components == component_id] = next_id
            next_id += 1
            continue

        nearest_dist = np.full(components.shape, np.inf, dtype=np.float32)
        nearest_label = np.zeros(components.shape, dtype=np.int32)

        for component_id in component_ids:
            new_id = next_id
            next_id += 1
            component_mask = components == component_id
            repaired_centerline[y0:y1, x0:x1][component_mask] = new_id
            dist = ndi.distance_transform_edt(~component_mask)
            update = np.logical_and(inst_roi, dist < nearest_dist)
            nearest_dist[update] = dist[update]
            nearest_label[update] = new_id

        repaired_inst[y0:y1, x0:x1][inst_roi] = nearest_label[inst_roi]

    repaired_inst = np.where(foreground, repaired_inst, 0).astype(np.int32, copy=False)
    return repaired_inst, repaired_centerline.astype(np.int32, copy=False)

def centerline_guided_instance_labels(
    foreground: np.ndarray,
    centerline: np.ndarray,
    min_centerline_size: int = 3,
    min_instance_size: int = 20,
    centerline_label_mode: str = "components",
    merge_marker_distance: float = 0.0,
    adaptive_marker_merge: bool = False,
    adaptive_marker_min_distance: float = 8.0,
    adaptive_marker_scale: float = 0.75,
    skeletonize_centerline: bool = False,
    connect_broken_centerline_threshold: int = 0,
    connect_broken_centerline_maximum_length: int = 250,
    seg_prob: np.ndarray | None = None,
    centerline_prob: np.ndarray | None = None,
    shape_refine: bool = False,
    shape_refine_seg_low_threshold: float = 0.55,
    shape_refine_center_support_threshold: float = 0.25,
    shape_refine_center_support_radius: int = 5,
    shape_refine_edge_band_radius: float = 3.0,
    shape_refine_min_bridge_size: int = 8,
    junction_aware: bool = False,
    junction_radius: int = 1,
    junction_min_degree: int = 3,
    split_disconnected_output_centerlines: bool = True,
    max_output_centerline_length: int = 250,
    graph_reconnect: bool = False,
    graph_reconnect_max_distance: float = 25.0,
    graph_reconnect_max_angle: float = 45.0,
    graph_reconnect_min_cl_prob: float = 0.10,
    graph_reconnect_min_seg_prob: float = 0.40,
    distance_map: np.ndarray | None = None,
    distance_ridge_threshold: float = 0.60,
    distance_ridge_radius: int = 2,
    distance_watershed_weight: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Build instance masks and instance centerlines from semantic predictions.

    Args:
        foreground: binary or label foreground/mask image.
        centerline: binary or label centerline image.
        min_centerline_size: remove tiny centerline markers before watershed.
        min_instance_size: remove tiny predicted instances after watershed.

    Returns:
        `(instance_mask, instance_centerline)` integer label images.
    """
    fg = np.asarray(foreground) > 0
    watershed_fg = fg
    if shape_refine:
        watershed_fg, _ = build_shape_refined_foreground(
            fg,
            seg_prob=seg_prob,
            centerline_prob=centerline_prob,
            seg_low_threshold=shape_refine_seg_low_threshold,
            center_support_threshold=shape_refine_center_support_threshold,
            center_support_radius=shape_refine_center_support_radius,
            edge_band_radius=shape_refine_edge_band_radius,
            min_bridge_size=shape_refine_min_bridge_size,
        )
    centerline_arr = np.asarray(centerline)
    centerline_arr = repair_centerline_with_distance_ridge(
        centerline_arr,
        distance_map,
        watershed_fg,
        threshold=distance_ridge_threshold,
        local_max_radius=distance_ridge_radius,
    )
    reconnect_cl_prob = centerline_prob
    if distance_map is not None:
        dist_prob = np.clip(np.asarray(distance_map, dtype=np.float32), 0.0, 1.0)
        reconnect_cl_prob = dist_prob if centerline_prob is None else np.maximum(centerline_prob, dist_prob)
    centerline_arr = maybe_connect_broken_centerline(
        centerline_arr,
        watershed_fg,
        connect_threshold=connect_broken_centerline_threshold,
        skeletonize_before_connect=skeletonize_centerline,
        connect_maximum_length=connect_broken_centerline_maximum_length,
        centerline_prob=reconnect_cl_prob,
        seg_prob=seg_prob,
        graph_reconnect=graph_reconnect,
        graph_reconnect_max_distance=graph_reconnect_max_distance,
        graph_reconnect_max_angle=graph_reconnect_max_angle,
        graph_reconnect_min_cl_prob=graph_reconnect_min_cl_prob,
        graph_reconnect_min_seg_prob=graph_reconnect_min_seg_prob,
    )
    if skeletonize_centerline:
        centerline_arr = skeletonize_label_image(np.where(watershed_fg, centerline_arr, 0))
    cl = np.logical_and(centerline_arr > 0, watershed_fg)
    cl_for_output = cl.copy()
    cl_for_markers = cl.copy()
    if junction_aware:
        cl_for_markers, _ = suppress_junction_regions(
            cl_for_markers,
            radius=junction_radius,
            min_degree=junction_min_degree,
        )

    if centerline_label_mode == "instance":
        raw_markers = centerline_arr.astype(np.int32, copy=False)
        raw_markers = np.where(cl_for_markers, raw_markers, 0)
        markers = relabel_sequential(raw_markers)
    elif centerline_label_mode == "components":
        markers = label(cl_for_markers, connectivity=2).astype(np.int32)
    else:
        raise ValueError(f"Unknown centerline_label_mode: {centerline_label_mode}")
    markers = remove_small_labels(markers, min_centerline_size)
    markers = merge_nearby_markers(
        markers,
        watershed_fg,
        merge_marker_distance,
        adaptive=adaptive_marker_merge,
        adaptive_min_distance=adaptive_marker_min_distance,
        adaptive_scale=adaptive_marker_scale,
    )
    markers = add_fallback_markers(markers, watershed_fg)

    if markers.max() == 0:
        empty = np.zeros_like(foreground, dtype=np.int32)
        return empty, empty

    distance_to_centerline = ndi.distance_transform_edt(markers == 0).astype(np.float32)
    if distance_map is not None and distance_watershed_weight > 0:
        max_marker_distance = float(distance_to_centerline[watershed_fg].max()) if np.any(watershed_fg) else 0.0
        if max_marker_distance > 0:
            distance_to_centerline /= max_marker_distance
        field = np.clip(np.asarray(distance_map, dtype=np.float32), 0.0, 1.0)
        weight = float(np.clip(distance_watershed_weight, 0.0, 1.0))
        # Both terms have minima on an instance axis; predicted field valleys
        # encourage watershed boundaries between touching objects.
        watershed_surface = (1.0 - weight) * distance_to_centerline + weight * (1.0 - field)
    else:
        watershed_surface = distance_to_centerline
    inst = watershed(watershed_surface, markers=markers, mask=watershed_fg).astype(np.int32)
    if shape_refine:
        inst = expand_instances_to_foreground(inst, fg)
    inst = remove_small_labels(inst, min_instance_size)

    inst_centerline = np.zeros_like(inst, dtype=np.int32)
    inst_centerline[cl_for_output] = inst[cl_for_output]
    if split_disconnected_output_centerlines:
        inst, inst_centerline = split_instances_by_centerline_components(
            inst,
            inst_centerline,
            fg,
            min_centerline_size=min_centerline_size,
            max_centerline_length=max_output_centerline_length,
        )
    inst, inst_centerline = filter_instances_and_centerlines(
        inst,
        inst_centerline,
        min_instance_size=min_instance_size,
        min_centerline_size=min_centerline_size,
        max_centerline_length=max_output_centerline_length,
    )
    return inst, inst_centerline


def run_folder(
    seg_dir: str,
    centerline_dir: str,
    out_mask_dir: str,
    out_centerline_dir: str,
    min_centerline_size: int = 3,
    min_instance_size: int = 20,
    centerline_label_mode: str = "components",
    merge_marker_distance: float = 0.0,
    adaptive_marker_merge: bool = False,
    adaptive_marker_min_distance: float = 8.0,
    adaptive_marker_scale: float = 0.75,
    skeletonize_centerline: bool = False,
    connect_broken_centerline_threshold: int = 0,
    connect_broken_centerline_maximum_length: int = 250,
    seg_prob_dir: str | None = None,
    centerline_prob_dir: str | None = None,
    shape_refine: bool = False,
    shape_refine_seg_low_threshold: float = 0.55,
    shape_refine_center_support_threshold: float = 0.25,
    shape_refine_center_support_radius: int = 5,
    shape_refine_edge_band_radius: float = 3.0,
    shape_refine_min_bridge_size: int = 8,
    junction_aware: bool = False,
    junction_radius: int = 1,
    junction_min_degree: int = 3,
    split_disconnected_output_centerlines: bool = True,
    max_output_centerline_length: int = 250,
    graph_reconnect: bool = False,
    graph_reconnect_max_distance: float = 25.0,
    graph_reconnect_max_angle: float = 45.0,
    graph_reconnect_min_cl_prob: float = 0.10,
    graph_reconnect_min_seg_prob: float = 0.40,
    distance_map_dir: str | None = None,
    distance_ridge_threshold: float = 0.60,
    distance_ridge_radius: int = 2,
    distance_watershed_weight: float = 0.50,
) -> None:
    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(out_centerline_dir, exist_ok=True)
    for name in list_image_names(seg_dir):
        cl_path = os.path.join(centerline_dir, name)
        if not os.path.exists(cl_path):
            continue
        seg = read_label(os.path.join(seg_dir, name))
        centerline = read_label(cl_path)
        seg_prob = None
        centerline_prob = None
        distance_map = None
        if seg_prob_dir:
            seg_prob_path = os.path.join(seg_prob_dir, name)
            if os.path.exists(seg_prob_path):
                seg_prob = read_prob(seg_prob_path)
        if centerline_prob_dir:
            centerline_prob_path = os.path.join(centerline_prob_dir, name)
            if os.path.exists(centerline_prob_path):
                centerline_prob = read_prob(centerline_prob_path)
        if distance_map_dir:
            distance_map_path = os.path.join(distance_map_dir, name)
            if os.path.exists(distance_map_path):
                distance_map = read_prob(distance_map_path)
        inst, inst_cl = centerline_guided_instance_labels(
            seg,
            centerline,
            min_centerline_size=min_centerline_size,
            min_instance_size=min_instance_size,
            centerline_label_mode=centerline_label_mode,
            merge_marker_distance=merge_marker_distance,
            adaptive_marker_merge=adaptive_marker_merge,
            adaptive_marker_min_distance=adaptive_marker_min_distance,
            adaptive_marker_scale=adaptive_marker_scale,
            skeletonize_centerline=skeletonize_centerline,
            connect_broken_centerline_threshold=connect_broken_centerline_threshold,
            connect_broken_centerline_maximum_length=connect_broken_centerline_maximum_length,
            seg_prob=seg_prob,
            centerline_prob=centerline_prob,
            shape_refine=shape_refine,
            shape_refine_seg_low_threshold=shape_refine_seg_low_threshold,
            shape_refine_center_support_threshold=shape_refine_center_support_threshold,
            shape_refine_center_support_radius=shape_refine_center_support_radius,
            shape_refine_edge_band_radius=shape_refine_edge_band_radius,
            shape_refine_min_bridge_size=shape_refine_min_bridge_size,
            junction_aware=junction_aware,
            junction_radius=junction_radius,
            junction_min_degree=junction_min_degree,
            split_disconnected_output_centerlines=split_disconnected_output_centerlines,
            max_output_centerline_length=max_output_centerline_length,
            graph_reconnect=graph_reconnect,
            graph_reconnect_max_distance=graph_reconnect_max_distance,
            graph_reconnect_max_angle=graph_reconnect_max_angle,
            graph_reconnect_min_cl_prob=graph_reconnect_min_cl_prob,
            graph_reconnect_min_seg_prob=graph_reconnect_min_seg_prob,
            distance_map=distance_map,
            distance_ridge_threshold=distance_ridge_threshold,
            distance_ridge_radius=distance_ridge_radius,
            distance_watershed_weight=distance_watershed_weight,
        )
        write_label_png(os.path.join(out_mask_dir, name), inst)
        write_label_png(os.path.join(out_centerline_dir, name), inst_cl)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create instance masks and instance centerlines from semantic mask + centerline predictions.")
    parser.add_argument("--seg-dir", default="../../experiments/runs/E19_birefine_shape_topology_fromscratch_150ep/large_test/seg/")
    parser.add_argument("--centerline-dir", default="../../experiments/runs/E19_birefine_shape_topology_fromscratch_150ep/large_test/centerlines")
    parser.add_argument("--out-mask-dir", default="../../experiments/runs/E19_E3_merge40_skeletonized_reconnect/large_test/masks")
    parser.add_argument("--out-centerline-dir", default="../../experiments/runs/E19_E3_merge40_skeletonized_reconnect/large_test/centerlines")
    parser.add_argument("--min-centerline-size", type=int, default=3)
    parser.add_argument("--min-instance-size", type=int, default=20)
    parser.add_argument("--centerline-label-mode", default="components", choices=["components", "instance"])
    parser.add_argument("--merge-marker-distance", type=float, default=5, help="Merge centerline markers in the same foreground component when centroid distance is <= this value; 0 disables merging.")
    parser.add_argument("--adaptive-marker-merge", action="store_true", help="Use a per-foreground-component marker merge distance derived from local area per marker.")
    parser.add_argument("--adaptive-marker-min-distance", type=float, default=8.0)
    parser.add_argument("--adaptive-marker-scale", type=float, default=0.75)
    parser.add_argument("--skeletonize-centerline", default=True, action="store_true", help="Skeletonize predicted centerline before marker generation and output.")
    parser.add_argument("--connect-broken-centerline-threshold", type=int, default=20, help="If > 0, first detect fragmented centerlines inside each foreground component and reconnect them before marker generation.")
    parser.add_argument("--connect-broken-centerline-maximum-length", type=int, default=200, help="Do not accept a repaired centerline if the connected centerline length would exceed this value.")
    parser.add_argument("--seg-prob-dir", default=None, help="Optional 8-bit probability directory from infer_current_model --save-prob.")
    parser.add_argument("--centerline-prob-dir", default=None, help="Optional 8-bit centerline probability directory from infer_current_model --save-prob.")
    parser.add_argument("--shape-refine", action="store_true", help="Use low-confidence bridge suppression before watershed, then expand labels back to the full foreground.")
    parser.add_argument("--shape-refine-seg-low-threshold", type=float, default=0.55)
    parser.add_argument("--shape-refine-center-support-threshold", type=float, default=0.25)
    parser.add_argument("--shape-refine-center-support-radius", type=int, default=5)
    parser.add_argument("--shape-refine-edge-band-radius", type=float, default=3.0)
    parser.add_argument("--shape-refine-min-bridge-size", type=int, default=8)
    parser.add_argument("--junction-aware", action="store_true", help="Split marker skeleton at likely junction regions before connected-component marker generation.")
    parser.add_argument("--junction-radius", type=int, default=1, help="Dilate each detected junction by this radius before removing it from the marker skeleton.")
    parser.add_argument("--junction-min-degree", type=int, default=3, help="Treat a skeleton pixel as a junction when it has at least this many 8-connected neighbors.")
    parser.add_argument("--no-split-disconnected-output-centerlines", dest="split_disconnected_output_centerlines", action="store_false", help="Disable final splitting of one output instance label into disconnected centerline components.")
    parser.add_argument("--max-output-centerline-length", type=int, default=200, help="Reference maximum centerline length for output centerline consistency checks.")
    parser.add_argument("--graph-reconnect", action="store_true", help="Use probability/direction/length constrained graph reconnection instead of pure distance-based reconnection.")
    parser.add_argument("--graph-reconnect-max-distance", type=float, default=25.0)
    parser.add_argument("--graph-reconnect-max-angle", type=float, default=45.0)
    parser.add_argument("--graph-reconnect-min-cl-prob", type=float, default=0.10)
    parser.add_argument("--graph-reconnect-min-seg-prob", type=float, default=0.40)
    parser.add_argument("--distance-map-dir", default=None, help="Optional predicted maps/ field (1 at centerline, 0 at boundary).")
    parser.add_argument("--distance-ridge-threshold", type=float, default=0.60)
    parser.add_argument("--distance-ridge-radius", type=int, default=2)
    parser.add_argument("--distance-watershed-weight", type=float, default=0.50)
    parser.set_defaults(split_disconnected_output_centerlines=True)
    args = parser.parse_args()
    run_folder(
        args.seg_dir,
        args.centerline_dir,
        args.out_mask_dir,
        args.out_centerline_dir,
        args.min_centerline_size,
        args.min_instance_size,
        args.centerline_label_mode,
        args.merge_marker_distance,
        args.adaptive_marker_merge,
        args.adaptive_marker_min_distance,
        args.adaptive_marker_scale,
        args.skeletonize_centerline,
        args.connect_broken_centerline_threshold,
        args.connect_broken_centerline_maximum_length,
        args.seg_prob_dir,
        args.centerline_prob_dir,
        args.shape_refine,
        args.shape_refine_seg_low_threshold,
        args.shape_refine_center_support_threshold,
        args.shape_refine_center_support_radius,
        args.shape_refine_edge_band_radius,
        args.shape_refine_min_bridge_size,
        args.junction_aware,
        args.junction_radius,
        args.junction_min_degree,
        args.split_disconnected_output_centerlines,
        args.max_output_centerline_length,
        args.graph_reconnect,
        args.graph_reconnect_max_distance,
        args.graph_reconnect_max_angle,
        args.graph_reconnect_min_cl_prob,
        args.graph_reconnect_min_seg_prob,
        args.distance_map_dir,
        args.distance_ridge_threshold,
        args.distance_ridge_radius,
        args.distance_watershed_weight,
    )


if __name__ == "__main__":
    main()








