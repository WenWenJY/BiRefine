import argparse
import concurrent.futures
import os
import sys
import time
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.morphology import skeletonize
from skimage.segmentation import watershed
from tqdm import tqdm

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from other_methods.common.png_instance import write_label_png
from centerlineProcess import connect_centerline_fast
from other_methods.instance_centerline.centerline_guided_instances import (
    build_shape_refined_foreground,
    centerline_guided_instance_labels,
    graph_reconnect_centerline,
    filter_instances_and_centerlines,
)

SEG_TWOSTREAM_MODELS = {
    "unet_att_twostreamseg",
    "unet_att_twostreamseg_light",
    "mobile_unet_twostreamseg",
    "unet_att_twostreamseg_light_joint",
    "unet_att_twostreamseg_birefine",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run E19-style semantic inference and centerline-guided instance construction on large images."
    )
    parser.add_argument("--model-name", default="unet_att_twostreamseg_birefine")
    parser.add_argument(
        "--weight-path",
        default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/experiments/runs/"
        "E19_birefine_shape_topology_fromscratch_150ep/best_model.pth",
    )
    parser.add_argument("--image", default=None, help="Single grayscale PNG image, e.g. a 6680x6680 full image.")
    parser.add_argument("--image-dir", default="E:/03_TestData/LifespanData/DataTest/ISDataset/large_test/images/",
                        help="Directory containing large grayscale PNG images.")
    parser.add_argument("--data-root", default=None, help="Dataset root with an images/ subdirectory. Used when image-dir is omitted.")
    parser.add_argument("--out-dir", default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/experiments/runs/"
                                             "E19_birefine_shape_topology_fromscratch_150ep/large_test/")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--loss-stage", default="full", choices=["base", "adv", "full"])
    parser.add_argument("--tile-size", type=int, default=512, help="Sliding-window tile size. Use 512 or 768 for large plates.")
    parser.add_argument("--tile-overlap", type=int, default=64, help="Overlap between adjacent tiles.")
    parser.add_argument("--batch-size", type=int, default=4, help="Number of tiles inferred per forward pass.")
    parser.add_argument("--roi-mode", default="active", choices=["active", "full"], help="active uses infer_plate4_4-style low-resolution edge screening to skip blank tiles; full evaluates every tile.")
    parser.add_argument("--active-scale", type=int, default=8, help="Downsample factor for active-ROI screening.")
    parser.add_argument("--active-edge-threshold", type=float, default=0.02, help="Edge threshold for active-ROI screening.")
    parser.add_argument("--active-dilate", type=int, default=2, help="Dilation iterations for active-ROI screening.")
    parser.add_argument("--autocast", action="store_true", default=True, help="Use mixed precision on CUDA for faster large-image inference.")
    parser.add_argument("--no-autocast", dest="autocast", action="store_false")
    parser.add_argument("--seg-threshold", type=float, default=0.5)
    parser.add_argument("--centerline-threshold", type=float, default=0.5)
    parser.add_argument("--save-prob", action="store_true", default=True)
    parser.add_argument("--no-save-prob", dest="save_prob", action="store_false")
    parser.add_argument("--run-instance", default=True, action="store_true", help="Also run centerline-guided instance construction.")
    parser.add_argument("--instance-mode", default="strict", choices=["fast", "strict"], help="fast uses large-image optimized local skeleton/connect + watershed; strict calls centerline_guided_instances.py logic used in patch experiments.")
    parser.add_argument("--fast-skeleton-dilate", type=int, default=5, help="Dilation kernel used to group nearby broken centerline fragments before local skeleton/connect.")
    parser.add_argument("--fast-skeleton-pad", type=int, default=8, help="Padding around local connected-component ROIs for fast skeleton/connect.")
    parser.add_argument("--fast-enforce-max-centerline-length", action="store_true", default=True, help="Split over-length output centerline labels and reassign their instance masks.")
    parser.add_argument("--no-fast-enforce-max-centerline-length", dest="fast_enforce_max_centerline_length", action="store_false")
    parser.add_argument("--max-output-centerline-length", type=int, default=200, help="Maximum allowed pixels for each output instance centerline; <=0 disables the final check.")
    parser.add_argument("--merge-max-turn-angle", type=float, default=60.0, help="Maximum local turn in degrees for a merged centerline, measured over five-pixel steps.")
    parser.add_argument("--merge-turn-step", type=int, default=5, help="Number of skeleton steps on each side of a turn measurement.")
    parser.add_argument("--min-centerline-size", type=int, default=100)
    parser.add_argument("--min-instance-size", type=int, default=500)
    parser.add_argument("--merge-marker-distance", type=float, default=40.0)
    parser.add_argument("--connect-broken-centerline-threshold", type=int, default=10)
    parser.add_argument("--connect-broken-centerline-maximum-length", type=int, default=200)
    parser.add_argument("--graph-reconnect", action="store_true", default=True, help="Use probability/direction/length constrained endpoint graph reconnection for broken centerlines.")
    parser.add_argument("--no-graph-reconnect", dest="graph_reconnect", action="store_false")
    parser.add_argument("--graph-reconnect-max-distance", type=float, default=25.0)
    parser.add_argument("--graph-reconnect-max-angle", type=float, default=45.0)
    parser.add_argument("--graph-reconnect-min-cl-prob", type=float, default=0.10)
    parser.add_argument("--graph-reconnect-min-seg-prob", type=float, default=0.40)
    parser.add_argument("--shape-refine", action="store_true", default=True)
    parser.add_argument("--no-shape-refine", dest="shape_refine", action="store_false")
    parser.add_argument("--junction-aware", action="store_true", default=True)
    parser.add_argument("--no-junction-aware", dest="junction_aware", action="store_false")
    parser.add_argument("--junction-radius", type=int, default=1)
    parser.add_argument("--junction-min-degree", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def list_images(args: argparse.Namespace) -> list[Path]:
    if args.image:
        return [Path(args.image)]
    if args.image_dir:
        image_dir = Path(args.image_dir)
    elif args.data_root:
        image_dir = Path(args.data_root) / "images"
    else:
        raise ValueError("Provide --image, --image-dir, or --data-root.")
    names = sorted(p for p in image_dir.iterdir() if p.suffix.lower() == ".png")
    if args.limit is not None:
        names = names[: args.limit]
    return names


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(os.fspath(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    arr = img.astype(np.float32)
    max_value = float(arr.max())
    if max_value > 0:
        arr /= max_value
    return arr


def save_binary_png(path: Path, prob: np.ndarray, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    binary = (prob >= threshold).astype(np.uint8) * 255
    cv2.imwrite(os.fspath(path), binary)


def save_prob_png(path: Path, prob: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prob_u8 = np.clip(np.round(prob * 255.0), 0, 255).astype(np.uint8)
    cv2.imwrite(os.fspath(path), prob_u8)



def remove_small_components_binary(binary: np.ndarray, min_size: int) -> np.ndarray:
    binary = (binary > 0).astype(np.uint8)
    if min_size <= 1 or binary.max() == 0:
        return binary.astype(bool)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(num_labels, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= int(min_size)
    return keep[labels]


def remove_small_label_components(label_img: np.ndarray, min_size: int) -> np.ndarray:
    label_img = np.asarray(label_img, dtype=np.int32)
    if min_size <= 1 or label_img.max(initial=0) == 0:
        return relabel_sequential_fast(label_img)
    out = label_img.copy()
    for instance_id in np.unique(label_img):
        if instance_id == 0:
            continue
        if int(np.count_nonzero(label_img == instance_id)) < int(min_size):
            out[label_img == instance_id] = 0
    return relabel_sequential_fast(out)


def relabel_sequential_fast(label_img: np.ndarray) -> np.ndarray:
    label_img = np.asarray(label_img, dtype=np.int32)
    out = np.zeros_like(label_img, dtype=np.int32)
    next_id = 1
    for instance_id in np.unique(label_img):
        if instance_id == 0:
            continue
        out[label_img == instance_id] = next_id
        next_id += 1
    return out


def _local_skeleton_connect_worker(task):
    comp_id, labels, centerline_bin, pad, connect_threshold = task
    ys, xs = np.where(labels == comp_id)
    if ys.size < 3:
        return None
    h, w = centerline_bin.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    comp_roi = labels[y0:y1, x0:x1] == comp_id
    cl_roi = np.logical_and(centerline_bin[y0:y1, x0:x1] > 0, comp_roi).astype(np.uint8)
    if int(cl_roi.sum()) < 3:
        return None
    skel = skeletonize(cl_roi > 0).astype(np.uint8)
    if connect_threshold > 0:
        skel = connect_centerline_fast(skel, centerline_filter_threshold=int(connect_threshold)).astype(np.uint8)
    return y0, x0, skel


def fast_skeletonize_connect_large(
    centerline_bin: np.ndarray,
    foreground: np.ndarray,
    connect_threshold: int = 10,
    dilation_kernel_size: int = 5,
    pad: int = 8,
) -> np.ndarray:
    centerline_bin = np.logical_and(centerline_bin > 0, foreground > 0).astype(np.uint8)
    if centerline_bin.max() == 0:
        return np.zeros_like(centerline_bin, dtype=np.uint8)
    if dilation_kernel_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(dilation_kernel_size), int(dilation_kernel_size)))
        grouped = cv2.dilate(centerline_bin, kernel)
    else:
        grouped = centerline_bin
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(grouped.astype(np.uint8), connectivity=8)
    tasks = []
    for comp_id in range(1, num_labels):
        if stats[comp_id, cv2.CC_STAT_AREA] < 3:
            continue
        tasks.append((comp_id, labels, centerline_bin, int(pad), int(connect_threshold)))
    skeleton = np.zeros_like(centerline_bin, dtype=np.uint8)
    if not tasks:
        return skeleton
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = [executor.submit(_local_skeleton_connect_worker, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result is None:
                continue
            y0, x0, skel = result
            h, w = skel.shape
            skeleton[y0:y0 + h, x0:x0 + w] = np.maximum(skeleton[y0:y0 + h, x0:x0 + w], skel)
    return np.logical_and(skeleton > 0, foreground > 0).astype(np.uint8)


def add_fast_fallback_markers(markers: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    markers = markers.astype(np.int32, copy=True)
    fg_num, fg_labels, stats, centroids = cv2.connectedComponentsWithStats((foreground > 0).astype(np.uint8), connectivity=8)
    next_id = int(markers.max()) + 1
    for comp_id in range(1, fg_num):
        x, y, ww, hh, area = stats[comp_id]
        if area <= 0:
            continue
        roi = fg_labels[y:y + hh, x:x + ww] == comp_id
        if np.any(markers[y:y + hh, x:x + ww][roi] > 0):
            continue
        cx, cy = centroids[comp_id]
        cy_i, cx_i = int(round(cy)), int(round(cx))
        if 0 <= cy_i < markers.shape[0] and 0 <= cx_i < markers.shape[1] and foreground[cy_i, cx_i] > 0:
            markers[cy_i, cx_i] = next_id
            next_id += 1
    return markers



def skeleton_neighbor_degree(binary: np.ndarray) -> np.ndarray:
    binary_u8 = (binary > 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    return ndi.convolve(binary_u8, kernel, mode="constant", cval=0).astype(np.int16) - binary_u8.astype(np.int16)


def order_skeleton_pixels(component: np.ndarray) -> np.ndarray:
    coords = np.column_stack(np.nonzero(component > 0))
    if coords.size == 0:
        return coords.reshape(0, 2)
    coord_to_index = {(int(y), int(x)): i for i, (y, x) in enumerate(coords)}
    degree = skeleton_neighbor_degree(component)
    endpoints = [i for i, (y, x) in enumerate(coords) if degree[int(y), int(x)] <= 1]
    unvisited = set(range(len(coords)))
    ordered: list[np.ndarray] = []

    def choose_start() -> int:
        for idx in endpoints:
            if idx in unvisited:
                return idx
        return next(iter(unvisited))

    current = choose_start()
    while unvisited:
        if current not in unvisited:
            current = choose_start()
        while current in unvisited:
            y, x = coords[current]
            ordered.append(coords[current])
            unvisited.remove(current)
            candidates = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ni = coord_to_index.get((int(y) + dy, int(x) + dx))
                    if ni is not None and ni in unvisited:
                        ny, nx = coords[ni]
                        candidates.append((degree[int(ny), int(nx)], ni))
            current = min(candidates, default=(None, None))[1]
            if current is None:
                break
    return np.asarray(ordered, dtype=np.int32)


def split_component_by_length(component: np.ndarray, max_length: int, min_size: int) -> list[np.ndarray]:
    coords = order_skeleton_pixels(component)
    if len(coords) < int(min_size):
        return []
    if max_length <= 0 or len(coords) <= int(max_length):
        out = np.zeros_like(component, dtype=bool)
        out[coords[:, 0], coords[:, 1]] = True
        return [out]
    n_chunks = int(np.ceil(len(coords) / float(max_length)))
    chunk_size = int(np.ceil(len(coords) / float(n_chunks)))
    pieces = []
    for start in range(0, len(coords), chunk_size):
        chunk = coords[start:start + chunk_size]
        if len(chunk) < int(min_size):
            continue
        out = np.zeros_like(component, dtype=bool)
        out[chunk[:, 0], chunk[:, 1]] = True
        pieces.append(out)
    return pieces


def split_overlength_centerline_component(
    component: np.ndarray,
    max_length: int,
    min_size: int,
    junction_min_degree: int,
    junction_radius: int,
) -> list[np.ndarray]:
    component = component > 0
    if int(component.sum()) < int(min_size):
        return []
    if max_length <= 0 or int(component.sum()) <= int(max_length):
        return [component]

    degree = skeleton_neighbor_degree(component)
    junction = np.logical_and(component, degree >= int(junction_min_degree))
    if int(junction_radius) > 0 and np.any(junction):
        k = 2 * int(junction_radius) + 1
        junction = ndi.binary_dilation(junction, structure=np.ones((k, k), dtype=bool))
    cut = np.logical_and(component, ~junction)

    pieces = []
    labels, n_labels = ndi.label(cut, structure=np.ones((3, 3), dtype=np.uint8))
    for comp_id in range(1, n_labels + 1):
        piece = labels == comp_id
        if int(piece.sum()) < int(min_size):
            continue
        pieces.extend(split_component_by_length(piece, int(max_length), int(min_size)))
    if not pieces:
        pieces = split_component_by_length(component, int(max_length), int(min_size))
    return pieces


def enforce_fast_centerline_length(
    inst: np.ndarray,
    inst_cl: np.ndarray,
    max_length: int,
    min_centerline_size: int,
    junction_min_degree: int,
    junction_radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_length <= 0 or inst.max(initial=0) == 0:
        return inst.astype(np.int32), inst_cl.astype(np.int32)

    new_inst = np.zeros_like(inst, dtype=np.int32)
    new_cl = np.zeros_like(inst_cl, dtype=np.int32)
    next_id = 1
    split_count = 0

    for old_id in np.unique(inst):
        if old_id == 0:
            continue
        inst_mask = inst == old_id
        cl_mask = inst_cl == old_id
        if not np.any(cl_mask):
            new_inst[inst_mask] = next_id
            next_id += 1
            continue

        cl_labels, n_cl = ndi.label(cl_mask, structure=np.ones((3, 3), dtype=np.uint8))
        pieces = []
        for comp_id in range(1, n_cl + 1):
            comp = cl_labels == comp_id
            pieces.extend(
                split_overlength_centerline_component(
                    comp,
                    max_length=int(max_length),
                    min_size=int(min_centerline_size),
                    junction_min_degree=int(junction_min_degree),
                    junction_radius=int(junction_radius),
                )
            )
        pieces = [p for p in pieces if int(p.sum()) >= int(min_centerline_size)]
        if not pieces:
            new_inst[inst_mask] = next_id
            next_id += 1
            continue

        if len(pieces) == 1:
            new_inst[inst_mask] = next_id
            new_cl[pieces[0]] = next_id
            next_id += 1
            continue

        split_count += 1
        support = inst_mask.copy()
        for piece in pieces:
            support |= piece
        ys, xs = np.where(support)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        local_mask = inst_mask[y0:y1, x0:x1]
        local_markers = np.zeros((y1 - y0, x1 - x0), dtype=np.int32)
        assigned_ids = []
        for piece in pieces:
            local_piece = piece[y0:y1, x0:x1]
            if not np.any(local_piece):
                continue
            local_markers[local_piece] = next_id
            new_cl[piece] = next_id
            assigned_ids.append(next_id)
            next_id += 1
        if not assigned_ids:
            continue
        local_dist = ndi.distance_transform_edt(local_markers == 0)
        local_ws = watershed(local_dist, markers=local_markers, mask=local_mask).astype(np.int32)
        sub_inst = new_inst[y0:y1, x0:x1]
        sub_inst[local_ws > 0] = local_ws[local_ws > 0]
        new_inst[y0:y1, x0:x1] = sub_inst

    if split_count > 0:
        max_after = 0
        for label_id in np.unique(new_cl):
            if label_id != 0:
                max_after = max(max_after, int(np.count_nonzero(new_cl == label_id)))
        print(f"Final centerline length enforcement: split_instances={split_count}, max_centerline_pixels={max_after}")
    return new_inst, new_cl

def fast_instance_construction_large(seg_prob: np.ndarray, cl_prob: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    t0 = time.time()
    fg = seg_prob >= args.seg_threshold
    if args.shape_refine:
        watershed_fg, _ = build_shape_refined_foreground(
            fg,
            seg_prob=seg_prob,
            centerline_prob=cl_prob,
            seg_low_threshold=0.55,
            center_support_threshold=0.25,
            center_support_radius=5,
            edge_band_radius=3.0,
            min_bridge_size=8,
        )
    else:
        watershed_fg = fg
    cl_bin = cl_prob >= args.centerline_threshold
    cl_bin = remove_small_components_binary(cl_bin, args.min_centerline_size)
    skel = fast_skeletonize_connect_large(
        cl_bin,
        watershed_fg,
        connect_threshold=0 if args.graph_reconnect else args.connect_broken_centerline_threshold,
        dilation_kernel_size=args.fast_skeleton_dilate,
        pad=args.fast_skeleton_pad,
    )
    if args.graph_reconnect:
        skel = graph_reconnect_centerline(
            skel,
            watershed_fg,
            centerline_prob=cl_prob,
            seg_prob=seg_prob,
            max_endpoint_distance=args.graph_reconnect_max_distance,
            max_angle_degrees=args.graph_reconnect_max_angle,
            min_path_centerline_prob=args.graph_reconnect_min_cl_prob,
            min_path_seg_prob=args.graph_reconnect_min_seg_prob,
            max_centerline_length=args.connect_broken_centerline_maximum_length,
        )
    markers_num, markers = cv2.connectedComponents(skel.astype(np.uint8), connectivity=8)
    markers = markers.astype(np.int32)
    if args.min_centerline_size > 1 and markers_num > 1:
        markers = remove_small_label_components(markers, args.min_centerline_size)
    markers = add_fast_fallback_markers(markers, watershed_fg)
    if markers.max(initial=0) == 0:
        empty = np.zeros_like(markers, dtype=np.int32)
        return empty, empty
    distance_to_marker = ndi.distance_transform_edt(markers == 0)
    inst = watershed(distance_to_marker, markers=markers, mask=watershed_fg).astype(np.int32)
    if args.shape_refine and np.any(np.logical_and(fg, inst == 0)):
        # Fast nearest-label expansion from refined foreground back to original foreground.
        _, nearest_indices = ndi.distance_transform_edt(inst == 0, return_indices=True)
        residual = np.logical_and(fg, inst == 0)
        inst[residual] = inst[nearest_indices[0][residual], nearest_indices[1][residual]]
    inst = remove_small_label_components(inst, args.min_instance_size)
    inst_cl = np.zeros_like(inst, dtype=np.int32)
    valid_cl = np.logical_and(skel > 0, inst > 0)
    inst_cl[valid_cl] = inst[valid_cl]
    if args.fast_enforce_max_centerline_length:
        inst, inst_cl = enforce_fast_centerline_length(
            inst,
            inst_cl,
            max_length=args.max_output_centerline_length,
            min_centerline_size=args.min_centerline_size,
            junction_min_degree=args.junction_min_degree,
            junction_radius=args.junction_radius,
        )
    inst, inst_cl = filter_instance_outputs(inst, inst_cl, args)
    print(f"Fast instance construction: markers={int(markers.max())}, instances={int(inst.max())}, time={time.time() - t0:.3f}s")
    return inst, inst_cl



def filter_instance_outputs(inst: np.ndarray, inst_cl: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    inst, inst_cl = filter_instances_and_centerlines(
        inst,
        inst_cl,
        min_instance_size=args.min_instance_size,
        min_centerline_size=args.min_centerline_size,
        max_centerline_length=args.max_output_centerline_length,
    )
    return inst.astype(np.int32, copy=False), inst_cl.astype(np.int32, copy=False)

def pad_batch_to_max_shape(tensors: list[torch.Tensor], multiple: int = 16) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Pad variable-size ROI tensors to the same multiple-of-16 shape."""
    max_h = max(int(t.shape[-2]) for t in tensors)
    max_w = max(int(t.shape[-1]) for t in tensors)
    target_h = max_h + ((multiple - max_h % multiple) % multiple)
    target_w = max_w + ((multiple - max_w % multiple) % multiple)
    padded = []
    shapes = []
    for t in tensors:
        h, w = int(t.shape[-2]), int(t.shape[-1])
        shapes.append((h, w))
        padded.append(torch.nn.functional.pad(t, [0, target_w - w, 0, target_h - h]))
    return torch.cat(padded, dim=0), shapes


def get_active_rois(
    image: np.ndarray,
    roi: int = 512,
    overlap: int = 128,
    scale: int = 8,
    edge_threshold: float = 0.02,
    dilate_iter: int = 2,
) -> list[tuple[int, int, int, int]]:
    """infer_plate4_4-style CPU foreground screening for large plates.

    Returns (x0, x1, y0, y1) windows. Blank regions are skipped when an
    edge-derived low-resolution activity mask indicates no worm-like content.
    If no active region is detected, the function falls back to full tiling.
    """
    h, w = image.shape
    stride = roi - overlap
    if stride <= 0:
        raise ValueError("overlap must be smaller than roi")
    scale = max(1, int(scale))
    sw = max(1, w // scale)
    sh = max(1, h // scale)
    small = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (3, 3), 0)
    grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    edge_mag = edge_mag / (float(edge_mag.max()) + 1e-6)
    active = edge_mag > float(edge_threshold)
    if dilate_iter > 0:
        kernel = np.ones((5, 5), np.uint8)
        active = cv2.dilate(active.astype(np.uint8), kernel, iterations=int(dilate_iter)) > 0

    rois: list[tuple[int, int, int, int]] = []
    full_rois: list[tuple[int, int, int, int]] = []
    for y0 in tile_starts(h, roi, stride):
        y1 = min(h, y0 + roi)
        for x0 in tile_starts(w, roi, stride):
            x1 = min(w, x0 + roi)
            full_rois.append((x0, x1, y0, y1))
            sx0, sx1 = x0 // scale, max(x0 // scale + 1, int(np.ceil(x1 / scale)))
            sy0, sy1 = y0 // scale, max(y0 // scale + 1, int(np.ceil(y1 / scale)))
            sx1 = min(active.shape[1], sx1)
            sy1 = min(active.shape[0], sy1)
            if np.any(active[sy0:sy1, sx0:sx1]):
                rois.append((x0, x1, y0, y1))
    return rois if rois else full_rois

def tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def make_weight(tile_size: int) -> np.ndarray:
    # Smooth tile blending suppresses seams while keeping non-zero edges.
    one = np.hanning(tile_size)
    if np.all(one == 0):
        return np.ones((tile_size, tile_size), dtype=np.float32)
    w = np.outer(one, one).astype(np.float32)
    w = np.maximum(w, 0.05)
    return w


def batched(iterable: list[tuple[int, int, np.ndarray]], batch_size: int) -> Iterable[list[tuple[int, int, np.ndarray]]]:
    for i in range(0, len(iterable), batch_size):
        yield iterable[i : i + batch_size]


def load_model(args: argparse.Namespace):
    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0], "--loss_stage", args.loss_stage]
    from config import Config
    from model import build_model
    sys.argv = original_argv

    cfg = Config()
    cfg.modelName = args.model_name
    cfg.device = args.device
    model = build_model(cfg)
    state = torch.load(args.weight_path, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    model.float()
    return model


def predict_batch(model, batch: torch.Tensor, model_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    outputs = model(batch)
    if model_name not in SEG_TWOSTREAM_MODELS:
        raise NotImplementedError(f"Large-image instance inference requires a segmentation+centerline model: {model_name}")
    pred_seg, _, _, _, pred_cl, _, _, _ = outputs
    return torch.sigmoid(pred_seg), torch.sigmoid(pred_cl)


def infer_tiled(model, image: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape
    tile_size = int(args.tile_size)
    overlap = int(args.tile_overlap)
    if tile_size <= 0:
        raise ValueError("tile-size must be positive")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("tile-overlap must satisfy 0 <= overlap < tile-size")

    if args.roi_mode == "active":
        rois = get_active_rois(
            image,
            roi=tile_size,
            overlap=overlap,
            scale=args.active_scale,
            edge_threshold=args.active_edge_threshold,
            dilate_iter=args.active_dilate,
        )
    else:
        stride = tile_size - overlap
        rois = []
        for y0 in tile_starts(h, tile_size, stride):
            y1 = min(h, y0 + tile_size)
            for x0 in tile_starts(w, tile_size, stride):
                x1 = min(w, x0 + tile_size)
                rois.append((x0, x1, y0, y1))

    print(f"Large-image inference: {h}x{w}, roi_mode={args.roi_mode}, tiles={len(rois)}, tile={tile_size}, overlap={overlap}")
    seg_sum = np.zeros((h, w), dtype=np.float32)
    cl_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)
    weight_cache: dict[tuple[int, int], np.ndarray] = {}

    image_tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(args.device, dtype=torch.float32)
    use_autocast = bool(args.autocast and "cuda" in str(args.device).lower())

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
        for i in tqdm(range(0, len(rois), max(1, args.batch_size)), desc="Tiles", leave=False):
            batch_rois = rois[i : i + max(1, args.batch_size)]
            roi_tensors = []
            for x0, x1, y0, y1 in batch_rois:
                roi_tensors.append(image_tensor[:, :, y0:y1, x0:x1])
            batch_input, orig_shapes = pad_batch_to_max_shape(roi_tensors, multiple=16)
            seg_prob, cl_prob = predict_batch(model, batch_input, args.model_name)
            seg_prob = seg_prob[:, 0].float().detach().cpu().numpy()
            cl_prob = cl_prob[:, 0].float().detach().cpu().numpy()

            for j, (x0, x1, y0, y1) in enumerate(batch_rois):
                rh, rw = orig_shapes[j]
                key = (rh, rw)
                if key not in weight_cache:
                    wy = np.hanning(rh) if rh > 2 else np.ones(rh, dtype=np.float32)
                    wx = np.hanning(rw) if rw > 2 else np.ones(rw, dtype=np.float32)
                    ww = np.outer(wy, wx).astype(np.float32)
                    weight_cache[key] = np.maximum(ww, 0.05)
                weight = weight_cache[key]
                seg_roi = seg_prob[j, :rh, :rw]
                cl_roi = cl_prob[j, :rh, :rw]
                seg_sum[y0:y1, x0:x1] += seg_roi * weight
                cl_sum[y0:y1, x0:x1] += cl_roi * weight
                weight_sum[y0:y1, x0:x1] += weight

    covered = weight_sum > 0
    seg = np.zeros((h, w), dtype=np.float32)
    cl = np.zeros((h, w), dtype=np.float32)
    seg[covered] = seg_sum[covered] / weight_sum[covered]
    cl[covered] = cl_sum[covered] / weight_sum[covered]
    return seg, cl


def split_disconnected_masks(inst: np.ndarray, inst_cl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Integer labeling separates adjacent pixels that have different instance IDs.
    connected = label(inst, background=0, connectivity=2).astype(np.int32)
    if connected.max(initial=0) == np.unique(inst[inst > 0]).size:
        return inst, inst_cl
    # The mask component determines the new ID of each matching centerline pixel.
    aligned_centerline = np.where((inst > 0) & (inst_cl == inst), connected, 0)
    return connected, aligned_centerline


def centerline_allows_merge(axis: np.ndarray, args: argparse.Namespace) -> bool:
    length = int(axis.sum())
    if length < args.min_centerline_size or 0 < args.max_output_centerline_length < length:
        return False
    step = max(1, args.merge_turn_step)
    points = order_skeleton_pixels(axis).astype(float)
    if len(points) <= 2 * step:
        return False
    before = points[step:-step] - points[:-2 * step]
    after = points[2 * step:] - points[step:-step]
    norms = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    if np.any(norms == 0):
        return False
    cosine = np.sum(before * after, axis=1) / norms
    return bool(np.all(cosine >= np.cos(np.deg2rad(args.merge_max_turn_angle))))


def merge_unbranched_fragments(inst, inst_cl, centerline_foreground, args):
    """Merge touching labels supported by one unbranched predicted centerline."""
    axes = label(skeletonize(centerline_foreground & (inst > 0)), connectivity=2)
    for axis_id, bounds in enumerate(ndi.find_objects(axes), start=1):
        axis = axes[bounds] == axis_id
        degree = ndi.convolve(axis.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), mode="constant")
        if np.count_nonzero(axis & (degree == 2)) != 2 or np.any(axis & (degree > 3)):
            continue
        if not centerline_allows_merge(axis, args):
            continue
        ids = np.unique(inst[bounds][axis])
        if ids.size < 2:
            continue
        # Each candidate must be supported by this axis alone.
        candidate = np.isin(inst, ids)
        supporting_axes = np.unique(axes[candidate & (axes > 0)])
        if supporting_axes.size != 1 or label(candidate, connectivity=2).max() != 1:
            continue
        # Preserve the instance IDs of pixels outside these fragments.
        if not inst.flags.writeable:
            inst = inst.copy()
        if not inst_cl.flags.writeable:
            inst_cl = inst_cl.copy()
        inst[candidate] = ids[0]
        inst_cl[np.isin(inst_cl, ids)] = 0
        inst_cl[bounds][axis] = ids[0]
    return inst, inst_cl


def save_instance_outputs(name: str, out_root: Path, seg_prob: np.ndarray, cl_prob: np.ndarray, args: argparse.Namespace) -> None:
    if args.instance_mode == "fast":
        inst, inst_cl = fast_instance_construction_large(seg_prob, cl_prob, args)
    else:
        seg_bin = seg_prob >= args.seg_threshold
        cl_bin = cl_prob >= args.centerline_threshold
        inst, inst_cl = centerline_guided_instance_labels(
            seg_bin,
            cl_bin,
            min_centerline_size=args.min_centerline_size,
            min_instance_size=args.min_instance_size,
            centerline_label_mode="components",
            merge_marker_distance=args.merge_marker_distance,
            skeletonize_centerline=True,
            connect_broken_centerline_threshold=args.connect_broken_centerline_threshold,
            connect_broken_centerline_maximum_length=args.connect_broken_centerline_maximum_length,
            seg_prob=seg_prob,
            centerline_prob=cl_prob,
            shape_refine=args.shape_refine,
            junction_aware=args.junction_aware,
            junction_radius=args.junction_radius,
            junction_min_degree=args.junction_min_degree,
            split_disconnected_output_centerlines=True,
            max_output_centerline_length=args.max_output_centerline_length,
            graph_reconnect=args.graph_reconnect,
            graph_reconnect_max_distance=args.graph_reconnect_max_distance,
            graph_reconnect_max_angle=args.graph_reconnect_max_angle,
            graph_reconnect_min_cl_prob=args.graph_reconnect_min_cl_prob,
            graph_reconnect_min_seg_prob=args.graph_reconnect_min_seg_prob,
        )
    inst, inst_cl = filter_instance_outputs(inst, inst_cl, args)
    inst, inst_cl = merge_unbranched_fragments(inst, inst_cl, cl_prob >= args.centerline_threshold, args)
    inst, inst_cl = split_disconnected_masks(inst, inst_cl)
    write_label_png(out_root / "instances" / "masks" / name, inst)
    write_label_png(out_root / "instances" / "centerlines" / name, inst_cl)


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    images = list_images(args)
    model = load_model(args)

    for image_path in tqdm(images, desc="Images"):
        image = read_image(image_path)
        seg_prob, cl_prob = infer_tiled(model, image, args)
        name = image_path.name
        save_binary_png(out_root / "seg" / name, seg_prob, args.seg_threshold)
        save_binary_png(out_root / "centerlines" / name, cl_prob, args.centerline_threshold)
        if args.save_prob:
            save_prob_png(out_root / "seg_prob" / name, seg_prob)
            save_prob_png(out_root / "centerlines_prob" / name, cl_prob)
        if args.run_instance:
            save_instance_outputs(name, out_root, seg_prob, cl_prob, args)

    print(f"Saved predictions for {len(images)} image(s) to {out_root}")


if __name__ == "__main__":
    main()




