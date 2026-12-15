import argparse
import concurrent.futures
import os
import sys
from itertools import combinations

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from centerlineProcess import connect_centerline_fast
from other_methods.common.png_instance import list_image_names, read_label, write_label_png


def remove_small_labels(label_img: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0:
        return relabel_sequential(label_img)
    out = np.asarray(label_img).copy()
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
        instance_id = int(instance_id)
        if instance_id == 0:
            continue
        out[label_img == instance_id] = next_id
        next_id += 1
    return out


def get_edges_and_endpoints(coords: np.ndarray, img_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = img_shape
    coords = np.asarray(coords, dtype=np.int32)
    num_pts = len(coords)
    idx_map = np.full((h, w), -1, dtype=np.int32)
    for i, (y, x) in enumerate(coords):
        idx_map[y, x] = i

    rows = []
    cols = []
    dists = []
    endpoints = []
    for i, (y, x) in enumerate(coords):
        neighbors = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    j = idx_map[ny, nx]
                    if j >= 0:
                        neighbors += 1
                        rows.append(i)
                        cols.append(int(j))
                        dists.append(1.41421356 if dy != 0 and dx != 0 else 1.0)
        if neighbors == 1:
            endpoints.append(i)
    return (
        np.asarray(rows, dtype=np.int32),
        np.asarray(cols, dtype=np.int32),
        np.asarray(dists, dtype=np.float32),
        np.asarray(endpoints, dtype=np.int32),
    )


def solve_topology_fast(coords: np.ndarray, img_shape: tuple[int, int], min_len: int = 15, max_candidates: int = 12) -> list[np.ndarray]:
    """Split a possibly merged centerline component by pairing endpoints with graph paths.

    This is the batch-evaluation version of the topology splitter used by
    infer_plate4_4.py. It keeps the same endpoint-pairing idea but avoids numba
    so it can be imported and tested as a normal experiment module.
    """
    coords = np.asarray(coords, dtype=np.int32)
    if len(coords) < min_len:
        return [coords]
    rows, cols, weights, ep_indices = get_edges_and_endpoints(coords, img_shape)
    if len(ep_indices) < 2 or len(rows) == 0:
        return [coords]

    graph = csr_matrix((weights, (rows, cols)), shape=(len(coords), len(coords)))
    dists, predecessors = dijkstra(graph, directed=False, indices=ep_indices, return_predecessors=True)
    candidates = []
    for i, j in combinations(range(len(ep_indices)), 2):
        dist = float(dists[i, ep_indices[j]])
        if not np.isfinite(dist) or dist < min_len:
            continue
        path_idx = []
        curr = int(ep_indices[j])
        while curr != -9999:
            path_idx.append(curr)
            if curr == int(ep_indices[i]):
                break
            curr = int(predecessors[i, curr])
        if not path_idx or path_idx[-1] != int(ep_indices[i]):
            continue
        path_arr = coords[np.asarray(path_idx, dtype=np.int32)]
        straightness = float(np.linalg.norm(path_arr[0] - path_arr[-1]) / max(len(path_arr), 1))
        candidates.append({"path": path_arr, "straightness": straightness, "length": dist, "ids": (i, j)})

    if not candidates:
        return [coords]
    if len(candidates) > max_candidates:
        candidates.sort(key=lambda x: x["straightness"], reverse=True)
        candidates = candidates[:max_candidates]

    num_paths = max(1, len(ep_indices) // 2)
    best_paths = None
    best_score = -np.inf
    for combo in combinations(candidates, min(num_paths, len(candidates))):
        used = set()
        valid = True
        for cand in combo:
            if cand["ids"][0] in used or cand["ids"][1] in used:
                valid = False
                break
            used.update(cand["ids"])
        if not valid:
            continue
        lens = np.asarray([cand["length"] for cand in combo], dtype=np.float32)
        length_consistency = 1.0 / (1.0 + float(np.std(lens) / (np.mean(lens) + 1e-6)))
        score = float(np.mean([cand["straightness"] for cand in combo])) * 0.6 + length_consistency * 0.4
        if score > best_score:
            best_score = score
            best_paths = [cand["path"] for cand in combo]
    return best_paths if best_paths else [coords]


def preprocess_centerline(centerline: np.ndarray, foreground: np.ndarray, connect_threshold: int, skeleton_method: str) -> np.ndarray:
    cl = np.logical_and(np.asarray(centerline) > 0, foreground).astype(np.uint8)
    if cl.max() == 0:
        return cl
    skel = skeletonize(cl, method=skeleton_method).astype(np.uint8)
    if connect_threshold > 0:
        skel = connect_centerline_fast(skel, centerline_filter_threshold=connect_threshold)
    return np.logical_and(skel > 0, foreground).astype(np.uint8)


def split_centerline_instances(centerline: np.ndarray, min_path_len: int = 15, max_workers: int = 0) -> np.ndarray:
    centerline = (np.asarray(centerline) > 0).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(centerline, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(centerline, dtype=np.int32)
    h, w = centerline.shape
    components = []
    for label_id in range(1, num_labels):
        coords = np.argwhere(labels == label_id).astype(np.int32)
        if coords.size:
            components.append(coords)

    inst_cl = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    if max_workers == 1:
        results = [solve_topology_fast(coords, (h, w), min_len=min_path_len) for coords in components]
    else:
        workers = None if max_workers <= 0 else max_workers
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(lambda c: solve_topology_fast(c, (h, w), min_len=min_path_len), components))

    for paths in results:
        for path in paths:
            if len(path) < min_path_len:
                continue
            inst_cl[path[:, 0], path[:, 1]] = next_id
            next_id += 1
    return inst_cl


def inferplate44_instance_labels(
    foreground: np.ndarray,
    centerline: np.ndarray,
    connect_threshold: int = 10,
    min_path_len: int = 15,
    min_instance_size: int = 20,
    skeleton_method: str = "zhang",
    max_workers: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    fg = np.asarray(foreground) > 0
    cl = preprocess_centerline(centerline, fg, connect_threshold=connect_threshold, skeleton_method=skeleton_method)
    inst_cl_markers = split_centerline_instances(cl, min_path_len=min_path_len, max_workers=max_workers)
    if inst_cl_markers.max() == 0:
        empty = np.zeros_like(foreground, dtype=np.int32)
        return empty, empty

    # infer_plate4_4.py uses watershed(-distance_or_segmentation, markers, mask=distance>0).
    # In the segmentation-branch experiments, the available second output is a
    # binary foreground mask, so this is equivalent to marker-controlled
    # watershed over a flat foreground surface.
    inst = watershed(-fg.astype(np.float32), markers=inst_cl_markers, mask=fg).astype(np.int32)
    inst = remove_small_labels(inst, min_instance_size)
    inst_cl = np.zeros_like(inst, dtype=np.int32)
    inst_cl[cl > 0] = inst[cl > 0]
    return inst, inst_cl


def run_folder(
    seg_dir: str,
    centerline_dir: str,
    out_mask_dir: str,
    out_centerline_dir: str,
    connect_threshold: int = 10,
    min_path_len: int = 15,
    min_instance_size: int = 20,
    skeleton_method: str = "zhang",
    max_workers: int = 0,
) -> None:
    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(out_centerline_dir, exist_ok=True)
    for name in list_image_names(seg_dir):
        cl_path = os.path.join(centerline_dir, name)
        if not os.path.exists(cl_path):
            continue
        seg = read_label(os.path.join(seg_dir, name))
        centerline = read_label(cl_path)
        inst, inst_cl = inferplate44_instance_labels(
            seg,
            centerline,
            connect_threshold=connect_threshold,
            min_path_len=min_path_len,
            min_instance_size=min_instance_size,
            skeleton_method=skeleton_method,
            max_workers=max_workers,
        )
        write_label_png(os.path.join(out_mask_dir, name), inst)
        write_label_png(os.path.join(out_centerline_dir, name), inst_cl)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch infer_plate4_4-style topology instance reconstruction.")
    parser.add_argument("--seg-dir", required=True)
    parser.add_argument("--centerline-dir", required=True)
    parser.add_argument("--out-mask-dir", required=True)
    parser.add_argument("--out-centerline-dir", required=True)
    parser.add_argument("--connect-threshold", type=int, default=10)
    parser.add_argument("--min-path-len", type=int, default=15)
    parser.add_argument("--min-instance-size", type=int, default=20)
    parser.add_argument("--skeleton-method", default="zhang", choices=["zhang", "lee"])
    parser.add_argument("--max-workers", type=int, default=0)
    args = parser.parse_args()
    run_folder(
        args.seg_dir,
        args.centerline_dir,
        args.out_mask_dir,
        args.out_centerline_dir,
        connect_threshold=args.connect_threshold,
        min_path_len=args.min_path_len,
        min_instance_size=args.min_instance_size,
        skeleton_method=args.skeleton_method,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
