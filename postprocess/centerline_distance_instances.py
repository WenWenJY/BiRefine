"""Distance-ridge repair and marker-controlled instance reconstruction.

Inputs are float probability fields, not encoded PNG intensities. No GT labels
are used. All geometric parameters are in input-image pixels.
"""
from dataclasses import dataclass, asdict
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.graph import route_through_array
from skimage.morphology import h_maxima, local_maxima, reconstruction, skeletonize
from skimage.segmentation import watershed


@dataclass
class InstanceConfig:
    sigma: float = 1.0
    foreground_low: float = 0.05
    foreground_high: float = 0.20
    centerline_threshold: float = 0.5
    ridge_threshold: float = 0.45
    min_foreground_size: int = 20
    min_centerline_size: int = 3
    max_gap: float = 25.0
    max_angle: float = 50.0
    min_path_distance: float = 0.35
    max_detour: float = 1.6
    h: float = 0.10
    fallback_separation: float = 12.0
    marker_distance_weight: float = 0.15
    merge_max_area: int = 30
    merge_max_depth: float = 0.10

    def validate(self):
        for name in ('foreground_low', 'foreground_high', 'centerline_threshold',
                     'ridge_threshold', 'min_path_distance', 'h', 'marker_distance_weight', 'merge_max_depth'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in [0,1]')
        if not 0 < self.foreground_low <= self.foreground_high:
            raise ValueError('Require 0 < foreground_low <= foreground_high')
        for name in ('sigma', 'max_gap', 'fallback_separation', 'min_foreground_size',
                     'min_centerline_size', 'merge_max_area'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be nonnegative')
        if not 0 <= self.max_angle <= 90 or self.max_detour < 1:
            raise ValueError('Invalid angle or detour constraint')


def _components(binary, minimum=0):
    labels, _ = ndi.label(binary, np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= minimum
    keep[0] = False
    return ndi.label(keep[labels], np.ones((3, 3)))[0]


def _ridge(field, foreground, threshold):
    # Transverse nonmaximum suppression: compare across the most negatively
    # curved Hessian direction, not along the ridge's longitudinal direction.
    dy, dx = np.gradient(field)
    yy, yx = np.gradient(dy)
    xy, xx = np.gradient(dx)
    matrix = np.empty(field.shape + (2, 2), dtype=np.float32)
    matrix[..., 0, 0], matrix[..., 1, 1] = yy, xx
    matrix[..., 0, 1] = matrix[..., 1, 0] = (yx + xy) / 2
    eigenvalues, vectors = np.linalg.eigh(matrix)
    normal = vectors[..., :, 0]
    coords = np.indices(field.shape).astype(np.float32)
    offset = np.moveaxis(normal, -1, 0)
    a = ndi.map_coordinates(field, coords + offset, order=1, mode='nearest')
    b = ndi.map_coordinates(field, coords - offset, order=1, mode='nearest')
    return skeletonize(foreground & (field >= threshold) &
                       (eigenvalues[..., 0] < -1e-6) & (field >= a) & (field >= b))


def _repair(centerline, field, ridge, foreground, cfg):
    labels = _components(centerline, cfg.min_centerline_size)
    result = labels > 0
    degree = ndi.convolve(result.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant') - result
    endpoints = np.argwhere(result & (degree == 1))
    if len(endpoints) < 2 or cfg.max_gap == 0:
        return result
    tangents = []
    for point in endpoints:
        y, x = point
        y0, y1 = max(0, y - 8), min(result.shape[0], y + 9)
        x0, x1 = max(0, x - 8), min(result.shape[1], x + 9)
        points = np.argwhere(labels[y0:y1, x0:x1] == labels[y, x]) + [y0, x0]
        vector = point - points[np.argmax(np.linalg.norm(points - point, axis=1))]
        tangents.append(vector / max(np.linalg.norm(vector), 1e-8))
    fg_labels = _components(foreground)
    pairs = cKDTree(endpoints).query_pairs(cfg.max_gap)
    candidates = []
    cosine = np.cos(np.deg2rad(cfg.max_angle))
    for i, j in pairs:
        a, b = endpoints[i], endpoints[j]
        if labels[tuple(a)] == labels[tuple(b)] or fg_labels[tuple(a)] != fg_labels[tuple(b)]:
            continue
        length = np.linalg.norm(b - a)
        direction = (b - a) / length
        if np.dot(tangents[i], direction) < cosine or np.dot(tangents[j], -direction) < cosine:
            continue
        margin = int(np.ceil(cfg.max_gap / 2)) + 2
        lo = np.maximum(np.minimum(a, b) - margin, 0)
        hi = np.minimum(np.maximum(a, b) + margin + 1, field.shape)
        region = np.s_[lo[0]:hi[0], lo[1]:hi[1]]
        cost = 1 + 6 * (1 - field[region]) + 2 * (~ridge[region])
        cost[~foreground[region]] = np.inf
        try:
            path, _ = route_through_array(cost, tuple(a - lo), tuple(b - lo), fully_connected=True)
        except ValueError:
            continue
        path = np.asarray(path) + lo
        index = tuple(path.T)
        route_length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        if route_length > cfg.max_detour * length or not foreground[index].all():
            continue
        if field[index].min() < cfg.min_path_distance:
            continue
        # Reject paths crossing a third centerline or running alongside it.
        third = (labels != labels[tuple(a)]) & (labels != labels[tuple(b)]) & (labels > 0)
        if ndi.binary_dilation(third)[index].any():
            continue
        candidates.append((route_length + 10 * (1 - field[index].mean()), i, j, path))
    used = set()
    parent = list(range(int(labels.max()) + 1))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for _, i, j, path in sorted(candidates, key=lambda item: item[0]):
        a, b = root(int(labels[tuple(endpoints[i])])), root(int(labels[tuple(endpoints[j])]))
        if i in used or j in used or a == b:
            continue
        result[tuple(path.T)] = True
        parent[b] = a
        used.update((i, j))
    return skeletonize(result)


def reconstruct_instances(centerline_prob, distance, config=None, boundary_prob=None,
                          boundary_weight=1.0, boundary_threshold=0.65):
    cfg = config or InstanceConfig()
    cfg.validate()
    cl, distance = np.asarray(centerline_prob, np.float32), np.asarray(distance, np.float32)
    if cl.ndim != 2 or cl.shape != distance.shape or min(cl.shape) < 3:
        raise ValueError('Matching 2D fields of size >= 3 required')
    if not np.isfinite(cl).all() or not np.isfinite(distance).all():
        raise ValueError('Non-finite input fields')
    if min(cl.min(), distance.min()) < 0 or max(cl.max(), distance.max()) > 1:
        raise ValueError('Input probabilities must be normalized to [0,1]')
    boundary_field = None
    if boundary_prob is not None:
        boundary_field = np.asarray(boundary_prob, np.float32)
        if (boundary_field.shape != cl.shape or not np.isfinite(boundary_field).all()
                or boundary_field.min() < 0 or boundary_field.max() > 1):
            raise ValueError('Boundary must match input shape and be finite in [0,1]')
        if boundary_weight < 0 or not 0 < boundary_threshold <= 1:
            raise ValueError('Invalid boundary weight/threshold')
    field = ndi.gaussian_filter(distance, cfg.sigma) if cfg.sigma else distance.copy()
    low = field >= cfg.foreground_low
    seeds = low & ((field >= cfg.foreground_high) | (cl >= cfg.centerline_threshold))
    foreground = reconstruction(seeds.astype(np.uint8), low.astype(np.uint8), method='dilation') > 0
    foreground = _components(foreground, cfg.min_foreground_size) > 0
    ridge = _ridge(field, foreground, cfg.ridge_threshold)
    original = skeletonize((cl >= cfg.centerline_threshold) & foreground)
    if boundary_field is not None:
        barrier = boundary_field >= boundary_threshold
        # Split markers at explicit boundary evidence. Preserve the original
        # foreground for watershed so this does not erode object masks.
        repair_foreground = foreground & ~barrier
        repair_field = field * (1 - boundary_field)
        repaired = _repair(original & ~barrier, repair_field, ridge, repair_foreground, cfg)
    else:
        repaired = _repair(original, field, ridge, foreground, cfg)
    markers = _components(repaired, cfg.min_centerline_size).astype(np.int32)
    protected = set(range(1, int(markers.max()) + 1))
    # h-maxima(D) is equivalent to h-minima(1-D): shallow peaks do not
    # independently seed basins. Centerline markers are retained regardless.
    peaks = (h_maxima(field, cfg.h) if cfg.h else local_maxima(field)) & foreground & (field >= cfg.foreground_high)
    if boundary_field is not None:
        peaks &= boundary_field < boundary_threshold
    peak_labels = _components(peaks)
    next_id = int(markers.max()) + 1
    for peak_id in range(1, int(peak_labels.max()) + 1):
        points = np.argwhere(peak_labels == peak_id)
        point = points[np.argmax(field[tuple(points.T)])]
        if markers[tuple(point)] > 0:
            continue
        # Spatially nearby markers suppress duplicate fallback seeds along an axis.
        if markers.any():
            nearest = ndi.distance_transform_edt(markers == 0)
            if nearest[tuple(point)] < cfg.fallback_separation:
                continue
        markers[tuple(point)] = next_id
        next_id += 1
    # Every retained foreground component receives an in-mask seed, including
    # components with no significant h-maximum or no predicted centerline.
    components = _components(foreground)
    for component_id in range(1, int(components.max()) + 1):
        mask = components == component_id
        if not markers[mask].any():
            points = np.argwhere(mask)
            point = points[np.argmax(field[mask])]
            markers[tuple(point)] = next_id
            next_id += 1
    surface = 1 - field
    if markers.any() and cfg.marker_distance_weight:
        # Bounded pixel-distance contribution, independent of whole-image size.
        md = ndi.distance_transform_edt(markers == 0)
        md = md / (md + max(cfg.fallback_separation, 1))
        surface = (1 - cfg.marker_distance_weight) * surface + cfg.marker_distance_weight * md
    if boundary_field is not None:
        surface = surface + boundary_weight * boundary_field
    instances = watershed(surface, markers=markers, mask=foreground, connectivity=np.ones((3, 3))).astype(np.int32)
    merges = 0
    for marker_id in range(1, next_id):
        if marker_id in protected:
            continue
        region = instances == marker_id
        if not region.any() or region.sum() > cfg.merge_max_area:
            continue
        ring = ndi.binary_dilation(region) & ~region
        neighbors = np.unique(instances[ring])
        best = None
        for neighbor in neighbors[neighbors > 0]:
            boundary = ring & (instances == neighbor)
            inner = ndi.binary_dilation(boundary) & region
            if boundary_field is not None and max(float(boundary_field[boundary].mean()),
                                                  float(boundary_field[inner].mean())) >= boundary_threshold:
                continue
            saddle = min(float(field[boundary].max()), float(field[inner].max()))
            depth = float(field[region].max()) - saddle
            if depth <= cfg.merge_max_depth and (best is None or saddle > best[0]):
                best = (saddle, int(neighbor))
        if best:
            instances[region] = best[1]
            markers[markers == marker_id] = best[1]
            merges += 1
    # Compact IDs together; markers and instance centerlines use identical IDs.
    compact = np.zeros_like(instances)
    compact_markers = np.zeros_like(markers)
    for new_id, old_id in enumerate(np.unique(instances[instances > 0]), 1):
        compact[instances == old_id] = new_id
        compact_markers[markers == old_id] = new_id
    result = dict(foreground=foreground, ridge=ridge, repaired_centerline=repaired,
                markers=compact_markers, instances=compact,
                instance_centerlines=np.where(repaired, compact, 0).astype(np.int32),
                distance_smoothed=field, surface=surface,
                stats={'instances': int(compact.max()), 'accepted_bridges_pixels': int((repaired & ~original).sum()),
                       'merged_fallback_basins': merges})
    if boundary_field is not None:
        # Flag unresolved crossings; a single-label image cannot encode two
        # overlapping identities at the same pixel. Do not silently claim a
        # junction is a uniquely resolved instance assignment.
        degree = ndi.convolve(original.astype(np.uint8), np.ones((3, 3), np.uint8), mode='constant') - original
        junctions = original & (degree >= 3)
        result['ambiguous_junctions'] = junctions
        result['stats']['junction_regions_to_review'] = int(_components(junctions).max())
        result['stats']['boundary_cut_centerline_pixels'] = int((original & (boundary_field >= boundary_threshold)).sum())
    return result


def save_result(result, output, stem):
    import cv2
    output = Path(output)
    keys = ['foreground', 'ridge', 'repaired_centerline', 'markers', 'instances', 'instance_centerlines']
    if 'ambiguous_junctions' in result:
        keys.append('ambiguous_junctions')
    for key in keys:
        folder = output / key
        folder.mkdir(parents=True, exist_ok=True)
        array = result[key]
        if array.dtype == bool:
            array = array.astype(np.uint8) * 255
        else:
            if array.max() > 65535:
                raise ValueError('Too many instance IDs for uint16 PNG')
            array = array.astype(np.uint16)
        if not cv2.imwrite(str(folder / (stem + '.png')), array):
            raise OSError(f'Cannot save {key}/{stem}')
    for key in ('distance_smoothed', 'surface'):
        (output / key).mkdir(parents=True, exist_ok=True)
        np.save(output / key / (stem + '.npy'), result[key])
    (output / 'diagnostics').mkdir(parents=True, exist_ok=True)
    (output / 'diagnostics' / (stem + '.json')).write_text(json.dumps(result['stats'], indent=2), encoding='utf-8')


def add_arguments(parser):
    for name, value in asdict(InstanceConfig()).items():
        parser.add_argument('--pp-' + name.replace('_', '-'), type=type(value), default=value)


def config_from_args(args):
    return InstanceConfig(**{key: getattr(args, 'pp_' + key) for key in asdict(InstanceConfig())})


def main():
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--centerline-prob-dir', required=True)
    parser.add_argument('--distance-dir', required=True, help='float32 NPY preferred; normalized float or uint8/uint16 images supported')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--boundary-dir', default=None, help='Optional boundary probability NPY or uint8/uint16 images')
    parser.add_argument('--boundary-weight', type=float, default=1.0)
    parser.add_argument('--boundary-threshold', type=float, default=0.65)
    add_arguments(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    cfg.validate()
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    saved_config = asdict(cfg)
    saved_config.update(boundary_dir=args.boundary_dir, boundary_weight=args.boundary_weight,
                        boundary_threshold=args.boundary_threshold)
    (output / 'postprocess_config.json').write_text(json.dumps(saved_config, indent=2), encoding='utf-8')
    def read(path):
        value = np.load(path, allow_pickle=False) if path.suffix == '.npy' else cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if value is None:
            raise FileNotFoundError(path)
        scale = 255 if value.dtype == np.uint8 else 65535 if value.dtype == np.uint16 else 1
        return value.astype(np.float32) / scale
    paths = sorted(p for p in Path(args.centerline_prob_dir).iterdir() if p.suffix.lower() in {'.png', '.tif', '.tiff', '.npy'})
    if not paths:
        raise ValueError('No centerline probability files')
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError('Duplicate centerline stems')
    for path in paths:
        matches = [Path(args.distance_dir) / (path.stem + suffix) for suffix in ('.npy', '.png', '.tif', '.tiff')]
        match = next((p for p in matches if p.is_file()), None)
        if match is None:
            raise FileNotFoundError(f'Missing distance for {path.name}')
        kwargs = {}
        if args.boundary_dir:
            candidates = [Path(args.boundary_dir) / (path.stem + suffix) for suffix in ('.npy', '.png', '.tif', '.tiff')]
            boundary_path = next((p for p in candidates if p.is_file()), None)
            if boundary_path is None:
                raise FileNotFoundError(f'Missing boundary probability: {path.name}')
            kwargs = dict(boundary_prob=read(boundary_path), boundary_weight=args.boundary_weight,
                          boundary_threshold=args.boundary_threshold)
        save_result(reconstruct_instances(read(path), read(match), cfg, **kwargs), output, path.stem)
    print(f'Postprocessed {len(paths)} images into {output}')


if __name__ == '__main__':
    main()
