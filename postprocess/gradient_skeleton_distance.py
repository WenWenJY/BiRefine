"""Inference-time distance-guided optimization using Menten et al. ICCV 2023.

Uses the unmodified official Skeletonize module, not soft morphological clDice.
Only per-image logits are optimized; network weights and predictions are fixed.
"""
import argparse
from dataclasses import dataclass, asdict, replace
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number
import torch
import torch.nn.functional as F

from postprocess.centerline_distance_instances import (
    InstanceConfig, reconstruct_instances, save_result, add_arguments, config_from_args,
)

SOURCE = (Path(__file__).resolve().parents[1] / 'third_party' / 'menten_vendor' /
          'skeletonization-for-gradient-based-optimization-master' / 'skeletonize.py')


def skeletonizer_class():
    if not SOURCE.is_file():
        raise FileNotFoundError(f'Official Menten implementation missing: {SOURCE}')
    spec = importlib.util.spec_from_file_location('menten_official_skeletonize', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Skeletonize


@dataclass
class OptimizationConfig:
    steps: int = 30
    lr: float = 0.10
    thinning_iterations: int = 5
    beta: float = 0.10
    tau: float = 1.0
    corridor_radius: int = 4
    max_roi_pixels: int = 65536
    seed: int = 42
    distance_weight: float = 2.0
    coverage_weight: float = 2.0
    length_weight: float = 0.2
    fidelity_weight: float = 0.1

    def validate(self):
        if self.steps < 0 or self.lr <= 0 or self.thinning_iterations < 1 or self.tau <= 0:
            raise ValueError('Invalid optimization steps/lr/iterations/tau')
        if self.beta < 0 or self.corridor_radius < 1 or self.max_roi_pixels < 9:
            raise ValueError('Invalid noise, corridor or ROI limit')
        for name in ('distance_weight', 'coverage_weight', 'length_weight', 'fidelity_weight'):
            if getattr(self, name) < 0:
                raise ValueError(f'{name} must be nonnegative')


def topology(mask):
    return (ndi.label(mask, np.ones((3, 3)))[1], euler_number(mask, connectivity=2))


def optimize_centerline(cl, distance, boundary=None, instance_config=None,
                        optimization_config=None, device='cpu'):
    """Return accepted optimized skeleton and detailed per-ROI diagnostics.

    Distance-supported gap repair precedes optimization. Acceptance compares to
    that repaired baseline, preserving component count/Euler number and >=95%
    baseline coverage within three pixels. This is a guard, not an identity or
    full topology proof. ROI size limits avoid uncontrolled large-image memory.
    """
    cfg = optimization_config or OptimizationConfig()
    cfg.validate()
    pp = instance_config or InstanceConfig()
    baseline = reconstruct_instances(cl, distance, pp, boundary_prob=boundary)
    initial = baseline['repaired_centerline'].copy()
    accepted = initial.copy()
    diagnostics = []
    if not initial.any() or cfg.steps == 0:
        return accepted, baseline, diagnostics
    Skeletonize = skeletonizer_class()
    stochastic = Skeletonize(probabilistic=True, beta=cfg.beta, tau=cfg.tau,
                             simple_point_detection='Boolean', num_iter=cfg.thinning_iterations).to(device)
    deterministic = Skeletonize(probabilistic=False, simple_point_detection='Boolean',
                                num_iter=cfg.thinning_iterations).to(device)
    labels, _ = ndi.label(baseline['foreground'], np.ones((3, 3)))
    boxes = ndi.find_objects(labels)
    # fork_rng confines seeded Monte Carlo draws to this postprocessor.
    devices = [torch.device(device).index or 0] if torch.device(device).type == 'cuda' else []
    with torch.random.fork_rng(devices=devices), torch.enable_grad():
        torch.manual_seed(cfg.seed)
        for label_id, box in enumerate(boxes, 1):
            if box is None:
                continue
            margin = cfg.corridor_radius + 2
            region = tuple(slice(max(0, s.start - margin), min(n, s.stop + margin))
                           for s, n in zip(box, initial.shape))
            seed = initial[region] & (labels[region] == label_id)
            if not seed.any():
                continue
            record = {'component': label_id, 'roi_shape': list(seed.shape), 'accepted': False, 'trace': []}
            if seed.size > cfg.max_roi_pixels or min(seed.shape) < 3:
                record['reason'] = 'roi_size_limit'
                diagnostics.append(record)
                continue
            field = baseline['distance_smoothed'][region]
            support = (labels[region] == label_id) & (ndi.distance_transform_edt(~seed) <= cfg.corridor_radius)
            if boundary is not None:
                support &= np.asarray(boundary)[region] < 0.65
            support |= seed
            tube = ndi.binary_dilation(seed, iterations=1) & support
            prior = np.where(tube, 0.8, np.where(support, 0.25, 0.0)).astype(np.float32)
            def tensor(value):
                return torch.tensor(value, dtype=torch.float32, device=device)[None, None]
            valid, target, anchors, prior_t = map(tensor, (support, field, seed, prior))
            boundary_t = tensor(np.asarray(boundary)[region]) if boundary is not None else torch.zeros_like(valid)
            logits = torch.nn.Parameter(torch.logit(prior_t.clamp(0.01, 0.99)))
            optimizer = torch.optim.Adam([logits], lr=cfg.lr)
            target_length = float(seed.sum())
            best_score = float(field[seed].mean())
            best = seed.copy()
            for step in range(cfg.steps):
                optimizer.zero_grad(set_to_none=True)
                probability = logits.sigmoid() * valid
                skeleton = stochastic(probability)
                attraction = (skeleton * (1 - target + boundary_t)).sum() / skeleton.sum().clamp_min(1)
                coverage = ((1 - F.max_pool2d(skeleton, 7, 1, 3)) * anchors).sum() / anchors.sum().clamp_min(1)
                length = ((skeleton.sum() - target_length) / max(target_length, 1)).square()
                fidelity = ((probability - prior_t).square() * valid).sum() / valid.sum().clamp_min(1)
                loss = (cfg.distance_weight * attraction + cfg.coverage_weight * coverage +
                        cfg.length_weight * length + cfg.fidelity_weight * fidelity)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite skeleton optimization loss')
                loss.backward()
                if logits.grad is None or not torch.isfinite(logits.grad).all():
                    raise RuntimeError('Invalid gradient through official Skeletonize')
                grad_norm = float(logits.grad.norm())
                optimizer.step()
                # Evaluate deterministic skeletons, never choose by noisy loss.
                with torch.no_grad():
                    candidate = deterministic(((logits.sigmoid() * valid) >= 0.5).float())[0, 0].cpu().numpy() > 0
                valid_topology = candidate.any() and topology(candidate) == topology(seed)
                coverage_value = float((ndi.distance_transform_edt(~candidate)[seed] <= 3).mean()) if candidate.any() else 0.0
                ratio = float(candidate.sum()) / max(target_length, 1)
                score = float(field[candidate].mean()) if candidate.any() else 0.0
                if valid_topology and coverage_value >= 0.95 and 0.7 <= ratio <= 1.3 and score > best_score + 1e-6:
                    best, best_score = candidate.copy(), score
                    record['accepted'] = True
                record['trace'].append(dict(step=step, loss=float(loss.detach()), gradient_norm=grad_norm,
                                            distance_score=score, coverage=coverage_value, topology_ok=bool(valid_topology)))
            destination = accepted[region]
            destination[labels[region] == label_id] = best[labels[region] == label_id]
            record.update(reason='improved_distance_score' if record['accepted'] else 'baseline_retained',
                          before_distance_score=float(field[seed].mean()), after_distance_score=best_score)
            diagnostics.append(record)
    return accepted, baseline, diagnostics


def read_probability(path):
    array = np.load(path, allow_pickle=False) if path.suffix.lower() == '.npy' else cv2.imread(str(path), -1)
    if array is None:
        raise FileNotFoundError(path)
    scale = 255 if array.dtype == np.uint8 else 65535 if array.dtype == np.uint16 else 1
    return array.astype(np.float32) / scale


def paired_path(folder, stem):
    matches = [Path(folder) / (stem + suffix) for suffix in ('.npy', '.png', '.tif', '.tiff')]
    result = next((p for p in matches if p.is_file()), None)
    if result is None:
        raise FileNotFoundError(f'Missing {stem} in {folder}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--centerline-prob-dir', required=True)
    parser.add_argument('--distance-dir', required=True)
    parser.add_argument('--boundary-dir')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--cpu-threads', type=int, default=2)
    add_arguments(parser)
    for name, default in asdict(OptimizationConfig()).items():
        parser.add_argument('--opt-' + name.replace('_', '-'), type=type(default), default=default)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        raise ValueError('cpu-threads must be positive')
    torch.set_num_threads(args.cpu_threads)
    cfg = OptimizationConfig(**{key: getattr(args, 'opt_' + key) for key in asdict(OptimizationConfig())})
    cfg.validate()
    pp = config_from_args(args)
    pp.validate()
    paths = sorted(p for p in Path(args.centerline_prob_dir).iterdir() if p.suffix.lower() in {'.png', '.npy', '.tif', '.tiff'})
    if args.limit:
        paths = paths[:args.limit]
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError('No inputs or duplicate input stems')
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(optimization=asdict(cfg), instances=asdict(pp), device=args.device,
                    source_url='https://github.com/martinmenten/skeletonization-for-gradient-based-optimization',
                    source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    (output / 'optimization_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    for path in paths:
        cl = read_probability(path)
        distance = read_probability(paired_path(args.distance_dir, path.stem))
        boundary = read_probability(paired_path(args.boundary_dir, path.stem)) if args.boundary_dir else None
        optimized, baseline, records = optimize_centerline(cl, distance, boundary, pp, cfg, args.device)
        # Already repaired/optimized: disable another gap repair pass.
        final = reconstruct_instances(optimized.astype(np.float32), distance, replace(pp, max_gap=0), boundary_prob=boundary)
        save_result(baseline, output / 'before', path.stem)
        save_result(final, output / 'after', path.stem)
        (output / 'optimized_centerlines').mkdir(exist_ok=True)
        if not cv2.imwrite(str(output / 'optimized_centerlines' / (path.stem + '.png')), optimized.astype(np.uint8) * 255):
            raise OSError('Failed to save optimized centerline')
        (output / 'optimization_logs').mkdir(exist_ok=True)
        (output / 'optimization_logs' / (path.stem + '.json')).write_text(json.dumps(records, indent=2), encoding='utf-8')
        print(f'{path.name}: {sum(r["accepted"] for r in records)}/{len(records)} ROIs improved', flush=True)


if __name__ == '__main__':
    main()
