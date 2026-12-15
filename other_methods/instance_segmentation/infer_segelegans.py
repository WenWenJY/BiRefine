import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from other_methods.common.png_instance import list_image_names, read_gray, write_label_png
from other_methods.instance_segmentation.SegElegan_official.model.SmaAt_Attention_LSTM import UNet
from other_methods.instance_segmentation.SegElegan_official.utils import (
    Ndims2image,
    check_edge_worms,
    check_noneOverlapping,
    check_overlapping,
    get_none_overlapping,
    obtain_overlappings,
    overlapping_worms,
    worms2NDims,
)
from skimage import measure


CLASS_BACKGROUND = 0
CLASS_BODY = 1
CLASS_OVERLAP = 2
CLASS_BOUNDARY = 3


@torch.no_grad()
def infer_one(model, image: np.ndarray, device: torch.device):
    x = image.astype(np.float32)
    x = x / max(1.0, float(x.max()))
    x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).to(device)
    seg_logits, skl_logits = model(x)
    seg_prob = torch.softmax(seg_logits, dim=1).squeeze(0).cpu().numpy()
    skl_prob = torch.sigmoid(skl_logits).squeeze().cpu().numpy()
    return seg_prob, skl_prob


def probs_to_official_maps(seg_prob: np.ndarray, skl_prob: np.ndarray, skeleton_thresh: float):
    # The official SegElegans post-processing uses per-channel thresholded maps.
    body = (seg_prob[CLASS_BODY] >= 0.5).astype(np.uint8) * 255
    overlap = (seg_prob[CLASS_OVERLAP] >= 0.5).astype(np.uint8) * 255
    edge = (seg_prob[CLASS_BOUNDARY] >= 0.5).astype(np.uint8) * 255
    image_seg = np.stack([body, overlap, edge], axis=-1).astype(np.uint8)
    image_skl = (skl_prob >= skeleton_thresh).astype(np.uint8) * 255
    return image_seg, image_skl


def concat_masks(*mask_arrays: np.ndarray) -> np.ndarray:
    valid = []
    for arr in mask_arrays:
        if arr is None:
            continue
        if arr.ndim == 3 and arr.shape[0] > 0:
            valid.append(arr.astype(np.uint8, copy=False))
    if not valid:
        # caller will handle empty case with shape from image
        return np.zeros((0, 0, 0), dtype=np.uint8)
    return np.concatenate(valid, axis=0)


def final_instance_from_official_postproc(
    image_seg: np.ndarray,
    image_skl: np.ndarray,
    area_percentage: int = 60,
    area_min: int = 600,
    kernel_size: int = 3,
    angle_value: int = 20,
):
    h, w, _ = image_seg.shape
    edge_final = check_edge_worms(image_seg, kernel_size)
    none_overlappings, overlapping = obtain_overlappings(image_seg, edge_final, kernel_size + 2)
    labels_overlapping = measure.label(overlapping, background=0)
    labels_none_overlapping = measure.label(none_overlappings, background=0)

    true_overlaps = check_overlapping(labels_overlapping, labels_none_overlapping, image_skl)
    mask_worms = get_none_overlapping(labels_none_overlapping, true_overlaps, area_min, kernel_size)
    mask_worms_dims = worms2NDims(mask_worms, kernel_size + 2)
    results_masks_no = check_noneOverlapping(mask_worms_dims, area_percentage)

    mask_overlaps_dims = overlapping_worms(
        true_overlaps,
        mask_worms,
        labels_overlapping,
        labels_none_overlapping,
        image_skl,
        area_min,
        kernel_size + 2,
        angle_value,
    )

    combined = concat_masks(
        results_masks_no['worms_good'],
        results_masks_no['worms_bads'],
        mask_overlaps_dims,
    )
    if combined.size == 0:
        return np.zeros((h, w), dtype=np.int32), {
            'good_count': 0,
            'bad_count': 0,
            'overlap_count': 0,
        }
    label_img, _ = Ndims2image(combined, 1)
    return label_img.astype(np.int32, copy=False), {
        'good_count': int(results_masks_no['worms_good'].shape[0]) if results_masks_no['worms_good'].ndim == 3 else 0,
        'bad_count': int(results_masks_no['worms_bads'].shape[0]) if results_masks_no['worms_bads'].ndim == 3 else 0,
        'overlap_count': int(mask_overlaps_dims.shape[0]) if mask_overlaps_dims.ndim == 3 else 0,
    }


def binary_and_instance_centerlines(
    inst: np.ndarray,
    image_skl: np.ndarray,
    skeletonize_binary: bool = True,
):
    binary = (image_skl > 0) & (inst > 0)
    if skeletonize_binary:
        binary = skeletonize(binary)
    binary_u8 = (binary.astype(np.uint8) * 255)
    inst_cl = np.zeros_like(inst, dtype=np.int32)
    inst_cl[binary] = inst[binary]
    return binary_u8, inst_cl


def main() -> None:
    parser = argparse.ArgumentParser(description='Run SegElegans reproduction inference and export official-style instance masks plus centerline outputs.')
    parser.add_argument('--data-root', default='E:/03_TestData/LifespanData/DataTest/ISDataset/patch/testforvisual')
    parser.add_argument('--weight-path', default='J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/experiments/runs/C4_segelegans_150ep/best_model.pth')
    parser.add_argument('--out-dir', default='J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/experiments/runs/C4_segelegans_150ep/testforvisual/')
    parser.add_argument('--out-mask-dir', default=None)
    parser.add_argument('--out-binary-centerline-dir', default=None)
    parser.add_argument('--out-instance-centerline-dir', default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--skeleton-thresh', type=float, default=0.5)
    parser.add_argument('--area-percentage', type=int, default=60)
    parser.add_argument('--area-min', type=int, default=600)
    parser.add_argument('--kernel-size', type=int, default=3)
    parser.add_argument('--angle-value', type=int, default=20)
    parser.add_argument('--skeletonize-centerline', action='store_true')
    parser.add_argument('--save-intermediate', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')
    model = UNet(n_channels=1, n_classes1=4, n_classes2=1, bilinear=True).to(device)
    state = torch.load(args.weight_path, map_location=device)
    model.load_state_dict(state['model'] if isinstance(state, dict) and 'model' in state else state)
    model.eval()

    out_root = Path(args.out_dir)
    mask_dir = Path(args.out_mask_dir) if args.out_mask_dir else out_root / 'masks'
    binary_centerline_dir = Path(args.out_binary_centerline_dir) if args.out_binary_centerline_dir else out_root / 'centerlines_binary'
    instance_centerline_dir = Path(args.out_instance_centerline_dir) if args.out_instance_centerline_dir else out_root / 'centerlines'
    mask_dir.mkdir(parents=True, exist_ok=True)
    binary_centerline_dir.mkdir(parents=True, exist_ok=True)
    instance_centerline_dir.mkdir(parents=True, exist_ok=True)
    inter_seg_dir = out_root / 'semantic_rgb'
    inter_skl_dir = out_root / 'skeleton_bin'
    if args.save_intermediate:
        inter_seg_dir.mkdir(parents=True, exist_ok=True)
        inter_skl_dir.mkdir(parents=True, exist_ok=True)

    names = list_image_names(os.path.join(args.data_root, 'images'))
    if args.limit > 0:
        names = names[:args.limit]

    for i, name in enumerate(names, start=1):
        image = read_gray(os.path.join(args.data_root, 'images', name))
        seg_prob, skl_prob = infer_one(model, image, device)
        image_seg, image_skl = probs_to_official_maps(seg_prob, skl_prob, args.skeleton_thresh)
        inst, counts = final_instance_from_official_postproc(
            image_seg,
            image_skl,
            area_percentage=args.area_percentage,
            area_min=args.area_min,
            kernel_size=args.kernel_size,
            angle_value=args.angle_value,
        )
        binary_cl, inst_cl = binary_and_instance_centerlines(
            inst,
            image_skl,
            skeletonize_binary=args.skeletonize_centerline,
        )
        write_label_png(os.fspath(mask_dir / name), inst)
        write_label_png(os.fspath(binary_centerline_dir / name), binary_cl.astype(np.int32, copy=False))
        write_label_png(os.fspath(instance_centerline_dir / name), inst_cl)
        if args.save_intermediate:
            cv2.imwrite(os.fspath(inter_seg_dir / name), image_seg)
            cv2.imwrite(os.fspath(inter_skl_dir / name), image_skl)
        print(
            f"[{i}/{len(names)}] saved {name} "
            f"good={counts['good_count']} bad={counts['bad_count']} overlap={counts['overlap_count']}",
            flush=True,
        )


if __name__ == '__main__':
    main()
