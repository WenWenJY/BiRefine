import argparse
import csv
import os

import numpy as np

from other_methods.common.metrics_extended import (
    average_symmetric_surface_distance,
    centerline_f1_with_tolerance,
    centerline_length_error,
    centerline_width_ratio,
    dice_iou,
    endpoint_error,
    hausdorff_distance_95,
    instance_centerline_scores,
    skeletonized_dice_iou,
)
from other_methods.common.png_instance import list_image_names, read_label


def evaluate_folder(pred_dir: str, gt_dir: str, out_csv: str | None = None, tolerance: int = 3) -> dict[str, float]:
    rows = []
    for name in list_image_names(gt_dir):
        pred_path = os.path.join(pred_dir, name)
        gt_path = os.path.join(gt_dir, name)
        if not os.path.exists(pred_path):
            continue

        pred = read_label(pred_path)
        gt = read_label(gt_path)
        pred_bin = pred > 0
        gt_bin = gt > 0

        dice, iou = dice_iou(pred_bin, gt_bin)
        skeleton_dice, skeleton_iou = skeletonized_dice_iou(pred_bin, gt_bin)
        precision, recall, f1 = centerline_f1_with_tolerance(pred_bin, gt_bin, tolerance=tolerance)
        inst = instance_centerline_scores(pred, gt, tolerance=tolerance)
        length_err = centerline_length_error(pred_bin, gt_bin)
        end_err = endpoint_error(pred_bin, gt_bin)
        pred_width = centerline_width_ratio(pred_bin)
        gt_width = centerline_width_ratio(gt_bin)
        hd95 = hausdorff_distance_95(pred_bin, gt_bin, skeletonize_input=False)
        assd = average_symmetric_surface_distance(pred_bin, gt_bin, skeletonize_input=False)

        rows.append(
            {
                "name": name,
                "dice": dice,
                "iou": iou,
                "skeleton_dice": skeleton_dice,
                "skeleton_iou": skeleton_iou,
                "precision_tol": precision,
                "recall_tol": recall,
                "f1_tol": f1,
                "length_rel_error": length_err,
                "endpoint_error": end_err,
                "hd95_px": hd95,
                "assd_px": assd,
                "pred_width_ratio": pred_width,
                "gt_width_ratio": gt_width,
                "width_ratio_abs_error": abs(pred_width - gt_width),
                **inst,
            }
        )

    if not rows:
        raise RuntimeError(f"No matched prediction files found in {pred_dir}")

    summary = {
        "num_images": float(len(rows)),
        "dice": float(np.mean([r["dice"] for r in rows])),
        "iou": float(np.mean([r["iou"] for r in rows])),
        "skeleton_dice": float(np.mean([r["skeleton_dice"] for r in rows])),
        "skeleton_iou": float(np.mean([r["skeleton_iou"] for r in rows])),
        "precision_tol": float(np.mean([r["precision_tol"] for r in rows])),
        "recall_tol": float(np.mean([r["recall_tol"] for r in rows])),
        "f1_tol": float(np.mean([r["f1_tol"] for r in rows])),
        "length_rel_error": float(np.nanmean([r["length_rel_error"] for r in rows])),
        "endpoint_error": float(np.nanmean([r["endpoint_error"] for r in rows])),
        "hd95_px": float(np.nanmean([r["hd95_px"] for r in rows])),
        "assd_px": float(np.nanmean([r["assd_px"] for r in rows])),
        "pred_width_ratio": float(np.nanmean([r["pred_width_ratio"] for r in rows])),
        "gt_width_ratio": float(np.nanmean([r["gt_width_ratio"] for r in rows])),
        "width_ratio_abs_error": float(np.nanmean([r["width_ratio_abs_error"] for r in rows])),
        "mean_instance_centerline_f1": float(np.mean([r["mean_instance_centerline_f1"] for r in rows])),
    }

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predicted centerline PNG folder against GT centerline PNG folder.")
    parser.add_argument("--pred-dir", default="../../experiments/runs/E5_E3_merge40_skeletonized_centerline/centerlines")
    parser.add_argument("--gt-dir", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/test/centerlines")
    parser.add_argument("--out-csv", default="../../experiments/runs/E5_E3_merge40_skeletonized_centerline/test_eval1.csv")
    parser.add_argument("--tolerance", type=int, default=3)
    args = parser.parse_args()
    summary = evaluate_folder(args.pred_dir, args.gt_dir, args.out_csv, args.tolerance)
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
