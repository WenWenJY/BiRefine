import argparse
import csv
import os

import numpy as np

from other_methods.common.metrics_extended import (
    dice_iou,
    panoptic_quality,
)
from other_methods.common.png_instance import list_image_names, read_label


def best_iou_per_gt(pred: np.ndarray, gt: np.ndarray) -> tuple[float, int, int]:
    gt_ids = [int(v) for v in np.unique(gt) if v != 0]
    pred_ids = [int(v) for v in np.unique(pred) if v != 0]
    scores = []
    for gid in gt_ids:
        gt_mask = gt == gid
        best = 0.0
        for pid in pred_ids:
            pred_mask = pred == pid
            inter = np.logical_and(gt_mask, pred_mask).sum()
            union = np.logical_or(gt_mask, pred_mask).sum()
            if union > 0:
                best = max(best, inter / union)
        scores.append(best)
    return float(np.mean(scores)) if scores else 0.0, len(gt_ids), len(pred_ids)


def evaluate_folder(pred_dir: str, gt_dir: str, out_csv: str | None = None) -> dict[str, float]:
    rows = []
    for name in list_image_names(gt_dir):
        pred_path = os.path.join(pred_dir, name)
        gt_path = os.path.join(gt_dir, name)
        if not os.path.exists(pred_path):
            continue

        pred = read_label(pred_path)
        gt = read_label(gt_path)
        fg_dice, fg_iou = dice_iou(pred > 0, gt > 0)
        mean_best_iou, gt_count, pred_count = best_iou_per_gt(pred, gt)

        pq = panoptic_quality(pred, gt, iou_threshold=0.50)

        rows.append(
            {
                "name": name,
                "foreground_dice": fg_dice,
                "foreground_iou": fg_iou,
                "mean_best_iou_per_gt": mean_best_iou,
                "gt_count": gt_count,
                "pred_count": pred_count,
                "abs_count_error": abs(pred_count - gt_count),
                "pq": pq["pq"],
                "sq": pq["sq"],
                "rq": pq["rq"],
                "pq_tp": pq["pq_tp"],
                "pq_fp": pq["pq_fp"],
                "pq_fn": pq["pq_fn"],
                "pq_sum_iou": pq["pq_sum_iou"],
            }
        )

    if not rows:
        raise RuntimeError(f"No matched prediction files found in {pred_dir}")

    # Per-image means (same aggregation convention as the original evaluator).
    summary = {
        "num_images": float(len(rows)),
        "foreground_dice": float(np.mean([r["foreground_dice"] for r in rows])),
        "foreground_iou": float(np.mean([r["foreground_iou"] for r in rows])),
        "mean_best_iou_per_gt": float(np.mean([r["mean_best_iou_per_gt"] for r in rows])),
        "mean_gt_count": float(np.mean([r["gt_count"] for r in rows])),
        "mean_pred_count": float(np.mean([r["pred_count"] for r in rows])),
        "mean_abs_count_error": float(np.mean([r["abs_count_error"] for r in rows])),
        "pq": float(np.mean([r["pq"] for r in rows])),
        "sq": float(np.mean([r["sq"] for r in rows])),
        "rq": float(np.mean([r["rq"] for r in rows])),
    }

    # Also report dataset-level PQ by accumulating TP/FP/FN and matched IoUs.
    tp = sum(r["pq_tp"] for r in rows)
    fp = sum(r["pq_fp"] for r in rows)
    fn = sum(r["pq_fn"] for r in rows)
    sum_iou = sum(r["pq_sum_iou"] for r in rows)
    denom = tp + 0.5 * fp + 0.5 * fn
    summary["dataset_pq"] = float(sum_iou / (denom + 1e-8)) if denom > 0 else 1.0
    summary["dataset_sq"] = float(sum_iou / (tp + 1e-8)) if tp > 0 else 0.0
    summary["dataset_rq"] = float(tp / (denom + 1e-8)) if denom > 0 else 1.0

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate instance-label PNG folder against GT instance masks.")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--out-csv")
    args = parser.parse_args()
    summary = evaluate_folder(args.pred_dir, args.gt_dir, args.out_csv)
    for key, value in summary.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
