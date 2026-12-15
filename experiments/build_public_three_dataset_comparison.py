"""Build seven-method comparison tables for xmury-256, MD, and CSB-1."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from skimage.morphology import medial_axis

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments.public_test_metrics import evaluate, skeleton_labels
from other_methods.common.png_instance import read_label


RUNS = PROJECT / "experiments/runs"
SOURCE = RUNS / "public_test_three_datasets_instance_delta1_20261007"
SEGELEGANS_MD_AREA20 = RUNS / "segelegans_md_area20_test_delta1_20261008/segelegans/md/summary.json"
SEGELEGANS_OTHER_AREA20 = RUNS / "segelegans_area20_other_public_test_delta1_20261008/segelegans"
OUTPUT = RUNS / "public_three_datasets_seven_methods_delta1_20261008"
DATASET_KEYS = ("omnipose_worm", "md", "csb1")
DATASETS = {
    "omnipose_worm": PROJECT / "other_data/Omnipose/xmury-osfstorage-worm-archive/e19_dataset_256x256",
    "md": PROJECT / "other_data/md_dataset/instance_dataset_256",
    "csb1": PROJECT / "other_data/csb-1_dataset/e19_dataset",
}
LEARNED_MODELS = ("cldice", "deepskeleton", "maskrcnn", "segelegans", "e19")
MODEL_ORDER = ("skeletonize", "medial_axis", *LEARNED_MODELS)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def save_json(path, value):
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def aggregate(rows):
    results = {"num_images": len(rows)}
    for key in rows[0]:
        if key == "name":
            continue
        values = np.asarray([row[key] for row in rows], dtype=float)
        valid = np.isfinite(values)
        results[key] = float(values[valid].mean()) if valid.any() else None
        results[key + "_valid_n"] = int(valid.sum())
        positive = valid & np.asarray([not row["gt_empty"] for row in rows])
        results[key + "_gt_nonempty"] = float(values[positive].mean()) if positive.any() else None
    total_junctions = sum(row["bcs_junctions"] for row in rows)
    results["BCS_2D_micro"] = sum(row["bcs_preserved"] for row in rows) / total_junctions if total_junctions else None
    results["bcs_junction_total"] = total_junctions
    return results


def medial_axis_labels(labels):
    result = np.zeros_like(labels, dtype=np.int32)
    for identity in np.unique(labels):
        if identity > 0:
            result[medial_axis(labels == identity)] = int(identity)
    return result


def evaluate_mask_derived(dataset, method):
    source = Path(json.loads((SOURCE / "e19" / dataset / "summary.json").read_text(encoding="utf-8"))[
        "source_prediction_directory"
    ])
    gt_root = DATASETS[dataset] / "test"
    names = sorted(path.name for path in (source / "masks").glob("*.png"))
    rows = []
    destination = OUTPUT / method / dataset
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = None
        for name in names:
            pred_mask = read_label(str(source / "masks" / name))
            gt_cl = read_label(str(gt_root / "centerlines" / name))
            pred_cl = skeleton_labels(pred_mask) if method == "skeletonize" else medial_axis_labels(pred_mask)
            row = {"name": name, **evaluate(pred_cl, gt_cl, None, None)}
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
    summary = {
        "dataset": dataset,
        "model": method,
        "num_images": len(rows),
        "tolerance_px": 1,
        "centerline_source": f"{method} per predicted BiRefine instance mask",
        "mask_metrics_applicable": False,
        **aggregate(rows),
    }
    save_json(destination / "summary.json", summary)
    return summary


def load_learned(dataset, model):
    if model == "segelegans" and dataset == "md":
        path = SEGELEGANS_MD_AREA20
    elif model == "segelegans" and dataset in ("omnipose_worm", "csb1"):
        path = SEGELEGANS_OTHER_AREA20 / dataset / "summary.json"
    else:
        path = SOURCE / model / dataset / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["model"] = "birefine" if model == "e19" else model
    return data


def main():
    refresh_only = OUTPUT.exists()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for dataset in DATASET_KEYS:
        for method in ("skeletonize", "medial_axis"):
            if refresh_only:
                summary = json.loads((OUTPUT / method / dataset / "summary.json").read_text(encoding="utf-8"))
            else:
                summary = evaluate_mask_derived(dataset, method)
            all_rows.append(summary)
            print(f"{'LOAD' if refresh_only else 'DONE'} {dataset} {method}: {summary['num_images']}", flush=True)
        for model in LEARNED_MODELS:
            summary = load_learned(dataset, model)
            all_rows.append(summary)
            print(f"LOAD {dataset} {summary['model']}: {summary['num_images']}", flush=True)

    # Public-domain failures can yield empty predictions. Use the current evaluator's
    # empty-penalized distance variants so every test image contributes comparably.
    for row in all_rows:
        row["HD95_px"] = row.get("HD95_empty_penalized_px", row.get("HD95_px"))
        row["ASSD_px"] = row.get("ASSD_empty_penalized_px", row.get("ASSD_px"))
    fields = ["dataset", "model", "num_images", "Dice_c", "F1_delta1", "HD95_px", "ASSD_px",
              "E_WR", "E_LR", "E_beta0", "E_beta1", "Disconnection_2D", "Over_connection_2D",
              "BCS_2D", "BCS_2D_valid_n", "bcs_junction_total", "F1_inst_cl", "Dice", "IoU",
              "Best_IoU_GT", "PQ"]
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    save_json(OUTPUT / "status.json", {"status": "completed", "datasets": list(DATASET_KEYS),
                                       "models": list(MODEL_ORDER), "tolerance_px": 1})


if __name__ == "__main__":
    main()
