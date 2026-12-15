"""Re-evaluate archived predictions for three public datasets with current metrics."""

import csv
from datetime import datetime
import json
from pathlib import Path
import shutil

from evaluate_public_models import DATASETS, MODELS, aggregate, build_tables, save_json
from public_test_metrics import evaluate
from other_methods.common.png_instance import read_label


PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "experiments" / "runs"
OUTPUT = RUNS / "public_test_three_datasets_instance_delta1_20261007"
DATASET_KEYS = ("omnipose_worm", "md", "csb1")
OLD_COMPLETE = RUNS / "public_test_evaluation_20261006"
MD_SUPPLEMENT = RUNS / "public_test_md_missing_instance_delta1_20261007"


def source_for(model: str, dataset: str) -> Path:
    if dataset == "md" and model != "e19":
        return MD_SUPPLEMENT / model / dataset
    return OLD_COMPLETE / model / dataset


def load_old_semantic_rows(source: Path) -> dict[str, dict[str, float]]:
    path = source / "per_image.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["name"]: row for row in csv.DictReader(handle)}


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    records = []
    for dataset in DATASET_KEYS:
        gt_root = DATASETS[dataset] / "test"
        for model in MODELS:
            source = source_for(model, dataset)
            summary_path = source / "summary.json"
            if not summary_path.is_file():
                raise FileNotFoundError(summary_path)
            source_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            old_rows = load_old_semantic_rows(source)
            destination = OUTPUT / model / dataset
            destination.mkdir(parents=True)
            rows = []
            with (destination / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = None
                for name in old_rows:
                    pred_cl = read_label(str(source / "centerlines_instances" / name))
                    gt_cl = read_label(str(gt_root / "centerlines" / name))
                    pred_mask_path = source / "masks" / name
                    pred_mask = read_label(str(pred_mask_path)) if pred_mask_path.is_file() else None
                    gt_mask = read_label(str(gt_root / "masks" / name)) if pred_mask is not None else None
                    row = {"name": name, **evaluate(pred_cl, gt_cl, pred_mask, gt_mask)}
                    for key in ("semantic_Dice", "semantic_IoU"):
                        value = old_rows[name].get(key, "")
                        row[key] = float(value) if value not in ("", None) else float("nan")
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
            complexity = {key: source_summary.get(key) for key in (
                "Params_M", "GFLOPs_FMA1", "input_shape", "FMA_convention",
                "unsupported_ops", "uncalled_modules", "partial_operator_count", "reference_image"
            ) if key in source_summary}
            summary = {
                "model": model,
                "dataset": dataset,
                "status": "completed",
                "num_images": len(rows),
                "source_prediction_directory": str(source),
                "source_checkpoint_sha256": source_summary.get("checkpoint_sha256"),
                "reevaluated_with": "experiments/public_test_metrics.py",
                "tolerance_px": 1,
                **aggregate(rows),
                **complexity,
                "finished": datetime.now().isoformat(),
            }
            save_json(destination / "summary.json", summary)
            records.append({"dataset": dataset, "model": model, "status": "completed", "num_images": len(rows)})
            save_json(OUTPUT / "status.json", records)
            print(f"DONE {dataset} {model}: {len(rows)}", flush=True)
    build_tables(OUTPUT)
    for filename in ("public_test_metrics.py", "PUBLIC_TEST_PROTOCOL.md"):
        shutil.copy2(PROJECT / "experiments" / filename, OUTPUT / filename)


if __name__ == "__main__":
    main()
