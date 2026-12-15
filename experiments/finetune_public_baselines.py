"""Prepare or run baseline fine-tuning on the four public worm datasets.

Every run starts from the existing in-project trained model, resets the optimizer,
and writes to an isolated model/dataset output directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT / "experiments" / "runs" / "public_dataset_finetune"

DATASETS = {
    "omnipose_worm": PROJECT / "other_data" / "Omnipose" / "xmury-osfstorage-worm-archive" / "e19_dataset_256x256",
    "omnipose_worm_high_res": PROJECT / "other_data" / "Omnipose" / "xmury-osfstorage-worm_high_res-archive" / "e19_dataset_256",
    "csb1": PROJECT / "other_data" / "csb-1_dataset" / "e19_dataset",
    "md": PROJECT / "other_data" / "md_dataset" / "instance_dataset_256",
}

CHECKPOINTS = {
    "maskrcnn": PROJECT / "experiments" / "runs" / "C1_maskrcnn_detectron2" / "detectron2_output" / "model_final.pth",
    "deepskeleton": PROJECT / "experiments" / "runs" / "B3_deepskeleton_side_unet_150ep" / "best_model.pth",
    "segelegans": PROJECT / "experiments" / "runs" / "C4_segelegans_150ep" / "best_model.pth",
}


def validate_dataset(root: Path) -> None:
    required = ("images", "masks", "centerlines")
    for split in ("train", "valid", "test"):
        for name in required:
            folder = root / split / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Missing dataset folder: {folder}")
        image_names = {p.stem for p in (root / split / "images").iterdir() if p.is_file()}
        for name in ("masks", "centerlines"):
            label_names = {p.stem for p in (root / split / name).iterdir() if p.is_file()}
            if image_names != label_names:
                raise ValueError(
                    f"Unmatched {split}/{name} in {root}: "
                    f"images={len(image_names)}, labels={len(label_names)}"
                )


def command_for(model: str, dataset: str, root: Path, out_dir: Path, args: argparse.Namespace) -> list[str]:
    train_root = root / "train"
    val_root = root / "valid"
    init_from = CHECKPOINTS[model]
    common_roots = ["--train-root", str(train_root), "--val-root", str(val_root), "--out-dir", str(out_dir)]
    if model == "deepskeleton":
        return [
            args.python, "-m", "other_methods.centerline.deepskeleton_side_unet", *common_roots,
            "--init-from", str(init_from), "--epochs", str(args.epochs),
            "--batch-size", str(args.deepskeleton_batch_size), "--lr", str(args.deepskeleton_lr),
            "--device", args.device, "--num-workers", str(args.num_workers),
        ]
    if model == "segelegans":
        return [
            args.python, "-m", "other_methods.instance_segmentation.segelegans_train", *common_roots,
            "--init-from", str(init_from), "--epochs", str(args.epochs),
            "--batch-size", str(args.segelegans_batch_size), "--lr", str(args.segelegans_lr),
            "--device", args.device, "--num-workers", str(args.num_workers),
        ]
    prepare_dir = out_dir
    prepare = [
        args.python, "-m", "other_methods.instance_segmentation.maskrcnn_detectron2", *common_roots,
        "--init-from", str(init_from), "--epochs", str(args.epochs),
        "--batch-size", str(args.maskrcnn_batch_size), "--lr", str(args.maskrcnn_lr),
        "--min-size", "256", "--max-size", "256", "--num-workers", str(args.num_workers),
    ]
    subprocess.run(prepare, cwd=PROJECT, check=True)
    return [args.python, str(prepare_dir / "train_maskrcnn_detectron2.py")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune three trained baselines independently on four public datasets.")
    parser.add_argument("--models", nargs="+", choices=tuple(CHECKPOINTS), default=list(CHECKPOINTS))
    parser.add_argument("--datasets", nargs="+", choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--deepskeleton-batch-size", type=int, default=8)
    parser.add_argument("--segelegans-batch-size", type=int, default=4)
    parser.add_argument("--maskrcnn-batch-size", type=int, default=4)
    parser.add_argument("--deepskeleton-lr", type=float, default=1e-4)
    parser.add_argument("--segelegans-lr", type=float, default=1e-5)
    parser.add_argument("--maskrcnn-lr", type=float, default=1e-5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-existing", action="store_true")
    args = parser.parse_args()

    for checkpoint in CHECKPOINTS.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing initialization checkpoint: {checkpoint}")
    for dataset in args.datasets:
        validate_dataset(DATASETS[dataset])

    plan = []
    # Dataset-first order makes the smallest complete three-model comparison
    # available before moving on to the much larger public datasets.
    for dataset in args.datasets:
        for model in args.models:
            out_dir = RUN_ROOT / model / dataset
            if out_dir.exists() and any(out_dir.iterdir()) and not args.allow_existing:
                raise FileExistsError(f"Refusing to overwrite non-empty run directory: {out_dir}")
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.dry_run and model == "maskrcnn":
                command = ["<prepare Mask R-CNN COCO files>", "then", args.python, str(out_dir / "train_maskrcnn_detectron2.py")]
            else:
                command = command_for(model, dataset, DATASETS[dataset], out_dir, args)
            record = {
                "model": model,
                "dataset": dataset,
                "dataset_root": str(DATASETS[dataset]),
                "init_from": str(CHECKPOINTS[model]),
                "output_dir": str(out_dir),
                "command": command,
            }
            plan.append(record)
            print("RUN", model, dataset, os.linesep, subprocess.list2cmdline(command), flush=True)
            if not args.dry_run:
                with (out_dir / "launch_config.json").open("w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2, ensure_ascii=False)
                log_path = out_dir / "train.log"
                with log_path.open("w", encoding="utf-8") as log:
                    subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    with (RUN_ROOT / "finetune_plan.json").open("w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
