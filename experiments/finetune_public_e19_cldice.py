import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime

from finetune_public_baselines import DATASETS, PROJECT, validate_dataset


SOURCES = {
    "e19": PROJECT / "experiments/runs/E19_birefine_shape_topology_fromscratch_150ep_2/best_model.pth",
    "cldice": PROJECT / "experiments/runs/B2_cldice_unet_150ep/best_model.pth",
}


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output_root = PROJECT / "experiments/runs" / (
        "public_e19_cldice_smoke_20261005" if args.smoke else "public_e19_cldice_finetune_20261005"
    )
    if output_root.exists():
        raise FileExistsError(f"Refusing to reuse output directory: {output_root}")
    datasets = ["omnipose_worm"] if args.smoke else list(DATASETS)
    for dataset in datasets:
        validate_dataset(DATASETS[dataset])
    hashes = {model: hashlib.sha256(source.read_bytes()).hexdigest() for model, source in SOURCES.items()}
    plan = []
    for dataset in datasets:
        for model, source in SOURCES.items():
            destination = output_root / model / dataset
            common = ["--train-root", str(DATASETS[dataset] / "train"),
                      "--val-root", str(DATASETS[dataset] / "valid"),
                      "--epochs", "1" if args.smoke else "50", "--batch-size", "4",
                      "--num-workers", "0", "--device", "cuda"]
            if model == "e19":
                command = [sys.executable, "-u", "experiments/run_e19_shape_topology_from_scratch.py",
                           "--python", sys.executable, "--project-root", str(PROJECT),
                           "--run-name", destination.relative_to(PROJECT / "experiments/runs").as_posix(),
                           "--resume-from", str(source), "--resume-epoch", "0", "--lr", "1e-5", *common]
                if args.smoke:
                    command += ["--limit-train", "4", "--limit-val", "4"]
            else:
                command = [sys.executable, "-u", "-m", "other_methods.centerline.cldice_unet",
                           "--out-dir", str(destination), "--init-from", str(source),
                           "--lr", "1e-4", *common]
                if args.smoke:
                    command += ["--max-steps", "1"]
            plan.append({"model": model, "dataset": dataset, "init_from": str(source),
                         "source_sha256": hashes[model], "output": str(destination),
                         "command": command, "status": "pending"})
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing CPU fallback")
    payload = torch.load(SOURCES["e19"], map_location="cpu")
    if "model" in payload or "best_score" in payload:
        raise ValueError("E19 initialization must be weights-only to reset the source best score")
    del payload
    output_root.mkdir(parents=True)
    status_path = output_root / "queue_status.json"
    save_json(output_root / "queue_process.json", {"pid": os.getpid(), "python": sys.executable,
                                                 "started": datetime.now().isoformat()})
    save_json(status_path, plan)
    for record in plan:
        destination = Path(record["output"])
        destination.mkdir(parents=True)
        save_json(destination / "launch_config.json", record)
        record.update(status="running", started=datetime.now().isoformat())
        save_json(status_path, plan)
        print(f"START {record['model']} {record['dataset']}", flush=True)
        try:
            with (destination / "train.log").open("w", encoding="utf-8") as log:
                subprocess.run(record["command"], cwd=PROJECT, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            if not (destination / "best_model.pth").is_file():
                raise RuntimeError("Training exited without best_model.pth")
        except Exception as error:
            record.update(status="failed", error=str(error), ended=datetime.now().isoformat())
            save_json(status_path, plan)
            raise
        record.update(status="completed", ended=datetime.now().isoformat())
        save_json(status_path, plan)
        print(f"DONE {record['model']} {record['dataset']}", flush=True)


if __name__ == "__main__":
    main()
