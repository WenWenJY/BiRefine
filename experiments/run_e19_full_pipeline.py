import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd):
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full E19 evaluation pipeline after training finishes.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--test-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/test")
    parser.add_argument("--run-name", default="E19_singlemodel_shape_topology_150ep")
    parser.add_argument("--merge-marker-distance", type=float, default=40.0)
    parser.add_argument("--connect-broken-centerline-threshold", type=int, default=10)
    parser.add_argument("--connect-broken-centerline-maximum-length", type=int, default=200)
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    runs = project / "experiments" / "runs"
    run_root = runs / args.run_name
    weight_path = run_root / "best_model.pth"
    test_pred = run_root / "test_pred"
    test_eval = run_root / "test_eval"
    inst_root = runs / "E19_singlemodel_shape_topology_instances"

    if not weight_path.exists():
        raise FileNotFoundError(f"Missing best model: {weight_path}")

    infer_cmd = [
        args.python,
        "experiments/infer_current_model.py",
        "--model-name", "unet_att_twostreamseg_birefine",
        "--weight-path", os.fspath(weight_path),
        "--data-root", args.test_root,
        "--out-dir", os.fspath(test_pred),
        "--device", "cuda",
        "--save-prob",
    ]
    sem_eval_cmd = [
        args.python,
        "experiments/evaluate_semantic_outputs.py",
        "--pred-seg-dir", os.fspath(test_pred / "seg"),
        "--gt-mask-dir", os.path.join(args.test_root, "masks"),
        "--pred-centerline-dir", os.fspath(test_pred / "centerlines"),
        "--gt-centerline-dir", os.path.join(args.test_root, "centerlines"),
        "--out-dir", os.fspath(test_eval),
        "--tolerance", "3",
    ]
    inst_cmd = [
        args.python,
        "-m", "other_methods.instance_centerline.centerline_guided_instances",
        "--seg-dir", os.fspath(test_pred / "seg"),
        "--centerline-dir", os.fspath(test_pred / "centerlines"),
        "--seg-prob-dir", os.fspath(test_pred / "seg_prob"),
        "--centerline-prob-dir", os.fspath(test_pred / "centerlines_prob"),
        "--out-mask-dir", os.fspath(inst_root / "masks"),
        "--out-centerline-dir", os.fspath(inst_root / "centerlines"),
        "--min-centerline-size", "3",
        "--min-instance-size", "20",
        "--centerline-label-mode", "components",
        "--merge-marker-distance", str(args.merge_marker_distance),
        "--connect-broken-centerline-threshold", str(args.connect_broken_centerline_threshold),
        "--connect-broken-centerline-maximum-length", str(args.connect_broken_centerline_maximum_length),
        "--shape-refine",
    ]
    inst_eval_cmd = [
        args.python,
        "-m", "other_methods.instance_centerline.evaluate_instance_centerline_pair",
        "--pred-mask-dir", os.fspath(inst_root / "masks"),
        "--gt-mask-dir", os.path.join(args.test_root, "masks"),
        "--pred-centerline-dir", os.fspath(inst_root / "centerlines"),
        "--gt-centerline-dir", os.path.join(args.test_root, "centerlines"),
        "--out-dir", os.fspath(inst_root / "eval"),
        "--tolerance", "3",
    ]

    run(infer_cmd, project)
    run(sem_eval_cmd, project)
    run(inst_cmd, project)
    run(inst_eval_cmd, project)
    print(f"Done: {run_root}", flush=True)


if __name__ == "__main__":
    main()
