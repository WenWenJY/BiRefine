import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd):
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train E19-style shape-topology branch from scratch for aligned paper comparison.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    # parser.add_argument("--train-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/20260811_worm/patch_split/train")
    # parser.add_argument("--val-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/20260811_worm/patch_split/valid")
    # parser.add_argument("--train-root",
    #                     default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/other_data/csb-1_dataset/e19_dataset/train")
    # parser.add_argument("--val-root",
    #                     default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/other_data/csb-1_dataset/e19_dataset/valid")
    # parser.add_argument("--train-root",
    #                     default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/other_data/md_dataset/instance_dataset_256/train")
    # parser.add_argument("--val-root",
    #                     default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/other_data/md_dataset/instance_dataset_256/valid")
    # parser.add_argument("--train-root",
    #                     default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/other_data/"
    #                             "Omnipose/xmury-osfstorage-worm_high_res-archive/e19_dataset_256/train")
    # parser.add_argument("--val-root",
    #                     default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/other_data/"
    #                             "Omnipose/xmury-osfstorage-worm_high_res-archive/e19_dataset_256/valid")
    # parser.add_argument("--train-root",
    #                     default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/other_data/"
    #                             "Omnipose/xmury-osfstorage-worm-archive/e19_dataset_256x256/train")
    # parser.add_argument("--val-root",
    #                     default="J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/other_data/"
    #                             "Omnipose/xmury-osfstorage-worm-archive/e19_dataset_256x256/valid")
    parser.add_argument("--train-root",
                        default="BiRefine_Dataset/touchingWorm/corp_split/train")
    parser.add_argument("--val-root",
                        default="BiRefine_Dataset/touchingWorm/corp_split/valid")
    parser.add_argument("--run-name", default="E19")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument(
        "--resume-from",
        default="checkpoints/birefine/E19_BiRefine_best_model.pth",
        help="Load an existing model/checkpoint and continue training from it.",
    )
    parser.add_argument(
        "--resume-optimizer",
        action="store_true",
        help="Restore optimizer state when --resume-from points to a full checkpoint.",
    )
    parser.add_argument(
        "--resume-epoch",
        type=int,
        default=-1,
        help="Override the starting epoch; otherwise infer it from the checkpoint.",
    )
    parser.add_argument(
        "--append-metrics",
        action="store_true",
        help="Append resumed-training metrics to the existing metrics.csv.",
    )
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    out_run = project / "experiments" / "runs" / args.run_name
    cmd = [
        args.python,
        "experiments/train_e5_birefine_boundary_endpoint_aux.py",
        "--train-root", args.train_root,
        "--val-root", args.val_root,
        "--out-dir", str(out_run),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--num-workers", str(args.num_workers),
        "--device", args.device,
        "--lr", str(args.lr),
        "--width-weight", "0.08",
        "--band-weight", "0.08",
        "--connectivity-weight", "0.04",
        "--deep-cl-weight", "0.15",
        "--consistency-weight", "0.10",
        "--topology-refine-weight", "0.06",
        "--centerline-ce-weight", "0.05",
        "--marker-peak-weight", "0.05",
        "--axis-alignment-weight", "0.08",
        "--seg-bridge-weight", "0.06",
        "--corridor-weight", "0.06",
        "--axis-repulsion-weight", "0.05",
        "--axis-contrast-weight", "0.04",
        "--boundary-clearance-weight", "0.04",
        "--topology-ridge-band-radius", "2.5",
        "--topology-ridge-margin", "0.35",
        "--centerline-ce-offband-radius", "2.5",
        "--marker-peak-margin", "0.10",
        "--marker-endpoint-boost", "0.05",
        "--axis-target-power", "2.2",
        "--axis-outside-weight", "1.0",
        "--axis-offaxis-weight", "1.2",
        "--seg-bridge-support-radius", "2",
        "--seg-bridge-min-center-support", "0.85",
        "--seg-bridge-center-prior-threshold", "0.6",
        "--corridor-radius", "2.5",
        "--corridor-min-response", "0.65",
        "--corridor-gap-power", "2.0",
        "--corridor-outside-penalty", "0.35",
        "--axis-repulsion-prior-threshold", "0.55",
        "--axis-repulsion-local-max-margin", "0.12",
        "--axis-repulsion-support-radius", "1",
        "--axis-contrast-core-threshold", "0.72",
        "--axis-contrast-ring-threshold", "0.35",
        "--axis-contrast-min-gap", "0.28",
        "--axis-contrast-ring-penalty", "0.6",
        "--boundary-clearance-radius", "2.5",
        "--boundary-clearance-max-axis-boundary", "0.12",
        "--boundary-clearance-min-boundary", "0.30",
        "--consistency-support-radius", "2",
        "--consistency-min-seg-support", "0.75",
        "--consistency-outside-margin", "0.50",
        "--consistency-boundary-band-radius", "2.5",
        "--width-target-ratio", "1.0",
        "--band-radius", "2.0",
        "--min-neighbor-response", "1.25",
    ]
    if args.limit_train > 0:
        cmd.extend(["--limit-train", str(args.limit_train)])
    if args.limit_val > 0:
        cmd.extend(["--limit-val", str(args.limit_val)])
    if args.resume_from:
        cmd.extend(["--resume-from", args.resume_from])
    if args.resume_optimizer:
        cmd.append("--resume-optimizer")
    if args.resume_epoch >= 0:
        cmd.extend(["--resume-epoch", str(args.resume_epoch)])
    if args.append_metrics:
        cmd.append("--append-metrics")
    run(cmd, project)


if __name__ == "__main__":
    main()
