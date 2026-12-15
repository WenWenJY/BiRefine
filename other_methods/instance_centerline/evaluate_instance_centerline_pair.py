import argparse
import os

from other_methods.common.evaluate_centerline_folder import evaluate_folder as evaluate_centerline
from other_methods.common.evaluate_instance_folder import evaluate_folder as evaluate_instances


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate instance masks and instance centerlines together.")
    parser.add_argument("--pred-mask-dir", required=True)
    parser.add_argument("--gt-mask-dir", required=True)
    parser.add_argument("--pred-centerline-dir", required=True)
    parser.add_argument("--gt-centerline-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tolerance", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    inst_summary = evaluate_instances(
        args.pred_mask_dir,
        args.gt_mask_dir,
        os.path.join(args.out_dir, "instance_mask_eval.csv"),
    )
    cl_summary = evaluate_centerline(
        args.pred_centerline_dir,
        args.gt_centerline_dir,
        os.path.join(args.out_dir, "instance_centerline_eval.csv"),
        tolerance=args.tolerance,
    )

    print("Instance mask:")
    for key, value in inst_summary.items():
        print(f"{key}: {value:.6f}")
    print("Instance centerline:")
    for key, value in cl_summary.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
