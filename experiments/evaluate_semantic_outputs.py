import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from other_methods.common.evaluate_centerline_folder import evaluate_folder as evaluate_centerline
from other_methods.common.evaluate_instance_folder import evaluate_folder as evaluate_foreground


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate semantic segmentation and binary centerline prediction folders.")
    parser.add_argument("--pred-seg-dir", required=True)
    parser.add_argument("--gt-mask-dir", required=True)
    parser.add_argument("--pred-centerline-dir", required=True)
    parser.add_argument("--gt-centerline-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tolerance", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seg_summary = evaluate_foreground(
        args.pred_seg_dir,
        args.gt_mask_dir,
        os.path.join(args.out_dir, "semantic_seg_eval.csv"),
    )
    centerline_summary = evaluate_centerline(
        args.pred_centerline_dir,
        args.gt_centerline_dir,
        os.path.join(args.out_dir, "semantic_centerline_eval.csv"),
        tolerance=args.tolerance,
    )

    print("Semantic segmentation:")
    for key, value in seg_summary.items():
        print(f"{key}: {value:.6f}")
    print("Binary centerline:")
    for key, value in centerline_summary.items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
