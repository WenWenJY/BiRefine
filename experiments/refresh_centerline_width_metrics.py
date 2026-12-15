import os
import subprocess
import sys
from pathlib import Path


PROJECT = Path(r"J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation")
PYTHON = r"D:/anaconda3/envs/py310_2/python.exe"
TEST_ROOT = Path(r"E:/03_TestData/LifespanData/DataTest/ISDataset/patch/test")
GT_CENTERLINES = TEST_ROOT / "centerlines"


JOBS = [
    ("B3 DeepSkeleton side U-Net", PROJECT / "experiments/runs/B3_deepskeleton_side_unet_150ep/test_pred", PROJECT / "experiments/runs/B3_deepskeleton_side_unet_150ep/test_eval.csv"),
    ("skeletonize from GT mask", PROJECT / "experiments/runs/morph_skeleton_test", PROJECT / "experiments/runs/morph_skeleton_test_eval.csv"),
    ("medial_axis from GT mask", PROJECT / "experiments/runs/medial_axis_test", PROJECT / "experiments/runs/medial_axis_test_eval.csv"),
    ("skeletonize from E5+E3 pred mask", PROJECT / "experiments/runs/skeletonize_from_E5_E3_pred_mask", PROJECT / "experiments/runs/skeletonize_from_E5_E3_pred_mask_eval.csv"),
    ("medial_axis from E5+E3 pred mask", PROJECT / "experiments/runs/medial_axis_from_E5_E3_pred_mask", PROJECT / "experiments/runs/medial_axis_from_E5_E3_pred_mask_eval.csv"),
    ("D4 light cl1 semantic", PROJECT / "experiments/runs/D4_current_twostreamseg_light_150ep_cl1/test_pred/centerlines", PROJECT / "experiments/runs/D4_current_twostreamseg_light_150ep_cl1/test_eval/semantic_centerline_eval.csv"),
    ("D4 joint cl1 semantic", PROJECT / "experiments/runs/D4_current_twostreamseg_light_joint_150ep_cl1/test_pred/centerlines", PROJECT / "experiments/runs/D4_current_twostreamseg_light_joint_150ep_cl1/test_eval/semantic_centerline_eval.csv"),
    ("E1 BiRefine cl1 semantic", PROJECT / "experiments/runs/E1_proposed_birefine_150ep_cl1/test_pred/centerlines", PROJECT / "experiments/runs/E1_proposed_birefine_150ep_cl1/test_eval/semantic_centerline_eval.csv"),
    ("E3 E1 marker merge40", PROJECT / "experiments/runs/E3_E1_cl1_merge40_centerline_guided_instances/centerlines", PROJECT / "experiments/runs/E3_E1_cl1_merge40_centerline_guided_instances/eval/instance_centerline_eval.csv"),
    ("E5 BiRefine aux semantic", PROJECT / "experiments/runs/E5_birefine_boundary_endpoint_aux/test_pred/centerlines", PROJECT / "experiments/runs/E5_birefine_boundary_endpoint_aux/test_eval/semantic_centerline_eval.csv"),
    ("E5 + E3 merge40", PROJECT / "experiments/runs/E5_E3_merge40_centerline_guided_instances/centerlines", PROJECT / "experiments/runs/E5_E3_merge40_centerline_guided_instances/eval/instance_centerline_eval.csv"),
    ("E6 E5 infer_plate4_4 topology", PROJECT / "experiments/runs/E6_E5_inferplate44_topology_instances/centerlines", PROJECT / "experiments/runs/E6_E5_inferplate44_topology_instances/eval/instance_centerline_eval.csv"),
]


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT)
    for name, pred_dir, out_csv in JOBS:
        if not pred_dir.exists():
            print(f"[skip] {name}: missing {pred_dir}")
            continue
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            PYTHON,
            "-m",
            "other_methods.common.evaluate_centerline_folder",
            "--pred-dir",
            os.fspath(pred_dir),
            "--gt-dir",
            os.fspath(GT_CENTERLINES),
            "--out-csv",
            os.fspath(out_csv),
            "--tolerance",
            "3",
        ]
        print(f"[eval] {name}")
        subprocess.run(cmd, cwd=os.fspath(PROJECT), env=env, check=True)


if __name__ == "__main__":
    main()
