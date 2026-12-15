"""Recompute manuscript table metrics on the primary patch/test predictions."""

import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from experiments.evaluate_public_models import aggregate, save_json
from experiments.public_test_metrics import components, evaluate, skeleton_labels
from other_methods.common.png_instance import read_label


RUNS = PROJECT / "experiments/runs"
GT = Path(r"E:\03_TestData\LifespanData\DataTest\ISDataset\patch\test")
OUTPUT = RUNS / "main_test_manuscript_tables_delta1_20261008"

SPECS = {
    "nguyen": {"centerlines": RUNS / "D1_current_150ep_cl1/test_pred/centerlines"},
    "nguyen_light_cl": {"centerlines": RUNS / "D2_current_light_150ep_cl1/test_pred/centerlines"},
    "nguyen_light_seg": {"masks": RUNS / "D2_current_light_seg_150ep_cl1/test_pred/seg"},
    "two_stream": {"centerlines": RUNS / "latest_cgi_D3_current_twostreamseg_light_150ep_cl1/centerlines",
                   "masks": RUNS / "latest_cgi_D3_current_twostreamseg_light_150ep_cl1/masks"},
    "birefine": {"centerlines": RUNS / "latest_cgi_E19_birefine_shape_topology_fromscratch_150ep/centerlines",
                 "masks": RUNS / "latest_cgi_E19_birefine_shape_topology_fromscratch_150ep/masks"},
    "skeletonize": {"centerlines": RUNS / "A2_morph_skeleton_from_E5_E3_pred_mask/test_pred"},
    "medial_axis": {"centerlines": RUNS / "A1_medial_axis_from_E5_E3_pred_mask/test_pred"},
    "cldice": {"centerlines": RUNS / "B2_cldice_unet_150ep/test_pred"},
    "deepskeleton": {"centerlines": RUNS / "B3_deepskeleton_side_unet_150ep/test_pred"},
    "maskrcnn": {"masks": RUNS / "C1_maskrcnn_detectron2/test_pred/masks", "centerlines_from_masks": True},
    "segelegans": {"centerlines": RUNS / "C4_segelegans_150ep/test/test_pred/centerlines",
                    "masks": RUNS / "C4_segelegans_150ep/test/test_pred/masks"},
    "s2c_only": {"centerlines": RUNS / "latest_cgi_E25_interaction_s2c_only_150ep/centerlines",
                 "masks": RUNS / "latest_cgi_E25_interaction_s2c_only_150ep/masks"},
    "c2s_only": {"centerlines": RUNS / "latest_cgi_E26_interaction_c2s_only_150ep/centerlines",
                 "masks": RUNS / "latest_cgi_E26_interaction_c2s_only_150ep/masks"},
    "residual_gate": {"centerlines": RUNS / "latest_cgi_E27_interaction_residual_gate_no_cgmr_150ep/centerlines",
                      "masks": RUNS / "latest_cgi_E27_interaction_residual_gate_no_cgmr_150ep/masks"},
    "direct_gate": {"centerlines": RUNS / "latest_cgi_E28_interaction_direct_gate_150ep/centerlines",
                    "masks": RUNS / "latest_cgi_E28_interaction_direct_gate_150ep/masks"},
    "additive": {"centerlines": RUNS / "latest_cgi_E29_interaction_additive_150ep/centerlines",
                 "masks": RUNS / "latest_cgi_E29_interaction_additive_150ep/masks"},
}


def as_instance_centerlines(array):
    array = np.asarray(array)
    positive = np.unique(array[array > 0])
    if len(positive) <= 1:
        return components(array > 0)[0].astype(np.int32)
    return array.astype(np.int32)


def evaluate_spec(name, spec):
    source = spec.get("centerlines") or spec.get("masks")
    names = sorted(path.name for path in source.glob("*.png"))
    if len(names) != 1242:
        raise RuntimeError(f"{name}: expected 1242 predictions, found {len(names)} in {source}")
    rows = []
    destination = OUTPUT / name
    destination.mkdir(parents=True)
    with (destination / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = None
        for image_name in names:
            gt_cl = read_label(str(GT / "centerlines" / image_name))
            gt_mask = read_label(str(GT / "masks" / image_name))
            pred_mask = read_label(str(spec["masks"] / image_name)) if spec.get("masks") else None
            if spec.get("centerlines_from_masks"):
                pred_cl = skeleton_labels(pred_mask)
            elif spec.get("centerlines"):
                pred_cl = as_instance_centerlines(read_label(str(spec["centerlines"] / image_name)))
            else:
                pred_cl = np.zeros_like(gt_cl, dtype=np.int32)
            row = {"name": image_name, **evaluate(pred_cl, gt_cl, pred_mask, gt_mask if pred_mask is not None else None)}
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
    summary = {"model": name, "num_images": len(rows), "tolerance_px": 1,
               "centerline_source": str(spec.get("centerlines", "derived_from_masks")),
               "mask_source": str(spec.get("masks", "not_available")), **aggregate(rows)}
    save_json(destination / "summary.json", summary)
    print(f"DONE {name}", flush=True)
    return summary


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    summaries = [evaluate_spec(name, spec) for name, spec in SPECS.items()]
    keys = ["model", "num_images", "Dice_c", "F1_delta1", "HD95_px", "ASSD_px", "E_WR", "E_LR",
            "E_beta0", "E_beta1", "Disconnection_2D", "Over_connection_2D", "BCS_2D", "BCS_2D_valid_n",
            "bcs_junction_total", "F1_inst_cl", "Dice", "IoU", "Best_IoU_GT", "PQ"]
    with (OUTPUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    save_json(OUTPUT / "status.json", {"status": "completed", "models": len(summaries), "tolerance_px": 1})


if __name__ == "__main__":
    main()
