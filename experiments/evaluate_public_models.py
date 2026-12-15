"""Run all five fine-tuned methods on the four held-out test partitions."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import cv2
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from finetune_public_baselines import DATASETS as PUBLIC_DATASETS
from public_test_metrics import components, evaluate, skeleton_labels
from other_methods.common.png_instance import list_image_names, read_gray, read_label, write_label_png


MODELS = ("e19", "cldice", "deepskeleton", "segelegans", "maskrcnn")
DATASETS = {
    **PUBLIC_DATASETS,
    "omnipose_highres_full_resize256": (
        PROJECT / "other_data" / "Omnipose" / "xmury-osfstorage-worm_high_res-archive"
        / "e19_dataset_resized_256x256"
    ),
}
COLUMNS = ("Params_M", "GFLOPs_FMA1", "Dice_c", "F1_delta1", "HD95_px", "ASSD_px", "E_WR", "E_LR",
           "E_beta0", "E_beta1", "Disconnection_2D", "Over_connection_2D", "BCS_2D",
           "F1_inst_cl", "Dice", "IoU", "Best_IoU_GT", "PQ")


def checkpoint_for(model, dataset):
    if dataset == "omnipose_highres_full_resize256":
        root = PROJECT / "experiments/runs/highres_whole_resize256_finetune_20261006" / model
        return root / ("detectron2_output/model_final.pth" if model == "maskrcnn" else "best_model.pth")
    group = "public_e19_cldice_finetune_20261005" if model in ("e19", "cldice") else "public_dataset_finetune"
    filename = "detectron2_output/model_final.pth" if model == "maskrcnn" else "best_model.pth"
    return PROJECT / "experiments/runs" / group / model / dataset / filename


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
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_predictor(model_name, checkpoint, device):
    if model_name == "maskrcnn":
        from other_methods.instance_segmentation.infer_maskrcnn_detectron2 import build_cfg
        from detectron2.engine import DefaultPredictor
        predictor = DefaultPredictor(build_cfg(str(checkpoint), 0.5, 256, 256, device))
        return predictor.model, predictor
    if model_name == "e19":
        from model.unet_att_twostreamseg_birefine import UnetAttentionTwoStreamBiRefine
        model = UnetAttentionTwoStreamBiRefine()
    elif model_name == "cldice":
        from other_methods.centerline.cldice_unet import SmallUNet
        model = SmallUNet()
    elif model_name == "deepskeleton":
        from other_methods.centerline.deepskeleton_side_unet import SideOutputSkeletonNet
        model = SideOutputSkeletonNet()
    else:
        from other_methods.instance_segmentation.infer_segelegans import UNet
        model = UNet(n_channels=1, n_classes1=4, n_classes2=1, bilinear=True)
    payload = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(payload["model"] if "model" in payload else payload, strict=True)
    return model.to(device).eval(), None


def input_tensor(image, model_name, device):
    maximum = float(image.max())
    denominator = max(1.0, maximum) if model_name == "segelegans" else maximum + 1e-6
    return torch.from_numpy(image.astype(np.float32) / denominator)[None, None].to(device)


@torch.no_grad()
def predict(model_name, model, predictor, image, device, e19_max_centerline_length=200,
            e19_centerline_threshold=0.5, segelegans_area_min=600):
    if model_name == "maskrcnn":
        from other_methods.instance_segmentation.infer_maskrcnn_detectron2 import instances_to_label
        output = predictor(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        masks = instances_to_label(output["instances"].to("cpu"), image.shape).astype(np.int32)
        centers = skeleton_labels(masks)
        return centers > 0, centers, masks, {"semantic": (masks > 0).astype(np.uint8)}
    output = model(input_tensor(image, model_name, device))
    if model_name in ("cldice", "deepskeleton"):
        logits = output[0] if isinstance(output, tuple) else output
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()
        binary = probability >= 0.5
        return binary, components(binary)[0], None, {"centerline_prob": probability}
    if model_name == "e19":
        from other_methods.instance_centerline.centerline_guided_instances import centerline_guided_instance_labels
        seg_prob = torch.sigmoid(output[0])[0, 0].cpu().numpy()
        cl_prob = torch.sigmoid(output[4])[0, 0].cpu().numpy()
        binary = cl_prob >= e19_centerline_threshold
        masks, centers = centerline_guided_instance_labels(
            seg_prob >= 0.5, binary, min_centerline_size=3, min_instance_size=20,
            merge_marker_distance=40.0, skeletonize_centerline=True,
            connect_broken_centerline_threshold=10,
            connect_broken_centerline_maximum_length=e19_max_centerline_length,
            seg_prob=seg_prob, centerline_prob=cl_prob, shape_refine=True,
            max_output_centerline_length=e19_max_centerline_length)
        return binary, centers, masks, {"centerline_prob": cl_prob, "seg_prob": seg_prob,
                                       "semantic": (seg_prob >= 0.5).astype(np.uint8)}
    from other_methods.instance_segmentation.infer_segelegans import (
        probs_to_official_maps, final_instance_from_official_postproc, binary_and_instance_centerlines)
    seg_prob = torch.softmax(output[0], dim=1)[0].cpu().numpy()
    cl_prob = torch.sigmoid(output[1])[0, 0].cpu().numpy()
    image_seg, image_skl = probs_to_official_maps(seg_prob, cl_prob, 0.5)
    masks, _ = final_instance_from_official_postproc(image_seg, image_skl, area_min=segelegans_area_min)
    _, centers = binary_and_instance_centerlines(masks, image_skl, skeletonize_binary=True)
    return cl_prob >= 0.5, centers, masks, {"centerline_prob": cl_prob, "seg_prob": seg_prob,
                                          "semantic": (seg_prob.argmax(axis=0) > 0).astype(np.uint8)}


@torch.no_grad()
def profile(model_name, model, image, device):
    from fvcore.nn import FlopCountAnalysis
    result = {"Params_M": sum(parameter.numel() for parameter in model.parameters()) / 1e6,
              "GFLOPs_FMA1": None, "input_shape": list(image.shape), "FMA_convention": "one fused multiply-add = one operation"}
    try:
        if model_name == "maskrcnn":
            from detectron2.export import TracingAdapter
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            tensor = torch.from_numpy(bgr.transpose(2, 0, 1).copy()).float().to(device)
            inputs = ([{"image": tensor, "height": image.shape[0], "width": image.shape[1]}],)
            wrapper = TracingAdapter(model, inputs, allow_non_tensor=True)
            analysis = FlopCountAnalysis(wrapper, wrapper.flattened_inputs)
        else:
            inputs = (input_tensor(image, model_name, device),)
            analysis = FlopCountAnalysis(model, inputs)
        analysis = analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False).tracer_warnings("none")
        result["GFLOPs_FMA1"] = analysis.total() / 1e9
        result["unsupported_ops"] = dict(analysis.unsupported_ops())
        result["uncalled_modules"] = sorted(analysis.uncalled_modules())
        result["partial_operator_count"] = bool(result["unsupported_ops"])
    except Exception as error:
        result["profiling_error"] = str(error)
    return result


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
    for key in ("Disconnection_2D", "Over_connection_2D", "gt_empty", "pred_empty", "terminal_matches", "unmatched_gt_terminals"):
        results[key + "_total"] = int(sum(row[key] for row in rows))
    pq_denom = sum(row["pq_denominator"] for row in rows)
    results["PQ_micro"] = (sum(row["pq_sum_iou"] for row in rows) / pq_denom
                           if np.isfinite(pq_denom) and pq_denom > 0 else None)
    return results


def worker(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    checkpoint = checkpoint_for(args.model, args.dataset)
    destination = args.output / args.model / args.dataset
    destination.mkdir(parents=True, exist_ok=False)
    names = list_image_names(str(DATASETS[args.dataset] / args.split / "images"))
    if args.limit:
        names = names[:args.limit]
    root = DATASETS[args.dataset] / args.split
    if not names:
        raise RuntimeError("Empty test dataset")
    source_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    save_json(destination / "config.json", {"model": args.model, "dataset": args.dataset,
              "checkpoint": str(checkpoint), "checkpoint_sha256": source_hash, "test_root": str(root),
              "split": args.split, "expected_images": len(names),
              "threshold": args.e19_centerline_threshold if args.model == "e19" else 0.5,
              "tolerance_px": 1,
              "e19_max_centerline_length": args.e19_max_centerline_length,
              "segelegans_area_min": args.segelegans_area_min,
              "protocol": "PUBLIC_TEST_PROTOCOL.md",
              "device": args.device, "torch": torch.__version__, "started": datetime.now().isoformat()})
    model, predictor = load_predictor(args.model, checkpoint, args.device)
    reference_image = read_gray(str(root / "images" / names[0]))
    if reference_image.shape != (256, 256):
        raise ValueError("Profiling reference is not 256x256")
    complexity = profile(args.model, model, reference_image, args.device)
    complexity["reference_image"] = names[0]
    save_json(destination / "complexity.json", complexity)
    rows = []
    with (destination / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = None
        for index, name in enumerate(names, start=1):
            image = read_gray(str(root / "images" / name))
            gt_centerlines = read_label(str(root / "centerlines" / name))
            gt_masks = read_label(str(root / "masks" / name))
            if image.shape != (256, 256) or gt_masks.shape != image.shape or gt_centerlines.shape != image.shape:
                raise ValueError(f"Unexpected shape in {name}")
            binary, centers, masks, auxiliary = predict(
                args.model, model, predictor, image, args.device,
                e19_max_centerline_length=args.e19_max_centerline_length,
                e19_centerline_threshold=args.e19_centerline_threshold,
                segelegans_area_min=args.segelegans_area_min)
            write_label_png(str(destination / "centerlines_raw" / name), binary.astype(np.uint8) * 255)
            write_label_png(str(destination / "centerlines_instances" / name), centers)
            if masks is not None:
                write_label_png(str(destination / "masks" / name), masks)
            archive_dir = destination / "probabilities"
            archive_dir.mkdir(exist_ok=True)
            np.savez_compressed(archive_dir / (Path(name).stem + ".npz"), **auxiliary)
            # All reported centerline metrics use the finalized instance-labeled
            # centerlines. ``binary`` is retained only as the archived raw output.
            row = {"name": name, **evaluate(centers, gt_centerlines, masks, gt_masks)}
            if "semantic" in auxiliary:
                from public_test_metrics import dice_iou
                row["semantic_Dice"], row["semantic_IoU"] = dice_iou(auxiliary["semantic"] > 0, gt_masks > 0)
            else:
                row["semantic_Dice"] = row["semantic_IoU"] = float("nan")
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            if index % 50 == 0 or index == len(names):
                print(f"{args.model}/{args.dataset}: {index}/{len(names)}", flush=True)
    summary = {"model": args.model, "dataset": args.dataset, "status": "completed",
               "checkpoint_sha256": source_hash, **aggregate(rows), **complexity,
               "finished": datetime.now().isoformat()}
    save_json(destination / "summary.json", summary)


def build_tables(output):
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("*/*/summary.json"))]
    if not summaries:
        return
    fields = ["dataset", "model", "num_images", *COLUMNS, "gt_empty_total", "pred_empty_total",
              "HD95_px_valid_n", "ASSD_px_valid_n", "bcs_junction_total", "BCS_2D_micro", "partial_operator_count"]
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    with (output / "comparison_gt_nonempty.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "model", "num_gt_nonempty", *COLUMNS])
        writer.writeheader()
        for summary in summaries:
            record = {"dataset": summary["dataset"], "model": summary["model"],
                      "num_gt_nonempty": summary["num_images"] - summary["gt_empty_total"]}
            for key in COLUMNS:
                record[key] = summary.get(key if key in ("Params_M", "GFLOPs_FMA1") else key + "_gt_nonempty")
            writer.writerow(record)
    quality_fields = ["dataset", "model", "num_images", "gt_empty_total", "pred_empty_total",
                      "bcs_junction_total", "BCS_2D_micro", "PQ_micro", "Disconnection_2D_total",
                      "Over_connection_2D_total", "terminal_matches_total", "unmatched_gt_terminals_total",
                      "HD95_empty_penalized_px", "ASSD_empty_penalized_px",
                      *[key + "_valid_n" for key in COLUMNS if key not in ("Params_M", "GFLOPs_FMA1")]]
    with (output / "quality_control.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=quality_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    lines = ["# Public test evaluation", "", "Only completed runs are included. See PUBLIC_TEST_PROTOCOL.md for metric adaptations and missing values.", "",
             "GFLOPs are counted operators (FMA=1); consult complexity.json for unsupported operations. N/A is not zero.", ""]
    for dataset in DATASETS:
        selected = [row for row in summaries if row["dataset"] == dataset]
        if not selected:
            continue
        lines += [f"## {dataset}", "", "| Model | " + " | ".join(COLUMNS) + " |",
                  "|---|" + "---:|" * len(COLUMNS)]
        for row in selected:
            cells = ["N/A" if row.get(key) is None else f"{row[key]:.4f}" for key in COLUMNS]
            lines.append("| " + row["model"] + " | " + " | ".join(cells) + " |")
        lines.append("")
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--dataset", choices=list(DATASETS))
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS))
    parser.add_argument("--e19-max-centerline-length", type=int, default=200)
    parser.add_argument("--e19-centerline-threshold", type=float, default=0.5)
    parser.add_argument("--segelegans-area-min", type=int, default=600)
    parser.add_argument("--split", choices=("train", "valid", "test"), default="test")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.worker:
        worker(args)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    selected_models = set(args.models or ([args.model] if args.model else MODELS))
    selected_datasets = set(args.datasets or ([args.dataset] if args.dataset else DATASETS))
    plan = [{"model": model, "dataset": dataset, "status": "pending"}
            for dataset in DATASETS if dataset in selected_datasets
            for model in MODELS if model in selected_models]
    for record in plan:
        if not checkpoint_for(record["model"], record["dataset"]).is_file():
            raise FileNotFoundError(checkpoint_for(record["model"], record["dataset"]))
    args.output.mkdir(parents=True)
    save_json(args.output / "process.json", {"pid": os.getpid(), "started": datetime.now().isoformat()})
    source_files = [Path(__file__), Path(__file__).with_name("public_test_metrics.py"),
                    Path(__file__).with_name("PUBLIC_TEST_PROTOCOL.md")]
    for source in source_files:
        (args.output / source.name).write_bytes(source.read_bytes())
    for record in plan:
        record.update(status="running", started=datetime.now().isoformat())
        save_json(args.output / "status.json", plan)
        log_path = args.output / f"{record['dataset']}_{record['model']}.log"
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", "--output", str(args.output),
                   "--model", record["model"], "--dataset", record["dataset"], "--device", args.device,
                   "--limit", str(args.limit), "--e19-max-centerline-length",
                   str(args.e19_max_centerline_length), "--e19-centerline-threshold",
                   str(args.e19_centerline_threshold), "--segelegans-area-min",
                   str(args.segelegans_area_min), "--split", args.split]
        print(f"START {record['dataset']} {record['model']}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
        record.update(status="completed" if completed.returncode == 0 else "failed",
                      returncode=completed.returncode, finished=datetime.now().isoformat())
        save_json(args.output / "status.json", plan)
        build_tables(args.output)
        print(f"{record['status'].upper()} {record['dataset']} {record['model']}", flush=True)
    if any(record["status"] == "failed" for record in plan):
        raise RuntimeError("Some evaluations failed; inspect status.json and individual logs")


if __name__ == "__main__":
    main()
