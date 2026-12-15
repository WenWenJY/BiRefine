import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


SEG_TWOSTREAM_MODELS = {
    "unet_att_twostreamseg",
    "unet_att_twostreamseg_light",
    "mobile_unet_twostreamseg",
    "unet_att_twostreamseg_light_joint",
    "unet_att_twostreamseg_birefine",
    "unet_att_twostreamseg_birefine_context",
    "unet_att_twostreamseg_birefine_distance",
}

DIST_TWOSTREAM_MODELS = {
    "unet_att_twostream",
    "unet_att_twostream_light",
    "mobile_unet_twostream",
    "unet_att_twostream_light_joint",
}

SINGLE_CENTERLINE_MODELS = {"unet_att", "unet_att_light"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export current repository model predictions as PNG masks.")
    parser.add_argument("--model-name", default="unet_att_twostreamseg_birefine")
    parser.add_argument("--weight-path", default="J:/00_Science/02_Lifespan/01_Code/Centerline/"
                                                 "CenterlineSegmentation/experiments/runs/"
                                                 "E19_birefine_shape_topology_fromscratch_150ep/best_model.pth")
    # parser.add_argument("--data-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid")
    parser.add_argument("--data-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid")
    parser.add_argument("--out-dir", default='./runs/E19_birefine_shape_topology_fromscratch_150ep/valid/')
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seg-threshold", type=float, default=0.5)
    parser.add_argument("--centerline-threshold", type=float, default=0.5)
    parser.add_argument("--save-prob", default=True, action="store_true", help="Also save 8-bit probability maps under seg_prob/ and centerlines_prob/.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--loss-stage", default="full", choices=["base", "adv", "full"])
    parser.add_argument("--interaction-mode", default="full", choices=["full", "none", "s2c_only", "c2s_only", "residual_gate_no_cgmr", "direct_gate", "additive", "concat", "mask_refine_logits", "mask_refine_support"], help="BiRefine interaction mode used for ablation inference.")
    return parser.parse_args()


def read_image(path: str) -> torch.Tensor:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    arr = img.astype(np.float32)
    arr = arr / (float(arr.max()) + 1e-6)
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


def save_binary_png(path: Path, prob: np.ndarray, threshold: float) -> None:
    binary = (prob >= threshold).astype(np.uint8) * 255
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), binary)


def save_prob_png(path: Path, prob: np.ndarray) -> None:
    prob_u8 = np.clip(np.round(prob * 255.0), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), prob_u8)


def main() -> None:
    args = parse_args()
    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0], "--loss_stage", args.loss_stage]
    from config import Config
    from model import build_model
    sys.argv = original_argv

    cfg = Config()
    cfg.modelName = args.model_name
    cfg.device = args.device
    cfg.interaction_mode = args.interaction_mode
    model = build_model(cfg)
    state = torch.load(args.weight_path, map_location=args.device)
    model.load_state_dict(state)
    model.eval()
    model.float()

    img_dir = Path(args.data_root) / "images"
    names = sorted([p.name for p in img_dir.iterdir() if p.suffix.lower() == ".png"])
    if args.limit is not None:
        names = names[: args.limit]

    out_root = Path(args.out_dir)
    seg_dir = out_root / "seg"
    centerline_dir = out_root / "centerlines"
    seg_prob_dir = out_root / "seg_prob"
    centerline_prob_dir = out_root / "centerlines_prob"
    distance_map_dir = out_root / "distance_maps"

    with torch.no_grad():
        for name in tqdm(names, desc="Inference"):
            img = read_image(str(img_dir / name)).to(args.device)
            outputs = model(img)

            if args.model_name in SEG_TWOSTREAM_MODELS:
                pred_seg, _, _, _, pred_cl, _, _, _ = outputs[:8]
                seg_prob = torch.sigmoid(pred_seg).squeeze().detach().cpu().numpy()
                cl_prob = torch.sigmoid(pred_cl).squeeze().detach().cpu().numpy()
                save_binary_png(seg_dir / name, seg_prob, args.seg_threshold)
                save_binary_png(centerline_dir / name, cl_prob, args.centerline_threshold)
                if args.save_prob:
                    save_prob_png(seg_prob_dir / name, seg_prob)
                    save_prob_png(centerline_prob_dir / name, cl_prob)
                if len(outputs) > 8:
                    distance_prob = torch.sigmoid(outputs[8]).squeeze().detach().cpu().numpy()
                    save_prob_png(distance_map_dir / name, distance_prob)
            elif args.model_name in DIST_TWOSTREAM_MODELS:
                _, _, _, _, pred_cl, _, _, _ = outputs
                cl_prob = torch.sigmoid(pred_cl).squeeze().detach().cpu().numpy()
                save_binary_png(centerline_dir / name, cl_prob, args.centerline_threshold)
                if args.save_prob:
                    save_prob_png(centerline_prob_dir / name, cl_prob)
            elif args.model_name in SINGLE_CENTERLINE_MODELS:
                pred_cl, _, _, _ = outputs
                cl_prob = torch.sigmoid(pred_cl).squeeze().detach().cpu().numpy()
                save_binary_png(centerline_dir / name, cl_prob, args.centerline_threshold)
                if args.save_prob:
                    save_prob_png(centerline_prob_dir / name, cl_prob)
            else:
                raise NotImplementedError(f"Unsupported model for inference: {args.model_name}")

    print(f"Saved predictions for {len(names)} images to {out_root}")


if __name__ == "__main__":
    main()

