import argparse
import os

import numpy as np
import torch

from other_methods.centerline.cldice_unet import CenterlinePngDataset, SmallUNet
from other_methods.centerline.deepskeleton_side_unet import SideOutputSkeletonNet
from other_methods.common.png_instance import write_label_png


def build_model(model_name: str) -> torch.nn.Module:
    if model_name == "cldice_unet":
        return SmallUNet()
    if model_name == "deepskeleton_side_unet":
        return SideOutputSkeletonNet()
    raise ValueError(f"Unknown model: {model_name}")


def infer(model_name: str, weight_path: str, data_root: str, out_dir: str, threshold: float = 0.5, device: str = "cuda") -> None:
    device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
    model = build_model(model_name).to(device)
    ckpt = torch.load(weight_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    ds = CenterlinePngDataset(data_root)
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        for img, _, name in ds:
            img = img.unsqueeze(0).to(device)
            out = model(img)
            logits = out[0] if isinstance(out, tuple) else out
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred = (prob >= threshold).astype(np.uint8)*255
            write_label_png(os.path.join(out_dir, name), pred)


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer centerline model and save binary PNG predictions.")
    parser.add_argument("--model-name", default="cldice_unet", choices=["cldice_unet", "deepskeleton_side_unet"])
    parser.add_argument("--weight-path", default="../../experiments/runs/B2_cldice_unet_150ep/best_model.pth")
    # parser.add_argument("--data-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/test")
    # parser.add_argument("--data-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid")
    parser.add_argument("--data-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/testforvisual")
    parser.add_argument("--out-dir", default="../../experiments/runs/B2_cldice_unet_150ep/testforvisual_pred")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    infer(args.model_name, args.weight_path, args.data_root, args.out_dir, args.threshold, args.device)


if __name__ == "__main__":
    main()
