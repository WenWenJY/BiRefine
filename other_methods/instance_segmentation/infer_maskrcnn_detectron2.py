import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

from other_methods.common.png_instance import list_image_names


def build_cfg(weight_path: str, score_thresh: float, min_size: int, max_size: int, device: str):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.WEIGHTS = weight_path
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_thresh
    cfg.INPUT.MIN_SIZE_TEST = min_size
    cfg.INPUT.MAX_SIZE_TEST = max_size
    cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.MODEL.DEVICE = device
    return cfg


def instances_to_label(instances, shape: tuple[int, int]) -> np.ndarray:
    label = np.zeros(shape, dtype=np.uint16)
    if len(instances) == 0:
        return label
    scores = instances.scores.detach().cpu().numpy() if instances.has("scores") else np.ones(len(instances))
    masks = instances.pred_masks.detach().cpu().numpy().astype(bool)
    order = np.argsort(scores)
    for out_id, idx in enumerate(order, start=1):
        label[masks[idx]] = out_id
    return label


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Detectron2 Mask R-CNN and export instance-label PNG predictions.")
    parser.add_argument("--weight-path", default='../../experiments/runs/C1_maskrcnn_detectron2/detectron2_output/model_final.pth')
    parser.add_argument("--data-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/testforvisual")
    parser.add_argument("--out-dir", default="../../experiments/runs/C1_maskrcnn_detectron2/testforvisual/masks")
    parser.add_argument("--score-thresh", type=float, default=0.5)
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=20000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    img_dir = Path(args.data_root) / "images"
    names = list_image_names(str(img_dir))
    if args.limit > 0:
        names = names[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_cfg(args.weight_path, args.score_thresh, args.min_size, args.max_size, args.device)
    predictor = DefaultPredictor(cfg)

    with torch.no_grad():
        for name in tqdm(names, desc="Mask R-CNN inference"):
            image = cv2.imread(str(img_dir / name), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(img_dir / name)
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            outputs = predictor(bgr)
            instances = outputs["instances"].to("cpu")
            label = instances_to_label(instances, image.shape)
            cv2.imwrite(str(out_dir / name), label)

    print(f"Saved predictions for {len(names)} images to {out_dir}")


if __name__ == "__main__":
    main()
