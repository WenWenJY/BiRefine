import argparse
import os

from other_methods.common.coco_export import convert_to_coco


DETECTRON2_TRAIN_TEMPLATE = r'''
import os
os.environ.setdefault("FVCORE_CACHE", r"{cache_dir}")
from detectron2.config import get_cfg
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2 import model_zoo

register_coco_instances("worm_train", {{}}, r"{train_json}", r"{train_images}")
register_coco_instances("worm_val", {{}}, r"{val_json}", r"{val_images}")

cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
cfg.DATASETS.TRAIN = ("worm_train",)
cfg.DATASETS.TEST = ("worm_val",)
cfg.DATALOADER.NUM_WORKERS = {num_workers}
cfg.MODEL.WEIGHTS = r"{init_from}"
cfg.SOLVER.IMS_PER_BATCH = {batch_size}
cfg.SOLVER.BASE_LR = {lr}
cfg.SOLVER.MAX_ITER = {max_iter}
cfg.SOLVER.STEPS = []
cfg.SOLVER.CHECKPOINT_PERIOD = {checkpoint_period}
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
cfg.INPUT.MIN_SIZE_TRAIN = ({min_size},)
cfg.INPUT.MAX_SIZE_TRAIN = {max_size}
cfg.INPUT.MIN_SIZE_TEST = {min_size}
cfg.INPUT.MAX_SIZE_TEST = {max_size}
cfg.INPUT.MASK_FORMAT = "bitmask"
cfg.OUTPUT_DIR = r"{out_dir}"
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()
'''


def prepare(train_root: str, val_root: str, out_dir: str, limit: int = 0) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    train_json = os.path.join(out_dir, "train_coco.json")
    val_json = os.path.join(out_dir, "val_coco.json")
    convert_to_coco(train_root, train_json, limit=limit)
    convert_to_coco(val_root, val_json, limit=limit)
    return train_json, val_json


def write_detectron2_train_script(
    train_root: str,
    val_root: str,
    out_dir: str,
    batch_size: int,
    lr: float,
    max_iter: int | None,
    epochs: int,
    min_size: int,
    max_size: int,
    num_workers: int,
    init_from: str,
    checkpoint_period: int,
    limit: int = 0,
) -> str:
    train_json, val_json = prepare(train_root, val_root, out_dir, limit=limit)
    if max_iter is None:
        import json
        import math

        with open(train_json, "r", encoding="utf-8") as f:
            train_coco = json.load(f)
        max_iter = math.ceil(len(train_coco["images"]) * epochs / batch_size)
    script_path = os.path.join(out_dir, "train_maskrcnn_detectron2.py")
    script = DETECTRON2_TRAIN_TEMPLATE.format(
        train_json=train_json,
        val_json=val_json,
        train_images=os.path.join(train_root, "images"),
        val_images=os.path.join(val_root, "images"),
        out_dir=os.path.join(out_dir, "detectron2_output"),
        cache_dir=os.path.join(out_dir, "fvcore_cache"),
        batch_size=batch_size,
        lr=lr,
        max_iter=max_iter,
        min_size=min_size,
        max_size=max_size,
        num_workers=num_workers,
        init_from=os.path.abspath(init_from),
        checkpoint_period=checkpoint_period,
    )
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script)
    return script_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Detectron2 Mask R-CNN reproduction for worm instance PNG labels.")
    parser.add_argument("--train-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/train")
    parser.add_argument("--val-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid")
    parser.add_argument("--out-dir", default='../../experiments/runs/C1_maskrcnn_detectron2')
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-iter", type=int, default=None, help="Override Detectron2 SOLVER.MAX_ITER. If omitted, computed from --epochs.")
    parser.add_argument("--epochs", type=int, default=150, help="Dataset passes used to compute MAX_ITER when --max-iter is omitted.")
    parser.add_argument("--min-size", type=int, default=512)
    parser.add_argument("--max-size", type=int, default=20000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--init-from",
        default="experiments/runs/C1_maskrcnn_detectron2/detectron2_output/model_final.pth",
        help="Existing one-class Mask R-CNN checkpoint used to initialize fine-tuning.",
    )
    parser.add_argument("--checkpoint-period", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    script_path = write_detectron2_train_script(**vars(args))
    print(f"Wrote {script_path}")
    print("Run it in an environment with detectron2 installed:")
    print(f"python {script_path}")


if __name__ == "__main__":
    main()

