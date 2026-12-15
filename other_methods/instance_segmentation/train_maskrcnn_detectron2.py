import os
from detectron2.config import get_cfg
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2 import model_zoo

register_coco_instances("worm_train", {}, r"../../experiments/runs/C1_maskrcnn_detectron2_150ep\train_coco.json", r"E:/03_TestData/LifespanData/DataTest/ISDataset/patch/train\images")
register_coco_instances("worm_val", {}, r"../../experiments/runs/C1_maskrcnn_detectron2_150ep\val_coco.json", r"E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid\images")

cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
cfg.DATASETS.TRAIN = ("worm_train",)
cfg.DATASETS.TEST = ("worm_val",)
cfg.DATALOADER.NUM_WORKERS = 2
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
cfg.SOLVER.IMS_PER_BATCH = 8
cfg.SOLVER.BASE_LR = 0.00025
cfg.SOLVER.MAX_ITER = 150
cfg.SOLVER.STEPS = []
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
cfg.INPUT.MIN_SIZE_TRAIN = (512,)
cfg.INPUT.MAX_SIZE_TRAIN = 20000
cfg.INPUT.MIN_SIZE_TEST = 512
cfg.INPUT.MAX_SIZE_TEST = 20000
cfg.OUTPUT_DIR = r"../../experiments/runs/C1_maskrcnn_detectron2_150ep\detectron2_output"
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()

