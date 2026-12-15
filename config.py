import os
import argparse
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--loss_stage", type=str, default="full", choices=["base", "adv", "full"], help="ablation loss stage")
parser.add_argument("--distill_run", action="store_true", default="False", help="run knowledge distillation")
args = parser.parse_args()
# python train.py --loss_stage full
# python train_distill.py --loss_stage full --distill_run

class Config:
    expName = "WormCenterline_unet_att_light"
    loss_stage = args.loss_stage
    trainDataPath = "E:/03_TestData/LifespanData/DataTest/ISDataset/patch/train"
    valDataPath = "E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid"
    checkpointPath = "checkpoints"
    saverPath = os.path.join(checkpointPath, expName + "_" + loss_stage)
    os.makedirs(saverPath, exist_ok=True)

    numWorkers = 4
    batchSize = 1
    optimizer = "adam"
    baseLR = 1e-4
    momentum = 0.9
    weightDecay = 1e-5
    lrScheduler = "reduce_on_plateau"
    T_0 = 100
    T_mul = 1
    factor = 0.7
    patience = 7
    milestones = [60, 120]
    gamma = 0.5
    modelName = "unet_att_light"
    modelLoadPath = None
    device = "cuda"
    maxEpoch = 100

    # 蒸馏配置
    DISTILL = args.distill_run
    TEACHER_MODEL_NAME = "unet_att_twostreamseg"
    TEACHER_WEIGHT_PATH = "./checkpoints/WormCenterline_unet_att_twostreamseg_full/best_model.pth"
    STUDENT_MODEL_NAME = "mobile_unet_twostreamseg"
    ALPHA_DISTILL = 0.7
    BCE_DICE_WEIGHT = 0.3