import torch
import torch.optim as optim
from loss import (
    CenterlineBaseLoss, CenterlineAdvLoss, CenterlineFullLoss,
    CenterlineDistBaseLoss, CenterlineDistAdvLoss, CenterlineDistFullLoss,
    Loss4DistanceMatrix, Loss4Segmentation, DistillMSELoss
)

def build_loss_centerline(cfg):
    model_name = cfg.modelName
    stage = cfg.loss_stage
    if model_name in ["unet_att_twostream", "unet_att_twostream_light", "mobile_unet_twostream"]:
        if stage == "base":
            return CenterlineDistBaseLoss()
        elif stage == "adv":
            return CenterlineDistAdvLoss()
        elif stage == "full":
            return CenterlineDistFullLoss()
        else:
            raise ValueError("loss_stage only base / adv / full")
    else:
        if stage == "base":
            return CenterlineBaseLoss()
        elif stage == "adv":
            return CenterlineAdvLoss()
        elif stage == "full":
            return CenterlineFullLoss()
        else:
            raise ValueError("loss_stage only base / adv / full")

def build_loss_distanceMatrix():
    return Loss4DistanceMatrix()

def build_loss_segmentation():
    return Loss4Segmentation()

def build_optimizer(cfg, model):
    if cfg.optimizer == "adam":
        return optim.AdamW(
            model.parameters(),
            lr=cfg.baseLR,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=cfg.weightDecay
        )
    elif cfg.optimizer == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=cfg.baseLR,
            momentum=cfg.momentum,
            nesterov=True,
            weight_decay=cfg.weightDecay
        )
    else:
        raise NotImplementedError("optimizer support adam/sgd only")

def build_scheduler(cfg, optimizer):
    if cfg.lrScheduler == "reduce_on_plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=cfg.factor, patience=cfg.patience, min_lr=1e-6
        )
    elif cfg.lrScheduler == "cosine":
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, cfg.T_0, cfg.T_mul)
    elif cfg.lrScheduler == "step":
        return optim.lr_scheduler.MultiStepLR(optimizer, cfg.milestones, cfg.gamma)
    else:
        raise NotImplementedError

def build_distill_loss():
    return DistillMSELoss()