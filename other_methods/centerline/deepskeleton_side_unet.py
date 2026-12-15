import argparse
import csv
import json
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from other_methods.centerline.cldice_unet import CenterlinePngDataset
from other_methods.common.metrics import centerline_f1_with_tolerance


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SideOutputSkeletonNet(nn.Module):
    """DeepSkeleton/HED-style side-output model for worm centerlines.

    The original DeepSkeleton used scale-associated side outputs. This version keeps the
    same reproduction idea in a compact U-Net-like PyTorch model: supervise each encoder
    scale after upsampling to full resolution, then fuse side predictions.
    """

    def __init__(self, base: int = 32):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = ConvBlock(1, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.side1 = nn.Conv2d(base, 1, 1)
        self.side2 = nn.Conv2d(base * 2, 1, 1)
        self.side3 = nn.Conv2d(base * 4, 1, 1)
        self.side4 = nn.Conv2d(base * 8, 1, 1)
        self.fuse = nn.Conv2d(4, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h, w = x.shape[-2:]
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        sides = [
            self.side1(e1),
            F.interpolate(self.side2(e2), size=(h, w), mode="bilinear", align_corners=False),
            F.interpolate(self.side3(e3), size=(h, w), mode="bilinear", align_corners=False),
            F.interpolate(self.side4(e4), size=(h, w), mode="bilinear", align_corners=False),
        ]
        fused = self.fuse(torch.cat(sides, dim=1))
        return fused, sides


@dataclass
class TrainConfig:
    train_root: str
    val_root: str
    out_dir: str
    epochs: int = 80
    batch_size: int = 4
    lr: float = 1e-3
    side_weight: float = 0.4
    device: str = "cuda"
    max_steps: int = 0
    log_interval: int = 20
    val_interval: int = 1
    num_workers: int = 0
    resume_path: str = ""
    init_from: str = ""
    append_log: bool = False


def evaluate(model: nn.Module, loader: DataLoader, device: str, loss_fn: nn.Module, side_weight: float) -> tuple[float, float]:
    model.eval()
    losses = []
    f1_scores = []
    with torch.no_grad():
        for img, gt, _ in loader:
            img, gt = img.to(device), gt.to(device)
            fused, sides = model(img)
            loss = loss_fn(fused, gt)
            loss = loss + side_weight * sum(loss_fn(side, gt) for side in sides) / len(sides)
            losses.append(float(loss.detach().cpu()))
            probs = torch.sigmoid(fused).cpu().numpy()
            gt_np = gt.cpu().numpy()
            for i in range(probs.shape[0]):
                _, _, f1 = centerline_f1_with_tolerance(probs[i, 0] >= 0.5, gt_np[i, 0] > 0, tolerance=3)
                f1_scores.append(f1)
    return float(np.mean(losses)) if losses else 0.0, float(np.mean(f1_scores)) if f1_scores else 0.0


def train(cfg: TrainConfig) -> None:
    device = cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu"
    model = SideOutputSkeletonNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([15.0], device=device))
    loader = DataLoader(
        CenterlinePngDataset(cfg.train_root),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        CenterlinePngDataset(cfg.val_root),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
    )
    os.makedirs(cfg.out_dir, exist_ok=True)
    log_path = os.path.join(cfg.out_dir, "train_log.csv")
    best_f1 = -1.0
    start_epoch = 1
    if cfg.resume_path and cfg.init_from:
        raise ValueError("Use only one of resume_path and init_from")
    if cfg.init_from:
        checkpoint = torch.load(cfg.init_from, map_location=device)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state)
        print(f"initialized_from={cfg.init_from} start_epoch=1 best_reset", flush=True)
    elif cfg.resume_path:
        checkpoint = torch.load(cfg.resume_path, map_location=device)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1 if isinstance(checkpoint, dict) else 1
        best_f1 = float(checkpoint.get("val_f1_tol3", -1.0)) if isinstance(checkpoint, dict) else -1.0
        print(f"resumed_from={cfg.resume_path} start_epoch={start_epoch} best={best_f1:.5f}", flush=True)
    with open(os.path.join(cfg.out_dir, "finetune_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(cfg), f, indent=2, ensure_ascii=False)
    log_mode = "a" if cfg.append_log and os.path.exists(log_path) else "w"
    with open(log_path, log_mode, newline="", encoding="utf-8") as f:
        if log_mode == "w":
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_f1_tol3", "is_best"])
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        losses = []
        for step, (img, gt, _) in enumerate(loader, start=1):
            img, gt = img.to(device), gt.to(device)
            fused, sides = model(img)
            loss = loss_fn(fused, gt)
            loss = loss + cfg.side_weight * sum(loss_fn(side, gt) for side in sides) / len(sides)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
            if cfg.log_interval > 0 and step % cfg.log_interval == 0:
                print(f"epoch={epoch:03d} step={step:05d} loss={np.mean(losses):.5f}", flush=True)
            if cfg.max_steps > 0 and step >= cfg.max_steps:
                break
        train_loss = float(np.mean(losses)) if losses else 0.0
        should_validate = cfg.val_interval > 0 and (epoch % cfg.val_interval == 0 or epoch == cfg.epochs)
        val_loss, val_f1 = evaluate(model, val_loader, device, loss_fn, cfg.side_weight) if should_validate else (0.0, 0.0)
        is_best = should_validate and val_f1 > best_f1
        if is_best:
            best_f1 = val_f1
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_f1_tol3": val_f1}, os.path.join(cfg.out_dir, "best_model.pth"))
        print(f"epoch={epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f} val_f1_tol3={val_f1:.5f} best={best_f1:.5f}", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch, "val_f1_tol3": val_f1}, os.path.join(cfg.out_dir, "last.pth"))
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, val_f1, int(is_best)])


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSkeleton/HED-style side-output centerline baseline.")
    parser.add_argument("--train-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/train")
    parser.add_argument("--val-root", default="E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid")
    parser.add_argument("--out-dir", default='../../experiments/runs/B3_deepskeleton_side_unet_150ep')
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume-path", default="")
    parser.add_argument("--init-from", default="", help="Load model weights only and start a new fine-tuning run at epoch 1.")
    parser.add_argument("--append-log", action="store_true")
    args = parser.parse_args()
    train(TrainConfig(**vars(args)))


if __name__ == "__main__":
    main()
