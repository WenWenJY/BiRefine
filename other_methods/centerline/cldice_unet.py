import argparse
import csv
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from other_methods.common.metrics import centerline_f1_with_tolerance
from other_methods.common.png_instance import list_image_names, read_gray, read_label


class DoubleConv(nn.Module):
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


class SmallUNet(nn.Module):
    def __init__(self, base: int = 32):
        super().__init__()
        self.enc1 = DoubleConv(1, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.up2(e3)
        d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, (3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(p1, p2)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, 3, stride=1, padding=1)


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iterations: int = 10) -> torch.Tensor:
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iterations):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftClDiceLoss(nn.Module):
    """clDice-style loss from the official clDice formulation."""

    def __init__(self, iterations: int = 10, smooth: float = 1e-6):
        super().__init__()
        self.iterations = iterations
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(logits)
        skel_pred = soft_skeletonize(pred, self.iterations)
        skel_true = soft_skeletonize(target, self.iterations)
        tprec = (torch.sum(skel_pred * target) + self.smooth) / (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_true * pred) + self.smooth) / (torch.sum(skel_true) + self.smooth)
        return 1.0 - (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)


class CenterlinePngDataset(Dataset):
    def __init__(self, root: str, image_dir: str = "images", centerline_dir: str = "centerlines"):
        self.root = root
        self.image_dir = image_dir
        self.centerline_dir = centerline_dir
        self.names = list_image_names(os.path.join(root, image_dir))

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        img = read_gray(os.path.join(self.root, self.image_dir, name)).astype(np.float32)
        img = img / (img.max() + 1e-6)
        cl = (read_label(os.path.join(self.root, self.centerline_dir, name)) > 0).astype(np.float32)
        return torch.from_numpy(img).unsqueeze(0), torch.from_numpy(cl).unsqueeze(0), name


@dataclass
class TrainConfig:
    train_root: str
    val_root: str
    out_dir: str
    epochs: int = 80
    batch_size: int = 4
    lr: float = 1e-3
    base: int = 32
    cldice_weight: float = 0.5
    device: str = "cuda"
    max_steps: int = 0
    log_interval: int = 20
    val_interval: int = 1
    num_workers: int = 0
    resume_path: str = ""
    init_from: str = ""
    append_log: bool = False


def evaluate(model: nn.Module, loader: DataLoader, device: str, bce: nn.Module, cldice: SoftClDiceLoss, cldice_weight: float) -> tuple[float, float]:
    model.eval()
    losses = []
    f1_scores = []
    with torch.no_grad():
        for img, gt, _ in loader:
            img, gt = img.to(device), gt.to(device)
            logits = model(img)
            loss = bce(logits, gt) + cldice_weight * cldice(logits, gt)
            losses.append(float(loss.detach().cpu()))
            probs = torch.sigmoid(logits).cpu().numpy()
            gt_np = gt.cpu().numpy()
            for i in range(probs.shape[0]):
                _, _, f1 = centerline_f1_with_tolerance(probs[i, 0] >= 0.5, gt_np[i, 0] > 0, tolerance=3)
                f1_scores.append(f1)
    return float(np.mean(losses)) if losses else 0.0, float(np.mean(f1_scores)) if f1_scores else 0.0


def train(cfg: TrainConfig) -> None:
    device = cfg.device if torch.cuda.is_available() and cfg.device == "cuda" else "cpu"
    model = SmallUNet(base=cfg.base).to(device)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([15.0], device=device))
    cldice = SoftClDiceLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    train_loader = DataLoader(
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
        raise ValueError("Specify only one of resume_path and init_from")
    if cfg.init_from:
        checkpoint = torch.load(cfg.init_from, map_location=device)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state, strict=True)
        print(f"initialized_from={cfg.init_from} start_epoch=1 best_reset", flush=True)
    elif cfg.resume_path:
        checkpoint = torch.load(cfg.resume_path, map_location=device)
        state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        model.load_state_dict(state)
        start_epoch = int(checkpoint.get("epoch", 0)) + 1 if isinstance(checkpoint, dict) else 1
        best_f1 = float(checkpoint.get("val_f1_tol3", -1.0)) if isinstance(checkpoint, dict) else -1.0
        print(f"resumed_from={cfg.resume_path} start_epoch={start_epoch} best={best_f1:.5f}", flush=True)
    log_mode = "a" if cfg.append_log and os.path.exists(log_path) else "w"
    with open(log_path, log_mode, newline="", encoding="utf-8") as f:
        if log_mode == "w":
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_f1_tol3", "is_best"])
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        losses = []
        for step, (img, gt, _) in enumerate(train_loader, start=1):
            img, gt = img.to(device), gt.to(device)
            logits = model(img)
            loss = bce(logits, gt) + cfg.cldice_weight * cldice(logits, gt)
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
        val_loss, val_f1 = evaluate(model, val_loader, device, bce, cldice, cfg.cldice_weight) if should_validate else (0.0, 0.0)
        is_best = should_validate and val_f1 > best_f1
        if is_best:
            best_f1 = val_f1
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_f1_tol3": val_f1}, os.path.join(cfg.out_dir, "best_model.pth"))
        print(f"epoch={epoch:03d} train_loss={train_loss:.5f} val_loss={val_loss:.5f} val_f1_tol3={val_f1:.5f} best={best_f1:.5f}", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch, "val_f1_tol3": val_f1}, os.path.join(cfg.out_dir, "last.pth"))
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, val_f1, int(is_best)])


def main() -> None:
    parser = argparse.ArgumentParser(description="U-Net + soft clDice baseline for centerline extraction.")
    parser.add_argument("--train-root", default='E:/03_TestData/LifespanData/DataTest/ISDataset/patch/train')
    parser.add_argument("--val-root", default='E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid')
    parser.add_argument("--out-dir", default='../../experiments/runs/B2_cldice_unet_150ep')
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume-path", default="")
    parser.add_argument("--init-from", default="", help="Load weights only; reset epoch, optimizer and best score.")
    parser.add_argument("--append-log", action="store_true")
    args = parser.parse_args()
    train(TrainConfig(**vars(args)))


if __name__ == "__main__":
    main()
