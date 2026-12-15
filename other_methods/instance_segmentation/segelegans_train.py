import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from other_methods.common.png_instance import list_image_names, read_gray, read_label
from other_methods.instance_segmentation.SegElegan_official.model.SmaAt_Attention_LSTM import UNet


CLASS_BACKGROUND = 0
CLASS_BODY = 1
CLASS_OVERLAP = 2
CLASS_BOUNDARY = 3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SegElegansDataset(Dataset):
    def __init__(self, root: str, crop_size: int = 256, train: bool = True, limit: int = 0):
        self.root = root
        self.crop_size = crop_size
        self.train = train
        self.names = list_image_names(os.path.join(root, 'images'))
        if limit > 0:
            self.names = self.names[:limit]

    def __len__(self) -> int:
        return len(self.names)

    def _build_seg_target(self, mask_instance: np.ndarray) -> np.ndarray:
        fg = mask_instance > 0
        boundary = find_boundaries(mask_instance, mode='outer') & fg
        overlap = np.zeros_like(fg, dtype=bool)
        kernel = np.ones((3, 3), dtype=np.uint8)
        for inst_id in np.unique(mask_instance):
            if inst_id == 0:
                continue
            inst = mask_instance == inst_id
            dil = ndi.binary_dilation(inst, structure=kernel)
            overlap |= dil & fg & (~inst)
        overlap &= fg
        body = fg & (~boundary) & (~overlap)
        target = np.zeros_like(mask_instance, dtype=np.int64)
        target[body] = CLASS_BODY
        target[overlap] = CLASS_OVERLAP
        target[boundary] = CLASS_BOUNDARY
        return target

    def _pad_to_crop(self, arr: np.ndarray, fill: int = 0) -> np.ndarray:
        h, w = arr.shape[:2]
        pad_h = max(0, self.crop_size - h)
        pad_w = max(0, self.crop_size - w)
        if arr.ndim == 2:
            return np.pad(arr, ((0, pad_h), (0, pad_w)), constant_values=fill)
        return np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=fill)

    def _random_crop(self, image: np.ndarray, seg: np.ndarray, skl: np.ndarray):
        image = self._pad_to_crop(image, 0)
        seg = self._pad_to_crop(seg, 0)
        skl = self._pad_to_crop(skl, 0)
        h, w = image.shape
        top = 0 if h == self.crop_size else random.randint(0, h - self.crop_size)
        left = 0 if w == self.crop_size else random.randint(0, w - self.crop_size)
        sl = (slice(top, top + self.crop_size), slice(left, left + self.crop_size))
        return image[sl], seg[sl], skl[sl]

    def _center_crop_or_pad(self, image: np.ndarray, seg: np.ndarray, skl: np.ndarray):
        image = self._pad_to_crop(image, 0)
        seg = self._pad_to_crop(seg, 0)
        skl = self._pad_to_crop(skl, 0)
        h, w = image.shape
        top = max(0, (h - self.crop_size) // 2)
        left = max(0, (w - self.crop_size) // 2)
        sl = (slice(top, top + self.crop_size), slice(left, left + self.crop_size))
        return image[sl], seg[sl], skl[sl]

    def __getitem__(self, idx: int):
        name = self.names[idx]
        image = read_gray(os.path.join(self.root, 'images', name)).astype(np.float32)
        mask_instance = read_label(os.path.join(self.root, 'masks', name)).astype(np.int32)
        centerline_instance = read_label(os.path.join(self.root, 'centerlines', name)).astype(np.int32)

        seg_target = self._build_seg_target(mask_instance)
        skl_target = (centerline_instance > 0).astype(np.float32)

        if self.train:
            image, seg_target, skl_target = self._random_crop(image, seg_target, skl_target)
            if random.random() < 0.5:
                image = np.fliplr(image).copy()
                seg_target = np.fliplr(seg_target).copy()
                skl_target = np.fliplr(skl_target).copy()
            if random.random() < 0.5:
                image = np.flipud(image).copy()
                seg_target = np.flipud(seg_target).copy()
                skl_target = np.flipud(skl_target).copy()
        else:
            image, seg_target, skl_target = self._center_crop_or_pad(image, seg_target, skl_target)

        image = image / max(1.0, float(image.max()))
        image_t = torch.from_numpy(image).unsqueeze(0).float()
        seg_t = torch.from_numpy(seg_target).long()
        skl_t = torch.from_numpy(skl_target).unsqueeze(0).float()
        return {'name': name, 'image': image_t, 'seg_target': seg_t, 'skl_target': skl_t}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, ce_loss: nn.Module, bce_loss: nn.Module):
    model.eval()
    total_loss = 0.0
    total_seg_acc = 0.0
    total_skl_dice = 0.0
    count = 0
    for batch in loader:
        image = batch['image'].to(device)
        seg_target = batch['seg_target'].to(device)
        skl_target = batch['skl_target'].to(device)
        seg_logits, skl_logits = model(image)
        loss = ce_loss(seg_logits, seg_target) + bce_loss(skl_logits, skl_target)
        total_loss += float(loss.item())
        pred_seg = seg_logits.argmax(dim=1)
        total_seg_acc += float((pred_seg == seg_target).float().mean().item())
        pred_skl = (torch.sigmoid(skl_logits) > 0.5).float()
        inter = (pred_skl * skl_target).sum(dim=(1, 2, 3))
        denom = pred_skl.sum(dim=(1, 2, 3)) + skl_target.sum(dim=(1, 2, 3))
        dice = (2 * inter + 1e-6) / (denom + 1e-6)
        total_skl_dice += float(dice.mean().item())
        count += 1
    return {
        'val_loss': total_loss / max(count, 1),
        'val_seg_acc': total_seg_acc / max(count, 1),
        'val_skl_dice': total_skl_dice / max(count, 1),
    }


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, ce_loss: nn.Module, bce_loss: nn.Module):
    model.train()
    total_loss = 0.0
    count = 0
    for batch in loader:
        image = batch['image'].to(device)
        seg_target = batch['seg_target'].to(device)
        skl_target = batch['skl_target'].to(device)
        optimizer.zero_grad(set_to_none=True)
        seg_logits, skl_logits = model(image)
        loss = ce_loss(seg_logits, seg_target) + bce_loss(skl_logits, skl_target)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        count += 1
    return total_loss / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description='Train SegElegans reproduction on PNG images + instance masks + instance centerlines.')
    parser.add_argument('--train-root', default='E:/03_TestData/LifespanData/DataTest/ISDataset/patch/train')
    parser.add_argument('--val-root', default='E:/03_TestData/LifespanData/DataTest/ISDataset/patch/valid')
    parser.add_argument('--out-dir', default='J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/experiments/runs/C4_segelegans_150ep')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--crop-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit-train', type=int, default=0)
    parser.add_argument('--limit-val', type=int, default=0)
    parser.add_argument('--resume-from', default=None)
    parser.add_argument('--init-from', default=None, help='Load model weights only for a new fine-tuning run.')
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')

    train_ds = SegElegansDataset(args.train_root, crop_size=args.crop_size, train=True, limit=args.limit_train)
    val_ds = SegElegansDataset(args.val_root, crop_size=args.crop_size, train=False, limit=args.limit_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = UNet(n_channels=1, n_classes1=4, n_classes2=1, bilinear=True).to(device)
    if args.resume_from and args.init_from:
        raise ValueError('Use only one of --resume-from and --init-from')
    weight_source = args.init_from or args.resume_from
    if weight_source:
        state = torch.load(weight_source, map_location=device)
        model.load_state_dict(state['model'] if isinstance(state, dict) and 'model' in state else state)
        print(f'initialized_from={weight_source}', flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()

    metrics_path = out_dir / 'metrics.csv'
    with (out_dir / 'finetune_config.json').open('w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    best_score = -1.0
    with metrics_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'val_loss', 'val_seg_acc', 'val_skl_dice', 'score'])
        writer.writeheader()
        for epoch in range(args.epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, device, ce_loss, bce_loss)
            val_metrics = evaluate(model, val_loader, device, ce_loss, bce_loss)
            score = 0.4 * val_metrics['val_seg_acc'] + 0.6 * val_metrics['val_skl_dice']
            row = {'epoch': epoch, 'train_loss': train_loss, 'score': score, **val_metrics}
            writer.writerow(row)
            f.flush()
            print(row, flush=True)
            ckpt = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'score': score}
            if score > best_score:
                best_score = score
                torch.save(ckpt, out_dir / 'best_model.pth')
            if (epoch + 1) % 10 == 0:
                torch.save(ckpt, out_dir / f'epoch_{epoch}.pth')


if __name__ == '__main__':
    main()
