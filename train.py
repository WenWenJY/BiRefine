import os, csv
import torch
import torch.nn.functional as F
import logging
import pprint
from tqdm import tqdm
import numpy as np
from pathlib import Path
from torch.optim import lr_scheduler
from scipy.ndimage import distance_transform_edt
from config import Config
from dataloader import build_dataloader
from model import build_model
from solver import build_loss_centerline, build_loss_distanceMatrix, build_loss_segmentation, build_optimizer, \
    build_scheduler


def to_4d(x):
    if x.dim() == 2:
        return x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        return x.unsqueeze(1)
    return x


def skeleton_f_measure(pred_prob: np.ndarray, gt_binary: np.ndarray, tolerance=3, num_thresh=100):
    # 1. 转换为布尔值，加快后续运算速度
    gt_binary_bool = gt_binary > 0
    total_g = gt_binary_bool.sum()

    # 如果 GT 中没有任何前景像素，直接返回 0
    if total_g == 0:
        return 0.0

    # 2. 提取不变量：距离变换与容忍度掩码只需计算一次
    gt_dist = distance_transform_edt(~gt_binary_bool)
    gt_tol_mask = (gt_dist <= tolerance).ravel()

    # 展平预测图，用于后续矩阵广播
    pred_prob_flat = np.clip(pred_prob, 0.0, 1.0).ravel()

    # 3. 核心加速：使用 Numpy 广播替代 for 循环
    thresholds = np.linspace(0.0, 1.0, num_thresh).reshape(num_thresh, 1)
    pred_bin_matrix = pred_prob_flat > thresholds

    # 4. 沿特征维度(axis=1)统一求和，避免在 Python 层面上循环 sum
    total_p = pred_bin_matrix.sum(axis=1)
    tp = (pred_bin_matrix & gt_tol_mask).sum(axis=1)

    # 5. 向量化计算所有的 Precision, Recall 和 F-measure
    p = tp / (total_p + 1e-8)
    r = np.minimum(tp / (total_g + 1e-8), 1.0)
    f = 2 * p * r / (p + r + 1e-8)

    return float(np.max(f))


def seg_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray):
    pred = pred_bin.astype(bool)
    gt = gt_bin.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    smooth = 1e-8

    # 已修复 Dice 公式，补充上了 fn 参与分母计算
    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    prec = (tp + smooth) / (tp + fp + smooth)
    rec = (tp + smooth) / (tp + fn + smooth)
    f1 = (2 * prec * rec + smooth) / (prec + rec + smooth)

    return dice, iou, prec, rec, f1


def hd95(pred_bin: np.ndarray, gt_bin: np.ndarray):
    """使用 EDT (距离变换) 加速 HD95 计算，彻底消除 for 循环瓶颈"""
    pred_bool = pred_bin > 0
    gt_bool = gt_bin > 0

    if not pred_bool.any() or not gt_bool.any():
        return 999.0

    # 计算图像中每个像素到最近前景（预测/真实）像素的距离
    dist_to_pred = distance_transform_edt(~pred_bool)
    dist_to_gt = distance_transform_edt(~gt_bool)

    # 提取预测掩码上所有点到 GT 的距离，以及 GT 掩码上所有点到预测的距离
    dists_p2g = dist_to_gt[pred_bool]
    dists_g2p = dist_to_pred[gt_bool]

    # 拼接所有的最短距离，计算 95 分位数
    all_dists = np.concatenate([dists_p2g, dists_g2p])
    return float(np.percentile(all_dists, 95))


def dist_metrics(pred_dist: np.ndarray, gt_dist: np.ndarray):
    mse = np.mean((pred_dist - gt_dist) ** 2)
    mae = np.mean(np.abs(pred_dist - gt_dist))
    return mse, mae


class PrettyLog:
    def __init__(self, obj):
        self.obj = obj

    def __repr__(self):
        return pprint.pformat(self.obj)


def write_result(cfg, best_ep, maxF, dice=None, hd95_val=None, mse=None):
    csv_file = "result_summary.csv"
    header = ["ModelName", "loss_stage", "best_epoch", "Max-F", "Seg-Dice", "HD95", "Dist-MSE"]
    row = [cfg.modelName, cfg.loss_stage, best_ep, round(maxF, 4),
           round(dice, 4) if dice else "-",
           round(hd95_val, 2) if hd95_val else "-",
           round(mse, 6) if mse else "-"]
    file_exists = os.path.exists(csv_file)
    with open(csv_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.device
        self.train_loader, self.val_loader = build_dataloader(cfg)
        self.model = build_model(cfg)
        self.loss_cl = build_loss_centerline(cfg)
        self.loss_dist = build_loss_distanceMatrix()
        self.loss_seg = build_loss_segmentation()
        self.opt = build_optimizer(cfg, self.model)
        self.sch = build_scheduler(cfg, self.opt)
        self.save_dir = Path(cfg.saverPath)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=str(self.save_dir / "log.txt"), level=logging.INFO, format="%(message)s")
        if cfg.modelLoadPath is not None:
            load_info = self.model.load_state_dict(torch.load(cfg.modelLoadPath, map_location=self.device))
            print(f"加载预训练权重: {cfg.modelLoadPath}, {load_info}")
        else:
            print("从头训练")
        logging.info(PrettyLog(cfg))
        # 强制模型全程float32，彻底解决后续推理时mobile-unet权重变成float16的问题
        self.model.float()

    def train_one_epoch(self, epoch):
        self.model.train()
        name = self.cfg.modelName
        if name in ["unet_att", "unet_att_light"]:
            for img, cl, cl128, cl64, cl32 in tqdm(self.train_loader, desc="Training"):
                img, cl, cl128, cl64, cl32 = img.to(self.device), cl.to(self.device), cl128.to(self.device), cl64.to(
                    self.device), cl32.to(self.device)
                self.opt.zero_grad()
                pred_cl, p128, p64, p32 = self.model(img)
                pred_cl = to_4d(pred_cl)
                p128 = to_4d(p128)
                p64 = to_4d(p64)
                p32 = to_4d(p32)
                dl, bl = self.loss_cl(pred_cl, cl)
                d128, b128 = self.loss_cl(p128, cl128)
                d64, b64 = self.loss_cl(p64, cl64)
                d32, b32 = self.loss_cl(p32, cl32)
                total = 0.5 * (dl + bl) + 0.3 * (d128 + b128) + 0.15 * (d64 + b64) + 0.05 * (d32 + b32)
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10)
                self.opt.step()
        elif name in ["unet_att_light_seg"]:
            for img, seg, seg128, seg64, seg32 in tqdm(self.train_loader, desc="Training"):
                img = img.to(self.device)
                seg, seg128, seg64, seg32 = seg.to(self.device), seg128.to(self.device), seg64.to(
                    self.device), seg32.to(self.device)
                self.opt.zero_grad()
                pred_seg, s128, s64, s32 = self.model(img)
                ds, bs = self.loss_seg(pred_seg, seg)
                ds128, bs128 = self.loss_seg(to_4d(s128), seg128)
                ds64, bs64 = self.loss_seg(to_4d(s64), seg64)
                ds32, bs32 = self.loss_seg(to_4d(s32), seg32)
                seg_total = 0.5 * (ds + bs) + 0.3 * (ds128 + bs128) + 0.15 * (ds64 + bs64) + 0.05 * (ds32 + bs32)
                loss = 0.4 * seg_total
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10)
                self.opt.step()

        elif name in ["unet_att_twostreamseg", "unet_att_twostreamseg_light", "mobile_unet_twostreamseg", "unet_att_twostreamseg_light_joint", "unet_att_twostreamseg_birefine"]:
            for img, cl, cl128, cl64, cl32, seg, seg128, seg64, seg32 in tqdm(self.train_loader, desc="Training"):
                img = img.to(self.device)
                cl, cl128, cl64, cl32 = cl.to(self.device), cl128.to(self.device), cl64.to(self.device), cl32.to(
                    self.device)
                seg, seg128, seg64, seg32 = seg.to(self.device), seg128.to(self.device), seg64.to(
                    self.device), seg32.to(self.device)
                self.opt.zero_grad()
                pred_seg, s128, s64, s32, pred_cl, c128, c64, c32 = self.model(img)
                dc, bc = self.loss_cl(pred_cl, cl)
                dc128, bc128 = self.loss_cl(to_4d(c128), cl128)
                dc64, bc64 = self.loss_cl(to_4d(c64), cl64)
                dc32, bc32 = self.loss_cl(to_4d(c32), cl32)
                cl_total = 0.5 * (dc + bc) + 0.3 * (dc128 + bc128) + 0.15 * (dc64 + bc64) + 0.05 * (dc32 + bc32)
                ds, bs = self.loss_seg(pred_seg, seg)
                ds128, bs128 = self.loss_seg(to_4d(s128), seg128)
                ds64, bs64 = self.loss_seg(to_4d(s64), seg64)
                ds32, bs32 = self.loss_seg(to_4d(s32), seg32)
                seg_total = 0.5 * (ds + bs) + 0.3 * (ds128 + bs128) + 0.15 * (ds64 + bs64) + 0.05 * (ds32 + bs32)
                loss = 0.6 * cl_total + 0.4 * seg_total
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10)
                self.opt.step()

        elif name in ["unet_att_twostream", "unet_att_twostream_light", "mobile_unet_twostream", "unet_att_twostream_light_joint"]:
            for img, cl, cl128, cl64, cl32, dist, d128, d64, d32 in tqdm(self.train_loader, desc="Training"):
                img = img.to(self.device)
                cl, cl128, cl64, cl32 = cl.to(self.device), cl128.to(self.device), cl64.to(self.device), cl32.to(
                    self.device)
                dist, d128, d64, d32 = dist.to(self.device), d128.to(self.device), d64.to(self.device), d32.to(
                    self.device)
                self.opt.zero_grad()
                pred_dist, pd128, pd64, pd32, pred_cl, c128, c64, c32 = self.model(img)
                dc, bc = self.loss_cl(pred_cl, cl, dist)
                dc128, bc128 = self.loss_cl(to_4d(c128), cl128, d128)
                dc64, bc64 = self.loss_cl(to_4d(c64), cl64, d64)
                dc32, bc32 = self.loss_cl(to_4d(c32), cl32, d32)
                cl_total = 0.5 * (dc + bc) + 0.3 * (dc128 + bc128) + 0.15 * (dc64 + bc64) + 0.05 * (dc32 + bc32)
                m = self.loss_dist(pred_dist, dist)
                m128 = self.loss_dist(to_4d(pd128), d128)
                m64 = self.loss_dist(to_4d(pd64), d64)
                m32 = self.loss_dist(to_4d(pd32), d32)
                dist_total = 0.5 * m + 0.3 * m128 + 0.15 * m64 + 0.05 * m32
                loss = 0.6 * cl_total + 0.4 * dist_total
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10)
                self.opt.step()

    def val_epoch(self):
        self.model.eval()
        name = self.cfg.modelName
        cl_f_list = []
        seg_dice_list = []
        seg_iou_list = []
        seg_prec_list = []
        seg_rec_list = []
        seg_f1_list = []
        seg_hd95_list = []
        dist_mse_list = []

        with torch.no_grad():
            if name in ["unet_att", "unet_att_light"]:
                for img, cl, _, _, _ in tqdm(self.val_loader, desc="Validation"):
                    img, cl = img.to(self.device), cl.to(self.device)
                    pred_cl, _, _, _ = self.model(img)
                    pred_cl = to_4d(pred_cl)
                    pred_cl_prob = torch.sigmoid(pred_cl).squeeze(1).cpu().numpy()
                    cl_gt_np = cl.squeeze(1).cpu().numpy()
                    for i in range(pred_cl_prob.shape[0]):
                        cl_f_list.append(skeleton_f_measure(pred_cl_prob[i], cl_gt_np[i]))

            elif name in ["unet_att_light_seg"]:
                for img, seg, seg128, seg64, seg32 in tqdm(self.val_loader, desc="Validation"):
                    img = img.to(self.device)
                    pred_seg, s128, s64, s32 = self.model(img)
                    seg_prob = torch.sigmoid(pred_seg).squeeze(1).cpu().numpy()
                    seg_gt_bin = seg.squeeze(1).cpu().numpy().astype(np.uint8)
                    seg_pred_bin = (seg_prob > 0.5).astype(np.uint8)

                    for i in range(seg_pred_bin.shape[0]):
                        dice, iou, prec, rec, f1 = seg_metrics(seg_pred_bin[i], seg_gt_bin[i])
                        hd = hd95(seg_pred_bin[i], seg_gt_bin[i])
                        seg_dice_list.append(dice)
                        seg_iou_list.append(iou)
                        seg_prec_list.append(prec)
                        seg_rec_list.append(rec)
                        seg_f1_list.append(f1)
                        seg_hd95_list.append(hd)

            elif name in ["unet_att_twostreamseg", "unet_att_twostreamseg_light", "mobile_unet_twostreamseg", "unet_att_twostreamseg_light_joint", "unet_att_twostreamseg_birefine"]:
                for img, cl, cl128, cl64, cl32, seg, seg128, seg64, seg32 in tqdm(self.val_loader, desc="Validation"):
                    img = img.to(self.device)
                    cl = cl.to(self.device)
                    pred_seg, s128, s64, s32, pred_cl, c128, c64, c32 = self.model(img)

                    pred_cl_prob = torch.sigmoid(pred_cl).squeeze(1).cpu().numpy()
                    cl_gt_np = cl.squeeze(1).cpu().numpy()

                    seg_prob = torch.sigmoid(pred_seg).squeeze(1).cpu().numpy()
                    seg_gt_bin = seg.squeeze(1).cpu().numpy().astype(np.uint8)
                    seg_pred_bin = (seg_prob > 0.5).astype(np.uint8)

                    for i in range(pred_cl_prob.shape[0]):
                        cl_f_list.append(skeleton_f_measure(pred_cl_prob[i], cl_gt_np[i]))
                        dice, iou, prec, rec, f1 = seg_metrics(seg_pred_bin[i], seg_gt_bin[i])
                        hd = hd95(seg_pred_bin[i], seg_gt_bin[i])

                        seg_dice_list.append(dice)
                        seg_iou_list.append(iou)
                        seg_prec_list.append(prec)
                        seg_rec_list.append(rec)
                        seg_f1_list.append(f1)
                        seg_hd95_list.append(hd)

            elif name in ["unet_att_twostream", "unet_att_twostream_light", "mobile_unet_twostream", "unet_att_twostream_light_joint"]:
                for img, cl, _, _, _, dist, _, _, _ in tqdm(self.val_loader, desc="Validation"):
                    img = img.to(self.device)
                    cl = cl.to(self.device)
                    dist_gt = dist.to(self.device)
                    pred_dist, _, _, _, pred_cl, _, _, _ = self.model(img)

                    pred_cl_prob = torch.sigmoid(pred_cl).squeeze(1).cpu().numpy()
                    cl_gt_np = cl.squeeze(1).cpu().numpy()

                    pred_dist_np = pred_dist.squeeze(1).cpu().numpy()
                    dist_gt_np = dist_gt.squeeze(1).cpu().numpy()

                    for i in range(pred_cl_prob.shape[0]):
                        cl_f_list.append(skeleton_f_measure(pred_cl_prob[i], cl_gt_np[i]))
                        mse, _ = dist_metrics(pred_dist_np[i], dist_gt_np[i])
                        dist_mse_list.append(mse)

        avg_cl_f = float(np.mean(cl_f_list))
        total_score = avg_cl_f
        avg_dice, avg_hd95, avg_mse = None, None, None

        print("=" * 60)
        print(f"【中心线平均Max-F(3px)】: {avg_cl_f:.4f}")

        if name in ["unet_att_light_seg", "unet_att_twostreamseg", "unet_att_twostreamseg_light", "mobile_unet_twostreamseg", "unet_att_twostreamseg_light_joint", "unet_att_twostreamseg_birefine"]:
            avg_dice = np.mean(seg_dice_list)
            avg_iou = np.mean(seg_iou_list)
            avg_prec = np.mean(seg_prec_list)
            avg_rec = np.mean(seg_rec_list)
            avg_f1 = np.mean(seg_f1_list)

            # 安全过滤 HD95 的惩罚值 999.0
            valid_hd95 = [x for x in seg_hd95_list if x != 999.0]
            avg_hd95 = np.mean(valid_hd95) if len(valid_hd95) > 0 else 999.0

            print(f"Dice: {avg_dice:.4f} | IoU: {avg_iou:.4f}")
            print(f"Precision: {avg_prec:.4f} | Recall: {avg_rec:.4f} | F1: {avg_f1:.4f}")
            print(f"HD95(像素): {avg_hd95:.2f}")
            total_score = avg_cl_f * 0.6 + avg_dice * 0.4

        elif name in ["unet_att_twostream", "unet_att_twostream_light", "mobile_unet_twostream", "unet_att_twostream_light_joint"]:
            avg_mse = np.mean(dist_mse_list)
            print(f"距离图回归平均MSE: {avg_mse:.6f}")
            score_cl = avg_cl_f
            score_dist = max(0.0, 1.0 - avg_mse / 30.0)
            total_score = 0.6 * score_cl + 0.4 * score_dist

        print("=" * 60)
        return avg_cl_f, total_score, avg_dice, avg_hd95, avg_mse

    def run(self):
        best_total = -999.0
        best_ep = 0
        best_maxF = 0.0
        best_dice, best_hd95, best_mse = None, None, None
        logging.info(PrettyLog(self.cfg))

        for epoch in range(self.cfg.maxEpoch):
            print(f"\n==== Epoch {epoch} / {self.cfg.maxEpoch} ====")
            self.train_one_epoch(epoch)
            avg_cl_f, total_score, avg_dice, avg_hd95, avg_mse = self.val_epoch()
            current_lr = self.opt.param_groups[0]["lr"]
            print(f"Epoch:{epoch} | CL_F={avg_cl_f:.4f} TotalScore={total_score:.4f} LR={current_lr:.8f}")

            if total_score > best_total:
                best_total = total_score
                best_ep = epoch
                best_maxF = avg_cl_f
                best_dice = avg_dice
                best_hd95 = avg_hd95
                best_mse = avg_mse
                best_path = self.save_dir / "best_model.pth"
                torch.save(self.model.state_dict(), best_path)
                print(f"保存最优模型，综合得分: {best_total:.4f}")

            if (epoch + 1) % 5 == 0:
                ckpt_path = self.save_dir / f"epoch_{epoch}_model.pth"
                torch.save(self.model.state_dict(), ckpt_path)

            if isinstance(self.sch, lr_scheduler.ReduceLROnPlateau):
                self.sch.step(total_score)
            else:
                self.sch.step()

        write_result(self.cfg, best_ep, best_maxF, best_dice, best_hd95, best_mse)
        print(f"\n训练完成！最优Epoch:{best_ep}, Max-F:{best_maxF:.4f}, 综合分数:{best_total:.4f}")


if __name__ == "__main__":
    cfg = Config()
    trainer = Trainer(cfg)
    trainer.run()
