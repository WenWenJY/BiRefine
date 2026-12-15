import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random
import tifffile

def random_aug(img_list):
    h_flip = random.random() > 0.5
    v_flip = random.random() > 0.5
    rot = random.randint(-15, 15)
    out = []
    for arr in img_list:
        if h_flip:
            arr = cv2.flip(arr, 1)
        if v_flip:
            arr = cv2.flip(arr, 0)
        h, w = arr.shape
        M = cv2.getRotationMatrix2D((w // 2, h // 2), rot, 1.0)
        arr = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_NEAREST)
        out.append(arr)
    return out

# 单分支：image + centerline
class DatasetSingleSeg(Dataset):
    def __init__(self, root, is_train=True):
        self.is_train = is_train
        self.img_dir = os.path.join(root, "images")
        self.seg_dir = os.path.join(root, "masks")
        self.names = sorted(os.listdir(self.img_dir))
        self.eps = 1e-6

    def __getitem__(self, idx):
        name = self.names[idx]
        img = cv2.imread(os.path.join(self.img_dir, name), 0).astype(np.float32)
        img = img / (np.max(img) + self.eps)
        seg = cv2.imread(os.path.join(self.seg_dir, name), 0).astype(np.float32)
        seg[seg > 0] = 1
        if self.is_train:
            img, seg = random_aug([img, seg])
        seg128 = cv2.resize(seg, (128, 128), cv2.INTER_NEAREST)
        seg64 = cv2.resize(seg, (64, 64), cv2.INTER_NEAREST)
        seg32 = cv2.resize(seg, (32, 32), cv2.INTER_NEAREST)
        img = torch.from_numpy(img).unsqueeze(0)
        seg = torch.from_numpy(seg).unsqueeze(0)
        seg128 = torch.from_numpy(seg128).unsqueeze(0)
        seg64 = torch.from_numpy(seg64).unsqueeze(0)
        seg32 = torch.from_numpy(seg32).unsqueeze(0)
        return img, seg, seg128, seg64, seg32

    def __len__(self):
        return len(self.names)

# 单分支：image + centerline
class DatasetSingle(Dataset):
    def __init__(self, root, is_train=True):
        self.is_train = is_train
        self.img_dir = os.path.join(root, "images")
        self.cl_dir = os.path.join(root, "centerlines")
        self.names = sorted(os.listdir(self.img_dir))
        self.eps = 1e-6

    def __getitem__(self, idx):
        name = self.names[idx]
        img = cv2.imread(os.path.join(self.img_dir, name), 0).astype(np.float32)
        img = img / (np.max(img) + self.eps)
        cl = cv2.imread(os.path.join(self.cl_dir, name), 0).astype(np.float32)
        cl[cl > 0] = 1
        if self.is_train:
            img, cl = random_aug([img, cl])
        cl128 = cv2.resize(cl, (128, 128), cv2.INTER_NEAREST)
        cl64 = cv2.resize(cl, (64, 64), cv2.INTER_NEAREST)
        cl32 = cv2.resize(cl, (32, 32), cv2.INTER_NEAREST)
        img = torch.from_numpy(img).unsqueeze(0)
        cl = torch.from_numpy(cl).unsqueeze(0)
        cl128 = torch.from_numpy(cl128).unsqueeze(0)
        cl64 = torch.from_numpy(cl64).unsqueeze(0)
        cl32 = torch.from_numpy(cl32).unsqueeze(0)
        return img, cl, cl128, cl64, cl32

    def __len__(self):
        return len(self.names)

# 分割双分支：image + centerline + seg
class DatasetSegTwoStream(Dataset):
    def __init__(self, root, is_train=True):
        self.is_train = is_train
        self.img_dir = os.path.join(root, "images")
        self.cl_dir = os.path.join(root, "centerlines")
        self.seg_dir = os.path.join(root, "masks")
        self.names = sorted(os.listdir(self.img_dir))
        self.eps = 1e-6

    def __getitem__(self, idx):
        name = self.names[idx]
        img = cv2.imread(os.path.join(self.img_dir, name), 0).astype(np.float32)
        img = img / (np.max(img) + self.eps)
        cl = cv2.imread(os.path.join(self.cl_dir, name), 0).astype(np.float32)
        cl[cl > 0] = 1
        seg = cv2.imread(os.path.join(self.seg_dir, name), 0).astype(np.float32)
        seg[seg > 0] = 1
        if self.is_train:
            img, cl, seg = random_aug([img, cl, seg])
        cl128 = cv2.resize(cl, (128, 128), cv2.INTER_NEAREST)
        cl128[cl128 > 0] = 1
        cl64 = cv2.resize(cl, (64, 64), cv2.INTER_NEAREST)
        cl64[cl64 > 0] = 1
        cl32 = cv2.resize(cl, (32, 32), cv2.INTER_NEAREST)
        cl32[cl32 > 0] = 1
        seg128 = cv2.resize(seg, (128, 128), cv2.INTER_NEAREST)
        seg128[seg128 > 0] = 1
        seg64 = cv2.resize(seg, (64, 64), cv2.INTER_NEAREST)
        seg64[seg64 > 0] = 1
        seg32 = cv2.resize(seg, (32, 32), cv2.INTER_NEAREST)
        seg32[seg32 > 0] = 1
        img = torch.from_numpy(img).unsqueeze(0)
        cl = torch.from_numpy(cl).unsqueeze(0)
        cl128 = torch.from_numpy(cl128).unsqueeze(0)
        cl64 = torch.from_numpy(cl64).unsqueeze(0)
        cl32 = torch.from_numpy(cl32).unsqueeze(0)
        seg = torch.from_numpy(seg).unsqueeze(0)
        seg128 = torch.from_numpy(seg128).unsqueeze(0)
        seg64 = torch.from_numpy(seg64).unsqueeze(0)
        seg32 = torch.from_numpy(seg32).unsqueeze(0)
        return img, cl, cl128, cl64, cl32, seg, seg128, seg64, seg32

    def __len__(self):
        return len(self.names)

# 距离图双分支：image + centerline + dist（直接读取dist文件，不在线生成）
class DatasetDistTwoStream(Dataset):
    def __init__(self, root, is_train=True):
        self.is_train = is_train
        self.img_dir = os.path.join(root, "images")
        self.cl_dir = os.path.join(root, "centerlines")
        self.dist_dir = os.path.join(root, "maps")
        self.names = sorted(os.listdir(self.img_dir))
        self.eps = 1e-6

    def __getitem__(self, idx):
        name = self.names[idx]
        img = cv2.imread(os.path.join(self.img_dir, name), 0).astype(np.float32)
        img = img / (np.max(img) + self.eps)
        cl = cv2.imread(os.path.join(self.cl_dir, name), 0).astype(np.float32)
        cl[cl > 0] = 1
        dist = tifffile.imread(os.path.join(self.dist_dir, name)).astype(np.float32)
        dist = dist / (np.max(dist) + self.eps)
        if self.is_train:
            img, cl, dist = random_aug([img, cl, dist])
        cl128 = cv2.resize(cl, (128, 128), cv2.INTER_NEAREST)
        cl128[cl128 > 0] = 1
        cl64 = cv2.resize(cl, (64, 64), cv2.INTER_NEAREST)
        cl64[cl64 > 0] = 1
        cl32 = cv2.resize(cl, (32, 32), cv2.INTER_LINEAR)
        cl32[cl32 > 0] = 1
        dist128 = cv2.resize(dist, (128, 128), cv2.INTER_LINEAR)
        dist64 = cv2.resize(dist, (64, 64), cv2.INTER_LINEAR)
        dist32 = cv2.resize(dist, (32, 32), cv2.INTER_LINEAR)
        img = torch.from_numpy(img).unsqueeze(0)
        cl = torch.from_numpy(cl).unsqueeze(0)
        cl128 = torch.from_numpy(cl128).unsqueeze(0)
        cl64 = torch.from_numpy(cl64).unsqueeze(0)
        cl32 = torch.from_numpy(cl32).unsqueeze(0)
        dist = torch.from_numpy(dist).unsqueeze(0)
        dist128 = torch.from_numpy(dist128).unsqueeze(0)
        dist64 = torch.from_numpy(dist64).unsqueeze(0)
        dist32 = torch.from_numpy(dist32).unsqueeze(0)
        return img, cl, cl128, cl64, cl32, dist, dist128, dist64, dist32

    def __len__(self):
        return len(self.names)

def build_dataloader(cfg):
    name = cfg.modelName
    train_root = cfg.trainDataPath
    val_root = cfg.valDataPath
    if name in ["unet_att", "unet_att_light"]:
        train_ds = DatasetSingle(train_root, is_train=True)
        val_ds = DatasetSingle(val_root, is_train=False)
    if name in ["unet_att_light_seg"]:
        train_ds = DatasetSingleSeg(train_root, is_train=True)
        val_ds = DatasetSingleSeg(val_root, is_train=False)
    elif name in ["unet_att_twostreamseg", "unet_att_twostreamseg_light", "mobile_unet_twostreamseg", "unet_att_twostreamseg_light_joint", "unet_att_twostreamseg_birefine"]:
        train_ds = DatasetSegTwoStream(train_root, is_train=True)
        val_ds = DatasetSegTwoStream(val_root, is_train=False)
    elif name in ["unet_att_twostream", "unet_att_twostream_light", "mobile_unet_twostream", "unet_att_twostream_light_joint"]:
        train_ds = DatasetDistTwoStream(train_root, is_train=True)
        val_ds = DatasetDistTwoStream(val_root, is_train=False)
    else:
        raise NotImplementedError
    train_loader = DataLoader(train_ds, batch_size=cfg.batchSize, shuffle=True, num_workers=cfg.numWorkers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batchSize, shuffle=False, num_workers=cfg.numWorkers, pin_memory=True)
    return train_loader, val_loader
