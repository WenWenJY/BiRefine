import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


IMAGE_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")


@dataclass
class InstanceSample:
    name: str
    image: np.ndarray
    mask_instance: np.ndarray
    centerline_instance: np.ndarray

    @property
    def mask_binary(self) -> np.ndarray:
        return self.mask_instance > 0

    @property
    def centerline_binary(self) -> np.ndarray:
        return self.centerline_instance > 0


def list_image_names(image_dir: str) -> List[str]:
    return sorted(name for name in os.listdir(image_dir) if name.lower().endswith(IMAGE_EXTS))


def read_gray(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def read_label(path: str) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.int32, copy=False)


def write_label_png(path: str, label: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    label = np.asarray(label)
    if label.max(initial=0) > 255:
        Image.fromarray(label.astype(np.uint16)).save(path)
    else:
        Image.fromarray(label.astype(np.uint8)).save(path)


def relabel_sequential(label: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    out = np.zeros_like(label, dtype=np.int32)
    mapping: Dict[int, int] = {}
    next_id = 1
    for old_id in np.unique(label):
        old_id = int(old_id)
        if old_id == 0:
            continue
        mapping[old_id] = next_id
        out[label == old_id] = next_id
        next_id += 1
    return out, mapping


def load_sample(root: str, name: str, image_dir: str = "images", mask_dir: str = "masks", centerline_dir: str = "centerlines") -> InstanceSample:
    return InstanceSample(
        name=name,
        image=read_gray(os.path.join(root, image_dir, name)),
        mask_instance=read_label(os.path.join(root, mask_dir, name)),
        centerline_instance=read_label(os.path.join(root, centerline_dir, name)),
    )
