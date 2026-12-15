import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np

from .png_instance import list_image_names, read_gray, read_label


def rle_encode(mask: np.ndarray) -> Dict[str, Any]:
    pixels = np.asfortranarray(mask.astype(np.uint8)).reshape(-1, order="F")
    counts: List[int] = []
    last = 0
    run = 0
    for pix in pixels:
        if int(pix) == last:
            run += 1
        else:
            counts.append(run)
            run = 1
            last = int(pix)
    counts.append(run)
    return {"counts": counts, "size": list(mask.shape)}


def convert_to_coco(root: str, out_json: str, image_dir: str = "images", mask_dir: str = "masks", limit: int = 0) -> None:
    images = []
    annotations = []
    ann_id = 1
    names = list_image_names(os.path.join(root, image_dir))
    if limit > 0:
        names = names[:limit]
    for image_id, name in enumerate(names, start=1):
        image = read_gray(os.path.join(root, image_dir, name))
        label = read_label(os.path.join(root, mask_dir, name))
        h, w = image.shape
        images.append({"id": image_id, "file_name": name, "height": h, "width": w})
        for instance_id in np.unique(label):
            if instance_id == 0:
                continue
            mask = label == instance_id
            ys, xs = np.where(mask)
            if ys.size == 0:
                continue
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": int(mask.sum()),
                    "iscrowd": 0,
                    "segmentation": rle_encode(mask),
                }
            )
            ann_id += 1
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "images": images,
                "annotations": annotations,
                "categories": [{"id": 1, "name": "worm"}],
            },
            f,
            ensure_ascii=False,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export integer instance PNG labels to COCO JSON for Mask R-CNN/Detectron2.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--image-dir", default="images")
    parser.add_argument("--mask-dir", default="masks")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    convert_to_coco(args.root, args.out_json, args.image_dir, args.mask_dir, args.limit)


if __name__ == "__main__":
    main()
