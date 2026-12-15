import argparse
import os

import numpy as np
from skimage.morphology import medial_axis, skeletonize

from other_methods.common.png_instance import list_image_names, read_label, write_label_png


def skeletonize_instances(mask_label: np.ndarray, method: str = "skeletonize") -> np.ndarray:
    out = np.zeros_like(mask_label, dtype=np.int32)
    for instance_id in np.unique(mask_label):
        if instance_id == 0:
            continue
        mask = mask_label == instance_id
        if method == "medial_axis":
            skel = medial_axis(mask)
        elif method == "skeletonize":
            skel = skeletonize(mask)
        else:
            raise ValueError(f"Unknown method: {method}")
        out[skel] = int(instance_id)
    return out


def run_folder(root: str, out_dir: str, mask_dir: str = "masks", method: str = "skeletonize") -> None:
    source_dir = os.path.join(root, mask_dir)
    os.makedirs(out_dir, exist_ok=True)
    for name in list_image_names(source_dir):
        mask_label = read_label(os.path.join(source_dir, name))
        skel_label = skeletonize_instances(mask_label, method=method)
        write_label_png(os.path.join(out_dir, name), skel_label)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analytic instance skeleton baseline from instance masks.")
    parser.add_argument("--root", default="../../experiments/runs/E19_birefine_shape_topology_fromscratch_150ep/testforvisual_pred/")
    parser.add_argument("--out-dir", default="../../experiments/runs/A2_morph_skeleton_from_E5_E3_pred_mask/testforvisual/")
    parser.add_argument("--mask-dir", default="seg")
    parser.add_argument("--method", default="skeletonize", choices=["skeletonize", "medial_axis"])
    args = parser.parse_args()
    run_folder(args.root, args.out_dir, args.mask_dir, args.method)


if __name__ == "__main__":
    main()
