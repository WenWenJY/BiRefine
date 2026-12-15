import os, cv2, glob
import numpy as np
import tifffile
from sklearn.feature_extraction.image import extract_patches_2d
import random


def make_all_dirs(base_out):
    dirs = [
        os.path.join(base_out, "train/images"),
        os.path.join(base_out, "train/masks"),
        os.path.join(base_out, "train/maps"),
        os.path.join(base_out, "train/centerlines"),
        os.path.join(base_out, "valid/images"),
        os.path.join(base_out, "valid/masks"),
        os.path.join(base_out, "valid/maps"),
        os.path.join(base_out, "valid/centerlines"),
        os.path.join(base_out, "test/images"),
        os.path.join(base_out, "test/masks"),
        os.path.join(base_out, "test/maps"),
        os.path.join(base_out, "test/centerlines"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


if __name__ == '__main__':
    # ----------------配置参数----------------
    # dataset_path = 'E:/03_TestData/LifespanData/DataTest/ISDataset/20260811_worm/'
    # save_split_root = 'E:/03_TestData/LifespanData/DataTest/ISDataset/20260811_worm/patch_split/'
    dataset_path = '../BiRefine_Dataset/touchingWorm/'
    save_split_root = '../BiRefine_Dataset/touchingWorm/corp_split/'
    image_tag = 'images'
    mask_tag = 'masks'
    centerline_tag = 'centerlines'
    distance_tag = 'maps'

    train_ratio = 0.8
    val_ratio = 0.1
    test_ratio = 0.1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    patch_size = (256, 256)
    max_patches = 5
    seed = 42
    random.seed(seed)
    np.random.seed(seed)

    image_directory = os.path.join(dataset_path, image_tag)
    mask_directory = os.path.join(dataset_path, mask_tag)
    centerline_directory = os.path.join(dataset_path, centerline_tag)
    distance_directory = os.path.join(dataset_path, distance_tag)

    image_names = sorted([image_name for image_name in os.listdir(image_directory)
                          if image_name.endswith((".png", ".tif", ".jpg"))])
    print(f"总共原图数量:{len(image_names)}")
    make_all_dirs(save_split_root)

    # 全局patch序号
    num = 0
    for image_name in image_names:
        image_path = os.path.join(image_directory, image_name)
        mask_path = os.path.join(mask_directory, image_name)
        centerline_path = os.path.join(centerline_directory, image_name)
        distance_path = os.path.join(distance_directory, image_name)

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        centerline = cv2.imread(centerline_path, cv2.IMREAD_GRAYSCALE)
        distance = tifffile.imread(distance_path)

        # 提取patches
        image_patches = extract_patches_2d(image, patch_size, max_patches=max_patches, random_state=seed)
        mask_patches = extract_patches_2d(mask, patch_size, max_patches=max_patches, random_state=seed)
        centerline_patches = extract_patches_2d(centerline, patch_size, max_patches=max_patches, random_state=seed)
        distance_patches = extract_patches_2d(distance, patch_size, max_patches=max_patches, random_state=seed)

        num_count = 0
        number = 0

        for i in range(len(image_patches)):
            patch_img = image_patches[i]
            patch_msk = mask_patches[i]
            patch_cl = centerline_patches[i]
            patch_dist = distance_patches[i]

            # 实例重新编号逻辑和原来保持一致
            if (num_count / (number + 0.00001) < 0.8) and (i > 5):
                if patch_msk.max() > 0:
                    temp = patch_msk.copy()
                    label_unique = np.unique(temp)
                    new_label = 0
                    mask_patches_temp = patch_msk.copy()
                    centerline_patches_temp = patch_cl.copy()
                    for ilabel in label_unique:
                        if ilabel != 0:
                            new_label += 1
                            mask_patches_temp[mask_patches_temp == ilabel] = new_label
                            centerline_patches_temp[centerline_patches_temp == ilabel] = new_label
                else:
                    mask_patches_temp = patch_msk.copy()
                    centerline_patches_temp = patch_cl.copy()
            else:
                if patch_msk.max() > 0:
                    temp = patch_msk.copy()
                    label_unique = np.unique(temp)
                    new_label = 0
                    mask_patches_temp = patch_msk.copy()
                    centerline_patches_temp = patch_cl.copy()
                    for ilabel in label_unique:
                        if ilabel != 0:
                            new_label += 1
                            mask_patches_temp[mask_patches_temp == ilabel] = new_label
                            centerline_patches_temp[centerline_patches_temp == ilabel] = new_label
                else:
                    mask_patches_temp = patch_msk.copy()
                    centerline_patches_temp = patch_cl.copy()

            # 判断当前patch划分到哪个子集
            r = random.random()
            if r < train_ratio:
                subset = "train"
            elif r < train_ratio + val_ratio:
                subset = "valid"
            else:
                subset = "test"

            save_img_dir = os.path.join(save_split_root, subset, "images")
            save_msk_dir = os.path.join(save_split_root, subset, "masks")
            save_cl_dir = os.path.join(save_split_root, subset, "centerlines")
            save_dist_dir = os.path.join(save_split_root, subset, "maps")

            save_filename = f"{num}_{image_name}"

            cv2.imwrite(os.path.join(save_img_dir, save_filename), np.uint8(patch_img))
            cv2.imwrite(os.path.join(save_msk_dir, save_filename), np.uint8(mask_patches_temp))
            cv2.imwrite(os.path.join(save_cl_dir, save_filename), np.uint8(centerline_patches_temp))
            tifffile.imwrite(os.path.join(save_dist_dir, save_filename), np.float32(patch_dist))

            number += 1
            num += 1
            if patch_msk.max() > 0:
                num_count += 1

        if number > 0:
            print(f"{image_name} 有效标记占比: {num_count / number * 100:.2f}%")
        print(f"目前总共生成patch数量: {num}\n")

    print("全部处理完成！")