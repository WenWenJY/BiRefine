import os,cv2,glob
from sklearn.feature_extraction.image import extract_patches_2d
import numpy as np
import tifffile


if __name__ == '__main__':
    # 数据集存放路径
    dataset_path = 'E:/03_TestData/LifespanData/DataTest/ISDataset/All/'
    save_path = 'E:/03_TestData/LifespanData/DataTest/ISDataset/patch/'
    image_tag = 'image'
    mask_tag = 'mask'
    centerline_tag = 'centerline'
    # boundary_tag = 'boundary'
    distance_tag = 'distance'

    # 获取数据集路径
    image_directory = os.path.join(dataset_path, image_tag)
    mask_directory = os.path.join(dataset_path, mask_tag)
    centerline_directory = os.path.join(dataset_path, centerline_tag)
    # boundary_directory = os.path.join(dataset_path, boundary_tag)
    distance_directory = os.path.join(dataset_path, distance_tag)
    image_names = sorted([image_name for image_name in os.listdir(image_directory)
                          if image_name.endswith((".png", ".tif", ".jpg"))])
    print(len(image_names))
    num = 0
    save_image_path = os.path.join(save_path, image_tag)
    save_mask_path = os.path.join(save_path, mask_tag)
    save_centerline_path = os.path.join(save_path, centerline_tag)
    # save_boundary_path = os.path.join(save_path, boundary_tag)
    save_distance_path = os.path.join(save_path, distance_tag)
    os.makedirs(save_image_path, exist_ok=True)
    os.makedirs(save_mask_path, exist_ok=True)
    os.makedirs(save_centerline_path, exist_ok=True)
    # os.makedirs(save_boundary_path, exist_ok=True)
    os.makedirs(save_distance_path, exist_ok=True)
    for image_name in image_names:
        # 读取图像
        image_path = os.path.join(image_directory, image_name)
        mask_path = os.path.join(mask_directory, image_name)
        centerline_path = os.path.join(centerline_directory, image_name)
        # boundary_path = os.path.join(boundary_directory, image_name)
        distance_path = os.path.join(distance_directory, image_name)
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        centerline = cv2.imread(centerline_path, cv2.IMREAD_GRAYSCALE)
        # boundary = cv2.imread(boundary_path, cv2.IMREAD_GRAYSCALE)
        distance = tifffile.imread(distance_path)

        # 切割patch
        if image.shape[0] == 6680:
            max_patches = 1000
        else:
            max_patches = 100
        patch_size = (256, 256)
        seed = 42
        image_patches = extract_patches_2d(image, patch_size, max_patches=max_patches, random_state=seed)
        mask_patches = extract_patches_2d(mask, patch_size, max_patches=max_patches, random_state=seed)
        centerline_patches = extract_patches_2d(centerline, patch_size, max_patches=max_patches, random_state=seed)
        # boundary_patches = extract_patches_2d(boundary, patch_size, max_patches=max_patches, random_state=seed)
        distance_patches = extract_patches_2d(distance, patch_size, max_patches=max_patches, random_state=seed)
        print(len(image_patches))
        num_count = 0
        number = 0
        for i in range(len(image_patches)):
            if num_count / (number + 0.00001) < 0.8:
                if mask_patches[i].max() > 0:
                    temp = mask_patches[i].copy()
                    label_unique = np.unique(temp)
                    new_label = 0
                    mask_patches_temp = mask_patches[i].clone()
                    centerline_patches_temp = centerline_patches[i].clone()
                    # boundary_patches_temp = boundary_patches[i].clone()
                    for ilabel in label_unique:
                        if ilabel != 0:
                            new_label = new_label + 1
                            mask_patches_temp[mask_patches_temp == ilabel] = new_label
                            centerline_patches_temp[centerline_patches_temp == ilabel] = new_label
                            # boundary_patches_temp[boundary_patches_temp == ilabel] = new_label
                    cv2.imwrite(os.path.join(save_image_path, str(num) + '_' + image_name), image_patches[i])
                    cv2.imwrite(os.path.join(save_mask_path, str(num) + '_' + image_name), mask_patches_temp)
                    cv2.imwrite(os.path.join(save_centerline_path, str(num) + '_' + image_name),
                                centerline_patches_temp)
                    # cv2.imwrite(os.path.join(save_boundary_path, str(num) + '_' + image_name),
                    #             boundary_patches_temp)
                    tifffile.imwrite(os.path.join(save_distance_path, str(num) + '_' + image_name),
                                     np.float32(distance_patches[i]))
                    number = number + 1
                    num = num + 1
            else:
                if mask_patches[i].max() > 0:
                    temp = mask_patches[i].copy()
                    label_unique = np.unique(temp)
                    new_label = 0
                    mask_patches_temp = mask_patches[i].clone()
                    centerline_patches_temp = centerline_patches[i].clone()
                    # boundary_patches_temp = boundary_patches[i].clone()
                    for ilabel in label_unique:
                        if ilabel != 0:
                            new_label = new_label + 1
                            mask_patches_temp[mask_patches_temp == ilabel] = new_label
                            centerline_patches_temp[centerline_patches_temp == ilabel] = new_label
                            # boundary_patches_temp[boundary_patches_temp == ilabel] = new_label
                else:
                    mask_patches_temp = mask_patches[i].clone()
                    centerline_patches_temp = centerline_patches[i].clone()
                    # boundary_patches_temp = boundary_patches[i].clone()
                cv2.imwrite(os.path.join(save_image_path, str(num) + '_' + image_name), image_patches[i])
                cv2.imwrite(os.path.join(save_mask_path, str(num) + '_' + image_name), mask_patches_temp)
                cv2.imwrite(os.path.join(save_centerline_path, str(num) + '_' + image_name),
                            centerline_patches_temp)
                # cv2.imwrite(os.path.join(save_boundary_path, str(num) + '_' + image_name),
                #             boundary_patches_temp)
                tifffile.imwrite(os.path.join(save_distance_path, str(num) + '_' + image_name),
                                 np.float32(distance_patches[i]))
                number = number + 1
                num = num + 1
            if mask_patches[i].max() > 0:
                num_count = num_count + 1
        print('有效标记占比：', str(num_count / number * 100), '%')
        print('当前数据集大小：', str(len(glob.glob(os.path.join(save_mask_path, '*.png')))))
