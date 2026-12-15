import cv2
import glob
import numpy as np
from natsort import natsorted
from scipy import ndimage
import tifffile


def compute_euclidean_distance_map(segmentation, centerline):
    # 转换为布尔数组（True为有效区域，False为背景）
    seg = np.array(segmentation, dtype=np.bool_)
    cen = np.array(centerline, dtype=np.bool_)

    # 计算每个像素到中心线的欧氏距离（中心线处为0，往外逐渐增大）
    dist_map = ndimage.distance_transform_edt(np.logical_not(cen))

    # 仅在实例区域内计算最大距离（避免背景干扰）
    seg_dist = dist_map[seg]
    if len(seg_dist) == 0:
        raise ValueError("实例区域内无有效像素！")
    map_max = np.max(seg_dist)

    # 归一化到0~1（中心线=0，实例边界=1）
    dist_map_normalized = dist_map / map_max

    # 反转数值：中心线=1，实例边界=0（核心修改）
    dist_map_reversed = 1 - dist_map_normalized

    # 处理实例外的区域：设为0（背景，可根据需求调整为1）
    dist_map_reversed[~seg] = 0

    # 强制确保中心线处的值为1（避免浮点误差）
    dist_map_reversed[cen] = 1.0

    # 最终归一化（确保数值范围严格在0~1之间，可选）
    dist_map_reversed = np.clip(dist_map_reversed, 0.0, 1.0)

    return dist_map_reversed


# -------------------------- 主函数调用示例 --------------------------
if __name__ == "__main__":
    # # 文件路径
    # CENTER_LINE_PATH = "test/centerline/F2_N2L20250116-RNAi-L4440_2025-02-01__05-39-36.png"  # 中心线
    # INSTANCE_MASK_PATH = "test/label/F2_N2L20250116-RNAi-L4440_2025-02-01__05-39-36.png"  # 实例标签图（二值/多标签）
    # OUTPUT_PATH = "test/distance/F2_N2L20250116-RNAi-L4440_2025-02-01__05-39-36.png"  # 输出距离矩阵
    #
    # # 加载图像（灰度模式）
    # SegImage = cv2.imread(INSTANCE_MASK_PATH, cv2.IMREAD_GRAYSCALE)
    # Centerline = cv2.imread(CENTER_LINE_PATH, cv2.IMREAD_GRAYSCALE)
    #
    # # 计算距离矩阵
    # MapImage = compute_euclidean_distance_map(SegImage, Centerline)
    #
    # # 保存结果（float32格式，保留浮点精度）
    # tifffile.imwrite(OUTPUT_PATH, MapImage.astype(np.float32))
    # print("距离矩阵保存完成！")

    mask_paths = natsorted(glob.glob("E:/03_TestData/LifespanData/DataTest/VIS/20251215/mask/10/*.png"))
    print(len(mask_paths))
    for mask_path in mask_paths:
        segmentation = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        centerline = cv2.imread(mask_path.replace('mask', 'centerline'), cv2.IMREAD_GRAYSCALE)
        distance = compute_euclidean_distance_map(segmentation, centerline)
        distance = distance.astype(np.float32)
        tifffile.imwrite(mask_path.replace('mask', 'distance'), np.float32(distance))