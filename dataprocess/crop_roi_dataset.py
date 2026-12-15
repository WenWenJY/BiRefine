import os
from pathlib import Path
import cv2
import numpy as np
import tifffile
from scipy import ndimage


# ============================================================
# 1. 用户参数
# ============================================================
INPUT_ROOT = Path(
    # r"E:\03_TestData\LifespanData\DataTest\ISDataset\20260706_All"
    "../BiRefine_Dataset/touchingWorm/"
)
# 裁剪后数据保存位置
OUTPUT_ROOT = Path(
    # r"E:\03_TestData\LifespanData\DataTest\ISDataset\20260811_worm"
    "../BiRefine_Dataset/touchingWorm/corp_split/"
)
# ------------------------------------------------------------
# 用哪个文件夹中的标签确定线虫位置
#
# 可选：
#   "masks"
#   "centerlines"
#
# 如果 masks 是实例标签，推荐 masks
# 如果 centerlines 是实例中心线标签，也可以用 centerlines
# ------------------------------------------------------------
LABEL_SOURCE = "masks"
# 默认 ROI 尺寸
DEFAULT_ROI_SIZE = 512
# 在线虫 bounding box 四周额外保留的背景
MARGIN = 30
# 是否尽量保持正方形 ROI
MAKE_SQUARE = True
# ------------------------------------------------------------
# 如果 LABEL_SOURCE 是二值图：#
# True:
#   每个连通域作为一个独立目标#
# False:
#   所有非零区域视为同一个目标
# ------------------------------------------------------------
BINARY_CONNECTED_COMPONENTS = True
# 最小目标面积
MIN_OBJECT_AREA = 20
# 删除完全重复的 ROI
REMOVE_DUPLICATE_ROI = True
# 是否打印每个 ROI 的信息
PRINT_ROI_INFO = True

# ============================================================
# 2. 支持的输入文件格式
# ============================================================
IMAGE_EXTENSIONS = {
    ".tif",
    ".tiff",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
}

# ============================================================
# 3. 建立文件 stem -> path 对应关系
# ============================================================
def build_file_dict(folder):
    """
    例如：
        images/abc.tif
        masks/abc.png
    根据 abc 进行对应，因此不同扩展名也可以匹配。
    """
    folder = Path(folder)
    result = {}
    if not folder.exists():
        return result
    for path in folder.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        result[path.stem] = path
    return result

# ============================================================
# 4. 普通 uint8 图像读取
# ============================================================
def read_uint8_image(path):
    """
    读取：
        images
        centerlines
        masks
    支持 Windows 中文路径。
    """
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise RuntimeError(f"无法读取文件：{path}")
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"无法解析图像：{path}")
    return img

# ============================================================
# 5. maps 读取
# ============================================================
def read_map(path):
    """
    maps 的文件名后缀可以是 .png，
    但实际数据是 tifffile 写入的 float32 TIFF 数据。
    因此必须用 tifffile.imread 读取。
    返回：
        float32
        保留原始 0~1 数值
    """
    path = Path(path)
    img = tifffile.imread(str(path))
    img = img.astype(np.float32, copy=False)
    return img

# ============================================================
# 6. 保存普通 uint8 PNG
# ============================================================
def save_uint8_png(path, img):
    """
    images / centerlines / masks
    保存为真正的 PNG。
    要求：
        dtype = uint8
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype != np.uint8:
        raise TypeError(f"\n保存数据类型错误：{path}\n"
                        f"期望 uint8，实际 {img.dtype}")
    success, encoded = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError(f"PNG 编码失败：{path}")
    encoded.tofile(str(path))

# ============================================================
# 7. 保存 float32 map
# ============================================================
def save_float32_map(path, img):
    """
    maps 保存方式：
        文件名后缀：.png
        实际数据格式：tifffile 写入的 float32
        dtype：float32
        value：保持原始 0~1
    与用户已有方式一致：
        tifffile.imwrite(path, np.float32(img))
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.float32(img)
    # 数值范围检查，仅提示，不修改数据
    min_value = float(np.min(img))
    max_value = float(np.max(img))
    if min_value < 0 or max_value > 1:
        print(
            f"      [警告] map 数值超出 0~1："
            f"min={min_value:.6f}, "
            f"max={max_value:.6f}"
        )
    # 注意：
    # 后缀虽然是 .png，
    # 但这里直接使用 tifffile 写入 float32 数据
    tifffile.imwrite(str(path), np.float32(img))

# ============================================================
# 8. 标签图转换为实例标签
# ============================================================
def prepare_instance_labels(label_img):
    """
    输入可以是：
    1. 二值标签图
       0 / 255
       0 / 1
    2. 实例标签图
       0, 1, 2, 3, ...
    最终统一转换成：
       0 = background
       1 = object 1
       2 = object 2
       ...
    """
    # --------------------------------------------------------
    # 多通道 -> 单通道
    # --------------------------------------------------------
    if label_img.ndim == 3:
        if (
            label_img.shape[2] >= 3
            and np.array_equal(label_img[:, :, 0], label_img[:, :, 1])
            and np.array_equal(label_img[:, :, 0], label_img[:, :, 2])
        ):
            label_img = (label_img[:, :, 0])
        else:
            label_img = cv2.cvtColor(label_img, cv2.COLOR_BGR2GRAY)
    # --------------------------------------------------------
    # 获取所有标签值
    # --------------------------------------------------------
    unique_values = np.unique(label_img)
    foreground_values = (unique_values[unique_values != 0])
    # --------------------------------------------------------
    # 二值标签
    # --------------------------------------------------------
    if len(foreground_values) <= 1:
        binary = (label_img > 0)
        if BINARY_CONNECTED_COMPONENTS:
            instance_label, _ = (ndimage.label(binary, structure=np.ones((3, 3),dtype=np.uint8)))
            instance_label = (instance_label.astype(np.int32))
        else:
            instance_label = (binary.astype(np.int32))
    # --------------------------------------------------------
    # 已经是 instance label
    # --------------------------------------------------------
    else:
        instance_label = (label_img.astype(np.int32))
    # --------------------------------------------------------
    # 删除小目标并重新编号
    # --------------------------------------------------------
    foreground = (instance_label[instance_label > 0])
    if foreground.size == 0:
        return (np.zeros_like(instance_label, dtype=np.int32), 0)
    ids, counts = np.unique(foreground, return_counts=True)
    filtered = np.zeros_like(instance_label, dtype=np.int32)
    new_id = 0
    for obj_id, count in zip(ids, counts):
        if count < MIN_OBJECT_AREA:
            continue
        new_id += 1
        filtered[instance_label == obj_id] = new_id
    return (filtered, new_id)

# ============================================================
# 9. 获取所有对象的 bounding box
# ============================================================
def get_object_bboxes(instance_label):
    """
    返回：
        {
            object_id:
            (x1, y1, x2, y2)
        }
    x2/y2 是 Python slicing 的 exclusive 坐标。
    """
    objects = ndimage.find_objects(instance_label)
    bboxes = {}
    for object_id, slices in enumerate(objects, start=1):
        if slices is None:
            continue
        y_slice, x_slice = slices
        bboxes[object_id] = (x_slice.start, y_slice.start, x_slice.stop, y_slice.stop)
    return bboxes

# ============================================================
# 10. bbox 和 ROI 关系
# ============================================================
def bbox_intersects_roi(bbox,roi):
    """
    bbox 与 ROI 是否相交。
    """
    bx1, by1, bx2, by2 = bbox
    rx1, ry1, rx2, ry2 = roi
    return (bx1 < rx2 and bx2 > rx1 and by1 < ry2 and by2 > ry1)

def bbox_inside_roi(bbox, roi):
    """
    bbox 是否完整位于 ROI 内。
    """
    bx1, by1, bx2, by2 = bbox
    rx1, ry1, rx2, ry2 = roi
    return (bx1 >= rx1 and by1 >= ry1 and bx2 <= rx2 and by2 <= ry2)

# ============================================================
# 11. 将 ROI 调整到图像范围内
# ============================================================
def fit_roi_to_image(x1, y1, x2, y2, image_width, image_height):
    """
    尽量保持 ROI 原来的尺寸，
    同时保证 ROI 不越界。
    """
    roi_width = (x2 - x1)
    roi_height = (y2 - y1)
    # --------------------------------------------------------
    # X 方向
    # --------------------------------------------------------
    if roi_width >= image_width:
        x1 = 0
        x2 = image_width
    else:
        if x1 < 0:
            shift = -x1
            x1 += shift
            x2 += shift
        if x2 > image_width:
            shift = (x2 - image_width)
            x1 -= shift
            x2 -= shift
        x1 = max(0, x1)
        x2 = min(image_width, x2)
    # --------------------------------------------------------
    # Y 方向
    # --------------------------------------------------------
    if roi_height >= image_height:
        y1 = 0
        y2 = image_height
    else:
        if y1 < 0:
            shift = -y1
            y1 += shift
            y2 += shift
        if y2 > image_height:
            shift = (y2 - image_height)
            y1 -= shift
            y2 -= shift
        y1 = max(0, y1)
        y2 = min(image_height, y2)
    return (int(x1), int(y1), int(x2), int(y2))

# ============================================================
# 12. 根据一个目标创建初始 ROI
# ============================================================
def create_initial_roi(bbox, image_width, image_height):
    """
    正常情况下：
        512 × 512
    如果目标尺寸超过 512：
        自动扩大 ROI。
    同时增加 MARGIN。
    """
    x1, y1, x2, y2 = bbox
    obj_width = (x2 - x1)
    obj_height = (y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    required_width = max(DEFAULT_ROI_SIZE, obj_width + 2 * MARGIN)
    required_height = max(DEFAULT_ROI_SIZE, obj_height + 2 * MARGIN)
    if MAKE_SQUARE:
        size = max(required_width, required_height)
        required_width = size
        required_height = size
    rx1 = int(np.floor(cx - required_width / 2))
    ry1 = int(np.floor(cy - required_height / 2))
    rx2 = (rx1 + int(np.ceil( required_width)))
    ry2 = (ry1 + int(np.ceil(required_height)))
    return fit_roi_to_image(rx1, ry1, rx2, ry2, image_width, image_height)

# ============================================================
# 13. 自动扩大 ROI
# ============================================================
def expand_roi_until_all_objects_complete(roi, bboxes, image_width, image_height):
    """
    如果 ROI 边界切到了某条线虫：
        ┌──────────────┐
        │ worm1        │
        │           ───│──── worm2
        └──────────────┘
    则扩大 ROI，直到 worm2 完整。
    如果扩大后又切到 worm3，
    再继续扩大。
    直到 ROI 中所有出现的线虫均完整。
    """
    rx1, ry1, rx2, ry2 = roi
    max_iterations = 100
    for _ in range(max_iterations):
        current_roi = (rx1, ry1, rx2, ry2)
        need_expand = False
        new_x1 = rx1
        new_y1 = ry1
        new_x2 = rx2
        new_y2 = ry2
        # ----------------------------------------------------
        # 检查所有目标
        # ----------------------------------------------------
        for object_id, bbox in (bboxes.items()):
            # 与 ROI 无关
            if not bbox_intersects_roi(bbox, current_roi):
                continue
            # 已经完整包含
            if bbox_inside_roi(bbox, current_roi):
                continue
            # ------------------------------------------------
            # 该对象被 ROI 边界截断
            # -> 扩大 ROI
            # ------------------------------------------------
            bx1, by1, bx2, by2 = bbox
            new_x1 = min(new_x1, bx1 - MARGIN)
            new_y1 = min(new_y1, by1 - MARGIN)
            new_x2 = max(new_x2, bx2 + MARGIN)
            new_y2 = max(new_y2, by2 + MARGIN)
            need_expand = True
        # 不需要继续扩大
        if not need_expand:
            break
        # ----------------------------------------------------
        # 保持正方形
        # ----------------------------------------------------
        if MAKE_SQUARE:
            width = (new_x2 - new_x1)
            height = (new_y2 - new_y1)
            size = max(DEFAULT_ROI_SIZE, width, height)
            cx = (new_x1 + new_x2) / 2.0
            cy = (new_y1 + new_y2) / 2.0
            new_x1 = int(np.floor(cx - size / 2))
            new_y1 = int(np.floor(cy - size / 2))
            new_x2 = (new_x1 + size)
            new_y2 = (new_y1 + size)
        # ----------------------------------------------------
        # 调整至图像范围内
        # ----------------------------------------------------
        new_roi = fit_roi_to_image(new_x1, new_y1, new_x2, new_y2, image_width, image_height)
        # 防止死循环
        if new_roi == current_roi:
            break
        (rx1, ry1, rx2, ry2) = new_roi
    final_roi = (rx1, ry1, rx2, ry2)
    # --------------------------------------------------------
    # 获取最终 ROI 中包含的所有目标 ID
    # --------------------------------------------------------
    final_object_ids = []
    for object_id, bbox in (bboxes.items()):
        if bbox_intersects_roi(bbox, final_roi):
            final_object_ids.append(object_id)
    return (final_roi, final_object_ids)

# ============================================================
# 14. 一张图生成多个 ROI
# ============================================================
def generate_rois(instance_label):
    """
    一张图可以产生：
        ROI001
        ROI002
        ROI003
        ...
    当前策略：
        每个对象作为 seed 生成一个 ROI，
        再自动扩大避免切断其他对象。
    完全重复的 ROI 可以自动删除。
    """
    height, width = (instance_label.shape[:2])
    bboxes = get_object_bboxes(instance_label)
    rois = []
    seen_rois = set()
    for seed_id in sorted(bboxes.keys()):
        bbox = (bboxes[seed_id])
        # ----------------------------------------------------
        # 默认 512 ROI
        # ----------------------------------------------------
        roi = create_initial_roi(bbox, width, height)
        # ----------------------------------------------------
        # 自动扩大
        # ----------------------------------------------------
        (roi, included_ids) = (expand_roi_until_all_objects_complete(roi, bboxes, width,  height))
        included_ids = tuple(sorted(included_ids))
        # ----------------------------------------------------
        # 删除完全重复的 ROI
        # ----------------------------------------------------
        if REMOVE_DUPLICATE_ROI:
            key = (roi, included_ids)
            if key in seen_rois:
                continue
            seen_rois.add(key)
        rois.append(
            {
                "seed_id": seed_id,
                "object_ids": included_ids,
                "roi": roi
            }
        )
    return rois

# ============================================================
# 15. 裁剪
# ============================================================
def crop_image(img, roi):
    """
    同一个 ROI 同步作用于四类图。
    """
    x1, y1, x2, y2 = roi
    return img[y1:y2, x1:x2]

# ============================================================
# 16. 输入数据类型检查
# ============================================================
def check_data_types(data, stem):
    """
    images / centerlines / masks:
        uint8
    maps:
        float32 / float
    """
    for folder_name in ["images", "centerlines", "masks"]:
        img = data.get(folder_name)
        if img is None:
            continue
        if img.dtype != np.uint8:
            raise TypeError(
                f"\n{stem}\n"
                f"{folder_name} "
                f"应为 uint8，"
                f"实际为 {img.dtype}"
            )
    map_img = data.get("maps")
    if map_img is not None:
        if not np.issubdtype(map_img.dtype, np.floating):
            raise TypeError(
                f"\n{stem}\n"
                f"maps 应为浮点数据，"
                f"实际为 {map_img.dtype}"
            )

# ============================================================
# 17. 处理一张原始图像
# ============================================================
def process_one_image(stem, file_maps):
    """
    流程：
    1. 读取 LABEL_SOURCE
    2. 获取目标标签
    3. 生成多个 ROI
    4. 读取 images / centerlines / masks / maps
    5. 同步裁剪
    6. 保存
    """
    # --------------------------------------------------------
    # 标签文件
    # --------------------------------------------------------
    label_path = (file_maps[LABEL_SOURCE].get(stem))
    if label_path is None:
        print(
            f"    [跳过] "
            f"找不到 {LABEL_SOURCE}"
        )
        return 0
    label_img = read_uint8_image(label_path)
    # --------------------------------------------------------
    # 实例标签
    # --------------------------------------------------------
    (instance_label, num_objects) = prepare_instance_labels(label_img)
    print(
        f"    检测目标数："
        f"{num_objects}"
    )
    if num_objects == 0:
        print("    无目标，跳过。")
        return 0
    # --------------------------------------------------------
    # 生成多个 ROI
    # --------------------------------------------------------
    rois = generate_rois(instance_label)
    print(
        f"    生成 ROI 数："
        f"{len(rois)}"
    )
    # --------------------------------------------------------
    # 读取四类数据
    # --------------------------------------------------------
    data = {}
    for folder_name in ["images", "centerlines", "masks", "maps"]:
        path = (file_maps[folder_name].get(stem))
        if path is None:
            print(
                f"    [警告] "
                f"缺少 {folder_name}"
            )
            data[folder_name] = None
            continue
        if folder_name == "maps":
            data[folder_name] = read_map(path)
        else:
            data[folder_name] = read_uint8_image(path)
    # --------------------------------------------------------
    # 数据类型检查
    # --------------------------------------------------------
    check_data_types(data, stem)
    # --------------------------------------------------------
    # 尺寸一致性检查
    # --------------------------------------------------------
    reference_shape = (label_img.shape[:2])
    for folder_name, img in (data.items()):
        if img is None:
            continue
        if img.shape[:2] != (reference_shape):
            raise ValueError(
                f"\n尺寸不一致：{stem}\n"
                f"标签尺寸："
                f"{reference_shape}\n"
                f"{folder_name}："
                f"{img.shape[:2]}"
            )
    # --------------------------------------------------------
    # 输出 map 信息
    # --------------------------------------------------------
    if data["maps"] is not None:
        print(
            f"    maps: "
            f"dtype="
            f"{data['maps'].dtype}, "
            f"range=["
            f"{data['maps'].min():.6f}, "
            f"{data['maps'].max():.6f}]"
        )
    # --------------------------------------------------------
    # 保存所有 ROI
    # --------------------------------------------------------
    saved_count = 0
    for roi_index, roi_info in enumerate(rois, start=1):
        x1, y1, x2, y2 = (roi_info["roi"])
        included_ids = (roi_info["object_ids"])
        roi_width = (x2 - x1)
        roi_height = (y2 - y1)
        # ----------------------------------------------------
        # 统一文件名
        # 四个文件夹文件名完全一致
        # ----------------------------------------------------
        save_filename = (
            f"{stem}"
            f"_ROI{roi_index:03d}"
            f"_X{x1}"
            f"_Y{y1}"
            f"_W{roi_width}"
            f"_H{roi_height}"
            f".png"
        )
        if PRINT_ROI_INFO:
            print(
                f"      ROI{roi_index:03d}: "
                f"X={x1}, "
                f"Y={y1}, "
                f"W={roi_width}, "
                f"H={roi_height}, "
                f"worms={included_ids}"
            )
        # ----------------------------------------------------
        # 同步裁剪四类数据
        # ----------------------------------------------------
        for folder_name, img in (data.items()):
            if img is None:
                continue
            patch = crop_image(img, (x1, y1, x2, y2))
            output_path = (OUTPUT_ROOT / folder_name / save_filename)
            # ------------------------------------------------
            # maps
            # 文件后缀 .png
            # 数据 float32
            # 使用 tifffile.imwrite
            # ------------------------------------------------
            if folder_name == "maps":
                save_float32_map(output_path, patch)
            # ------------------------------------------------
            # images / centerlines / masks
            # 真正 uint8 PNG
            # ------------------------------------------------
            else:
                save_uint8_png(output_path, patch)
        saved_count += 1
    return saved_count

# ============================================================
# 18. 主函数
# ============================================================
def main():
    print()
    print("=" * 75)
    print("Worm Dataset Adaptive ROI Crop")
    print("=" * 75)
    print(
        f"输入目录："
        f"{INPUT_ROOT}"
    )
    print(
        f"输出目录："
        f"{OUTPUT_ROOT}"
    )
    print(
        f"标签来源："
        f"{LABEL_SOURCE}"
    )
    print(
        f"默认 ROI："
        f"{DEFAULT_ROI_SIZE}"
        f" × "
        f"{DEFAULT_ROI_SIZE}"
    )
    print(
        f"Margin："
        f"{MARGIN}"
    )
    print("=" * 75)
    # --------------------------------------------------------
    # 输入目录检查
    # --------------------------------------------------------
    if not INPUT_ROOT.exists():
        raise FileNotFoundError(
            f"输入目录不存在："
            f"{INPUT_ROOT}"
        )
    # --------------------------------------------------------
    # 创建输出目录
    # --------------------------------------------------------
    for folder_name in ["images", "centerlines",  "masks", "maps"]:
        (OUTPUT_ROOT / folder_name).mkdir(parents=True, exist_ok=True)
    # --------------------------------------------------------
    # 建立文件映射
    # --------------------------------------------------------
    file_maps = {}
    for folder_name in ["images", "centerlines", "masks", "maps"]:
        folder = (INPUT_ROOT / folder_name)
        file_maps[folder_name] = build_file_dict(folder)
        print(
            f"{folder_name:12s}: "
            f"{len(file_maps[folder_name])} files"
        )
    # --------------------------------------------------------
    # 检查标签目录
    # --------------------------------------------------------
    label_files = (file_maps[LABEL_SOURCE])
    if len(label_files) == 0:
        raise RuntimeError(
            f"{LABEL_SOURCE} "
            f"文件夹中没有找到图像。"
        )
    total_images = len(label_files)
    total_rois = 0
    failed_images = []
    # --------------------------------------------------------
    # 逐图处理
    # --------------------------------------------------------
    for index, stem in enumerate(sorted(label_files.keys()), start=1):
        print()
        print("-" * 75)
        print(
            f"[{index}/{total_images}] "
            f"{stem}"
        )
        try:
            num_rois = (process_one_image(stem, file_maps))
            total_rois += (num_rois)
        except Exception as e:
            print(f"    [错误] {e}")
            failed_images.append(stem)
    # --------------------------------------------------------
    # 最终统计
    # --------------------------------------------------------
    print()
    print("=" * 75)
    print("处理完成")
    print("=" * 75)
    print(
        f"原始图像数量："
        f"{total_images}"
    )
    print(
        f"生成 ROI 数量："
        f"{total_rois}"
    )
    print(
        f"失败图像数量："
        f"{len(failed_images)}"
    )
    print(
        f"保存目录："
        f"{OUTPUT_ROOT}"
    )
    if failed_images:
        print()
        print(
            "失败文件："
        )
        for stem in (failed_images):
            print(f"    {stem}")
    print("=" * 75)

# ============================================================
# 19. 程序入口
# ============================================================
if __name__ == "__main__":
    main()