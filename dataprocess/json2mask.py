import os
import json
import base64
import numpy as np
from PIL import Image
from io import BytesIO
from labelme.utils import shape_to_mask

def json_to_img_and_instance_mask(json_dir, out_img_dir, out_mask_dir):
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)

    for file in os.listdir(json_dir):
        if not file.endswith(".json"):
            continue
        json_path = os.path.join(json_dir, file)
        base_name = os.path.splitext(file)[0]

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        H = data["imageHeight"]
        W = data["imageWidth"]
        shapes = data["shapes"]
        if len(shapes) == 0:
            print(f"{file} 无标注，跳过")
            continue

        # 1. 导出原图
        img_bin = base64.b64decode(data["imageData"])
        img = Image.open(BytesIO(img_bin))
        img.save(os.path.join(out_img_dir, f"{base_name}.png"))

        # 核心修复：缓存所有实例mask，最后按顺序回填，不互相覆盖
        mask_cache = []
        current_id = 1
        for shape in shapes:
            pts = np.array(shape["points"], dtype=np.float32)
            seg_mask = shape_to_mask((H, W), pts, shape_type=shape["shape_type"])
            mask_cache.append((seg_mask, current_id))
            current_id += 1

        # 初始化全0背景
        instance_mask = np.zeros((H, W), dtype=np.uint8)
        # 按标注顺序回填，先标注的实例优先（不会被后标覆盖）
        for seg, inst_id in mask_cache:
            # 只在当前还是背景0的区域填充，保留原有实例ID
            instance_mask[(seg == 1) & (instance_mask == 0)] = inst_id

        Image.fromarray(instance_mask).save(os.path.join(out_mask_dir, f"{base_name}.png"))
        print(f"{file} 处理完成，实例总数：{len(shapes)}，ID范围 1~{len(shapes)}")

if __name__ == "__main__":
    # 修改为你的实际路径
    JSON_FOLDER = r"E:\03_TestData\LifespanData\DataTest\ISDataset\20260706_All\json"
    IMG_SAVE = r"E:\03_TestData\LifespanData\DataTest\ISDataset\20260706_All\images"
    MASK_SAVE = r"E:\03_TestData\LifespanData\DataTest\ISDataset\20260706_All\masks"
    json_to_img_and_instance_mask(JSON_FOLDER, IMG_SAVE, MASK_SAVE)