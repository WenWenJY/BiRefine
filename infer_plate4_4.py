import cv2
import numpy as np
import tifffile
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from itertools import combinations
from skimage.segmentation import watershed
import concurrent.futures
from numba import njit, types
import time
import torch
import torch.nn.functional as F
from model.unet_att import UnetAttention
from model.unet_att_twostream import UnetAttentionTwoStream
from model.unet_att_twostream_light import UnetAttentionTwoStreamLightweight
from model.unet_att_twostream_light_joint import UnetAttentionTwoStreamInteractive
from model.mobile_unet import MobileUnetTwoStream
import sys
from pathlib import Path
from skimage.morphology import skeletonize
# 导入连接函数
from centerlineProcess import connect_centerline_fast

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


# ===================== 1. 端点识别（Numba 极致加速） =====================
@njit(cache=True, fastmath=True)
def get_edges_and_endpoints(h, w, coords):
    num_pts = len(coords)
    rows = np.empty(num_pts * 8, dtype=np.int32)
    cols = np.empty(num_pts * 8, dtype=np.int32)
    dists = np.empty(num_pts * 8, dtype=np.float32)
    idx_map = np.full((h, w), -1, dtype=np.int32)

    for i in range(num_pts):
        idx_map[coords[i, 0], coords[i, 1]] = i

    edge_ptr = 0
    eps_indices_temp = np.empty(num_pts, dtype=np.int32)
    eps_ptr = 0

    for i in range(num_pts):
        y, x = coords[i]
        neighbors = 0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    t_idx = idx_map[ny, nx]
                    if t_idx != -1:
                        neighbors += 1
                        rows[edge_ptr] = i
                        cols[edge_ptr] = t_idx
                        dists[edge_ptr] = 1.41421356 if (dy != 0 and dx != 0) else 1.0
                        edge_ptr += 1
        if neighbors == 1:
            eps_indices_temp[eps_ptr] = i
            eps_ptr += 1

    return (rows[:edge_ptr],
            cols[:edge_ptr],
            dists[:edge_ptr],
            eps_indices_temp[:eps_ptr])


# ===================== 2. 拓扑拆分 =====================
def solve_topology_fast(coords, img_shape, min_len=15):
    if len(coords) < min_len:
        return [coords]
    h, w = img_shape
    r, c, d, ep_indices = get_edges_and_endpoints(h, w, coords)
    if len(ep_indices) < 2:
        return [coords]

    graph = csr_matrix((d, (r, c)), shape=(len(coords), len(coords)))
    dists, predecessors = dijkstra(csgraph=graph, directed=False,
                                   indices=ep_indices, return_predecessors=True)
    candidates = []
    num_eps = len(ep_indices)
    for i, j in combinations(range(num_eps), 2):
        dist = dists[i, ep_indices[j]]
        if dist == np.inf or dist < min_len:
            continue

        path_idx = []
        curr = ep_indices[j]
        while curr != -9999:
            path_idx.append(curr)
            if curr == ep_indices[i]:
                break
            curr = predecessors[i, curr]

        path_arr = coords[path_idx]
        st = np.linalg.norm(path_arr[0] - path_arr[-1]) / len(path_arr)
        candidates.append({'path': path_arr, 'st': st, 'len': dist, 'ids': (i, j)})

    if not candidates:
        return [coords]
    if len(candidates) > 12:
        candidates.sort(key=lambda x: x['st'], reverse=True)
        candidates = candidates[:12]

    num_nema = num_eps // 2
    best_combo = []
    max_score = -1.0
    for combo in combinations(candidates, num_nema):
        used = 0
        valid = True
        for cand in combo:
            m = (1 << cand['ids'][0]) | (1 << cand['ids'][1])
            if used & m:
                valid = False
                break
            used |= m
        if valid:
            lens = np.array([c['len'] for c in combo])
            score = np.mean([c['st'] for c in combo]) * 0.6 + (1.0 / (1.0 + np.std(lens) / np.mean(lens))) * 0.4
            if score > max_score:
                max_score = score
                best_combo = [c['path'] for c in combo]

    return best_combo if best_combo else [coords]


# ===================== 极速像素分组 =====================
def group_coords_by_label_vectorized(centerline_bin, labels, num_labels):
    result = {i: np.empty((0, 2), dtype=np.int32) for i in range(1, num_labels)}

    mask = centerline_bin > 0
    ys, xs = np.nonzero(mask)
    lbls = labels[mask]

    valid = lbls > 0
    ys, xs, lbls = ys[valid], xs[valid], lbls[valid]

    if len(lbls) == 0:
        return result

    sort_idx = np.argsort(lbls, kind='stable')
    ys_sorted, xs_sorted, lbls_sorted = ys[sort_idx], xs[sort_idx], lbls[sort_idx]

    split_idx = np.where(lbls_sorted[:-1] != lbls_sorted[1:])[0] + 1
    ys_split = np.split(ys_sorted, split_idx)
    xs_split = np.split(xs_sorted, split_idx)
    lbls_unique = lbls_sorted[np.append([0], split_idx)]

    for lbl, y_arr, x_arr in zip(lbls_unique, ys_split, xs_split):
        result[lbl] = np.column_stack((y_arr, x_arr)).astype(np.int32)

    return result


# ===================== 3. 中心线和分割实例化 =====================
def nematode_segmentation_extreme(centerline_bin, distance_map):
    centerline_bin = np.squeeze(centerline_bin)
    distance_map = np.squeeze(distance_map)
    centerline_bin = (centerline_bin > 0).astype(np.uint8)

    num_labels, labels = cv2.connectedComponents(centerline_bin)
    h, w = centerline_bin.shape

    all_coords_dict = group_coords_by_label_vectorized(centerline_bin, labels, num_labels)
    if not all_coords_dict:
        return np.zeros_like(centerline_bin), np.zeros_like(centerline_bin)

    inst_cl = np.zeros((h, w), dtype=np.uint32)
    img_shape = (h, w)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(solve_topology_fast, coords, img_shape): lbl
                   for lbl, coords in all_coords_dict.items()}
        curr_id = 1
        for future in concurrent.futures.as_completed(futures):
            paths = future.result()
            for p in paths:
                inst_cl[p[:, 0], p[:, 1]] = curr_id
                curr_id += 1

    if curr_id > 1:
        dist_inv = -distance_map.astype(np.float32)
        full_mask = distance_map > 0
        inst_mask = watershed(dist_inv, inst_cl.astype(np.int32), mask=full_mask)
        inst_cl_final = np.where(centerline_bin > 0, inst_mask, 0).astype(np.uint32)
        return inst_cl_final, inst_mask.astype(np.uint32)

    return inst_cl, np.zeros_like(inst_cl)


# ===================== 仅中心线实例化 =====================
def get_instance_centerline(centerline_bin):
    centerline_bin = np.squeeze(centerline_bin)
    centerline_bin = (centerline_bin > 0).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(centerline_bin)
    h, w = centerline_bin.shape

    all_coords_dict = group_coords_by_label_vectorized(centerline_bin, labels, num_labels)
    if not all_coords_dict:
        return np.zeros_like(centerline_bin)

    inst_cl = np.zeros((h, w), dtype=np.uint32)
    img_shape = (h, w)

    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(solve_topology_fast, coords, img_shape): lbl
                   for lbl, coords in all_coords_dict.items()}
        curr_id = 1
        for future in concurrent.futures.as_completed(futures):
            paths = future.result()
            for p in paths:
                inst_cl[p[:, 0], p[:, 1]] = curr_id
                curr_id += 1
    return inst_cl


# ===================== 统一 Padding 辅助函数 =====================
def pad_to_max_shape(tensors, multiple=16):
    max_h = max(t.shape[2] for t in tensors)
    max_w = max(t.shape[3] for t in tensors)

    pad_h = (multiple - max_h % multiple) % multiple
    target_h = max_h + pad_h
    pad_w = (multiple - max_w % multiple) % multiple
    target_w = max_w + pad_w

    padded_tensors = []
    for t in tensors:
        diff_h = target_h - t.shape[2]
        diff_w = target_w - t.shape[3]
        padded_tensors.append(F.pad(t, [0, diff_w, 0, diff_h]))

    return padded_tensors


# ===================== 【方案 B 修复版】局部骨架化 + 局部连接一体化 Worker =====================
def _skeletonize_and_connect_worker(args):
    label_id, stats, roi_dilated_labels, roi_original, pad, h, w, method, centerline_filter_threshold = args
    x, y, gw, gh, _ = stats[label_id]

    # 计算带 Padding 的局部切片边界（防止边缘溢出）
    sy = max(0, y - pad)
    ey = min(h, y + gh + pad)
    sx = max(0, x - pad)
    ex = min(w, x + gw + pad)

    # 利用膨胀标签，抓取属于该“融合个体”的全部原始断裂碎片掩膜（同时保留两端之间的 Gap 间隙）
    cropped_mask = np.where(roi_dilated_labels == label_id, roi_original, 0).astype(np.uint8)
    if np.sum(cropped_mask) < 3:
        return None, sx, sy

    # 1. 局部骨架化（保持断裂状态）
    sk_cropped = skeletonize(cropped_mask, method=method).astype(np.uint8)

    # 2. 局部快速断裂连接（因为所有断裂碎片都被聚合在同一个 ROI 中，算法可以完美识别端点并连接）
    sk_cropped = connect_centerline_fast(sk_cropped, centerline_filter_threshold=centerline_filter_threshold)

    return sk_cropped, sx, sy


# ===================== 【方案 B 修复版】并行局部处理调度器 =====================
def fast_skeletonize_cc_parallel_option_b(binary_image, method='zhang', centerline_filter_threshold=50):
    binary_image = (binary_image > 0).astype(np.uint8)

    # 1. 临时轻微膨胀，用于将距离相近的断裂碎片聚合到同一个连通域中
    # 膨胀核尺寸可以根据断裂间隙的大小进行微调（通常 15 像素已足够桥接常规断裂）
    dilation_kernel_size = 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_kernel_size, dilation_kernel_size))
    dilated_image = cv2.dilate(binary_image, kernel)

    # 使用【膨胀后】的图像获取整体连通域，以确定多线程切片范围
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dilated_image)

    if num_labels <= 1:
        return np.zeros_like(binary_image)

    skeleton = np.zeros_like(binary_image)
    h, w = binary_image.shape
    pad = 5  # 局部 bounding box 的外拓 padding

    tasks_inputs = []
    for i in range(1, num_labels):
        x, y, gw, gh, area = stats[i]
        if area < 5:
            continue

        sy = max(0, y - pad)
        ey = min(h, y + gh + pad)
        sx = max(0, x - pad)
        ex = min(w, x + gw + pad)

        # 提取局部的膨胀图标签以及最原始的二值图
        roi_dilated_labels = labels[sy:ey, sx:ex]
        roi_original = binary_image[sy:ey, sx:ex]

        tasks_inputs.append(
            (i, stats, roi_dilated_labels, roi_original, pad, h, w, method, centerline_filter_threshold))

    # 2. 启用多线程高并发处理
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = [executor.submit(_skeletonize_and_connect_worker, inp) for inp in tasks_inputs]

        # 将局部完成骨架化和连接的二值 ROI 拼回大图
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            if res is not None:
                sk_cropped, sx, sy = res
                if sk_cropped is not None:
                    ch, cw = sk_cropped.shape
                    skeleton[sy:sy + ch, sx:sx + cw] |= sk_cropped

    return skeleton


# ===================== 优化后的单例模型加载 =====================
_loaded_model = None
_loaded_model_path = None


def get_model(model_name, model_path, device):
    global _loaded_model, _loaded_model_path
    if _loaded_model is not None and _loaded_model_path == model_path:
        return _loaded_model

    if model_name == 'unet_att':
        model = UnetAttention()
    elif model_name in ['unet_att_twostream', 'unet_att_twostreamseg']:
        model = UnetAttentionTwoStream()
    elif model_name in ['unet_att_twostream_light', 'unet_att_twostreamseg_light']:
        model = UnetAttentionTwoStreamLightweight()
    elif model_name in ['mobile_unet_twostream', 'mobile_unet_twostreamseg']:
        model = MobileUnetTwoStream()
    elif model_name in ['unet_att_twostream_light_joint', 'unet_att_twostreamseg_light_joint']:
        model = UnetAttentionTwoStreamInteractive()
    elif model_name in ['unet_att_twostreamseg_birefine']:
        # E19 uses the repository builder because the BiRefine architecture is
        # selected through Config/model.build_model rather than the older
        # explicit class imports used above.
        original_argv = sys.argv[:]
        sys.argv = [sys.argv[0], '--loss_stage', 'full']
        from config import Config
        from model import build_model
        sys.argv = original_argv
        cfg = Config()
        cfg.modelName = model_name
        cfg.device = device
        model = build_model(cfg)
    else:
        print("unsupport model type")
        sys.exit()

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 安全编译防护：Windows 平台下跳过 torch.compile 防止缺失 Triton 报错
    if hasattr(torch, 'compile') and sys.platform != 'win32':
        try:
            model = torch.compile(model)
        except Exception:
            pass

    _loaded_model = model
    _loaded_model_path = model_path
    return model


# ===================== CPU-based 前景区域快速感知筛选器 =====================
def get_active_rois(image, roi=512, overlap=40):
    h, w = image.shape
    scale = 8
    small_img = cv2.resize(image, (w // scale, h // scale), interpolation=cv2.INTER_AREA)

    blur = cv2.GaussianBlur(small_img, (3, 3), 0)
    grad_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    edge_mag = edge_mag / (edge_mag.max() + 1e-6)
    active_mask_small = edge_mag > 0.02

    kernel = np.ones((5, 5), np.uint8)
    active_mask_small = cv2.dilate(active_mask_small.astype(np.uint8), kernel, iterations=2)

    divideNumX = int(np.ceil(w / roi))
    divideNumY = int(np.ceil(h / roi))

    roi_coords = []
    for ix in range(0, divideNumX + 1):
        for iy in range(0, divideNumY + 1):
            start_x = ix * roi - ix * overlap if ix * roi - ix * overlap > 0 else 0
            end_x = (ix + 1) * roi - ix * overlap if (ix + 1) * roi - ix * overlap < w else w
            start_y = iy * roi - iy * overlap if iy * roi - iy * overlap > 0 else 0
            end_y = (iy + 1) * roi - iy * overlap if (iy + 1) * roi - iy * overlap < h else h

            sx_s, ex_s = start_x // scale, end_x // scale
            sy_s, ey_s = start_y // scale, end_y // scale

            if np.any(active_mask_small[sy_s:ey_s, sx_s:ex_s] > 0):
                roi_coords.append((start_x, end_x, start_y, end_y))

    if not roi_coords:
        for ix in range(0, divideNumX + 1):
            for iy in range(0, divideNumY + 1):
                start_x = ix * roi - ix * overlap if ix * roi - ix * overlap > 0 else 0
                end_x = (ix + 1) * roi - ix * overlap if (ix + 1) * roi - ix * overlap < w else w
                start_y = iy * roi - iy * overlap if iy * roi - iy * overlap > 0 else 0
                end_y = (iy + 1) * roi - iy * overlap if (iy + 1) * roi - iy * overlap < h else h
                roi_coords.append((start_x, end_x, start_y, end_y))

    return roi_coords


# ===================== 4. 模型推理 (支持分块与整图) =====================
def infer_centerline_distance(image, model_name, model_path, device, divide_roi=False, batch_size=16):
    threshold = 0.5
    model = get_model(model_name, model_path, device)

    img_max = image.max() + 1e-6
    image_norm = (image / img_max).astype(np.float32)

    orig_h, orig_w = image.shape
    image_tensor = torch.from_numpy(image_norm).unsqueeze(0).unsqueeze(1).to(device)

    # 使用精确匹配白名单定义单通道（单分支）模型
    single_stream_models = ['unet_att', 'unet_att_light']

    with torch.no_grad(), torch.autocast(device_type="cuda" if "cuda" in str(device) else "cpu", dtype=torch.float16):

        # ------------------ 模式 A: 整图直接推理（适用于小尺寸图像） ------------------
        if not divide_roi:
            pad_h = (16 - orig_h % 16) % 16
            pad_w = (16 - orig_w % 16) % 16
            batch_input = F.pad(image_tensor, [0, pad_w, 0, pad_h]) if (pad_h > 0 or pad_w > 0) else image_tensor

            if model_name in single_stream_models:
                pred_cl_batch, _, _, _ = model(batch_input)
                pred_cl_batch = torch.sigmoid(pred_cl_batch)
                pred_dist_batch = None
            else:
                pred_dist_batch, _, _, _, pred_cl_batch, _, _, _ = model(batch_input)
                pred_cl_batch = torch.sigmoid(pred_cl_batch)
                if 'seg' in model_name:
                    pred_dist_batch = torch.sigmoid(pred_dist_batch)

            pred_centerline = (pred_cl_batch[0, 0, :orig_h, :orig_w] >= threshold).to(torch.uint8).cpu().numpy()

            if pred_dist_batch is not None:
                dist_roi = pred_dist_batch[0, 0, :orig_h, :orig_w]
                if 'seg' in model_name:
                    dist_roi = (dist_roi >= threshold).to(torch.uint8)
                pred_distance_or_segmentation = dist_roi.cpu().numpy()
            else:
                pred_distance_or_segmentation = None

        # ------------------ 模式 B: 滑动窗口分块拼图推理（适用于大盘图） ------------------
        else:
            pred_centerline_tensor = torch.zeros((1, orig_h, orig_w), dtype=torch.uint8, device=device)
            if 'seg' in model_name:
                pred_distance_or_segmentation_tensor = torch.zeros((1, orig_h, orig_w), dtype=torch.uint8,
                                                                   device=device)
            else:
                pred_distance_or_segmentation_tensor = torch.zeros((1, orig_h, orig_w), dtype=torch.float32,
                                                                   device=device)

            roi_coords = get_active_rois(image, roi=512, overlap=40)

            for i in range(0, len(roi_coords), batch_size):
                batch_coords = roi_coords[i:i + batch_size]
                batch_tensors = []
                orig_shapes = []

                for (start_x, end_x, start_y, end_y) in batch_coords:
                    imageROI = image_tensor[:, :, start_y:end_y, start_x:end_x]
                    orig_shapes.append((imageROI.shape[2], imageROI.shape[3]))
                    batch_tensors.append(imageROI)

                batch_tensors_padded = pad_to_max_shape(batch_tensors, multiple=16)
                batch_input = torch.cat(batch_tensors_padded, dim=0)

                if model_name in single_stream_models:
                    pred_cl_batch, _, _, _ = model(batch_input)
                    pred_cl_batch = torch.sigmoid(pred_cl_batch)
                    pred_dist_batch = None
                else:
                    pred_dist_batch, _, _, _, pred_cl_batch, _, _, _ = model(batch_input)
                    pred_cl_batch = torch.sigmoid(pred_cl_batch)
                    if 'seg' in model_name:
                        pred_dist_batch = torch.sigmoid(pred_dist_batch)

                for idx, (start_x, end_x, start_y, end_y) in enumerate(batch_coords):
                    orig_h_roi, orig_w_roi = orig_shapes[idx]

                    cl_roi = (pred_cl_batch[idx:idx + 1, :, :orig_h_roi, :orig_w_roi] >= threshold).to(torch.uint8)
                    pred_centerline_tensor[:, start_y:end_y, start_x:end_x] = cl_roi

                    if pred_dist_batch is not None:
                        dist_roi = pred_dist_batch[idx:idx + 1, :, :orig_h_roi, :orig_w_roi]
                        if 'seg' in model_name:
                            dist_roi = (dist_roi >= threshold).to(torch.uint8)
                            pred_distance_or_segmentation_tensor[:, start_y:end_y, start_x:end_x] = torch.max(
                                dist_roi, pred_distance_or_segmentation_tensor[:, start_y:end_y, start_x:end_x]
                            )
                        else:
                            pred_distance_or_segmentation_tensor[:, start_y:end_y, start_x:end_x] = dist_roi

            pred_centerline = pred_centerline_tensor.squeeze(0).cpu().numpy()

            if model_name not in single_stream_models:
                pred_distance_or_segmentation = pred_distance_or_segmentation_tensor.squeeze(0).cpu().numpy()
            else:
                pred_distance_or_segmentation = None

    if model_name in single_stream_models:
        return pred_centerline
    else:
        return pred_centerline, pred_distance_or_segmentation


# ===================== 伪彩色可视化映射函数 =====================
def convert_to_visible_colormap(label_mask):
    """
    将带有标签ID的实例大图 (0, 1, 2...) 转换为易于识别和观测的彩色图像。
    """
    if label_mask.max() == 0:
        return np.zeros((label_mask.shape[0], label_mask.shape[1], 3), dtype=np.uint8)
    vis = ((label_mask % 12) + 1) * 20
    vis = vis.astype(np.uint8)
    color_map = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
    color_map[label_mask == 0] = 0
    return color_map


if __name__ == "__main__":
    # Time of inference: 11.6331 s
    # Time of skeletonize and connection (Option B): 0.5998 s
    # Instance time consumption: 5.8116 s
    image_path = 'E:/03_TestData/LifespanData/DataTest/ISDataset/large_test/images/N2H20181113_G5_2018-11-17__17-12-31.png'
    save_directory = 'J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/experiments/runs/E19_birefine_shape_topology_fromscratch_150ep/large_test/infer/'
    model_name = 'unet_att_twostreamseg_birefine'
    model_path = 'J:/00_Science/02_Lifespan/01_Code/Centerline/CenterlineSegmentation/experiments/runs/E19_birefine_shape_topology_fromscratch_150ep/best_model.pth'
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # 如果是小尺寸裁剪图像（如几百像素），设为 False
    # 如果是培养皿全盘大图，必须设为 True
    USE_DIVIDE_ROI = True

    save_centerline_directory = save_directory + '/centerline/'
    save_distance_directory = save_directory + '/distance/'
    save_segmentation_directory = save_directory + '/segmentation/'
    save_instance_centerline_directory = save_directory + '/instance_centerline/'
    save_instance_segmentation_directory = save_directory + '/instance_segmentation/'

    Path(f'{save_centerline_directory}').mkdir(parents=True, exist_ok=True)
    Path(f'{save_instance_centerline_directory}').mkdir(parents=True, exist_ok=True)
    if model_name in ['unet_att_twostream', 'unet_att_twostream_light', 'mobile_unet_twostream', 'unet_att_twostream_light_joint']:
        Path(f"{save_distance_directory}").mkdir(parents=True, exist_ok=True)
        Path(f'{save_instance_segmentation_directory}').mkdir(parents=True, exist_ok=True)
    elif model_name in ['unet_att_twostreamseg', 'unet_att_twostreamseg_light',
                        'mobile_unet_twostreamseg', 'unet_att_twostreamseg_light_joint',
                        'unet_att_twostreamseg_birefine']:
        Path(f"{save_segmentation_directory}").mkdir(parents=True, exist_ok=True)
        Path(f'{save_instance_segmentation_directory}').mkdir(parents=True, exist_ok=True)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error: 无法读取图像，请检查路径是否正确: {image_path}")
        sys.exit()

    image_name = Path(image_path).stem

    if model_name in ['unet_att', 'unet_att_light']:
        start_time = time.time()
        centerline = infer_centerline_distance(
            image, model_name, model_path, device, divide_roi=USE_DIVIDE_ROI, batch_size=16
        )

        # ------------------- 方案 B 并行局部处理（含断裂自适应桥接） -------------------
        centerline = fast_skeletonize_cc_parallel_option_b(centerline, method='zhang', centerline_filter_threshold=50)
        end_time_inference = time.time()

        print(f'Time of centerline inference & skeletonize: {end_time_inference - start_time:.4f} s')
        instance_centerline = get_instance_centerline(centerline)
        print(f'Time of centerline instance: {time.time() - end_time_inference:.4f} s')

        # ------------------- 结果可视化处理并保存 -------------------
        cv2.imwrite(f"{save_centerline_directory}/{image_name}.png", centerline * 255)
        tifffile.imwrite(f"{save_instance_centerline_directory}/{image_name}.png", instance_centerline,
                         compression='zlib')
        cv2.imwrite(f"{save_instance_centerline_directory}/{image_name}_vis.png",
                    convert_to_visible_colormap(instance_centerline))

    elif model_name in ['unet_att_twostream', 'unet_att_twostream_light', 'mobile_unet_twostream',
                        'unet_att_twostreamseg', 'unet_att_twostreamseg_light', 'mobile_unet_twostreamseg',
                        'unet_att_twostream_light_joint', 'unet_att_twostreamseg_light_joint',
                        'unet_att_twostreamseg_birefine']:
        start_time = time.time()
        centerline, distance_or_segmentation = infer_centerline_distance(
            image, model_name, model_path, device, divide_roi=USE_DIVIDE_ROI, batch_size=16
        )
        infer_time = time.time()
        print(f'Time of inference: {infer_time - start_time:.4f} s')

        # ------------------- 方案 B 并行局部处理（含断裂自适应桥接） -------------------
        centerline = fast_skeletonize_cc_parallel_option_b(centerline, method='zhang', centerline_filter_threshold=20)
        end_time = time.time()
        print(f'Time of skeletonize and connection (Option B): {end_time - infer_time:.4f} s')

        instance_centerline, instance_segmentation = nematode_segmentation_extreme(centerline, distance_or_segmentation)
        print(f'Instance time consumption: {time.time() - end_time:.4f} s')

        # ------------------- 结果可视化处理并保存 -------------------
        cv2.imwrite(f"{save_centerline_directory}/{image_name}.png", centerline * 255)

        tifffile.imwrite(f"{save_instance_centerline_directory}/{image_name}.png", instance_centerline,
                         compression='zlib')
        cv2.imwrite(f"{save_instance_centerline_directory}/{image_name}_vis.png",
                    convert_to_visible_colormap(instance_centerline))

        if 'seg' in model_name:
            cv2.imwrite(f"{save_segmentation_directory}/{image_name}.png", distance_or_segmentation * 255)
        else:
            tifffile.imwrite(f"{save_distance_directory}/{image_name}.png", distance_or_segmentation,
                             compression='zlib')

        tifffile.imwrite(f"{save_instance_segmentation_directory}/{image_name}.png", instance_segmentation,
                         compression='zlib')
        cv2.imwrite(f"{save_instance_segmentation_directory}/{image_name}_vis.png",
                    convert_to_visible_colormap(instance_segmentation))

    print("任务完成。")