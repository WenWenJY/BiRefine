import cv2
import numpy as np
from postprocess.connectLine import find_endpoints, find_closest_endpoint_pairs, check_pairs
from postprocess.findPoint import getEndPoint, getIntersectionPoint
from postprocess.fitting import goodness_of_fit
from postprocess.custom import custom_combinations
from postprocess.dfs import a_star
from skimage.measure import label
from scipy.optimize import linear_sum_assignment


def _get_local_tangent(centerline, start_pt, trace_radius=6):
    """获取端点附近的骨架走向（切线向量），自动剔除背景 0 值"""
    h, w = centerline.shape
    x, y = start_pt

    min_y, max_y = max(0, y - trace_radius), min(h, y + trace_radius + 1)
    min_x, max_x = max(0, x - trace_radius), min(w, x + trace_radius + 1)

    roi = centerline[min_y:max_y, min_x:max_x]
    ys, xs = np.nonzero(roi)

    # 局部无骨架点时返回零向量
    if len(xs) < 2:
        return np.array([0.0, 0.0])

    # 质心与端点连线作为近似切线方向
    cx, cy = np.mean(xs) + min_x, np.mean(ys) + min_y
    vec = np.array([x - cx, y - cy], dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-6 else np.array([0.0, 0.0])


def _draw_smooth_bezier(img, p1, v1, p2, v2, gap_dist):
    """使用三次贝塞尔曲线平滑桥接，符合线虫自然弯曲形态"""
    scale = max(gap_dist * 0.4, 3.0)
    cp1 = (p1[0] + v1[0] * scale, p1[1] + v1[1] * scale)
    cp2 = (p2[0] + v2[0] * scale, p2[1] + v2[1] * scale)

    t = np.linspace(0, 1, int(gap_dist) + 5)[:, np.newaxis]
    bezier_points = (
            (1 - t) ** 3 * p1 +
            3 * (1 - t) ** 2 * t * cp1 +
            3 * (1 - t) * t ** 2 * cp2 +
            t ** 3 * p2
    ).astype(np.int32)

    cv2.polylines(img, [bezier_points], isClosed=False, color=1, thickness=1)


def connect_centerline_fast_optimized(centerline, centerline_filter_threshold=50, max_gap_distance=30,
                                      angle_tolerance=0.0):
    """
    鲁棒的中心线桥接函数，解决了并行 ROI 切片带来的 Index Error。
    """
    centerline = np.asarray(centerline, dtype=np.uint8)
    centerline[centerline > 0] = 1
    h, w = centerline.shape

    # 获取端点
    # 注意：确保 find_endpoints 在此处已定义或导入
    endpoints = find_endpoints(centerline)
    if len(endpoints) < 2:
        return remove_small_regoins(centerline, centerline_filter_threshold)

    # 计算连通域，用于判断是否属于同一分支（防止成环）
    num_labels, labels = cv2.connectedComponents(centerline)

    # 提取有效端点并计算切线方向
    endpoint_data = []
    for ep in endpoints:
        y, x = ep[0], ep[1]
        # 【核心修复】：边界安全检查，防止 ROI 边缘采样越界
        if not (0 <= y < h and 0 <= x < w):
            continue

        vec = _get_local_tangent(centerline, (x, y))
        label_id = labels[y, x]
        # 排除孤立点或无法识别连通域的点
        if label_id > 0:
            endpoint_data.append({'pt': np.array([x, y]), 'vec': vec, 'label': label_id})

    connected_image = centerline.copy()
    used_indices = set()
    n = len(endpoint_data)

    # 贪心匹配：基于距离和方向匹配端点
    for i in range(n):
        if i in used_indices: continue

        ep1 = endpoint_data[i]
        best_j = -1
        min_dist = max_gap_distance

        for j in range(n):
            if i == j or j in used_indices: continue

            ep2 = endpoint_data[j]

            # 【拓扑约束】：属于同一连通域的不能连接（防止成环）
            if ep1['label'] == ep2['label']: continue

            dist = np.linalg.norm(ep1['pt'] - ep2['pt'])

            # 【几何约束】：距离近且夹角合理
            if dist < min_dist:
                # 点积判断方向是否相向（相向时点积接近 -1）
                dot_product = np.dot(ep1['vec'], ep2['vec'])
                if dot_product <= angle_tolerance:
                    min_dist = dist
                    best_j = j

        if best_j != -1:
            ep2 = endpoint_data[best_j]

            # 桥接绘制
            if min_dist <= 5.0:
                cv2.line(connected_image, tuple(ep1['pt']), tuple(ep2['pt']), 1, 1)
            else:
                _draw_smooth_bezier(connected_image, ep1['pt'], ep1['vec'], ep2['pt'], ep2['vec'], min_dist)

            # 【连通域合并】：将 ep2 的 label 合并到 ep1，防止后续产生环路
            old_label, new_label = ep2['label'], ep1['label']
            for k in range(n):
                if endpoint_data[k]['label'] == old_label:
                    endpoint_data[k]['label'] = new_label

            used_indices.add(i)
            used_indices.add(best_j)

    return remove_small_regoins(connected_image, centerline_filter_threshold)


def connect_centerline_global_optimized(centerline, centerline_filter_threshold=50, max_gap_distance=35, alpha=0.6,
                                        beta=0.4):
    """
    带并行抑制功能的全局最优中心线桥接函数。
    """
    centerline = np.asarray(centerline, dtype=np.uint8)
    centerline[centerline > 0] = 1
    h, w = centerline.shape

    # 1. 提取有效端点及切线方向
    endpoints = find_endpoints(centerline)
    if len(endpoints) < 2:
        return remove_small_regoins(centerline, centerline_filter_threshold)

    # 计算连通域，防止成环 (只有不同 label 的才能连)
    _, labels = cv2.connectedComponents(centerline)

    data = []
    for ep in endpoints:
        y, x = ep[0], ep[1]
        if not (0 <= y < h and 0 <= x < w): continue  # 边界检查

        vec = _get_local_tangent(centerline, (x, y))
        label_id = labels[y, x]

        # 只处理非零背景区域
        if label_id > 0:
            data.append({'pt': np.array([x, y]), 'vec': vec, 'label': label_id})

    n = len(data)
    if n < 2: return centerline

    # 2. 构建全局代价矩阵
    # 默认代价为 1e6 (极高，表示禁止连接)
    cost_matrix = np.full((n, n), 1e6)

    for i in range(n):
        for j in range(i + 1, n):
            ep1, ep2 = data[i], data[j]

            # 【拓扑约束】：防止环路 (属于同个组件则代价无穷大)
            if ep1['label'] == ep2['label']: continue

            dist = np.linalg.norm(ep1['pt'] - ep2['pt'])

            # 【距离约束】：超过最大间距则不可连接
            if dist > max_gap_distance: continue

            # 【向量对齐与平行抑制】：
            # dot_prod: -1 (头对头，完美) 到 1 (同向平行，极差)
            dot_prod = np.dot(ep1['vec'], ep2['vec'])

            # 如果 dot_prod > 0.4，说明它们夹角 < 66度，是严重的同向平行，给予极高惩罚
            parallel_penalty = 10.0 if dot_prod > 0.4 else 0.0

            # 计算代价：距离权重 + 对齐度权重 + 并行惩罚
            alignment_cost = (dot_prod + 1) / 2.0  # [0, 1]
            cost = alpha * (dist / max_gap_distance) + beta * alignment_cost + parallel_penalty

            cost_matrix[i, j] = cost_matrix[j, i] = cost

    # 3. 求解全局最优指派 (匈牙利算法)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    connected_image = centerline.copy()

    # 4. 执行绘图
    for r, c in zip(row_ind, col_ind):
        # 过滤掉无效连接：代价大于某个阈值 (例如 0.8) 或者是指派到了自己
        if r >= c or cost_matrix[r, c] >= 0.8:
            continue

        ep1, ep2 = data[r], data[c]
        dist = np.linalg.norm(ep1['pt'] - ep2['pt'])

        # 桥接 (5像素内直接连，外侧用 Bezier 曲线)
        if dist <= 5.0:
            cv2.line(connected_image, tuple(ep1['pt']), tuple(ep2['pt']), 1, 1)
        else:
            _draw_smooth_bezier(connected_image, ep1['pt'], ep1['vec'], ep2['pt'], ep2['vec'], dist)

    return remove_small_regoins(connected_image, centerline_filter_threshold)

# 去除连通域
def remove_small_regoins(image, min_size=50):
    # 查找连通域
    num_labels, labels_im = cv2.connectedComponents(np.uint8(image))
    # 计算每个连通区域的面积
    sizes = np.bincount(labels_im.ravel())
    # 创建输出图像
    output = image.copy()
    # 过滤连通域
    for i in range(1, num_labels):
        if sizes[i] < min_size:
            output[labels_im == i] = 0

    return output

def connect_centerline(centerline, centerline_filter_threshold=50, centerline_maximum=250):
    centerline[centerline > 0] = 1
    # 找到断裂的端点
    endpoints = find_endpoints(centerline)
    # 找交点（端点也可能和某个交点连接）
    intersection_points = getIntersectionPoint(centerline)
    for element in intersection_points:
        endpoints.append((element[1], element[0]))
    # 找出可能的端点对
    pairs = find_closest_endpoint_pairs(endpoints, centerline)
    # 滤除不正确的端点对
    pairs = check_pairs(pairs)
    # 将连接的端点对标记在图像中
    connected_image = np.copy(centerline)
    # 使用cv2.line连接端点
    for (x1, y1), (x2, y2), _ in pairs:
        temp = connected_image.copy()
        cv2.line(temp, (x1, y1), (x2, y2), (1), 1)
        # 计算中心线的长度
        temp[temp > 0] = 1
        centerline_maxlength = 0
        labeled_skeleton, num_labels_skeleton = label(temp, connectivity=2, return_num=True)
        # 获取每个端点所属的连通域标签
        labelId = labeled_skeleton[y1, x1]
        s_bpixel = np.zeros_like(temp, dtype=np.uint8)
        s_bpixel[labeled_skeleton == labelId] = 255
        s_contours, _ = cv2.findContours(s_bpixel, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        # 计算长度
        for s_contour in s_contours:
            centerline_maxlength += cv2.arcLength(s_contour, True) / 2
        # 是否有交点
        intersection_points = getIntersectionPoint(s_bpixel)
        # print(centerline_maxlength, len(intersection_points))
        if (centerline_maxlength < centerline_maximum) | ((centerline_maxlength > centerline_maximum) & (len(intersection_points) > 0)):
            cv2.line(connected_image, (x1, y1), (x2, y2), (1), 1)
    # 去除很短的中心线识别结果
    connected_image = remove_small_regoins(connected_image, centerline_filter_threshold)
    return connected_image

def connect_centerline_fast(centerline, centerline_filter_threshold=50, centerline_maximum=250):
    centerline = np.asarray(centerline, dtype=np.uint8)
    centerline[centerline > 0] = 1
    endpoints = find_endpoints(centerline)
    intersection_points = getIntersectionPoint(centerline)
    for element in intersection_points:
        endpoints.append((element[1], element[0]))
    pairs = find_closest_endpoint_pairs(endpoints, centerline)
    pairs = check_pairs(pairs)

    connected_image = centerline.copy()

    for (x1, y1), (x2, y2), _ in pairs:
        temp = connected_image.copy()
        cv2.line(temp, (x1, y1), (x2, y2), 1, thickness=1)

        num_labels, labels_temp = cv2.connectedComponents(temp)
        label_id = labels_temp[y1, x1]
        if label_id == 0:
            continue

        mask_component = np.zeros_like(temp, dtype=np.uint8)
        mask_component[labels_temp == label_id] = 255
        contours, _ = cv2.findContours(mask_component, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        length = 0.0
        for cnt in contours:
            length += cv2.arcLength(cnt, closed=True) / 2.0

        allow_connect = False
        if length < centerline_maximum:
            allow_connect = True
        elif length > centerline_maximum:
            inter = getIntersectionPoint(mask_component)
            if len(inter) > 0:
                allow_connect = True

        if allow_connect:
            cv2.line(connected_image, (x1, y1), (x2, y2), 1, thickness=1)

    connected_image = remove_small_regoins(connected_image, centerline_filter_threshold)
    return connected_image


def get_points(centerline):
    centerline[centerline > 0] = 1
    # 寻找端点
    endpoints = getEndPoint(centerline)
    # 寻找交点
    intersection_points = getIntersectionPoint(centerline)
    # 统计每个连通域有多少个端点和交点
    num_labels, labels_im = cv2.connectedComponents(np.uint8(centerline))
    coordinateList = []
    pointNum = np.zeros((num_labels-1, 2))  # endpoint number and intersection number
    endpoin4tConnectedComponents = []
    intpoin4tConnectedComponents = []
    for i in range(1, num_labels + 1):
        coordinates = np.argwhere(labels_im == i)

        temp = []
        for idPoint in range(endpoints.shape[1]):
            iPoint = endpoints[:, idPoint]
            for idCoordinates in range(coordinates.shape[0]):
                iCoordinates = coordinates[idCoordinates, :]
                # dist = np.sqrt(np.sum((iPoint - iCoordinates) ** 2))
                if np.sqrt(np.sum((iPoint - iCoordinates) ** 2)) < 1e-6:
                    pointNum[i - 1, 0] = pointNum[i - 1, 0] + 1
                    temp.append(iPoint)
                    break
        endpoin4tConnectedComponents.append(temp)

        temp = []
        for idPoint in range(intersection_points.shape[0]):
            interPoint = intersection_points[idPoint, :]
            for idCoordinates in range(coordinates.shape[0]):
                iCoordinates = coordinates[idCoordinates, :]
                # dist = np.sqrt(np.sum((interPoint - iCoordinates) ** 2))
                if np.sqrt(np.sum((interPoint - iCoordinates) ** 2)) < 1e-6:
                    pointNum[i - 1, 1] = pointNum[i - 1, 1] + 1
                    temp.append(interPoint)
                    break
        intpoin4tConnectedComponents.append(temp)
        coordinateList.append(coordinates)

    # 一个连通域存在2个以上的端点，说明存在多条线虫
    mutilpoints = np.where(pointNum[:, 0] > 2)

    return endpoints, intersection_points, mutilpoints, coordinateList, endpoin4tConnectedComponents, intpoin4tConnectedComponents


def classify_centerline(centerline, mutilpoints, intpoin4tConnectedComponents, intROI=1, ROI=17, goodnessThreshold=0.6):
    # 处理交点，进行分类
    centerline[centerline > 0] = 1
    num_labels, labels_im = cv2.connectedComponents(np.uint8(centerline))
    maxNumber = num_labels + 1
    imgFilterInterpoint = labels_im.copy()
    for id in mutilpoints:
        if len(id) > 0:
            ipoint = np.uint(np.array(intpoin4tConnectedComponents[id.item()]))
            # print(imgFilterInterpoint[ipoint[0, 0] - intROI:ipoint[0, 0] + intROI + 1,
            #                     ipoint[0, 1] - intROI:ipoint[0, 1] + intROI + 1])
            imgFilterInterpoint[ipoint[0, 0] - intROI:ipoint[0, 0] + intROI + 1,
                                ipoint[0, 1] - intROI:ipoint[0, 1] + intROI + 1] = 0
        else:
            centerline = reid_centerline(labels_im)
            return centerline

    retvalF, labelsF, _, _ = cv2.connectedComponentsWithStats(np.uint8(imgFilterInterpoint))
    coordinatesList4ImgFilter = []
    for i in range(1, retvalF + 1):
        coordinates = np.argwhere(labelsF == i)
        coordinatesList4ImgFilter.append(coordinates)

    for id in mutilpoints:
        ipoint = np.uint(np.array(intpoin4tConnectedComponents[id.item()]))
        imgROI = imgFilterInterpoint[ipoint[0, 0] - ROI:ipoint[0, 0] + ROI + 1,
                                     ipoint[0, 1] - ROI:ipoint[0, 1] + ROI + 1].copy()
        retvalROI, labelsROI, _, _ = cv2.connectedComponentsWithStats(np.uint8(imgROI))
        retvalROI = retvalROI - 1
        coordinatesList4ImgROI = []
        for iROI in range(1, retvalROI + 1):
            coordinatesROI = np.argwhere(labelsROI == iROI)
            coordinatesList4ImgROI.append(coordinatesROI)

        numList = list(range(0, len(coordinatesList4ImgROI)))
        combinationResults = custom_combinations(numList, 2)

        fitGoodness = []
        fitCoefficient = []
        for icom in combinationResults:
            iSegment1 = np.array(coordinatesList4ImgROI[icom[0]])
            iSegment2 = np.array(coordinatesList4ImgROI[icom[1]])
            Coordinates = np.append(iSegment1, iSegment2, axis=0)
            Coordinate = Coordinates[np.argsort(Coordinates[:, 0])]
            xCoordinates = Coordinate[:, 0]
            xCoordinates = xCoordinates.flatten()
            yCoordinates = Coordinate[:, 1]
            yCoordinates = yCoordinates.flatten()

            # 1. 先拟合获取系数
            coeff = np.polyfit(xCoordinates, yCoordinates, 1)  # 一阶拟合系数
            # 2. 根据系数得到多项式
            polyFit = np.poly1d(coeff)  # 一阶多项式
            # 3. 输入变量(单个值或者变量数组)，得到拟合结果(数组)
            yFit = polyFit(xCoordinates)  # 一阶拟合得到的数据
            # 4. 根据原始数据以及拟合数据得到拟合优度
            rr = goodness_of_fit(yFit, yCoordinates)
            fitCoefficient.append(coeff)
            fitGoodness.append(rr.item())

        fitGoodness = np.array(fitGoodness)
        bestFit = np.where(fitGoodness == fitGoodness.max())

        pairsList = []
        pairsListId = []
        singleList = []
        if (bestFit is not None) and (fitGoodness[bestFit] > goodnessThreshold):
            pairs = combinationResults[int(bestFit[0][0])]
            pair1 = pairs[0]
            pair2 = pairs[1]
            pairsList.append(pairs)
            pairsListId.append(int(bestFit[0][0]))
            restPoints = np.ones((len(combinationResults), 1))
            for i, icom in enumerate(combinationResults):
                if (pair1 in icom) or (pair2 in icom):
                    restPoints[i] = 0

            idRest = restPoints == 1
            while True in idRest:
                fitGoodnessRest = fitGoodness * idRest.squeeze()
                bestFit = np.where(fitGoodnessRest == fitGoodnessRest.max())
                if (bestFit is not None) and (fitGoodnessRest[bestFit] > goodnessThreshold):
                    pairs = combinationResults[int(bestFit[0][0])]
                    pair1 = pairs[0]
                    pair2 = pairs[1]
                    pairsList.append(pairs)
                    pairsListId.append(int(bestFit[0][0]))
                    restPoints = np.ones((len(combinationResults), 1))
                    for i, icom in enumerate(combinationResults):
                        if (pair1 in icom) or (pair2 in icom):
                            restPoints[i] = 0
                    idRest = idRest & (restPoints == 1)
                else:
                    theRest = np.where(idRest.squeeze() == True)
                    for iRest in theRest:
                        pairs = combinationResults[int(iRest[0][0])]
                        singleList.append(pairs[0])
                        singleList.append(pairs[1])
                    idRest[:] = False

        pairsPoints = []
        skeletonList = []
        for idPair in range(len(pairsList)):
            skeletonList.append(pairsList[idPair])
            pairsPoints.append(pairsList[idPair][0])
            pairsPoints.append(pairsList[idPair][1])

        for inum in numList:
            if (inum not in pairsPoints) and (inum not in singleList):
                singleList.append(inum)

        for idSingle in range(len(singleList)):
            skeletonList.append(singleList[idSingle])

        # imgROI坐标和imgFilter坐标的对应关系
        coordinatesList4ImgFilterReorder = [[] for _ in range(len(coordinatesList4ImgROI))]
        for idList, idCoordROI in enumerate(coordinatesList4ImgROI):
            icoordROI = np.array(idCoordROI[0])
            icoordROI[0] = icoordROI[0] + ipoint[0, 0] - ROI
            icoordROI[1] = icoordROI[1] + ipoint[0, 1] - ROI
            for idcoordlist in coordinatesList4ImgFilter:
                for idcoord in idcoordlist:
                    idcoord = np.array(idcoord)
                    if np.sqrt(np.sum((idcoord - icoordROI) ** 2)) < 1e-6:
                        coordinatesList4ImgFilterReorder[idList] = idcoordlist
                        break

        imgROI[:] = 0
        for idSkeleton in range(len(skeletonList)):
            # print(idSkeleton)
            skeleton = skeletonList[idSkeleton]
            if type(skeleton) == list:
                for isk in skeleton:
                    coordinate = np.uint(coordinatesList4ImgFilterReorder[isk])
                    imgFilterInterpoint[coordinate[:, 0], coordinate[:, 1]] = maxNumber
                    coordinate = np.uint(coordinatesList4ImgROI[isk])
                    imgFilterInterpoint[coordinate[:, 0] + ipoint[0, 0] - ROI, coordinate[:, 1] + ipoint[0, 1] - ROI] = maxNumber
                temp = imgFilterInterpoint == maxNumber
                temp = np.uint8(temp)
                temp = connect_centerline(temp, centerline_filter_threshold=50, centerline_maximum=250)
                imgFilterInterpoint[temp == 1] = maxNumber
                maxNumber = maxNumber + 1
            else:
                coordinate = np.uint(coordinatesList4ImgFilterReorder[skeleton])
                imgFilterInterpoint[coordinate[:, 0], coordinate[:, 1]] = maxNumber
                coordinate = np.uint(coordinatesList4ImgROI[skeleton])
                imgFilterInterpoint[coordinate[:, 0] + ipoint[0, 0] - ROI, coordinate[:, 1] + ipoint[0, 1] - ROI] = maxNumber
                maxNumber = maxNumber + 1

    # 重新赋予标签
    centerline = reid_centerline(imgFilterInterpoint)

    return centerline

def reid_centerline(centerlineClassified):
    maxValue = centerlineClassified.max()
    number = 1
    centerline = np.zeros_like(centerlineClassified)
    valueList = []
    for value1 in range(1, int(np.ceil((maxValue + 1)/2)) + 1):
        value2 = maxValue + 1 - value1
        indexTemp1 = centerlineClassified == value1
        indexTemp2 = centerlineClassified == value2

        if (True in indexTemp1) and (value1 not in valueList):
            centerline[indexTemp1] = number
            number = number + 1
            valueList.append(value1)

        if (True in indexTemp2) and (value2 not in valueList):
            centerline[indexTemp2] = number
            number = number + 1
            valueList.append(value2)
    return centerline
