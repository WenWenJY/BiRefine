import numpy as np
import cv2
#import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean
from skimage.measure import label

# 提取断裂的端点
def find_endpoints(image):
    image[image > 0] = 1
    endpoints = []

    # 八领域方向：上、下、左、右、左上、右上、左下、右下
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    for y in range(1, image.shape[0] - 1):
        for x in range(1, image.shape[1] - 1):
            if image[y, x] == 1:  # 白色像素是中心线
                # 计算邻域内的白色像素数量
                white_neighbors = 0
                for dx, dy in directions:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < image.shape[1] and 0 <= ny < image.shape[0]:
                        if image[ny, nx] == 1:
                            white_neighbors += 1

                # 如果邻域内只有一个白色像素，说明是端点
                if white_neighbors == 1:
                    endpoints.append((x, y))

    return endpoints


# 计算端点对之间的欧几里得距离
def find_closest_endpoint_pairs(endpoints, binary_img, threshold=15):
    pairs = []
    for i, (x1, y1) in enumerate(endpoints):
        for j, (x2, y2) in enumerate(endpoints):
            if i >= j:
                continue
            distance = euclidean((x1, y1), (x2, y2))
            # 如果距离小于阈值，则认为是需要连接的端点对
            if distance < threshold:
                if not are_endpoints_from_same_region((x1, y1), (x2, y2), binary_img):
                    pairs.append(((x1, y1), (x2, y2), distance))
    return pairs


# 检查是否是同一个连通域的端点
def are_endpoints_from_same_region(endpoint1, endpoint2, binary_img):
    # 连通区域标记
    labeled_skeleton, num_labels_skeleton = label(binary_img, connectivity=2, return_num=True)
    # 获取每个端点所属的连通域标签
    label1 = labeled_skeleton[endpoint1[1], endpoint1[0]]  # 注意，y, x顺序
    label2 = labeled_skeleton[endpoint2[1], endpoint2[0]]  # 注意，y, x顺序

    # 如果两个端点属于同一个标签，则认为它们来自同一个连通域
    return label1 == label2

# 检查是否是同一个连通域的端点
def are_endpoints_from_same_region(endpoint1, endpoint2, binary_img):
    # 连通区域标记
    labeled_skeleton, num_labels_skeleton = label(binary_img, connectivity=2, return_num=True)
    # 获取每个端点所属的连通域标签
    label1 = labeled_skeleton[endpoint1[1], endpoint1[0]]  # 注意，y, x顺序
    label2 = labeled_skeleton[endpoint2[1], endpoint2[0]]  # 注意，y, x顺序

    # 如果两个端点属于同一个标签，则认为它们来自同一个连通域
    return label1 == label2


# 去除重复的端点对（仅去除，不保证全）
def filter_repeat_endpoints_pairs(pairs):
    remove_id = []
    for i, ipair in enumerate(pairs):
        for j, jpair in enumerate(pairs):
            if i <= j:
                continue

            if (ipair[0] == jpair[0]) | (ipair[0] == jpair[1]) | (ipair[1] == jpair[0]) | (ipair[1] == jpair[1]):
                # print(ipair[0], ipair[1])
                if ipair[2] < jpair[2]:
                    remove_id.append(j)
                else:
                    remove_id.append(i)
                    break
    return remove_id

# 检查端点对（一个端点只能有一个配对）
def check_pairs(pairs):
    new_pairs = pairs.copy()
    remove_id = filter_repeat_endpoints_pairs(pairs)

    while remove_id != []:
        endpoints_pairs = []
        remove_pairs = []
        for i, ipair in enumerate(new_pairs):
            if i in remove_id:
                remove_pairs.append(new_pairs[i])
                new_pairs[i] = []
            else:
                endpoints_pairs.append(ipair[0])
                endpoints_pairs.append(ipair[1])
        new_pairs = list(filter(None, new_pairs))
        for ipair in remove_pairs:
            if (ipair[0] not in endpoints_pairs) and (ipair[1] not in endpoints_pairs):
                new_pairs.append(ipair)
        remove_id = filter_repeat_endpoints_pairs(new_pairs)

    new_pairs = list(filter(None, new_pairs))
    return new_pairs

# 去除连通域
def remove_small_regoins(connected_image, min_size=50):
    # 查找连通域
    num_labels, labels_im = cv2.connectedComponents(connected_image)
    # 计算每个连通区域的面积
    sizes = np.bincount(labels_im.ravel())

    # 创建输出图像
    output = connected_image.copy()

    # 过滤连通域
    for i in range(1, num_labels):
        if sizes[i] < min_size:
            output[labels_im == i] = 0

    return output


if __name__ == '__main__':
    # 读取上传的图像
    path = 'E:/03_TestData/LifespanData/DataTest/ISDataset/Data/All/test/connect/'
    name = 'CB678H20220218_A10_2022-02-24__23-50-47.png'
    savename = 'CB678H20220218_A10_2022-02-24__23-50-47_connect.png'
    savename2 = 'CB678H20220218_A10_2022-02-24__23-50-47_connectFilter.png'
    img = cv2.imread(path + name, cv2.IMREAD_GRAYSCALE)
    img[img > 200] = 255

    # 将图像转换为二值图像
    _, binary_img = cv2.threshold(img, 0.5, 255, cv2.THRESH_BINARY)

    # # 显示原图像
    # plt.imshow(binary_img, cmap='gray')
    # plt.title("Original Image")
    # plt.show()

    # 找到断裂的端点
    endpoints = find_endpoints(binary_img)
    print(f"Endpoints found: {endpoints}")

    # 过滤出端点对
    pairs = find_closest_endpoint_pairs(endpoints, binary_img)
    print(f"Endpoint pairs to connect: {pairs}")
    pairs = check_pairs(pairs)
    print(f"Endpoint pairs to connect: {pairs}")

    # 将连接的端点对标记在图像中
    connected_image = np.copy(binary_img)

    # 使用cv2.line连接端点
    for (x1, y1), (x2, y2), _ in pairs:
        print()
        cv2.line(connected_image, (x1, y1), (x2, y2), (255), 1)

    # 显示连接后的图像
    # plt.imshow(connected_image, cmap='gray')
    # plt.title("Connected Endpoints")
    # plt.show()
    cv2.imwrite(path + savename, np.uint8(connected_image))

    # 去除小连通域
    connected_image = remove_small_regoins(connected_image, 50)
    cv2.imwrite(path + savename2, np.uint8(connected_image))

