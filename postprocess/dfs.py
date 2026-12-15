import heapq

# 定义8个方向：上下左右和四个对角线方向
directions = [(-1, 0), (1, 0), (0, -1), (0, 1),  # 上下左右
              (-1, -1), (-1, 1), (1, -1), (1, 1)]  # 四个对角线方向

def heuristic(x, y, end_x, end_y):
    """计算启发式估计值，使用曼哈顿距离作为启发式"""
    return abs(x - end_x) + abs(y - end_y)

def is_valid(x, y, grid):
    """检查坐标 (x, y) 是否在图像范围内，且该位置可通行"""
    return 0 <= x < len(grid) and 0 <= y < len(grid[0]) and grid[x][y] == 1

def a_star(start, end, grid):
    """A*算法寻找最短路径"""
    start_x, start_y = start
    start = (start_x, start_y)
    end_x, end_y = end
    end = (end_x, end_y)

    # 优先队列（堆）存储 f(n), g(n), (x, y) 元组
    open_list = []
    heapq.heappush(open_list, (0 + heuristic(start_x, start_y, end_x, end_y), 0, start_x, start_y))

    # 记录每个节点的父节点和g值
    g_values = {start: 0}
    came_from = {}

    # 访问标记
    visited = set()

    while open_list:
        _, g, x, y = heapq.heappop(open_list)

        if (x, y) == (end_x, end_y):
            # 找到终点，构建路径
            path = []
            while (x, y) in came_from:
                path.append((x, y))
                x, y = came_from[(x, y)]
            path.append((start_x, start_y))
            return path[::-1]  # 返回从起点到终点的路径

        if (x, y) in visited:
            continue
        visited.add((x, y))

        # 扩展邻居节点
        for dx, dy in directions:
            new_x, new_y = x + dx, y + dy
            if is_valid(new_x, new_y, grid):
                new_g = g + 1  # 每移动一步的代价为1
                if (new_x, new_y) not in g_values or new_g < g_values[(new_x, new_y)]:
                    g_values[(new_x, new_y)] = new_g
                    f = new_g + heuristic(new_x, new_y, end_x, end_y)
                    heapq.heappush(open_list, (f, new_g, new_x, new_y))
                    came_from[(new_x, new_y)] = (x, y)

    return None  # 如果没有找到路径，返回 None

if __name__ == '__main__':
    # 示例：指定起点和终点坐标，以及障碍信息
    # start = (4, 0)
    # end = (1, 4)

    start = (0, 1)
    end = (4, 2)

    # 4x4的网格，1表示可通行，0表示不可通行（障碍）
    grid = [
        [0, 1, 0, 0, 0],
        [0, 1, 0, 0, 1],
        [0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0],
        [1, 0, 1, 0, 0]
    ]
    # 找到从 start 到 end 的最短路径
    shortest_path = a_star(start, end, grid)

    # 输出结果
    if shortest_path:
        print(f"从 {start} 到 {end} 的最短路径：")
        print(shortest_path)
    else:
        print(f"从 {start} 到 {end} 没有找到路径。")