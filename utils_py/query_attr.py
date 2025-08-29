import numpy as np
import os.path as osp
import os
import math
from tqdm import tqdm
import argparse
from scipy.spatial.distance import cdist

def ivecs_read(fname):
    a = np.fromfile(fname, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy()


def fvecs_read(fname):
    return ivecs_read(fname).view('float32')


def get_strict_interval(x: int) -> tuple:
    """生成严格递增且不跨边界的区间，区间长度为 INTERVAL_LENGTH"""
    half_interval = INTERVAL_LENGTH // 2
    start = x - half_interval  # 向左延伸 half_interval
    end = x + half_interval    # 向右延伸 half_interval
    assert start >= 0 and end <= ATTRIBUTE_RANGE, f"区间 [{start}, {end}) 超出属性范围 [0, {ATTRIBUTE_RANGE})"
    return start, end

def ivecs_write(fname, vecs):
    """将整数向量保存为ivecs格式"""
    if vecs.dtype != np.int32:
        vecs = vecs.astype(np.int32)
    
    dim = vecs.shape[1]
    with open(fname, 'wb') as f:
        for vec in vecs:
            f.write(np.array([dim], dtype='int32').tobytes())
            f.write(vec.tobytes())
    
    print(f"已保存 {vecs.shape[0]} 个向量到 {fname} (ivecs格式)")


parser = argparse.ArgumentParser(description='属性查询和近邻计算')
parser.add_argument('--coverage', type=float, default=0.1, help='区间覆盖率 (默认: 0.1)')
parser.add_argument('--dataset', type=str, default='gist')
parser.add_argument('--range', type=int, default=10000)
args = parser.parse_args()

COVERAGE = args.coverage

DATASET = args.dataset     
if DATASET == 'sift':
    BASE_DIR = '/home/liuyuheng/VDB_onDevice_pre/EdgeRAG/B-Tree/main/sift_attr'
    base_path = "/data/liuyuheng/SIFT1M/sift_base.fvecs"
    query_path = "/data/liuyuheng/SIFT1M/sift_query.fvecs"
elif DATASET == 'paper':
    BASE_DIR = '/home/liuyuheng/VDB_onDevice_pre/EdgeRAG/B-Tree/main/paper_attr'
    base_path = "/data/liuyuheng/Paper/paper_base.fvecs"
    query_path = "/data/liuyuheng/Paper/paper_query.fvecs"
else:
    BASE_DIR = '/home/liuyuheng/VDB_onDevice_pre/EdgeRAG/B-Tree/main/gist_attr'
    base_path = "/data/liuyuheng/GIST1M/gist_base.fvecs"
    query_path = "/data/liuyuheng/GIST1M/gist_query.fvecs"

    
ATTRIBUTE_RANGE = args.range
print(pow(2, COVERAGE))
INTERVAL_LENGTH = int(ATTRIBUTE_RANGE * pow(2, COVERAGE))  # 1000
SAVE_DIR = osp.join(BASE_DIR, f"{DATASET}_attr_{COVERAGE}")
base_vectors = fvecs_read(base_path)  
query_vectors = fvecs_read(query_path) 
print("查询向量个数：", query_vectors.shape[0])
print("查询向量维度：", query_vectors.shape[1])
QUERY_SIZE = query_vectors.shape[0]

os.makedirs(SAVE_DIR, exist_ok=True)
half_interval = INTERVAL_LENGTH // 2

query_attrs = np.random.randint(
    low=half_interval, 
    high=ATTRIBUTE_RANGE - half_interval,
    size=QUERY_SIZE,
    dtype=np.int32
)

np.save(osp.join(SAVE_DIR, f'query_attribute_int32.npy'), query_attrs)
print("查询属性文件已保存，范围严格满足 start < end")


try:
    base_attrs = np.load(osp.join(BASE_DIR, 'attribute_int32.npy'))
except FileNotFoundError:
    print("警告：未找到 base 属性文件，请确保已生成")

query_attrs = np.load(osp.join(SAVE_DIR, f'query_attribute_int32.npy'))


K = 100 
gt_matrix = np.empty((QUERY_SIZE, K), dtype=np.int32)
for q_idx, x in tqdm(enumerate(query_attrs)):
    start, end = get_strict_interval(x)
    
    mask = (base_attrs >= start) & (base_attrs <= end)
    candidate_indices = np.where(mask)[0]

    if len(candidate_indices) == 0:
        print(f"警告: 查询 {q_idx} 没有候选向量 (属性值: {x}, 范围: [{start}, {end}])")
        gt_matrix[q_idx] = np.zeros(K, dtype=np.int32)
        continue
    
    # 计算k近邻
    query_vec = query_vectors[q_idx]
    candidate_vectors = base_vectors[candidate_indices]
    
    # 计算欧氏距离
    # distances = np.linalg.norm(candidate_vectors - query_vec, axis=1)

    # 使用scipy的cdist计算欧氏距离，比原始方法更快
    query_vec_reshaped = query_vec.reshape(1, -1)
    distances = cdist(query_vec_reshaped, candidate_vectors, 'euclidean')[0]
    
    # # 获取前K个最近邻的索引（基于候选集）
    # topk_indices = candidate_indices[np.argsort(distances)[:K]]
    # 获取前K个最近邻的索引（基于候选集）
    
    k_actual = min(len(candidate_indices), K)
    if k_actual < K:
        # 候选向量数量不足K，进行填充
        topk_indices = np.zeros(K, dtype=np.int32)
        nearest_indices = np.argsort(distances)[:k_actual]
        topk_indices[:k_actual] = candidate_indices[nearest_indices]
    else:
        nearest_indices = np.argsort(distances)[:K]
        topk_indices = candidate_indices[nearest_indices]

    # 保存结果
    gt_matrix[q_idx] = topk_indices
    
    if (q_idx + 1) % 100 == 0:
        print(f"已处理 {q_idx + 1}/{QUERY_SIZE} 个查询")

# 保存groundtruth为ivecs形式
output_ivecs = osp.join(SAVE_DIR, 'groundtruth.ivecs')
ivecs_write(output_ivecs, gt_matrix)
print(f"Groundtruth文件已保存至 {output_ivecs}，形状为 {gt_matrix.shape}")

# output_path = osp.join(SAVE_DIR, f'gist_groundtruth.npy')
# np.save(output_path, gt_matrix)
# print(f"Groundtruth文件已保存至 {output_path}，形状为 {gt_matrix.shape}")


# input_npy = output_path
# output_txt = osp.join(SAVE_DIR, 'gist_groundtruth.txt')

# # 加载数据
# print("正在加载groundtruth数据...")
# gt_data = np.load(input_npy)
# print("数据形状:", gt_data.shape)
# print("数据类型:", gt_data.dtype)

# # 验证数据格式
# if gt_data.ndim not in [1, 2]:
#     raise ValueError("Groundtruth数据应为1D或2D数组")

# # 写入txt文件
# print("正在写入txt文件...")
# with open(output_txt, 'w') as f:
#     for row in gt_data:
#         if gt_data.ndim == 1:  # 处理1D数组
#             line = f"{row}"
#         else:                   # 处理2D数组
#             line = " ".join(map(str, row))
#         f.write(line + "\n")

# print(f"结果已保存至: {output_txt}")
# print("样例首行内容:", open(output_txt).readline().strip())