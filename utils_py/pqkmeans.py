import numpy as np
import faiss
import os
import argparse
import time


def ivecs_read(fname):
    a = np.fromfile(fname, dtype='int32')
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy()

def fvecs_read(fname):
    return ivecs_read(fname).view('float32')

def parse_args():
    parser = argparse.ArgumentParser(description='PQ-KMeans向量量化工具')
    
    # 参数设置
    parser.add_argument('--dim', type=int, default=960, help='向量维度')
    parser.add_argument('--nlist', type=int, default=2048, help='聚类中心数量')
    parser.add_argument('--m', type=int, default=480, help='PQ子空间数量')
    parser.add_argument('--bits', type=int, default=8, help='每子空间量化比特数')
    parser.add_argument('--dataset', type=str, default='gist', help='量化的数据集')
    parser.add_argument('--base_path', type=str, default='/home/liuyuheng/VDB_onDevice_pre/EdgeRAG/Naive-RAG/gist-1M/gist/gist_base.fvecs', help='数据集路径')
    parser.add_argument('--train_path', type=str, default='/home/liuyuheng/VDB_onDevice_pre/EdgeRAG/Naive-RAG/gist-1M/gist/gist_learn.fvecs', help='训练集路径')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录路径')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    dataset = args.dataset
    d = args.dim                  # 向量维度
    nlist = args.nlist            # 聚类中心数量
    m = args.m                    # PQ子空间数量
    bits = args.bits              # 每子空间量化比特数
    
    if dataset == 'sift':
        base_path = f'/data/liuyuheng/SIFT1M/sift_base.fvecs'
        train_path = f'/data/liuyuheng/SIFT1M/sift_learn.fvecs'
    elif dataset =='paper':
        base_path = f'/data/liuyuheng/Paper/paper_base.fvecs'
        train_path = f'/data/liuyuheng/Paper/paper_learn.fvecs'
    else:
        base_path = f'/data/liuyuheng/GIST1M/gist_base.fvecs'
        train_path = f'/data/liuyuheng/GIST1M/gist_learn.fvecs'
    if args.output_dir is None:
        dir = f"./{dataset}_pq_nlist{nlist}_m{m}"
    else:
        dir = args.output_dir
    
    os.makedirs(dir, exist_ok=True)
    
    print(f"参数配置:")
    print(f"  向量维度(d): {d}")
    print(f"  聚类中心数量(nlist): {nlist}")
    print(f"  PQ子空间数量(m): {m}")
    print(f"  每子空间量化比特数(bits): {bits}")
    print(f"  数据集路径: {base_path}")
    print(f"  训练集路径: {train_path}")
    print(f"  输出目录: {dir}")
    
    # 加载数据
    print("加载数据...")
    data_start_time = time.time()
    data = fvecs_read(base_path)
    train = fvecs_read(train_path)
    data_end_time = time.time()
    data_load_time = data_end_time - data_start_time
    print(f"数据集形状: {data.shape}")
    print(f"训练集形状: {train.shape}")
    print(f"数据加载时间: {data_load_time:.2f}秒")
    
    # 检查参数有效性
    if m > d:
        raise ValueError(f"PQ子空间数量(m={m})不能大于向量维度(d={d})")
    if d % m != 0:
        print(f"警告: 向量维度({d})不能被PQ子空间数量({m})整除，可能影响量化效果")

    # 创建索引
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, bits)

    print("开始训练索引...")
    train_start_time = time.time()
    index.train(train)
    train_end_time = time.time()
    train_time = train_end_time - train_start_time
    print(f"索引训练完成，耗时: {train_time:.2f}秒")
    
    print("添加数据到索引...")
    add_start_time = time.time()
    index.add(data)
    add_end_time = time.time()
    add_time = add_end_time - add_start_time
    print(f"数据添加完成，耗时: {add_time:.2f}秒")
    print("索引中的向量总数:", index.ntotal) 

    # 获取聚类ID
    print("获取聚类ID...")
    cluster_start_time = time.time()
    _, cluster_ids = quantizer.search(data, 1)
    cluster_ids = cluster_ids.ravel().astype(np.int32)
    cluster_end_time = time.time()
    cluster_time = cluster_end_time - cluster_start_time
    print(f"聚类ID获取完成，耗时: {cluster_time:.2f}秒")

    # 提取PQ编码
    print("提取PQ编码...")
    pq_start_time = time.time()
    pq_codes = index.pq.compute_codes(data.astype(np.float32))
    pq_end_time = time.time()
    pq_time = pq_end_time - pq_start_time
    print(f"PQ编码提取完成，耗时: {pq_time:.2f}秒")
    print("PQ编码形状:", pq_codes.shape)

    # 提取码本
    print("提取码本...")
    codebook_start_time = time.time()
    # 提取粗聚类码本（粗聚类中心）
    coarse_codebook = np.vstack([
        quantizer.reconstruct(i) 
        for i in range(nlist)
    ]).astype(np.float32)
    # 提取PQ量化码本
    pq_codebook = faiss.vector_to_array(index.pq.centroids).reshape(m, 2**bits, d//m)
    codebook_end_time = time.time()
    codebook_time = codebook_end_time - codebook_start_time
    print(f"码本提取完成，耗时: {codebook_time:.2f}秒")

    # 保存结果
    print("保存结果...")
    save_start_time = time.time()
    np.save(os.path.join(dir, f'cluster_ids.npy'), cluster_ids)
    np.save(os.path.join(dir, f'pq_codes.npy'), pq_codes)
    np.save(os.path.join(dir, f'coarse_codebook.npy'), coarse_codebook)
    np.save(os.path.join(dir, f'pq_codebook.npy'), pq_codebook)
    save_end_time = time.time()
    save_time = save_end_time - save_start_time
    print(f"结果保存完成，耗时: {save_time:.2f}秒")

    # 记录总时间和各阶段时间
    total_time = data_load_time + train_time + add_time + cluster_time + pq_time + codebook_time + save_time
    
    # 将时间信息保存到文件
    time_info = {
        "数据加载时间": data_load_time,
        "索引训练时间": train_time,
        "数据添加时间": add_time,
        "聚类ID获取时间": cluster_time,
        "PQ编码提取时间": pq_time,
        "码本提取时间": codebook_time,
        "结果保存时间": save_time,
        "总耗时": total_time
    }
    
    # 保存时间信息到文本文件
    with open(os.path.join(dir, 'time_info.txt'), 'w') as f:
        f.write(f"PQ-KMeans向量量化时间统计 (dataset={dataset}, nlist={nlist}, m={m}, bits={bits})\n")
        f.write("-" * 60 + "\n")
        for key, value in time_info.items():
            f.write(f"{key}: {value:.2f}秒\n")
    
    print("-" * 40)
    print(f"总耗时: {total_time:.2f}秒")
    print(f"其中:")
    print(f"  - 索引训练时间: {train_time:.2f}秒 ({train_time/total_time*100:.1f}%)")
    print(f"  - 数据添加时间: {add_time:.2f}秒 ({add_time/total_time*100:.1f}%)")
    print(f"聚类ID: cluster_ids.npy")           # 应为 (1000000,)，每个元素是0~nlist-1的整数
    print(f"粗量化码本: coarse_codebook.npy")    # 应为 (nlist, d)
    print(f"PQ编码: pq_codes.npy")               # 应为 (1000000, m)，每个元素是0~255的整数
    print(f"PQ子码本: pq_codebook.npy")          # 应为 (m, 2^bits, d//m)
    print(f"时间统计: time_info.txt")
    print(f"所有文件已保存到目录: {dir}")

if __name__ == "__main__":
    main()