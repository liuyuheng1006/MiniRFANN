#ifndef BPTREE_COMMON_H
#define BPTREE_COMMON_H

#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <set>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <time.h>
#include <unordered_set>
#include <unordered_map>
#include <string>
#include <chrono>
#include "cnpy.h"
#include <sys/resource.h>

const size_t BLOCK_SIZE = 4096;
const size_t PQ_CODE_SIZE = 64;

#pragma pack(push, 1)
struct Metadata {
    long long root_offset = -1;      
    long long first_leaf_offset = -1;
    char padding[BLOCK_SIZE - 16];  
};
#pragma pack(pop)
static_assert(sizeof(Metadata) == BLOCK_SIZE, "Metadata size must be 4096 bytes");

// 节点参数
const int INTERNAL_ORDER = 100;
const int INTERNAL_MAX_KEYS = INTERNAL_ORDER - 1;
const int CLUSTER_MAXIMUM = 4096;
const int LEAF_MAX_KEYS = 50;

class DiskManager {
private:
    std::fstream file_;
    std::string filename_;

public:
    DiskManager(const std::string& filename);
    ~DiskManager();

    long long getFileSize();
    void ReadBlock(long long offset, char* buffer);
    void WriteBlock(long long offset, const char* buffer);
    long long AllocateBlock();
};

class MemoryMonitor {
private:
    size_t peak_memory = 0;

public:
    size_t getCurrentMemoryUsage();
    size_t getPeakMemory();
    void printMemoryUsage(const std::string& tag);
};

template<typename T>
std::vector<T> readNpy(const char *file_path, std::vector<size_t>& shape) {
    cnpy::NpyArray arr = cnpy::npy_load(file_path);
    size_t word_size = arr.word_size;
    // false: C顺序(行优先，默认)
    // index = i * (shape[1] * shape[2]) + j * shape[2] + k;
    // true: Fortran顺序(列优先)
    bool fortran_order = arr.fortran_order;
    shape = arr.shape;
    size_t num_dims = shape.size();
    T* data = arr.data<T>();
    return std::vector<T>(data, data+arr.num_vals);
}

// 参数结构体
struct ProgramArgs {
    // 数据集
    std::string dataset;
    // 基本路径
    std::string raw_dir = "/data/liuyuheng/GIST1M/gist";
    std::string pq_dir = "./gist_pq_nlist4096_m64_b8";
    std::string attr_dir = "./gist_attr_0.01";
    std::string index_dir = "./index";
    // std::string output_dir = "";
    // 量化文件路径
    std::string cluster_id_path;
    std::string coarse_codebook_path;
    std::string pq_codebook_path;
    std::string pq_codes_path;
    // 属性文件路径
    std::string attribute_file;
    std::string query_attr_file;
    // std::string groundtruth_file;
    // 原始文件路径
    std::string query_file;
    std::string base_file;
    // 索引文件
    std::string attrBPlusTree_index;
    std::string clusBPlusTree_index;
    // 输出文件
    std::string result_output_file = "./output/res.txt";
    std::string log_output_file = "./output/log.txt";
    std::string stats_output_file = "./output/stats.txt";
    
    // 搜索参数
    int L = -1;                    // 候选点上限
    int coarse_topk = 2750;        // 重排点数量
    int exact_topk = 100;          // 最终结果数量
    int num_queries = 1000;        // 查询数量
    int dim = 960;                 // 向量维度
    bool build_index = false;      // 是否构建索引
    float cluster_coverage = 0.09;
    float range_coverage = 0.01;
    
    void update_paths();
};

// 参数解析函数
bool parseArgs(int argc, char* argv[], ProgramArgs& args);
void printUsage(const char* programName);

// 添加原始向量管理类声明
class OriginalVectors {
private:
    std::string filename_;
    std::fstream file_;
    size_t vector_dim_;
    size_t vector_size_bytes_;
    bool is_fvecs_format_;

public:
    OriginalVectors(const std::string& filename, size_t dim, bool is_fvecs = true);
    ~OriginalVectors();

    std::vector<float> getVector(int32_t id);
    std::vector<std::vector<float>> getVectors(const std::vector<int32_t>& ids);
};

// 工具函数声明
float compute_l2_distance(const std::vector<float>& v1, const std::vector<float>& v2);
float fvec_L2sqr_avx(const float* x, const float* y, size_t d);
std::pair<int, int> get_strict_interval(int x, float coverage);
std::vector<int32_t> computeClusterDistances(
    const std::vector<float>& query, 
    const std::vector<float>& coarse_codebook,
    const std::vector<size_t>& coarse_codebook_shape);
std::vector<std::vector<float>> precompute_distance_tables(
    const std::vector<float>& query,
    const std::vector<float>& pq_codebook,
    const std::vector<size_t>& pq_codebook_shape);
std::vector<std::vector<float>> readFvecs(const std::string& filename, int max_num = -1);
std::vector<std::vector<int>> readIvecs(const std::string& filename, int max_num = -1);
std::vector<float> computeRecallAtK(const std::vector<std::vector<int>>& results, 
                                   const std::vector<std::vector<int>>& groundtruth, 
                                   const std::vector<int>& k_values);

#endif // BPTREE_COMMON_H 