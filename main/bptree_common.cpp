#include "bptree_common.h"
#include <iostream>
#include <cstring>
#include <immintrin.h>
#include <sys/stat.h>
#include <unistd.h>

size_t MemoryMonitor::getCurrentMemoryUsage() {
    size_t current = 0;
    FILE* fp = fopen("/proc/self/status", "r");
    if (fp != nullptr) {
        char line[128];
        while (fgets(line, 128, fp) != nullptr) {
            if (strncmp(line, "VmRSS:", 6) == 0) {
                // VmRSS行格式: "VmRSS: 9999 kB"
                long rss = 0;
                sscanf(line + 6, "%ld", &rss);
                current = rss * 1024; // 转换为字节
                break;
            }
        }
        fclose(fp);
    }
    if (current == 0) {
        fp = fopen("/proc/self/statm", "r");
        if (fp != nullptr) {
            long rss = 0;
            if (fscanf(fp, "%*s%ld", &rss) == 1) {
                current = rss * sysconf(_SC_PAGESIZE);
            }
            fclose(fp);
        }
    }
    if (current > peak_memory) {
        peak_memory = current;
    }
    return current;
}
    
size_t MemoryMonitor::getPeakMemory() {
    size_t peak = 0;
    FILE* fp = fopen("/proc/self/status", "r");
    if (fp != nullptr) {
        char line[128];
        while (fgets(line, 128, fp) != nullptr) {
            if (strncmp(line, "VmHWM:", 6) == 0) {
                // VmHWM行格式: "VmHWM: 9999 kB"
                long hwm = 0;
                sscanf(line + 6, "%ld", &hwm);
                peak = hwm * 1024; // 转换为字节
                break;
            }
        }
        fclose(fp);
    }
    return (peak > peak_memory) ? peak : peak_memory;
}
    
void MemoryMonitor::printMemoryUsage(const std::string& tag) {
    size_t current = MemoryMonitor::getCurrentMemoryUsage();
    size_t peak = MemoryMonitor::getPeakMemory();
    std::cout << tag << " - 当前内存使用: " << (current / 1024 / 1024) 
                << " MB, 峰值: " << (peak / 1024 / 1024) << " MB" << std::endl;
}

std::vector<float> computeRecallAtK(const std::vector<std::vector<int>>& results, 
                                   const std::vector<std::vector<int>>& groundtruth, 
                                   const std::vector<int>& k_values) {
    std::vector<float> recalls(k_values.size(), 0.0f);
    int nq = results.size();
    
    for (int q = 0; q < nq; q++) {
        const std::vector<int>& gt = groundtruth[q];
        const std::vector<int>& res = results[q];
        int gt_size = gt.size();
        
        for (size_t i = 0; i < k_values.size(); i++) {
            int k = k_values[i];
            int correct = 0;
            
            for (int j = 0; j < std::min(gt_size, k); j++) {
                for (int l = 0; l < k && l < res.size(); l++) {
                    if (res[l] == gt[j]) {
                        correct++;
                        break;
                    }
                }
            }
            recalls[i] += static_cast<float>(correct) / std::min(k, gt_size);
        }
    }
    for (size_t i = 0; i < recalls.size(); i++) {
        recalls[i] /= nq;
    }
    return recalls;
}


DiskManager::DiskManager(const std::string& filename) : filename_(filename) {
    file_.open(filename, std::ios::binary | std::ios::in | std::ios::out);
    if (!file_) {
        // 创建新文件并初始化元数据
        file_.open(filename, std::ios::binary | std::ios::out);
        file_.close();
        file_.open(filename, std::ios::binary | std::ios::in | std::ios::out);
        if (!file_) throw std::runtime_error("Cannot create file");
        
        Metadata meta;
        meta.root_offset = -1;
        meta.first_leaf_offset = -1;
        WriteBlock(0, reinterpret_cast<const char*>(&meta));
    }
}

DiskManager::~DiskManager() { 
    file_.close(); 
}

long long DiskManager::getFileSize() {
    file_.seekg(0, std::ios::end);
    long long file_size = file_.tellg();
    return file_size;
}

void DiskManager::ReadBlock(long long offset, char* buffer) {
    // 检查文件定位，定位至偏移量
    file_.seekg(offset);
    if (!file_.good()) {
        throw std::runtime_error("ReadBlock定位失败, 偏移量: " + std::to_string(offset));
    }
    // 检查文件大小
    file_.seekg(0, std::ios::end);
    long long file_size = file_.tellg();
    if (offset + static_cast<long long>(BLOCK_SIZE) > file_size) {
        throw std::runtime_error("ReadBlock超出文件末尾, 偏移量: " + std::to_string(offset) + "; 文件大小: " + std::to_string(file_size));
    }
    // 重文件定位至offset
    file_.seekg(offset);
    if (!file_.read(buffer, BLOCK_SIZE)) {
        throw std::runtime_error("Read failed at offset " + std::to_string(offset));
    }
}

void DiskManager::WriteBlock(long long offset, const char* buffer) {
    file_.seekp(offset);
    if (!file_.good()) {
        throw std::runtime_error("WriteBlock定位失败, 偏移量: " + std::to_string(offset));
    }
    if (!file_.write(buffer, BLOCK_SIZE)) {
        throw std::runtime_error("Write failed at offset " + std::to_string(offset));
    }
    file_.flush();
}

long long DiskManager::AllocateBlock() {
    // 定位至文件末尾
    file_.seekg(0, std::ios::end);
    if (!file_.good()) {
        throw std::runtime_error("AllocateBlock定位文件末尾失败: " + std::string(strerror(errno)));
    }
    // 获取当前文件大小
    const long long offset = file_.tellg();
    if (offset == -1) {
        throw std::runtime_error("AllocateBlock获取文件大小失败: " + std::string(strerror(errno)));
    }
    // 写入空白新块
    char empty[BLOCK_SIZE] = {0};
    WriteBlock(offset, empty);

    // 验证文件扩展是否成功
    file_.seekg(0, std::ios::end);
    const long long new_size = file_.tellg();
    if (new_size != offset + BLOCK_SIZE) {
        throw std::runtime_error("文件扩展失败: 预期大小=" + std::to_string(offset + BLOCK_SIZE) 
            + ", 实际大小=" + std::to_string(new_size));
    }
    // 返回新块起始位置
    return offset;
}

// 参数处理实现
void ProgramArgs::update_paths() {
    int status = mkdir(index_dir.c_str(), S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH);
    if (status != 0) {
        std::cerr << "警告: 无法创建索引目录: " << index_dir << std::endl;
    } else {
        std::cout << "已创建索引目录: " << index_dir << std::endl;
    }

    cluster_id_path = pq_dir + "/cluster_ids.npy";
    coarse_codebook_path = pq_dir + "/coarse_codebook.npy";
    pq_codebook_path = pq_dir + "/pq_codebook.npy";
    pq_codes_path = pq_dir + "/pq_codes.npy";

    attribute_file = attr_dir + "/attribute_int32.npy";
    query_attr_file = attr_dir + "/query_attribute_int32.npy";
    // groundtruth_file = attr_dir + 

    query_file = raw_dir + "/" + dataset + "_query.fvecs";
    base_file = raw_dir + "/" + dataset + "_base.fvecs";

    attrBPlusTree_index = index_dir + "/" + dataset + "_attr_bp.index";
    clusBPlusTree_index = index_dir + "/" + dataset + "_clus_bp.index";
}

void printUsage(const char* programName) {
    std::cout << "用法: " << programName << " [选项]" << std::endl;
    std::cout << "选项:" << std::endl;
    std::cout << "  -d, --data-dir PATH       设置数据目录路径 (默认: ./gist_pq_nlist4096_m64_b8)" << std::endl;
    std::cout << "  -i, --index-file PATH     设置索引文件路径" << std::endl;
    std::cout << "  -r, --result-file PATH    设置结果输出文件路径" << std::endl;
    std::cout << "  -l, --log-file PATH       设置日志输出文件路径" << std::endl;
    std::cout << "  -s, --stats-file PATH     设置统计数据输出文件路径" << std::endl;
    std::cout << "  -c, --coverage N          设置聚类覆盖比例" << std::endl;
    std::cout << "  -L, --candidates N        设置候选结果集大小L" << std::endl;
    std::cout << "  -k, --coarse-topk N       设置粗排序结果集大小" << std::endl;
    std::cout << "  -e, --exact-topk N        设置精确排序结果集大小" << std::endl;
    std::cout << "  -q, --num-queries N       设置查询数量" << std::endl;
    std::cout << "  -b, --build-index         构建索引模式" << std::endl;
    std::cout << "  -t, --tree-type TYPE      设置树类型 (attr: 属性树, clus: 聚类树)" << std::endl;
    std::cout << "  -h, --help                显示帮助信息" << std::endl;
}

bool parseArgs(int argc, char* argv[], ProgramArgs& args) {
    // 解析需要值的参数
    auto parseValueArg = [&](int& i, const std::string& arg, auto& value, const char* errorMsg) -> bool {
        if (i + 1 < argc) {
            value = argv[++i];
            return true;
        } else {
            std::cerr << "错误: " << arg << " " << errorMsg << std::endl;
            return false;
        }
    };

    // 解析整数参数
    auto parseIntArg = [&](int& i, const std::string& arg, int& value, const char* errorMsg) -> bool {
        if (i + 1 < argc) {
            try {
                value = std::stoi(argv[++i]);
                return true;
            } catch (const std::exception& e) {
                std::cerr << "错误: " << arg << " 参数不是有效整数" << std::endl;
                return false;
            }
        } else {
            std::cerr << "错误: " << arg << " " << errorMsg << std::endl;
            return false;
        }
    };

    // 解析浮点数参数
    auto parseFloatArg = [&](int& i, const std::string& arg, float& value, const char* errorMsg) -> bool {
        if (i + 1 < argc) {
            try {
                value = std::stof(argv[++i]);
                return true;
            } catch (const std::exception& e) {
                std::cerr << "错误: " << arg << " 参数不是有效浮点数" << std::endl;
                return false;
            }
        } else {
            std::cerr << "错误: " << arg << " " << errorMsg << std::endl;
            return false;
        }
    };

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return false;
        } else if (arg == "-data" || arg == "--dataset") {
            if (!parseValueArg(i, arg, args.dataset, "需要一个参数")) return false;
        } else if (arg == "-raw" || arg == "--raw-dir") {
            if (!parseValueArg(i, arg, args.raw_dir, "需要一个参数")) return false;
        } else if (arg == "-pq" || arg == "--pq-dir") {
            if (!parseValueArg(i, arg, args.pq_dir, "需要一个参数")) return false;
        } else if (arg == "-attr" || arg == "--attr-dir") {
            if (!parseValueArg(i, arg, args.attr_dir, "需要一个参数")) return false;
        } else if (arg == "-res" || arg == "--result-file") {
            if (!parseValueArg(i, arg, args.result_output_file, "需要一个参数")) return false;
        } else if (arg == "-log" || arg == "--log-file") {
            if (!parseValueArg(i, arg, args.log_output_file, "需要一个参数")) return false;
        } else if (arg == "-stat" || arg == "--stats-file") {
            if (!parseValueArg(i, arg, args.stats_output_file, "需要一个参数")) return false;
        } else if (arg == "-cluster" || arg == "--cluster_coverage") {
            if (!parseFloatArg(i, arg, args.cluster_coverage, "需要一个浮点数参数")) return false;
        } else if (arg == "-range" || arg == "--range_coverage") {
            if (!parseFloatArg(i, arg, args.range_coverage, "需要一个浮点数参数")) return false;
        } else if (arg == "-L" || arg == "--candidates") {
            if (!parseIntArg(i, arg, args.L, "需要一个整数参数")) return false;
        } else if (arg == "-coarse" || arg == "--coarse-topk") {
            if (!parseIntArg(i, arg, args.coarse_topk, "需要一个整数参数")) return false;
        } else if (arg == "-q" || arg == "--num-queries") {
            if (!parseIntArg(i, arg, args.num_queries, "需要一个整数参数")) return false;
        } else if (arg == "-d" || arg == "--dim") {
            if (!parseIntArg(i, arg, args.dim, "需要一个整数参数")) return false;
        } else if (arg == "-b" || arg == "--build-index") {
            args.build_index = true;
        } else {
            std::cerr << "未知参数: " << arg << std::endl;
            printUsage(argv[0]);
            return false;
        }
    }
    
    // 更新依赖于base_dir的路径
    args.update_paths();
    return true;
}

// OriginalVectors类实现
OriginalVectors::OriginalVectors(const std::string& filename, size_t dim, bool is_fvecs) : 
    filename_(filename), vector_dim_(dim), is_fvecs_format_(is_fvecs) {

    vector_size_bytes_ = dim * sizeof(float);
    // 打开文件
    file_.open(filename, std::ios::binary | std::ios::in);
    if (!file_) {
        throw std::runtime_error("无法打开原始向量文件: " + filename);
    }
}

OriginalVectors::~OriginalVectors() {
    if (file_.is_open()) {
        file_.close();
    }
}

std::vector<float> OriginalVectors::getVector(int32_t id) {
    std::vector<float> vector(vector_dim_);
    
    if (is_fvecs_format_) {
        // fvecs格式: [维度(int32)|数据(float32 x 维度)]
        size_t offset = id * (sizeof(int32_t) + vector_size_bytes_);
        file_.seekg(offset);
        if (!file_.good()) {
            throw std::runtime_error("读取向量失败，ID: " + std::to_string(id));
        }
        
        // 读取维度
        int32_t dim;
        file_.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
        
        if (dim != vector_dim_) {
            throw std::runtime_error("向量维度不匹配: 期望 " + std::to_string(vector_dim_) + 
                                    ", 实际 " + std::to_string(dim));
        }
        
        // 读取向量数据
        file_.read(reinterpret_cast<char*>(vector.data()), vector_size_bytes_);
    } else {
        // 普通二进制格式: [数据(float32 x 维度)]
        file_.seekg(id * vector_size_bytes_);
        if (!file_.good()) {
            throw std::runtime_error("读取向量失败，ID: " + std::to_string(id));
        }
        
        // 读取向量数据
        file_.read(reinterpret_cast<char*>(vector.data()), vector_size_bytes_);
    }
    
    return vector;
}

std::vector<std::vector<float>> OriginalVectors::getVectors(const std::vector<int32_t>& ids) {
    std::vector<std::vector<float>> vectors;
    vectors.reserve(ids.size());
    
    for (int32_t id : ids) {
        vectors.push_back(getVector(id));
    }
    
    return vectors;
}

// 工具函数实现
float compute_l2_distance(const std::vector<float>& v1, const std::vector<float>& v2) {
    if (v1.size() != v2.size()) {
        throw std::runtime_error("向量维度不匹配");
    }
    
    float distance = 0.0f;
    for (size_t i = 0; i < v1.size(); ++i) {
        float diff = v1[i] - v2[i];
        distance += diff * diff;
    }
    
    return distance;
}

float fvec_L2sqr_avx(const float* x, const float* y, size_t d) {
    __m256 msum1 = _mm256_setzero_ps();
    __m256 msum2 = _mm256_setzero_ps();
    __m256 msum3 = _mm256_setzero_ps();
    __m256 msum4 = _mm256_setzero_ps();
    
    size_t i;
    // 循环展开，一次处理32个元素
    for (i = 0; i + 31 < d; i += 32) {
        _mm_prefetch((const char*)(x + i + 32), _MM_HINT_T0);
        _mm_prefetch((const char*)(y + i + 32), _MM_HINT_T0);
        
        __m256 mx1 = _mm256_loadu_ps(x + i);
        __m256 my1 = _mm256_loadu_ps(y + i);
        __m256 mdiff1 = _mm256_sub_ps(mx1, my1);
        msum1 = _mm256_add_ps(msum1, _mm256_mul_ps(mdiff1, mdiff1));
        
        __m256 mx2 = _mm256_loadu_ps(x + i + 8);
        __m256 my2 = _mm256_loadu_ps(y + i + 8);
        __m256 mdiff2 = _mm256_sub_ps(mx2, my2);
        msum2 = _mm256_add_ps(msum2, _mm256_mul_ps(mdiff2, mdiff2));
        
        __m256 mx3 = _mm256_loadu_ps(x + i + 16);
        __m256 my3 = _mm256_loadu_ps(y + i + 16);
        __m256 mdiff3 = _mm256_sub_ps(mx3, my3);
        msum3 = _mm256_add_ps(msum3, _mm256_mul_ps(mdiff3, mdiff3));
        
        __m256 mx4 = _mm256_loadu_ps(x + i + 24);
        __m256 my4 = _mm256_loadu_ps(y + i + 24);
        __m256 mdiff4 = _mm256_sub_ps(mx4, my4);
        msum4 = _mm256_add_ps(msum4, _mm256_mul_ps(mdiff4, mdiff4));
    }
    
    for (; i + 7 < d; i += 8) {
        __m256 mx = _mm256_loadu_ps(x + i);
        __m256 my = _mm256_loadu_ps(y + i);
        __m256 mdiff = _mm256_sub_ps(mx, my);
        msum1 = _mm256_add_ps(msum1, _mm256_mul_ps(mdiff, mdiff));
    }
    
    msum1 = _mm256_add_ps(msum1, msum2);
    msum3 = _mm256_add_ps(msum3, msum4);
    msum1 = _mm256_add_ps(msum1, msum3);

    float remaining = 0.0f;
    for (; i < d; i++) {
        float diff = x[i] - y[i];
        remaining += diff * diff;
    }

    __m128 sum_4 = _mm_add_ps(_mm256_extractf128_ps(msum1, 0), _mm256_extractf128_ps(msum1, 1));
    __m128 sum_2 = _mm_add_ps(sum_4, _mm_movehl_ps(sum_4, sum_4));
    __m128 sum_1 = _mm_add_ss(sum_2, _mm_shuffle_ps(sum_2, sum_2, 1));

    float result;
    _mm_store_ss(&result, sum_1);
    return result + remaining;
}

std::pair<int, int> get_strict_interval(int x, float coverage) {
    int ATTRIBUTE_RANGE = 10000;                   
    int INTERVAL_LENGTH = int(ATTRIBUTE_RANGE * coverage);
    int start = x - INTERVAL_LENGTH / 2;  
    int end = x + INTERVAL_LENGTH / 2;   

    return {start, end};
}

std::vector<int32_t> computeClusterDistances(
    const std::vector<float>& query, 
    const std::vector<float>& coarse_codebook,
    const std::vector<size_t>& coarse_codebook_shape) {
    
    int num_clusters = coarse_codebook_shape[0];
    int dim = coarse_codebook_shape[1];
    
    std::vector<std::pair<int32_t, float>> cluster_distances;
    cluster_distances.reserve(num_clusters);
    
    for (int i = 0; i < num_clusters; i++) {
        float distance = 0.0f;
        for (int j = 0; j < dim; j++) {
            float diff = query[j] - coarse_codebook[i * dim + j];
            distance += diff * diff;
        }
        cluster_distances.emplace_back(i, distance);
    }

    std::sort(cluster_distances.begin(), cluster_distances.end(),
        [](const auto& a, const auto& b) {
            return a.second < b.second;
        });
    
    std::vector<int32_t> sorted_cluster_ids;
    sorted_cluster_ids.reserve(num_clusters);
    for (const auto& pair : cluster_distances) {
        sorted_cluster_ids.push_back(pair.first);
    }
    
    return sorted_cluster_ids;
}

std::vector<std::vector<float>> precompute_distance_tables(
    const std::vector<float>& query,
    const std::vector<float>& pq_codebook,
    const std::vector<size_t>& pq_codebook_shape) 
{
    const int m = pq_codebook_shape[0];          // 子空间数量
    const int ks = pq_codebook_shape[1];         // 每子空间码字数 (2^bits)
    const int d_sub = pq_codebook_shape[2];      // 子空间维度
    
    std::vector<std::vector<float>> dist_tables(m);
    
    // 分割查询向量到各子空间
    std::vector<std::vector<float>> query_sub(m);
    for (int i = 0; i < m; ++i) {
        query_sub[i].resize(d_sub);
        auto start = query.begin() + i * d_sub;
        std::copy(start, start + d_sub, query_sub[i].begin());
    }
    
    // 计算每个子空间的码本距离
    for (int i = 0; i < m; ++i) {
        dist_tables[i].resize(ks);
        for (int j = 0; j < ks; ++j) {
            float dist = 0.0f;
            // 码本中第i子空间第j码字的起始位置
            const float* code_ptr = &pq_codebook[i * ks * d_sub + j * d_sub];
            // 计算L2距离平方
            for (int k = 0; k < d_sub; ++k) {
                float diff = query_sub[i][k] - code_ptr[k];
                dist += diff * diff;
            }
            dist_tables[i][j] = dist;
        }
    }
    return dist_tables;
} 

std::vector<std::vector<float>> readFvecs(const std::string& filename, int max_num) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("无法打开文件: " + filename);
    }

    std::vector<std::vector<float>> vectors;
    int dimension;
    
    while (file.read(reinterpret_cast<char*>(&dimension), sizeof(int))) {
        std::vector<float> vector(dimension);
        file.read(reinterpret_cast<char*>(vector.data()), dimension * sizeof(float));
        vectors.push_back(vector);
        
        if (max_num > 0 && vectors.size() >= static_cast<size_t>(max_num)) {
            break;
        }
    }
    
    return vectors;
}

std::vector<std::vector<int>> readIvecs(const std::string& filename, int max_num) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("无法打开文件: " + filename);
    }

    std::vector<std::vector<int>> vectors;
    int dimension;
    
    while (file.read(reinterpret_cast<char*>(&dimension), sizeof(int))) {
        std::vector<int> vector(dimension);
        file.read(reinterpret_cast<char*>(vector.data()), dimension * sizeof(int));
        vectors.push_back(vector);
        
        if (max_num > 0 && vectors.size() >= static_cast<size_t>(max_num)) {
            break;
        }
    }
    
    return vectors;
}

