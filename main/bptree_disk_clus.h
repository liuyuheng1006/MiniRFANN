#ifndef BPTREE_DISK_CLUS_H
#define BPTREE_DISK_CLUS_H

#include "bptree_common.h"

#pragma pack(push, 1)
struct ClusInternalNode {
    bool is_leaf = false;
    uint16_t num_keys = 0;
    int keys[INTERNAL_MAX_KEYS+1];    // 聚类ID
    long long children[INTERNAL_ORDER+1]; // 子节点偏移
    long long parent = -1;
    char padding[BLOCK_SIZE - 
                (sizeof(bool) + sizeof(uint16_t) + (INTERNAL_MAX_KEYS+1)*sizeof(int) + 
                (INTERNAL_ORDER+1)*sizeof(long long) + sizeof(long long))];
};
#pragma pack(pop)
static_assert(sizeof(ClusInternalNode) == BLOCK_SIZE, "ClusInternalNode size must be 4096 bytes");

// 叶子节点块
#pragma pack(push, 1)
struct ClusLeafNode {
    bool is_leaf = true;
    uint16_t num_keys = 0;
    long long next_leaf = -1;
    long long prev_leaf = -1;
    long long parent = -1;
    int keys[LEAF_MAX_KEYS+1];       // 聚类ID(cluster_id)作为键
    int vID[LEAF_MAX_KEYS+1];        // 向量ID
    int attr[LEAF_MAX_KEYS+1];       // 向量属性值
    uint8_t pq_codes[LEAF_MAX_KEYS+1][PQ_CODE_SIZE]; // 存储PQ编码
    int id = -1;
    char padding[BLOCK_SIZE - 
                (sizeof(bool) + sizeof(uint16_t) + 3*sizeof(long long) + (LEAF_MAX_KEYS+1)*(sizeof(int))*3 + 
                (LEAF_MAX_KEYS+1)*PQ_CODE_SIZE*sizeof(uint8_t) + sizeof(int))];
};
#pragma pack(pop)
static_assert(sizeof(ClusLeafNode) == BLOCK_SIZE, "ClusLeafNode size must be 4096 bytes");

class ClusBPlusTree {
private:
    struct PathEntry {
        long long node_offset;
        int child_index;
    };

    Metadata metadata_;
    DiskManager disk_;

    bool checkOffset(long long offset);
    long long FindLeaf(int key, std::vector<PathEntry>& path);
    void update_parent(long long child, long long parent);
    void InsertIntoParent(long long left, int key, long long right, std::vector<PathEntry>& path);

public:
    ClusBPlusTree(const std::string& filename);
    ~ClusBPlusTree();

    void Insert(int cluster_id, int vID, int attr, const uint8_t* pq_code);
    void maintainTree();
    void SearchByClusters(const std::vector<int> select_cluster, int range_l, int range_r, 
                        std::vector<std::pair<int, std::vector<uint8_t>>>& results, int limit);
    long long find_first_leaf(int clusterid, int* leafid, int* readPage);
    void CountNodes(int& internal_count, int& leaf_count);
};

std::vector<int32_t> clus_coarse_rerank_candidates(
    const std::vector<std::pair<int, std::vector<uint8_t>>>& candidates,
    const std::vector<std::vector<float>>& dist_tables,
    int top_k);

std::vector<int32_t> clus_exact_rerank_candidates(
    const std::vector<int32_t>& candidate_ids,
    const std::vector<float>& query_vector,
    OriginalVectors& original_vecs,
    int top_k);

#endif // BPTREE_DISK_CLUS_H 