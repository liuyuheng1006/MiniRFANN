#ifndef BPTREE_DISK_ATTR_H
#define BPTREE_DISK_ATTR_H

#include "bptree_common.h"

// 内部节点块
#pragma pack(push, 1)
struct AttrInternalNode {
    bool is_leaf = false;
    uint16_t num_keys = 0;
    int l = -1;
    int r = -1;
    uint8_t cluster_bitmap[CLUSTER_MAXIMUM/8];
    int keys[INTERNAL_MAX_KEYS+1];    // attribute
    long long children[INTERNAL_ORDER+1]; // 子节点偏移
    long long parent = -1;
    
    char padding[BLOCK_SIZE - (sizeof(bool) + sizeof(uint16_t) + 2*sizeof(int) + (CLUSTER_MAXIMUM/8)*sizeof(uint8_t) +
        (INTERNAL_MAX_KEYS+1)*sizeof(int) + (INTERNAL_ORDER+1)*sizeof(long long) + sizeof(long long))];
};
#pragma pack(pop)
static_assert(sizeof(AttrInternalNode) == BLOCK_SIZE, "AttrInternalNode size must be 4096 bytes");

// 叶子节点块
#pragma pack(push, 1)
struct AttrLeafNode {
    bool is_leaf = true;
    uint16_t num_keys = 0;
    long long next_leaf = -1;
    long long prev_leaf = -1;
    long long parent = -1;
    int l = -1;
    int r = -1;
    int keys[LEAF_MAX_KEYS+1];       // attribute
    int vID[LEAF_MAX_KEYS+1];        // 向量ID
    int clus[LEAF_MAX_KEYS+1];
    uint8_t pq_codes[LEAF_MAX_KEYS+1][PQ_CODE_SIZE]; 
    int id = -1;
    char padding[BLOCK_SIZE - 
                (sizeof(bool) + sizeof(uint16_t) + 3*sizeof(long long) + 2*sizeof(int)  + 
                (LEAF_MAX_KEYS+1)*(sizeof(int))*3 + (LEAF_MAX_KEYS+1)*PQ_CODE_SIZE*sizeof(uint8_t) + sizeof(int))];
};
#pragma pack(pop)
static_assert(sizeof(AttrLeafNode) == BLOCK_SIZE, "AttrLeafNode size must be 4096 bytes");

class AttrBPlusTree {
private:
    struct PathEntry {
        long long node_offset;
        int child_index;
    };

    Metadata metadata_;
    DiskManager disk_;

    // 私有方法
    bool checkOffset(long long offset);
    long long FindLeaf(int key, std::vector<PathEntry>& path);
    void update_parent(long long child, long long parent);
    void InsertIntoParent(long long left, int key, long long right, std::vector<PathEntry>& path, int l, int r);

public:
    AttrBPlusTree(const std::string& filename);
    ~AttrBPlusTree();

    void Insert(int key, int vID, int cluster_id, const uint8_t* pq_code);
    void maintain();

    void RangeSearch(const std::set<int> select_cluster, int query_l, int query_r, 
                    std::vector<std::pair<int, std::vector<uint8_t>>>& results,  int L);
    long long find_first_leaf(int query_l, int* leafid, int* rangeSearchRead);
    void CountNodes(int& internal_count, int& leaf_count);
};

std::vector<int32_t> attr_exact_rerank_candidates(
    const std::vector<int32_t>& candidate_ids,
    const std::vector<float>& query_vector,
    OriginalVectors& original_vecs,
    int top_k); 

std::vector<int32_t> attr_coarse_rerank_candidates(
    const std::vector<std::pair<int, std::vector<uint8_t>>>& candidates,
    const std::vector<std::vector<float>>& dist_tables,
    int top_k);

#endif // BPTREE_DISK_ATTR_H 