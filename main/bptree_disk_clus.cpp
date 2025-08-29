#include "bptree_disk_clus.h"
#include <iostream>
#include <chrono>

extern std::ofstream result_outfile;
extern std::ofstream log_outfile;
extern std::ofstream stats_outfile;

ClusBPlusTree::ClusBPlusTree(const std::string& filename) : disk_(filename) {
    char buffer[BLOCK_SIZE];
    disk_.ReadBlock(0, buffer);
    memcpy(&metadata_, buffer, sizeof(Metadata));
}

ClusBPlusTree::~ClusBPlusTree() {
    disk_.WriteBlock(0, reinterpret_cast<const char*>(&metadata_));
}

void ClusBPlusTree::Insert(int cluster_id, int vID, int attr, const uint8_t* pq_code) {
    if (metadata_.root_offset == -1) {
        ClusLeafNode root;
        root.num_keys = 1;
        root.keys[0] = cluster_id;
        root.attr[0] = attr;
        root.vID[0] = vID;
        memcpy(root.pq_codes[0], pq_code, PQ_CODE_SIZE);
        long long new_offset = disk_.AllocateBlock();
        disk_.WriteBlock(new_offset, reinterpret_cast<char*>(&root));

        metadata_.root_offset = new_offset;
        metadata_.first_leaf_offset = new_offset;
        return;
    }

    std::vector<PathEntry> path;
    long long leaf_offset = FindLeaf(cluster_id, path);
    ClusLeafNode leaf;
    disk_.ReadBlock(leaf_offset, reinterpret_cast<char*>(&leaf));

    int pos = 0;
    while (pos < leaf.num_keys && cluster_id > leaf.keys[pos]) pos++;
    for (int i = leaf.num_keys; i > pos; i--) {
        leaf.keys[i] = leaf.keys[i-1];
        leaf.attr[i] = leaf.attr[i-1];
        leaf.vID[i] = leaf.vID[i-1];
        memcpy(leaf.pq_codes[i], leaf.pq_codes[i-1], PQ_CODE_SIZE);
    }
    leaf.keys[pos] = cluster_id;
    leaf.attr[pos] = attr;
    leaf.vID[pos] = vID;
    memcpy(leaf.pq_codes[pos], pq_code, PQ_CODE_SIZE);
    leaf.num_keys++;

    if (leaf.num_keys <= LEAF_MAX_KEYS) {
        disk_.WriteBlock(leaf_offset, reinterpret_cast<char*>(&leaf));
    } else {
        ClusLeafNode new_leaf;
        new_leaf.is_leaf = true;
        int split_pos = (LEAF_MAX_KEYS + 1) / 2;
        new_leaf.num_keys = leaf.num_keys - split_pos;
        leaf.num_keys = split_pos;
        for (int i = 0; i < new_leaf.num_keys; i++) {
            new_leaf.keys[i] = leaf.keys[split_pos + i];
            new_leaf.attr[i] = leaf.attr[split_pos + i];
            new_leaf.vID[i] = leaf.vID[split_pos + i];
            memcpy(new_leaf.pq_codes[i], leaf.pq_codes[split_pos + i], PQ_CODE_SIZE);
        }
        
        new_leaf.next_leaf = leaf.next_leaf;
        new_leaf.prev_leaf = leaf_offset;
        new_leaf.parent = leaf.parent;
        leaf.next_leaf = disk_.AllocateBlock();
        
        disk_.WriteBlock(leaf_offset, reinterpret_cast<char*>(&leaf));
        disk_.WriteBlock(leaf.next_leaf, reinterpret_cast<char*>(&new_leaf));
        
        InsertIntoParent(leaf_offset, new_leaf.keys[0], leaf.next_leaf, path);
    }
}

void ClusBPlusTree::maintainTree() {
    long long offset = metadata_.root_offset;
    long long leaf_offset = metadata_.first_leaf_offset;
    int leafid = 0;
    while (true) {
        char buffer[BLOCK_SIZE];
        disk_.ReadBlock(leaf_offset, buffer);
        ClusLeafNode leaf = *reinterpret_cast<ClusLeafNode*>(buffer);
        leaf.id = ++leafid;
        disk_.WriteBlock(leaf_offset, reinterpret_cast<char*>(&leaf));
        leaf_offset = leaf.next_leaf;
        if (leaf_offset == -1) 
            break;
    }
    return;
}

void ClusBPlusTree::SearchByClusters(const std::vector<int> select_cluster, int range_l, int range_r, 
                                    std::vector<std::pair<int, std::vector<uint8_t>>>& results, int limit) {
    int count = 0;
    int leaf_id = -1;
    std::unordered_map<int, ClusLeafNode> LeafNodeCache;
    
    int readPage = 0;
    for (auto clusterid : select_cluster) {
        long long leaf_offset = find_first_leaf(clusterid, &leaf_id, &readPage);
        while (leaf_offset != -1) {
            auto it = LeafNodeCache.find(leaf_id);
            ClusLeafNode leaf;
            if (it != LeafNodeCache.end()) {
                leaf = it->second;
            }
            else {
                char buffer[BLOCK_SIZE];
                disk_.ReadBlock(leaf_offset, buffer);
                leaf = *reinterpret_cast<ClusLeafNode*>(buffer);
                LeafNodeCache.emplace(leaf.id, leaf);
                readPage++;
            }
            
            for (int i = 0; i < leaf.num_keys; ++i) {
                int attr_value = leaf.attr[i];
                if ((leaf.keys[i] == clusterid) && (range_l <= attr_value && attr_value <= range_r)) {
                    std::vector<uint8_t> pq_copy(leaf.pq_codes[i], leaf.pq_codes[i] + PQ_CODE_SIZE);
                    results.emplace_back(leaf.vID[i], pq_copy);
                    if (limit > 0 && ++count >= limit) {
                        log_outfile << "ReadPage: " << readPage << std::endl;
                        return;
                    }
                }
            }
            if (leaf.keys[leaf.num_keys-1] > clusterid) break;

            leaf_offset = leaf.next_leaf;
            leaf_id++;
        }
    }
    log_outfile << "ReadPage: " << readPage << std::endl;
    return;
}

long long ClusBPlusTree::find_first_leaf(int clusterid, int* leafid, int* readPage) {
    long long current_offset = metadata_.root_offset;
    while (current_offset != -1) {
        char buffer[BLOCK_SIZE];
        disk_.ReadBlock(current_offset, buffer);
        bool is_leaf = *reinterpret_cast<bool*>(buffer);
        (*readPage)++;
        if (is_leaf) {
            ClusLeafNode node = *reinterpret_cast<ClusLeafNode*>(buffer);
            for (int i = 0; i < node.num_keys; i++) { 
                if (node.keys[i] == clusterid) {
                    *leafid = node.id;
                    return current_offset;
                }
                if (node.keys[i] > clusterid) {
                    return -1;
                }
            }
            current_offset = node.next_leaf;
        } else {
            ClusInternalNode node = *reinterpret_cast<ClusInternalNode*>(buffer);
            int i = 0;
            while (i < node.num_keys && clusterid > node.keys[i]) i++;
            current_offset = node.children[i];
        }
    }
    return -1; 
}

void ClusBPlusTree::CountNodes(int& internal_count, int& leaf_count) {
    internal_count = 0;
    leaf_count = 0;
    if (metadata_.root_offset == -1) return;

    std::queue<long long> node_queue;
    std::unordered_set<long long> visited;

    node_queue.push(metadata_.root_offset);

    while (!node_queue.empty()) {
        long long current_offset = node_queue.front();
        node_queue.pop();

        // 跳过已访问节点
        if (visited.count(current_offset)) continue;
        visited.insert(current_offset);

        char buffer[BLOCK_SIZE];
        disk_.ReadBlock(current_offset, buffer);
        bool is_leaf = *reinterpret_cast<bool*>(buffer);

        if (is_leaf) {
            // 统计叶子节点
            leaf_count++;
            ClusLeafNode* leaf = reinterpret_cast<ClusLeafNode*>(buffer);
            
            // 遍历叶子链表，统计后续所有未访问的叶子节点
            long long next_leaf = leaf->next_leaf;
            while (next_leaf != -1 && !visited.count(next_leaf)) {
                visited.insert(next_leaf);
                leaf_count++;
                
                // 读取下一个叶子节点
                char next_buffer[BLOCK_SIZE];
                disk_.ReadBlock(next_leaf, next_buffer);
                leaf = reinterpret_cast<ClusLeafNode*>(next_buffer);
                next_leaf = leaf->next_leaf;
            }
        } else {
            // 统计内部节点
            internal_count++;
            ClusInternalNode* internal_node = reinterpret_cast<ClusInternalNode*>(buffer);
            
            // 收集所有子节点偏移
            for (int i = 0; i <= internal_node->num_keys; ++i) {
                long long child_offset = internal_node->children[i];
                if (child_offset != -1) {
                    node_queue.push(child_offset);
                }
            }
        }
    }
}

bool ClusBPlusTree::checkOffset(long long offset) {
    if (offset % BLOCK_SIZE != 0) {
        std::runtime_error("没有对齐的offset: " + std::to_string(offset));
        return false;
    }
    else
        return true;
}

long long ClusBPlusTree::FindLeaf(int key, std::vector<PathEntry>& path) {
    long long current = metadata_.root_offset;
    while (true) {
        char buffer[BLOCK_SIZE];
        disk_.ReadBlock(current, buffer);
        bool is_leaf = *reinterpret_cast<bool*>(buffer);

        if (is_leaf)  {
            return current;
        }
        else {
            ClusInternalNode node = *reinterpret_cast<ClusInternalNode*>(buffer);
            disk_.WriteBlock(current, reinterpret_cast<char*>(&node));

            int i = 0;
            while (i < node.num_keys && key >= node.keys[i]) i++;
            path.push_back({current, i});
            current = node.children[i];
        }
    }
}

void ClusBPlusTree::update_parent(long long child, long long parent) {
    char buffer[BLOCK_SIZE];
    disk_.ReadBlock(child, buffer);
    bool is_leaf = *reinterpret_cast<bool*>(buffer);
    if (is_leaf) {
        ClusLeafNode node = *reinterpret_cast<ClusLeafNode*>(buffer);
        node.parent = parent;
        disk_.WriteBlock(child, reinterpret_cast<char*>(&node));
    }
    else {
        ClusInternalNode node = *reinterpret_cast<ClusInternalNode*>(buffer);
        node.parent = parent;
        disk_.WriteBlock(child, reinterpret_cast<char*>(&node));
    }
}

void ClusBPlusTree::InsertIntoParent(long long left, int key, long long right, 
                                   std::vector<PathEntry>& path) {
    checkOffset(left), checkOffset(right);
    if (path.empty()) {
        // 分裂根节点
        ClusInternalNode new_root;
        new_root.num_keys = 1;
        new_root.keys[0] = key;
        new_root.children[0] = left;
        new_root.children[1] = right;
        std::cout << "根结点分裂" << std::endl;
        long long new_offset = disk_.AllocateBlock();
        disk_.WriteBlock(new_offset, reinterpret_cast<char*>(&new_root));
        // 更新子节点的父节点
        update_parent(left, new_offset);
        update_parent(right, new_offset);

        metadata_.root_offset = new_offset;
        return;
    }

    PathEntry entry = path.back();
    path.pop_back();
    ClusInternalNode parent;
    disk_.ReadBlock(entry.node_offset, reinterpret_cast<char*>(&parent));

    // 插入键到父节点
    int pos = entry.child_index;

    /*
        更新键值和子节点; 注意数组越界问题
    */
    for (int i = parent.num_keys; i > pos; i--)
        parent.keys[i] = parent.keys[i-1];
    for (int i = parent.num_keys + 1; i > pos + 1; i--)
        parent.children[i] = parent.children[i-1];
    parent.keys[pos] = key;
    parent.children[pos] = left;
    parent.children[pos + 1] = right;

    parent.num_keys++;

    if (parent.num_keys <= INTERNAL_MAX_KEYS) {
        disk_.WriteBlock(entry.node_offset, reinterpret_cast<char*>(&parent));
    } else {
        // 分裂内部节点
        ClusInternalNode new_node;
        int split_pos = INTERNAL_ORDER / 2;
        new_node.num_keys = parent.num_keys - split_pos - 1;
        parent.num_keys = split_pos;

        // 复制键和子节点
        for (int i = 0; i < new_node.num_keys; i++)
            new_node.keys[i] = parent.keys[split_pos+1+i];
        for (int i = 0; i <= new_node.num_keys; i++)
            new_node.children[i] = parent.children[split_pos+1+i];

        new_node.parent = parent.parent;
        // 申请磁盘块，并写入新旧内部节点
        long long new_offset = disk_.AllocateBlock();
        for (int i = 0; i <= new_node.num_keys; i++) {
            update_parent(new_node.children[i], new_offset);
        }
        disk_.WriteBlock(entry.node_offset, reinterpret_cast<char*>(&parent));
        disk_.WriteBlock(new_offset, reinterpret_cast<char*>(&new_node));

        // 提升中间键
        int promote_key = parent.keys[split_pos];
        InsertIntoParent(entry.node_offset, promote_key, new_offset, path);
    }
}

std::vector<int32_t> clus_coarse_rerank_candidates(
    const std::vector<std::pair<int, std::vector<uint8_t>>>& candidates,
    const std::vector<std::vector<float>>& dist_tables,
    int top_k) 
{
    log_outfile << "Coarse rerank candidates num: " << candidates.size() << std::endl;
    const int m = dist_tables.size();
    std::vector<std::pair<int32_t, float>> scored_ids;
    
    for (auto item : candidates) {
        float total_dist = 0.0f;
        int id = item.first;
        std::vector<uint8_t> code_ptr = item.second;
        for (int i = 0; i < m; ++i) {
            total_dist += dist_tables[i][code_ptr[i]];
        }
        scored_ids.emplace_back(id, total_dist);
    }
    
    std::sort(scored_ids.begin(), scored_ids.end(),
    [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
        return a.second < b.second;
    });
 
    std::vector<int32_t> result;
    for (int i = 0; i < std::min(top_k, (int)scored_ids.size()); ++i) {
        result.push_back(scored_ids[i].first);
    }
    return result;
}

std::vector<int32_t> clus_exact_rerank_candidates(
    const std::vector<int32_t>& candidate_ids,
    const std::vector<float>& query_vector,
    OriginalVectors& original_vecs,
    int top_k) 
{
    log_outfile << "Exact rerank candidates num: " << candidate_ids.size() << std::endl;
    std::vector<std::pair<int32_t, float>> scored_ids;
    scored_ids.reserve(candidate_ids.size());
    
    auto start_get_vector = std::chrono::high_resolution_clock::now();
    std::vector<std::pair<int32_t, std::vector<float>>> original_vectors;
    // 根据向量ID获取原始向量
    for (int32_t id : candidate_ids) {
        original_vectors.emplace_back(id, original_vecs.getVector(id));
    }
    auto finish_get_vector = std::chrono::high_resolution_clock::now();
    auto duration_get_vectors = std::chrono::duration_cast<std::chrono::milliseconds>(finish_get_vector - start_get_vector);
    log_outfile << "Get original vectors: " << duration_get_vectors.count() << "ms"<< std::endl;

    auto start_compute_L2 = std::chrono::high_resolution_clock::now();
    for (auto item : original_vectors) {
        int32_t id = item.first;
        std::vector<float> original_vector = item.second;

        float exact_dist = compute_l2_distance(query_vector, original_vector);        
        scored_ids.emplace_back(id, exact_dist);
    }
    std::sort(scored_ids.begin(), scored_ids.end(),
        [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
            return a.second < b.second;
        });
    auto finish_compute_L2 = std::chrono::high_resolution_clock::now();
    auto duration_compute_L2 = std::chrono::duration_cast<std::chrono::milliseconds>(finish_compute_L2 - start_compute_L2);
    log_outfile << "Compute exact distance & rerank: " << duration_compute_L2.count() << "ms"<< std::endl;

    std::vector<int32_t> result;
    result.reserve(top_k);
    for (int i = 0; i < std::min(top_k, (int)scored_ids.size()); ++i) {
        result.push_back(scored_ids[i].first);
    }
    
    return result;
}