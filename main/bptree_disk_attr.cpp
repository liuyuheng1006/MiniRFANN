#include "bptree_disk_attr.h"
#include <iostream>
#include <chrono>

extern std::ofstream result_outfile;
extern std::ofstream log_outfile;
extern std::ofstream stats_outfile;

AttrBPlusTree::AttrBPlusTree(const std::string& filename) : disk_(filename) {
    char buffer[BLOCK_SIZE];
    disk_.ReadBlock(0, buffer);
    memcpy(&metadata_, buffer, sizeof(Metadata));
}

AttrBPlusTree::~AttrBPlusTree() {
    disk_.WriteBlock(0, reinterpret_cast<const char*>(&metadata_));
}

void AttrBPlusTree::Insert(int key, int vID, int cluster_id, const uint8_t* pq_code) {
    if (metadata_.root_offset == -1) {
        AttrLeafNode root;
        root.num_keys = 1;
        root.keys[0] = key;
        root.vID[0] = vID;
        root.clus[0] = cluster_id;
        root.l = key;
        root.r = key;
        memcpy(root.pq_codes[0], pq_code, PQ_CODE_SIZE);
        long long new_offset = disk_.AllocateBlock();
        disk_.WriteBlock(new_offset, reinterpret_cast<char*>(&root));

        metadata_.root_offset = new_offset;
        metadata_.first_leaf_offset = new_offset;
        return;
    }

    std::vector<PathEntry> path;
    long long leaf_offset = FindLeaf(key, path);
    AttrLeafNode leaf;
    disk_.ReadBlock(leaf_offset, reinterpret_cast<char*>(&leaf));

    int pos = 0;
    while (pos < leaf.num_keys && key > leaf.keys[pos]) pos++;
    for (int i = leaf.num_keys; i > pos; i--) {
        leaf.keys[i] = leaf.keys[i-1];
        leaf.vID[i] = leaf.vID[i-1];
        leaf.clus[i] = leaf.clus[i-1];
        memcpy(leaf.pq_codes[i], leaf.pq_codes[i-1], PQ_CODE_SIZE);
    }
    leaf.keys[pos] = key;
    leaf.vID[pos] = vID;
    leaf.clus[pos] = cluster_id;
    memcpy(leaf.pq_codes[pos], pq_code, PQ_CODE_SIZE);
    leaf.num_keys++;
    // 更新节点range范围
    leaf.r = leaf.keys[leaf.num_keys-1];
    leaf.l = leaf.keys[0];

    if (leaf.num_keys <= LEAF_MAX_KEYS) {
        disk_.WriteBlock(leaf_offset, reinterpret_cast<char*>(&leaf));
    } else {
        AttrLeafNode new_leaf;

        new_leaf.is_leaf = true;
        int split_pos = (LEAF_MAX_KEYS + 1) / 2;
        new_leaf.num_keys = leaf.num_keys - split_pos;
        leaf.num_keys = split_pos;
        for (int i = 0; i < new_leaf.num_keys; i++) {
            new_leaf.keys[i] = leaf.keys[split_pos + i];
            new_leaf.vID[i] = leaf.vID[split_pos + i];
            new_leaf.clus[i] = leaf.clus[split_pos + i];
            memcpy(new_leaf.pq_codes[i], leaf.pq_codes[split_pos + i], PQ_CODE_SIZE);
        }
        // 更新节点分裂后range范围
        new_leaf.r = leaf.r;
        new_leaf.l = new_leaf.keys[new_leaf.num_keys-1];
        leaf.r = leaf.keys[leaf.num_keys-1];
        
        // 维护叶节点链表
        new_leaf.next_leaf = leaf.next_leaf;
        new_leaf.prev_leaf = leaf_offset;
        new_leaf.parent = leaf.parent;
        leaf.next_leaf = disk_.AllocateBlock();
        
        disk_.WriteBlock(leaf_offset, reinterpret_cast<char*>(&leaf));
        disk_.WriteBlock(leaf.next_leaf, reinterpret_cast<char*>(&new_leaf));
        
        // 提升结点至父节点
        InsertIntoParent(leaf_offset, new_leaf.keys[0], leaf.next_leaf, path, leaf.l, new_leaf.r);
    }
}

void AttrBPlusTree::maintain(){
    long long offset = metadata_.root_offset;
    long long leaf_offset = metadata_.first_leaf_offset;
    int leafid = 0;
    while (true) {
        char buffer[BLOCK_SIZE];
        disk_.ReadBlock(leaf_offset, buffer);
        AttrLeafNode leaf = *reinterpret_cast<AttrLeafNode*>(buffer);
        leaf.id = ++leafid;
        disk_.WriteBlock(leaf_offset, reinterpret_cast<char*>(&leaf));
        leaf_offset = leaf.next_leaf;
        if (leaf_offset == -1) 
            break;
    }
    return;
}

void AttrBPlusTree::RangeSearch(const std::set<int> select_cluster, int query_l, int query_r, 
                                std::vector<std::pair<int, std::vector<uint8_t>>>& results,  int L) {
    int rangeSearchRead = 0;

    int count = 0; 
    int first_leaf_id = -1;
    long long first_leaf_offset = find_first_leaf(query_l,  &first_leaf_id, &rangeSearchRead);
    std::unordered_map<int, AttrLeafNode> LeafNodeCache;
    int cachemiss = 0;

    long long leaf_offset = first_leaf_offset;
    int leaf_id = first_leaf_id;
    while(true) {
        auto it = LeafNodeCache.find(leaf_id);
        AttrLeafNode leaf;
        if (it != LeafNodeCache.end()) {
            leaf = it->second; 
        }
        else {
            cachemiss++;
            char buffer[BLOCK_SIZE];
            disk_.ReadBlock(leaf_offset, buffer);
            rangeSearchRead++;
            leaf = *reinterpret_cast<AttrLeafNode*>(buffer);
            LeafNodeCache.emplace(leaf.id, leaf);
        }
        // 不相交
        if (leaf.l > query_r || query_l > leaf.r) { 
            // std::cout << "不相交" << std::endl;
            break;
        }
        // 叶节点范围完全包含于查询范围
        else if (query_l <= leaf.l && query_r >= leaf.r) {
            for (int i = 0; i < leaf.num_keys; ++i) {
                if(select_cluster.find(leaf.clus[i]) != select_cluster.end()) {
                    std::vector<uint8_t> pq_copy(leaf.pq_codes[i], leaf.pq_codes[i] + PQ_CODE_SIZE);    
                    results.emplace_back(leaf.vID[i], pq_copy);
                }
            }
        }
        // 部分包含 (边界叶节点)
        else if (query_l > leaf.l || query_r < leaf.r) {
            for (int i = 0; i < leaf.num_keys; ++i) {
                if (leaf.keys[i] >= query_l && leaf.keys[i] <= query_r) {
                    if(select_cluster.find(leaf.clus[i]) != select_cluster.end()) {
                        std::vector<uint8_t> pq_copy(leaf.pq_codes[i], leaf.pq_codes[i] + PQ_CODE_SIZE);
                        results.emplace_back(leaf.vID[i], pq_copy);
                    }
                }
            }
        }
        leaf_offset = leaf.next_leaf;
        leaf_id++;
        if (leaf_offset == -1) 
            break;
    }
    log_outfile << "RangeSearch Read Page: " << rangeSearchRead << std::endl;
    return;
}

long long AttrBPlusTree::find_first_leaf(int query_l, int* leafid, int* rangeSearchRead) {
    long long current_offset = metadata_.root_offset;
    // std::cout << "开始搜索起始叶节点" << current_offset << std::endl; 
    while (true) {
        char buffer[BLOCK_SIZE];
        disk_.ReadBlock(current_offset, buffer);
        (*rangeSearchRead)++;
        bool is_leaf = *reinterpret_cast<bool*>(buffer);

        if (is_leaf) {
            AttrLeafNode* leaf = reinterpret_cast<AttrLeafNode*>(buffer);
            if (query_l <= leaf->r) {
                *leafid = leaf->id;
                return current_offset;
            }
            // 范围不匹配则尝试下一个叶节点
            current_offset = leaf->next_leaf;
            if (current_offset == -1) break;
        } else {
            AttrInternalNode* node = reinterpret_cast<AttrInternalNode*>(buffer);
            int child_idx = 0;
            // 找到第一个可能包含query_l的子节点
            while (child_idx < node->num_keys && 
                node->keys[child_idx] < query_l) {
                child_idx++;
            }
            current_offset = node->children[child_idx];
        }
    }
    std::cout << "未找到" << std::endl;
    return -1; // 未找到
}

void AttrBPlusTree::CountNodes(int& internal_count, int& leaf_count) {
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
            AttrLeafNode* leaf = reinterpret_cast<AttrLeafNode*>(buffer);
            
            // 遍历叶子链表，统计后续所有未访问的叶子节点
            long long next_leaf = leaf->next_leaf;
            while (next_leaf != -1 && !visited.count(next_leaf)) {
                visited.insert(next_leaf);
                leaf_count++;
                
                // 读取下一个叶子节点
                char next_buffer[BLOCK_SIZE];
                disk_.ReadBlock(next_leaf, next_buffer);
                leaf = reinterpret_cast<AttrLeafNode*>(next_buffer);
                next_leaf = leaf->next_leaf;
            }
        } else {
            // 统计内部节点
            internal_count++;
            AttrInternalNode* internal_node = reinterpret_cast<AttrInternalNode*>(buffer);
            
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

bool AttrBPlusTree::checkOffset(long long offset) {
    if(offset % BLOCK_SIZE != 0) {
        std::runtime_error("没有对齐的offset: " + std::to_string(offset));
        return false;
    }
    else
        return true;
}

long long AttrBPlusTree::FindLeaf(int key, std::vector<PathEntry>& path) {
    long long current = metadata_.root_offset;
    while (true) {
        char buffer[BLOCK_SIZE];
        disk_.ReadBlock(current, buffer);
        bool is_leaf = *reinterpret_cast<bool*>(buffer);

        if (is_leaf)  {
            return current;
        }
        else {
            AttrInternalNode node = *reinterpret_cast<AttrInternalNode*>(buffer);
            // 更新内部节点range
            node.l  = std::min(node.l, key);
            node.r = std::max(node.r, key);
            disk_.WriteBlock(current, reinterpret_cast<char*>(&node));

            int i = 0;
            while (i < node.num_keys && key >= node.keys[i]) i++;
            path.push_back({current, i});
            current = node.children[i];
        }
    }
}

void AttrBPlusTree::update_parent(long long child, long long parent) {
    char buffer[BLOCK_SIZE];
    disk_.ReadBlock(child, buffer);
    bool is_leaf = *reinterpret_cast<bool*>(buffer);
    if(is_leaf) {
        AttrLeafNode node = *reinterpret_cast<AttrLeafNode*>(buffer);
        node.parent = parent;
        disk_.WriteBlock(child, reinterpret_cast<char*>(&node));
    }
    else {
        AttrInternalNode node = *reinterpret_cast<AttrInternalNode*>(buffer);
        node.parent = parent;
        disk_.WriteBlock(child, reinterpret_cast<char*>(&node));
    }

}

void AttrBPlusTree::InsertIntoParent(long long left, int key, long long right, 
                                    std::vector<PathEntry>& path, int l, int r) {
    checkOffset(left), checkOffset(right);
    if (path.empty()) {
        // 分裂根节点
        AttrInternalNode new_root;
        new_root.num_keys = 1;
        new_root.keys[0] = key;
        new_root.children[0] = left;
        new_root.children[1] = right;
        // 初始化内部节点范围
        new_root.l = l;
        new_root.r = r;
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
    AttrInternalNode parent;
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

    // 更新父节点range
    if(pos == parent.num_keys) parent.r = r;
    if(pos == 0) parent.l = l;
    
    parent.num_keys++;

    if (parent.num_keys <= INTERNAL_MAX_KEYS) {
        disk_.WriteBlock(entry.node_offset, reinterpret_cast<char*>(&parent));
    } else {
        AttrInternalNode new_node;
        int split_pos = INTERNAL_ORDER / 2;
        new_node.num_keys = parent.num_keys - split_pos - 1;
        parent.num_keys = split_pos;

        // 复制键和子节点
        for (int i = 0; i < new_node.num_keys; i++)
            new_node.keys[i] = parent.keys[split_pos+1+i];
        for (int i = 0; i <= new_node.num_keys; i++)
            new_node.children[i] = parent.children[split_pos+1+i];
        
        // 更新旧节点的range
        long long left_children = parent.children[split_pos];
        long long right_children = parent.children[split_pos+1];
        char left_buffer[BLOCK_SIZE], right_buffer[BLOCK_SIZE];
        disk_.ReadBlock(left_children, left_buffer);
        disk_.ReadBlock(right_children, right_buffer);
        bool is_leaf = *reinterpret_cast<bool*>(left_buffer);
        if (is_leaf) {
            AttrLeafNode* l_node = reinterpret_cast<AttrLeafNode*>(left_buffer);
            AttrLeafNode* r_node = reinterpret_cast<AttrLeafNode*>(right_buffer);
            new_node.r = parent.r;
            new_node.l = r_node->l;
            parent.r = l_node->r;
        }
        else {
            AttrInternalNode* l_node = reinterpret_cast<AttrInternalNode*>(left_buffer);
            AttrInternalNode* r_node = reinterpret_cast<AttrInternalNode*>(right_buffer);
            new_node.r = parent.r;
            new_node.l = r_node->l;
            parent.r = l_node->r;
        }
        new_node.parent = parent.parent;
        // 申请磁盘块，并写入新旧内部节点
        long long new_offset = disk_.AllocateBlock();
        for(int i = 0;i <= new_node.num_keys;i++) {
            update_parent(new_node.children[i], new_offset);
        }
        disk_.WriteBlock(entry.node_offset, reinterpret_cast<char*>(&parent));
        disk_.WriteBlock(new_offset, reinterpret_cast<char*>(&new_node));

        // 提升中间键
        int promote_key = parent.keys[split_pos];
        InsertIntoParent(entry.node_offset, promote_key, new_offset, path, parent.l, new_node.r);
    }
}   



std::vector<int32_t> attr_exact_rerank_candidates(
    const std::vector<int32_t>& candidate_ids,
    const std::vector<float>& query_vector,
    OriginalVectors& original_vecs,
    int top_k) {

    log_outfile << "精确重排候选点数量: " << candidate_ids.size() << std::endl;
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
    log_outfile << "获取原始向量用时: " << duration_get_vectors.count() << "ms"<< std::endl;

    auto start_compute_L2 = std::chrono::high_resolution_clock::now();
    // 计算精确距离并重排
    for (auto item : original_vectors) {
        int32_t id = item.first;
        std::vector<float> original_vector = item.second;

        float exact_dist = compute_l2_distance(query_vector, original_vector);        
        scored_ids.emplace_back(id, exact_dist);
    }
    
    auto finish_compute_L2 = std::chrono::high_resolution_clock::now();
    auto duration_compute_L2 = std::chrono::duration_cast<std::chrono::milliseconds>(finish_compute_L2 - start_compute_L2);
    log_outfile << "精确距离计算用时: " << duration_compute_L2.count() << "ms"<< std::endl;
    
    // 按距离升序排序
    std::sort(scored_ids.begin(), scored_ids.end(),
        [](const std::pair<int, float>& a, const std::pair<int, float>& b) {
            return a.second < b.second;
        });
 
    // 提取top_k结果
    std::vector<int32_t> result;
    result.reserve(top_k);
    for (int i = 0; i < std::min(top_k, (int)scored_ids.size()); ++i) {
        result.push_back(scored_ids[i].first);
    }
    
    // auto finish = std::chrono::high_resolution_clock::now();
    // auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(finish - start_compute_L2);
    // log_outfile << "精确重排用时: " << duration.count() << " ms"<< std::endl;
    return result;
}


std::vector<int32_t> attr_coarse_rerank_candidates(
    const std::vector<std::pair<int, std::vector<uint8_t>>>& candidates,
    const std::vector<std::vector<float>>& dist_tables,
    int top_k) {
       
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
    
    auto start2 = std::chrono::high_resolution_clock::now();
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