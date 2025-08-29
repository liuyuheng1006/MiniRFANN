#include "bptree_common.h"
#include "bptree_disk_attr.h"
#include "bptree_disk_clus.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <string>

std::ofstream result_outfile;
std::ofstream log_outfile;
std::ofstream stats_outfile;

void buildAttrBPlusTree(ProgramArgs& args) {
    std::string file = args.attrBPlusTree_index;
    const char *file_path = file.c_str();
    std::remove(file_path);

    const char* attribute_file = args.attribute_file.c_str();
    std::vector<size_t> attribute_shape;
    std::vector<int32_t> attribute = readNpy<int32_t>(attribute_file, attribute_shape);

    const std::string cluster_id_path = args.cluster_id_path;
    const char* cluster_id_file = cluster_id_path.c_str();
    std::vector<size_t> cluster_ids_shape;
    std::vector<int32_t> cluster_ids = readNpy<int32_t>(cluster_id_file, cluster_ids_shape);

    const std::string pq_codes_path = args.pq_codes_path;
    const char* pq_codes_file = pq_codes_path.c_str();
    std::vector<size_t> pq_codes_shape; // (num, m)
    std::vector<uint8_t> pq_codes = readNpy<uint8_t>(pq_codes_file, pq_codes_shape);

    AttrBPlusTree tree(file_path);
    size_t vec_id = 0;
    const int m = pq_codes_shape[1];    // pq编码长度
    for (size_t i = 0; i < attribute_shape[0]; i++) {
        try {
            int cluster_id = cluster_ids[i];
            int attr_value = attribute[i];
            const uint8_t* pq_code = &pq_codes[i * m];
            tree.Insert(attr_value, vec_id, cluster_id, pq_code);
            if (i % 10000 == 0) {
                std::cout << "已处理 " << i << " 个向量" << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "Error at vector " << i << ": " << e.what() << std::endl;
        }
        vec_id++;
    }
    tree.maintain();
    std::cout << "基于属性的索引构建完成!" << std::endl;
}

void buildClusBPlusTree(ProgramArgs& args) {
    std::string file = args.clusBPlusTree_index;
    const char *file_path = file.c_str();
    std::remove(file_path);

    const char* attribute_file = args.attribute_file.c_str();
    std::vector<size_t> attribute_shape;
    std::vector<int32_t> attribute = readNpy<int32_t>(attribute_file, attribute_shape);

    const std::string cluster_id_path = args.cluster_id_path;
    const char* cluster_id_file = cluster_id_path.c_str();
    std::vector<size_t> cluster_ids_shape;
    std::vector<int32_t> cluster_ids = readNpy<int32_t>(cluster_id_file, cluster_ids_shape);

    const std::string pq_codes_path = args.pq_codes_path;
    const char* pq_codes_file = pq_codes_path.c_str();
    std::vector<size_t> pq_codes_shape;
    std::vector<uint8_t> pq_codes = readNpy<uint8_t>(pq_codes_file, pq_codes_shape);

    ClusBPlusTree tree(file_path);
    size_t vec_id = 0;
    const int m = pq_codes_shape[1]; // PQ编码长度
    for (size_t i = 0; i < attribute_shape[0]; i++) {
        try {
            int cluster_id = cluster_ids[i];
            int attr_value = attribute[i]; 
            const uint8_t* pq_code = &pq_codes[i * m];
            tree.Insert(cluster_id, i, attr_value, pq_code);
            
            if (i % 10000 == 0) {
                std::cout << "已处理 " << i << " 个向量" << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "Error at vector " << i << ": " << e.what() << std::endl;
        }
        vec_id++;
    }
    tree.maintainTree();
    std::cout << "基于聚类的索引构建完成!" << std::endl;
}

void queryWithAttrTree(ProgramArgs& args) {
    // 加载树索引
    AttrBPlusTree tree(args.attrBPlusTree_index);
    int internal_nodes = 0, leaf_nodes = 0;
    tree.CountNodes(internal_nodes, leaf_nodes);
    std::cout << "内部节点数量: " << internal_nodes 
          << ", 叶子节点数量: " << leaf_nodes << std::endl;
    // 加载量化数据
    /*
        2. query向量
        3. query向量attribute range

        4. base向量PQ码本（计算距离表）
        5. base向量聚类中心
        6. base原始向量文件
    */
    std::vector<std::vector<float>> query = readFvecs(args.query_file);

    const char* query_attr_file = args.query_attr_file.c_str();
    std::vector<size_t> query_attr_shape;
    std::vector<int32_t> query_attr = readNpy<int32_t>(query_attr_file, query_attr_shape);

    const std::string coarse_codebook_path = args.coarse_codebook_path;
    const char* coarse_codebook_file = coarse_codebook_path.c_str();
    std::vector<size_t> coarse_codebook_shape;
    std::vector<float> coarse_codebook = readNpy<float>(coarse_codebook_file, coarse_codebook_shape);

    const std::string pq_codebook_path = args.pq_codebook_path;
    const char* pq_codebook_file = pq_codebook_path.c_str();
    std::vector<size_t> pq_codebook_shape;
    std::vector<float> pq_codebook = readNpy<float>(pq_codebook_file, pq_codebook_shape);

    OriginalVectors original_vecs(args.base_file, args.dim);

    int num_clusters = coarse_codebook_shape[0];
    int query_dim = query[0].size();

    long long total_compute_table_time = 0;
    long long total_cluster_search_time = 0;
    long long total_coarse_rerank_time = 0;
    long long total_exact_rerank_time = 0;
    long long total_query_time = 0;
    long long candidates = 0;

    auto start_all = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < args.num_queries; i++) {
        log_outfile << "Query: " << i << std::endl;
        auto start_single_query = std::chrono::high_resolution_clock::now();
        
        // 获取第i个查询向量
        std::vector<float> single_query = query[i];
        
        // 获取向量区间范围 
        std::pair<int, int> interval = get_strict_interval(query_attr[i], args.range_coverage);
        int query_l = interval.first;
        int query_r = interval.second;
        
        std::vector<int32_t> cluster_order = computeClusterDistances(single_query, coarse_codebook, coarse_codebook_shape);
        std::set<int> target_clusters;
        int nprobe = num_clusters * args.cluster_coverage;
        for (int j = 0; j < nprobe; j++) {
            target_clusters.insert(cluster_order[j]);
        }

        auto start_compute_table = std::chrono::high_resolution_clock::now();
        std::vector<std::vector<float>> dis_table = precompute_distance_tables(single_query, pq_codebook, pq_codebook_shape);
        auto finish_compute_table = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(finish_compute_table - start_compute_table);
        log_outfile << "Precompute_distance_tables: " << duration.count() << " ms"<< std::endl;
        total_compute_table_time += duration.count();

        auto start_cluster_search = std::chrono::high_resolution_clock::now();
        std::vector<std::pair<int, std::vector<uint8_t>>> results;
        tree.RangeSearch(target_clusters, query_l, query_r, results, args.L);
        auto finish_cluster_search = std::chrono::high_resolution_clock::now();
        auto duration_cluster_search = std::chrono::duration_cast<std::chrono::milliseconds>(finish_cluster_search - start_cluster_search);
        log_outfile << "Range search: " << duration_cluster_search.count() << " ms"<< std::endl;
        total_cluster_search_time += duration_cluster_search.count();
        candidates += results.size();

        auto start1 = std::chrono::high_resolution_clock::now();
        std::vector<int32_t> coarse_rerank_res = attr_coarse_rerank_candidates(results, dis_table, args.coarse_topk);
        auto finish1 = std::chrono::high_resolution_clock::now();
        auto duration_coarse = std::chrono::duration_cast<std::chrono::milliseconds>(finish1 - start1);
        log_outfile << "Coarse_rerank: " << duration_coarse.count() << " ms"<< std::endl;
        total_coarse_rerank_time += duration_coarse.count();

        auto start2 = std::chrono::high_resolution_clock::now();
        std::vector<int32_t> exact_rerank_res = attr_exact_rerank_candidates(coarse_rerank_res, single_query, original_vecs, args.exact_topk);
        auto finish2 = std::chrono::high_resolution_clock::now();
        auto duration_exact = std::chrono::duration_cast<std::chrono::milliseconds>(finish2 - start2);
        log_outfile << "Exact_rerank: " << duration_exact.count() << " ms"<< std::endl;
        total_exact_rerank_time += duration_exact.count();

        auto finish_single_query = std::chrono::high_resolution_clock::now();
        
        // 输出查询结果
        for (int j = 0; j < args.exact_topk && j < exact_rerank_res.size(); j++) {
            result_outfile << exact_rerank_res[j] << " ";
        }
        result_outfile << std::endl;
        
        // 记录查询时间
        auto duration_query = std::chrono::duration_cast<std::chrono::milliseconds>(finish_single_query - start_single_query);
        log_outfile << "Query[" << i << "]查用时: "<< duration_query.count() << " ms" << std::endl;
    }
    
    auto finish_all = std::chrono::high_resolution_clock::now();
    auto duration_all = std::chrono::duration_cast<std::chrono::milliseconds>(finish_all - start_all);
    stats_outfile << "================Config================" << std::endl;
    stats_outfile << "查询range coverage: " << args.range_coverage << std::endl;
    stats_outfile << "查询聚类比例: " << args.cluster_coverage << std::endl;
    stats_outfile << "候选点上限:" << args.L << std::endl;
    stats_outfile << "平均候选点数量: " << (candidates / args.num_queries)  << std::endl;
    stats_outfile << "重排点数量: " << args.coarse_topk << std::endl; 
    stats_outfile << "=====Time=====" << std::endl;
    stats_outfile << "平均距离表计算用时: " << (total_compute_table_time / args.num_queries) << " ms" << std::endl;
    stats_outfile << "平均聚类搜索用时: " << (total_cluster_search_time / args.num_queries) << " ms" << std::endl;
    stats_outfile << "平均粗粒度重排用时: " << (total_coarse_rerank_time / args.num_queries) << " ms" << std::endl;
    stats_outfile << "平均精确重排用时: " << (total_exact_rerank_time / args.num_queries) << " ms" << std::endl;
    stats_outfile << "平均查询用时: " << (duration_all.count() / args.num_queries) << "ms" << std::endl;
}

void queryWithClusTree(ProgramArgs& args) {
    // 加载树索引
    ClusBPlusTree tree(args.clusBPlusTree_index);
    int internal_nodes = 0, leaf_nodes = 0;
    tree.CountNodes(internal_nodes, leaf_nodes);
    std::cout << "内部节点数量: " << internal_nodes 
          << ", 叶子节点数量: " << leaf_nodes << std::endl;

    // 加载量化数据
    /*
        2. query向量
        3. query向量attribute range

        4. base向量PQ码本（计算距离表）
        5. base向量聚类中心
        6. base原始向量文件
    */
    std::vector<std::vector<float>> query = readFvecs(args.query_file);

    const char* query_attr_file = args.query_attr_file.c_str();
    std::vector<size_t> query_attr_shape;
    std::vector<int32_t> query_attr = readNpy<int32_t>(query_attr_file, query_attr_shape);

    const std::string coarse_codebook_path = args.coarse_codebook_path;
    const char* coarse_codebook_file = coarse_codebook_path.c_str();
    std::vector<size_t> coarse_codebook_shape;
    std::vector<float> coarse_codebook = readNpy<float>(coarse_codebook_file, coarse_codebook_shape);

    const std::string pq_codebook_path = args.pq_codebook_path;
    const char* pq_codebook_file = pq_codebook_path.c_str();
    std::vector<size_t> pq_codebook_shape;
    std::vector<float> pq_codebook = readNpy<float>(pq_codebook_file, pq_codebook_shape);

    OriginalVectors original_vecs(args.base_file, args.dim);

    int num_clusters = coarse_codebook_shape[0];
    int query_dim = query[0].size();

    long long total_compute_table_time = 0;
    long long total_cluster_search_time = 0;
    long long total_coarse_rerank_time = 0;
    long long total_exact_rerank_time = 0;
    long long total_query_time = 0;
    long long candidates = 0;

    auto start_all = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < args.num_queries; i++) {
        log_outfile << "Query: " << i << std::endl;
        auto start_single_query = std::chrono::high_resolution_clock::now();
        
        // 获取第i个查询向量
        std::vector<float> single_query = query[i];
        
        // 获取向量区间范围 
        std::pair<int, int> interval = get_strict_interval(query_attr[i], args.range_coverage);
        int query_l = interval.first;
        int query_r = interval.second;
        
        // 获取查询的向量ID排序
        std::vector<int32_t> cluster_order = computeClusterDistances(single_query, coarse_codebook, coarse_codebook_shape);
        std::vector<int32_t> target_clusters;
        int nprobe = num_clusters * args.cluster_coverage;
        for (int j = 0; j < nprobe; j++) {
            target_clusters.push_back(cluster_order[j]);
        }

        auto start_compute_table = std::chrono::high_resolution_clock::now();
        std::vector<std::vector<float>> dis_table = precompute_distance_tables(single_query, pq_codebook, pq_codebook_shape);
        auto finish_compute_table = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(finish_compute_table - start_compute_table);
        log_outfile << "Precompute_distance_tables: " << duration.count() << " ms"<< std::endl;
        total_compute_table_time += duration.count();

        auto start_cluster_search = std::chrono::high_resolution_clock::now();
        std::vector<std::pair<int, std::vector<uint8_t>>> results;
        tree.SearchByClusters(target_clusters, query_l, query_r, results, args.L);
        auto finish_cluster_search = std::chrono::high_resolution_clock::now();
        auto duration_cluster_search = std::chrono::duration_cast<std::chrono::milliseconds>(finish_cluster_search - start_cluster_search);
        log_outfile << "Cluster_search: " << duration_cluster_search.count() << " ms"<< std::endl;
        total_cluster_search_time += duration_cluster_search.count();
        candidates += results.size();

        auto start1 = std::chrono::high_resolution_clock::now();
        std::vector<int32_t> coarse_rerank_res = clus_coarse_rerank_candidates(results, dis_table, args.coarse_topk);
        auto finish1 = std::chrono::high_resolution_clock::now();
        auto duration_coarse = std::chrono::duration_cast<std::chrono::milliseconds>(finish1 - start1);
        log_outfile << "Coarse_rerank: " << duration_coarse.count() << " ms"<< std::endl;
        total_coarse_rerank_time += duration_coarse.count();

        auto start2 = std::chrono::high_resolution_clock::now();
        std::vector<int32_t> exact_rerank_res = clus_exact_rerank_candidates(coarse_rerank_res, single_query, original_vecs, args.exact_topk);
        auto finish2 = std::chrono::high_resolution_clock::now();
        auto duration_exact = std::chrono::duration_cast<std::chrono::milliseconds>(finish2 - start2);
        log_outfile << "Exact_rerank: " << duration_exact.count() << " ms"<< std::endl;
        total_exact_rerank_time += duration_exact.count();

        auto finish_single_query = std::chrono::high_resolution_clock::now();
        
        // 输出查询结果
        for (int j = 0; j < args.exact_topk && j < exact_rerank_res.size(); j++) {
            result_outfile << exact_rerank_res[j] << " ";
        }
        result_outfile << std::endl;
        
        // 记录查询时间
        auto duration_query = std::chrono::duration_cast<std::chrono::milliseconds>(finish_single_query - start_single_query);
        log_outfile << "Query[" << i << "]查用时: "<< duration_query.count() << " ms" << std::endl;
    }
    
    auto finish_all = std::chrono::high_resolution_clock::now();
    auto duration_all = std::chrono::duration_cast<std::chrono::milliseconds>(finish_all - start_all);
    stats_outfile << "================Config================" << std::endl;
    stats_outfile << "查询range coverage: " << args.range_coverage << std::endl;
    stats_outfile << "查询聚类比例: " << args.cluster_coverage << std::endl;
    stats_outfile << "候选点上限:" << args.L << std::endl;
    stats_outfile << "平均候选点数量: " << (candidates / args.num_queries)  << std::endl;
    stats_outfile << "重排点数量: " << args.coarse_topk << std::endl; 
    stats_outfile << "=====Time=====" << std::endl;
    stats_outfile << "平均距离表计算用时: " << (total_compute_table_time / args.num_queries) << " ms" << std::endl;
    stats_outfile << "平均聚类搜索用时: " << (total_cluster_search_time / args.num_queries) << " ms" << std::endl;
    stats_outfile << "平均粗粒度重排用时: " << (total_coarse_rerank_time / args.num_queries) << " ms" << std::endl;
    stats_outfile << "平均精确重排用时: " << (total_exact_rerank_time / args.num_queries) << " ms" << std::endl;
    stats_outfile << "平均查询用时: " << (duration_all.count() / args.num_queries) << "ms" << std::endl;
}

int main(int argc, char* argv[]) {
    /*
        建树过程需加载：
            1. 指定索引文件路径
            2. base向量attribute

            3. base向量cluster_id
            4. base向量PQ code
    */
    /*
        查询过程需加载：
            1. 指定索引文件路径
            2. query向量
            3. query向量attribute

            4. base向量PQ码本（计算距离表）
            5. base向量聚类中心
    */
    ProgramArgs args;
    if (!parseArgs(argc, argv, args)) {
        return 1;
    }
    try {
        if (args.build_index) {
            // 构建模式
            buildAttrBPlusTree(args);
            buildClusBPlusTree(args);
        } else {
            // 查询模式
            /*
                根据range_coverage和cluster_coverage选择树索引
            */
            // int range_coverage = args.range_coverage;
            // int L = 10000;
            // int cluster_coverage = 0.5;
            // args.cluster_coverage = cluster_coverage;
            
            result_outfile.open(args.result_output_file, std::ios::out | std::ios::trunc);
            log_outfile.open(args.log_output_file, std::ios::out | std::ios::trunc); 
            stats_outfile.open(args.stats_output_file, std::ios::out | std::ios::app);
            if (!result_outfile.is_open() || !log_outfile.is_open() || !stats_outfile.is_open()) {
                std::cerr << "无法打开输出文件！" << std::endl;
                return 1;
            }
            queryWithAttrTree(args);            
        }
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return 1;
    }
    
    result_outfile.close();
    log_outfile.close();
    stats_outfile.close();
    
    return 0;
} 