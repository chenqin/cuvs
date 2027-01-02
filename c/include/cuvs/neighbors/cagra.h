/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

#include <cuvs/core/c_api.h>
#include <cuvs/core/dataset.h>
#include <cuvs/distance/distance.h>
#include <cuvs/neighbors/common.h>
#include <cuvs/neighbors/ivf_pq.h>
#include <dlpack/dlpack.h>
#include <stdbool.h>
#include <stdint.h>

#include <cuvs/core/export.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup cagra_c_index_params C API for CUDA ANN Graph-based nearest neighbor search
 * @{
 */

/**
 * @brief Enum to denote which ANN algorithm is used to build CAGRA graph
 *
 */
enum cuvsCagraGraphBuildAlgo {
  /* Select build algorithm automatically */
  AUTO_SELECT = 0,
  /* Use IVF-PQ to build all-neighbors knn graph */
  IVF_PQ = 1,
  /* Experimental, use NN-Descent to build all-neighbors knn graph */
  NN_DESCENT = 2,
  /* Experimental, use iterative cagra search and optimize to build the knn graph */
  ITERATIVE_CAGRA_SEARCH = 3,
  /**
   * Experimental, use ACE (Augmented Core Extraction) to build the graph. ACE partitions the
   * dataset into core and augmented partitions and builds a sub-index for each partition. This
   * enables building indices for datasets too large to fit in GPU or host memory.
   * See cuvsAceParams for more details about the ACE algorithm and its parameters.
   */
  ACE = 4
};

/**
 * @brief A strategy for selecting the graph build parameters based on similar HNSW index
 * parameters.
 *
 * Define how cuvsCagraIndexParamsFromHnswParams should construct a graph to construct a graph
 * that is to be converted to (used by) a CPU HNSW index.
 */
enum cuvsCagraHnswHeuristicType {
  /**
   * Create a graph that is very similar to an HNSW graph in terms of the number of nodes and
   * search performance.
   * Unlike HNSW, the maximum degree of the graph is not fixed to 2*M, but is decided according
   * the internal logic (smaller than 2*M). The edge selection criteria of the
   * two algorithms also differ, so there's always a difference in the performance of the two.
   *
   * This function attempts to produce such a graph that the QPS and recall of the two graphs being
   * searched by HNSW are close for any search parameter combination. The CAGRA-produced graph tends
   * to have a "longer tail" on the low recall side (that is being slightly faster and less
   * precise).
   *
   */
   CUVS_CAGRA_HEURISTIC_SIMILAR_SEARCH_PERFORMANCE = 0,
  /**
   * Create a graph that has the same binary size as an HNSW graph with the given parameters
   * (graph_degree = 2 * M) while trying to match the search performance as closely as possible.
   *
   * The reference HNSW index and the corresponding from-CAGRA generated HNSW index will NOT produce
   * the same recalls and QPS for the same parameter ef. The graphs are different internally. For
   * the same ef, the from-CAGRA index likely has a slightly higher recall and slightly lower QPS.
   * However, the Recall-QPS curves should be similar (i.e. the points are just shifted along the
   * curve).
   */
   CUVS_CAGRA_HEURISTIC_SAME_GRAPH_FOOTPRINT = 1
};

/**
 * Parameters for PQ dataset compression.
 *
 * The `cuvsCagraCompressionParams` name is retained for ABI compatibility and is planned for
 * removal in the 27.02 ABI-breaking release. Use `cuvsPqParams` in new code.
 */
struct cuvsCagraCompressionParams {
  /**
   * The bit length of the vector element after compression by PQ.
   *
   * Possible values: [4, 5, 6, 7, 8].
   *
   * Hint: the smaller the `pq_bits`, the smaller the index size and the better the search
   * performance, but the lower the recall.
   */
  uint32_t pq_bits;
  /**
   * The dimensionality of the vector after compression by PQ.
   * When zero, an optimal value is selected using a heuristic.
   *
   * TODO: at the moment `dim` must be a multiple `pq_dim`.
   */
  uint32_t pq_dim;
  /**
   * Vector Quantization (VQ) codebook size - number of "coarse cluster centers".
   * When zero, an optimal value is selected using a heuristic.
   */
  uint32_t vq_n_centers;
  /** The number of iterations searching for kmeans centers (both VQ & PQ phases). */
  uint32_t kmeans_n_iters;
  /**
   * The fraction of data to use during iterative kmeans building (VQ phase).
   * When zero, an optimal value is selected using a heuristic.
   */
  double vq_kmeans_trainset_fraction;
  /**
   * The fraction of data to use during iterative kmeans building (PQ phase).
   * When zero, an optimal value is selected using a heuristic.
   */
  double pq_kmeans_trainset_fraction;
};

struct cuvsIvfPqParams {
  cuvsIvfPqIndexParams_t ivf_pq_build_params;
  cuvsIvfPqSearchParams_t ivf_pq_search_params;
  float refinement_rate;
};

typedef struct cuvsIvfPqParams* cuvsIvfPqParams_t;

/**
 * Parameters for ACE (Augmented Core Extraction) graph build.
 * ACE enables building indexes for datasets too large to fit in GPU memory by:
 * 1. Partitioning the dataset in core (closest) and augmented (second-closest)
 * partitions using balanced k-means.
 * 2. Building sub-indexes for each partition independently
 * 3. Concatenating sub-graphs into a final unified index
 */
struct cuvsAceParams {
  /**
   * Number of partitions for ACE (Augmented Core Extraction) partitioned build.
   *
   * When set to 0 (default), the number of partitions is automatically derived
   * based on available host and GPU memory to maximize partition size while
   * ensuring the build fits in memory.
   *
   * Small values might improve recall but potentially degrade performance and
   * increase memory usage. Partitions should not be too small to prevent issues
   * in KNN graph construction. The partition size is on average 2 * (n_rows /
   * npartitions) * dim * sizeof(T). 2 is because of the core and augmented
   * vectors. Please account for imbalance in the partition sizes (up to 3x in
   * our tests).
   *
   * If the specified number of partitions results in partitions that exceed
   * available memory, the value will be automatically increased to fit memory
   * constraints and a warning will be issued.
   */
  size_t npartitions;
  /**
   * The index quality for the ACE build.
   *
   * Bigger values increase the index quality. At some point, increasing this will no longer
   * improve the quality.
   */
  size_t ef_construction;
  /**
   * Directory to store ACE build artifacts (e.g., KNN graph, optimized graph).
   *
   * Used when `use_disk` is true or when the graph does not fit in host and GPU
   * memory. This should be the fastest disk in the system and hold enough space
   * for twice the dataset, final graph, and label mapping. The directory may
   * already exist, but ACE's named artifacts must not already exist. Simultaneous
   * builds must use different directories. On failure, ACE removes only artifacts
   * it created and never deletes unrelated directory contents.
   */
  const char* build_dir;
  /**
   * Whether to use disk-based storage for ACE build.
   *
   * When true, enables disk-based operations for memory-efficient graph construction.
   */
  bool use_disk;
  /**
   * Maximum host memory to use for ACE build in GiB.
   *
   * When set to 0 (default), uses available host memory.
   * When set to a positive value, limits host memory usage to the specified amount.
   * Useful for testing or when running alongside other memory-intensive processes.
   */
  double max_host_memory_gb;
  /**
   * Maximum GPU memory to use for ACE build in GiB.
   *
   * When set to 0 (default), uses available GPU memory.
   * When set to a positive value, limits GPU memory usage to the specified amount.
   * Useful for testing or when running alongside other memory-intensive processes.
   */
  double max_gpu_memory_gb;
};

typedef struct cuvsAceParams* cuvsAceParams_t;

/**
 * @brief Supplemental parameters to build CAGRA Index
 *
 */
struct cuvsCagraIndexParams {
  /** Distance type. */
  cuvsDistanceType metric;
  /** Degree of input graph for pruning. */
  size_t intermediate_graph_degree;
  /** Degree of output graph. */
  size_t graph_degree;
  /** ANN algorithm to build knn graph. */
  enum cuvsCagraGraphBuildAlgo build_algo;
  /** Number of Iterations to run if building with NN_DESCENT */
  size_t nn_descent_niter;
  /**
   * Optional: specify graph build params based on build_algo
   * - IVF_PQ: cuvsIvfPqParams_t
   * - ACE: cuvsAceParams_t
   * - Others: nullptr
   */
  void* graph_build_params;
  /**
   * Fraction of `graph_degree` to define the minimum output graph degree, allowing
   * variable-degree neighbor graphs.
   *
   * Must be in [0, 1]. The default value of 1.0 disables the variable-degree logic (normal CAGRA
   * behavior). Values < 1.0 enable variable-degree graphs: the optimize step finds the minimum
   * detour threshold that covers at least ceil(graph_degree * fraction) edges per node, then lets
   * reverse edges expand the degree further. Unused slots are filled with an invalid-neighbor
   * sentinel (all bits set, i.e. `UINT32_MAX` for the 32-bit graph indices).
   *
   * This is intended for the CAGRA-to-HNSW conversion pipeline (see
   * `cuvsCagraIndexParamsFromHnswParams`). Do not use this with CAGRA's native GPU search.
   */
  double variable_graph_degree_fraction;
  /**
   * Whether to use MST optimization to guarantee graph connectivity.
   *
   * When true, the optimize step keeps the edges of an approximate, degree-constrained minimum
   * spanning tree of the kNN graph in the output graph. If the kNN graph itself is disconnected, for
   * example for well separated clusters, nodes outside its largest component are also linked to
   * that component. Default: false.
   */
  bool guarantee_connectivity;

  /**
   * The fraction of the rows that the filters of later searches are expected to pass, in (0, 1].
   * Default: 0, which means that it is not given.
   *
   * Set it for an index that serves candidate generation with filters (`min_k` of
   * cuvsCagraSearchParams): the graph degree that serves these searches best depends on how many
   * rows pass the filter. With a value above 0, cuvsCagraBuild and cuvsCagraMerge choose the
   * degrees that still have the values of cuvsCagraIndexParamsCreate:
   *
   * - A `graph_degree` of 64 is replaced by 32 for a pass rate of at least 0.03, and by 48 for one
   *   of at least 0.01. Below that it stays 64.
   * - An `intermediate_graph_degree` of 128 is replaced by twice that degree. It stays 128 when
   *   `graph_degree` has a value other than 64.
   *
   * Any other degree is used as it is. A 64 or 128 that the caller has set is replaced too, because
   * it cannot be told from the default. To build with exactly these degrees, leave this field at 0.
   *
   * The index keeps the value, also in its file; cuvsCagraIndexGetExpectedPassRate returns it. The
   * index supports every other filter and search too, but its degree is not chosen for them.
   *
   * This field takes space that was tail padding of the struct before the field existed: a
   * cuvsCagraIndexParams that is not made by cuvsCagraIndexParamsCreate must be zeroed (for example
   * with memset) before its fields are set, so that this field is 0 rather than an indeterminate
   * value.
   *
   * See cuvs::neighbors::cagra::index_params::expected_pass_rate for the details.
   */
  float expected_pass_rate;
};

typedef struct cuvsCagraIndexParams* cuvsCagraIndexParams_t;

/** @brief Defined when cuvsCagraIndexParams has `expected_pass_rate`. */
#define CUVS_CAGRA_HAS_EXPECTED_PASS_RATE 1

/** Algorithm used to merge physical CAGRA indices. */
enum cuvsCagraMergeAlgo {
  CUVS_CAGRA_MERGE_AUTO     = 0,
  CUVS_CAGRA_MERGE_FASTENER = 1,
  CUVS_CAGRA_MERGE_REBUILD  = 2
};

/** Parameters controlling how physical CAGRA indices are merged. */
struct cuvsCagraMergeParams {
  enum cuvsCagraMergeAlgo algo;
  uint32_t levels;
  uint32_t root_fanout;
  uint32_t lower_fanout;
  double leader_fraction;
  uint32_t max_leaders;
  uint32_t leaf_size;
  uint32_t leaf_degree;
};

typedef struct cuvsCagraMergeParams* cuvsCagraMergeParams_t;

/**
 * @brief Allocate CAGRA Index params, and populate with default values
 *
 * @param[in] params cuvsCagraIndexParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexParamsCreate(cuvsCagraIndexParams_t* params);

/**
 * @brief De-allocate CAGRA Index params
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexParamsDestroy(cuvsCagraIndexParams_t params);

/** Allocate CAGRA merge params and populate them with AUTO defaults. */
CUVS_EXPORT cuvsError_t cuvsCagraMergeParamsCreate(cuvsCagraMergeParams_t* params);

/** De-allocate CAGRA merge params. */
CUVS_EXPORT cuvsError_t cuvsCagraMergeParamsDestroy(cuvsCagraMergeParams_t params);

/**
 * @brief Allocate CAGRA Compression params, and populate with default values.
 *
 * Deprecated: Use `cuvsPqParamsCreate`. This compatibility API is planned for removal in
 * the 27.02 ABI-breaking release.
 *
 * @param[in] params cuvsCagraCompressionParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraCompressionParamsCreate(cuvsCagraCompressionParams_t* params);

/**
 * @brief De-allocate CAGRA Compression params.
 *
 * Deprecated: Use `cuvsPqParamsDestroy`. This compatibility API is planned for removal in
 * the 27.02 ABI-breaking release.
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraCompressionParamsDestroy(cuvsCagraCompressionParams_t params);

/**
 * @brief Allocate ACE params, and populate with default values
 *
 * @param[in] params cuvsAceParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsAceParamsCreate(cuvsAceParams_t* params);

/**
 * @brief De-allocate ACE params
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsAceParamsDestroy(cuvsAceParams_t params);

/**
 * @brief Create CAGRA index parameters similar to an HNSW index
 *
 * This factory function creates CAGRA parameters that yield a graph compatible with
 * an HNSW graph with the given parameters.
 *
 * @param[out] params The CAGRA index params to populate
 * @param[in] n_rows Number of rows in the dataset
 * @param[in] dim Number of dimensions in the dataset
 * @param[in] M HNSW index parameter M
 * @param[in] ef_construction HNSW index parameter ef_construction
 * @param[in] heuristic Strategy for parameter selection
 * @param[in] metric Distance metric to use
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexParamsFromHnswParams(cuvsCagraIndexParams_t params,
                                                int64_t n_rows,
                                                int64_t dim,
                                                int M,
                                                int ef_construction,
                                                enum cuvsCagraHnswHeuristicType heuristic,
                                                cuvsDistanceType metric);

/**
 * @brief Create CAGRA index parameters heuristically tuned for a dataset
 *
 * This factory function selects the graph build algorithm and its parameters based on the shape of
 * the dataset.
 *
 * @param[out] params The CAGRA index params to populate
 * @param[in] n_rows Number of rows in the dataset
 * @param[in] dim Number of dimensions in the dataset
 * @param[in] graph_degree Degree of the output graph
 * @param[in] metric Distance metric to use
 * @param[in] build_quality Higher values increase build quality (and cost) up to a point
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexParamsFromDataset(cuvsCagraIndexParams_t params,
                                                int64_t n_rows,
                                                int64_t dim,
                                                size_t graph_degree,
                                                cuvsDistanceType metric,
                                                size_t build_quality);

/**
 * @}
 */

/**
 * @defgroup cagra_c_extend_params C API for CUDA ANN Graph-based nearest neighbor search
 * @{
 */
/**
 * @brief Supplemental parameters to extend CAGRA Index
 *
 */
struct cuvsCagraExtendParams {
  /** The additional dataset is divided into chunks and added to the graph. This is the knob to
   * adjust the tradeoff between the recall and operation throughput. Large chunk sizes can result
   * in high throughput, but use more working memory (O(max_chunk_size*degree^2)). This can also
   * degrade recall because no edges are added between the nodes in the same chunk. Auto select when
   * 0. */
  uint32_t max_chunk_size;
};

typedef struct cuvsCagraExtendParams* cuvsCagraExtendParams_t;

/**
 * @brief Allocate CAGRA Extend params, and populate with default values
 *
 * @param[in] params cuvsCagraExtendParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraExtendParamsCreate(cuvsCagraExtendParams_t* params);

/**
 * @brief De-allocate CAGRA Extend params
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraExtendParamsDestroy(cuvsCagraExtendParams_t params);

/**
 * @}
 */

/**
 * @defgroup cagra_c_search_params C API for CUDA ANN Graph-based nearest neighbor search
 * @{
 */

/**
 * @brief Enum to denote algorithm used to search CAGRA Index
 *
 */
enum cuvsCagraSearchAlgo {
  /** For large batch sizes. */
  SINGLE_CTA = 0,
  /** For small batch sizes. */
  MULTI_CTA    = 1,
  MULTI_KERNEL = 2,
  AUTO         = 100
};

/**
 * @brief Enum to denote Hash Mode used while searching CAGRA index
 *
 */
enum cuvsCagraHashMode { HASH = 0, SMALL = 1, AUTO_HASH = 100 };

/**
 * @brief Defined when cuvsCagraSearchParams has `filtering_rate`, `filter_expansion` and
 * `query_bitsets`.
 */
#define CUVS_CAGRA_HAS_FILTER_EXPANSION 1

/**
 * @brief Enum to denote how a filtered CAGRA search traverses the graph
 *
 * - `CUVS_CAGRA_FILTER_SCORE_ALL`: The distance is computed for every neighbor of a parent node,
 * whether or not it passes the filter, and a filtered-out node can be selected as a parent node.
 * Filtered-out nodes are removed from the search results. The MULTI_CTA algorithm increases
 * `itopk_size` according to `filtering_rate` to compensate for the filtered-out nodes in the itopk
 * list.
 * - `CUVS_CAGRA_FILTER_PASSING_TWO_HOP`: The distance is computed only for nodes that pass the
 * filter, and only these nodes enter the itopk list and are selected as parent nodes, apart from
 * the stepping stones below. The child nodes of a parent node are its neighbors that pass the
 * filter and, for neighbors that are filtered out (bridges), the neighbors of the bridge that pass
 * the filter, up to the child capacity of the result buffer (about `graph_degree` nodes).
 * `two_hop_bridges` sets how many bridges of a parent node are followed. By default these are the
 * ones nearest to the query, as many as the share of rows that pass the filter calls for, when that
 * share is known: from each query's bitset, or, on an index with source indices, from
 * `filtering_rate`. Otherwise, and with a `thread_block_size` below the graph degree, every bridge
 * is followed (see `two_hop_bridges`). A step that follows the nearest bridges can also put the
 * nearest one into the itopk list as a stepping stone, which can be selected as a parent node and
 * is never returned (see `two_hop_stone_gate`). With the default gate, 0 (automatic), the search
 * adds no stepping stones; they help filters whose passing rows are scattered over the graph and
 * cost time on filters whose passing rows are clustered. The initial random seed nodes are random
 * nodes that pass the filter, each the nearest of up to `num_random_samplings` such nodes.
 * `itopk_size` is not increased according to `filtering_rate`, and the filtering rate of a BITSET
 * filter is not computed, except with `min_k` and `algo` = AUTO.
 *
 * CUVS_CAGRA_FILTER_PASSING_TWO_HOP is intended for filters that pass a small fraction of the
 * dataset, where CUVS_CAGRA_FILTER_SCORE_ALL computes most distances for nodes that are filtered
 * out. The search only moves between nodes that pass the filter and are at most two hops apart in
 * the graph, so CUVS_CAGRA_FILTER_PASSING_TWO_HOP is effective when the rows that pass the filter
 * are close to each other in the graph. When fewer than roughly one row in
 * `graph_degree * graph_degree` passes the filter, the search cannot move beyond its initial random
 * seed nodes. When the rows that pass are spread uniformly over the dataset at a rate not far above
 * that, the search converges slowly and needs a much larger `itopk_size` than
 * CUVS_CAGRA_FILTER_SCORE_ALL for the same recall. Use CUVS_CAGRA_FILTER_SCORE_ALL or an exact
 * search (cuvsBruteForceSearch with a BITSET filter) for such filters.
 *
 * Both MULTI_CTA and SINGLE_CTA (including persistent search) implement
 * CUVS_CAGRA_FILTER_PASSING_TWO_HOP. cuvsCagraSearchMultiPartition always uses
 * CUVS_CAGRA_FILTER_SCORE_ALL.
 */
enum cuvsCagraFilterExpansion {
  /** Compute the distance to every neighbor of a parent node; remove filtered-out nodes. */
  CUVS_CAGRA_FILTER_SCORE_ALL = 0,
  /** Compute the distance only to nodes that pass the filter, reached through up to two hops. */
  CUVS_CAGRA_FILTER_PASSING_TWO_HOP = 1
};

/**
 * @brief Supplemental parameters to search CAGRA index
 *
 */
struct cuvsCagraSearchParams {
  /**
   * Maximum number of queries to search at the same time (batch size). Auto select when 0.
   *
   * With MULTI_CTA and MULTI_KERNEL, the hash tables of the queries of one batch must not have more
   * than 2^32 entries in total, and neither must their result buffers; the search fails otherwise.
   * In a multi-partition search, a query has one of each per partition. A smaller value splits the
   * call into more batches.
   */
  size_t max_queries;

  /** Number of intermediate search results retained during the search.
   *
   *  This is the main knob to adjust trade off between accuracy and search speed.
   *  Higher values improve the search accuracy.
   */
  size_t itopk_size;

  /** Upper limit of search iterations. Auto select when 0.*/
  size_t max_iterations;

  // In the following we list additional search parameters for fine tuning.
  // Reasonable default values are automatically chosen.

  /** Which search implementation to use. */
  enum cuvsCagraSearchAlgo algo;

  /** Number of threads used to calculate a single distance. 4, 8, 16, or 32. */
  size_t team_size;

  /** Number of graph nodes to select as the starting point for the search in each iteration. aka
   * search width?*/
  size_t search_width;
  /** Lower limit of search iterations. */
  size_t min_iterations;

  /** Thread block size. 0, 64, 128, 256, 512, 1024. Auto selection when 0. */
  size_t thread_block_size;
  /** Hashmap type. Auto selection when AUTO. */
  enum cuvsCagraHashMode hashmap_mode;
  /** Lower limit of hashmap bit length. More than 8. */
  size_t hashmap_min_bitlen;
  /** Upper limit of hashmap fill rate. More than 0.1, less than 0.9.*/
  float hashmap_max_fill_rate;

  /** Number of iterations of initial random seed node selection. 1 or more. */
  uint32_t num_random_samplings;
  /** Bit mask used for initial random seed node selection. */
  uint64_t rand_xor_mask;

  /** Whether to use the persistent version of the kernel (only SINGLE_CTA is supported a.t.m.) */
  bool persistent;
  /** Persistent kernel: time in seconds before the kernel stops if no requests received. */
  float persistent_lifetime;
  /**
   * Set the fraction of maximum grid size used by persistent kernel.
   * Value 1.0 means the kernel grid size is maximum possible for the selected device.
   * The value must be greater than 0.0 and not greater than 1.0.
   *
   * One may need to run other kernels alongside this persistent kernel. This parameter can
   * be used to reduce the grid size of the persistent kernel to leave a few SMs idle.
   * Note: running any other work on GPU alongside with the persistent kernel makes the setup
   * fragile.
   *   - Running another kernel in another thread usually works, but no progress guaranteed
   *   - Any CUDA allocations block the context (this issue may be obscured by using pools)
   *   - Memory copies to not-pinned host memory may block the context
   *
   * Even when we know there are no other kernels working at the same time, setting
   * kDeviceUsage to 1.0 surprisingly sometimes hurts performance. Proceed with care.
   * If you suspect this is an issue, you can reduce this number to ~0.9 without a significant
   * impact on the throughput.
   */
  float persistent_device_usage;

  /**
   * A parameter indicating the rate of nodes to be filtered-out, when filtering is used.
   *
   * The value must be greater than 0.0 and less than 1.0. When set to 0 (default), the filtering
   * rate is automatically calculated when possible. For a BITSET filter, each cuvsCagraSearch
   * call then counts the bits of the bitset and waits for the result, unless `filter_expansion`
   * is CUVS_CAGRA_FILTER_PASSING_TWO_HOP, which does not compute the rate.
   * cuvsCagraSearchMultiPartition then counts the bits of the partition bitsets in every call.
   *
   * CUVS_CAGRA_FILTER_PASSING_TWO_HOP uses a rate set here on an index with source indices, where
   * its automatic `two_hop_bridges` takes the number of bridges from it. And a search with `min_k`
   * and `algo` = AUTO takes the rate for its choice between walks and a scan. If the rate is not
   * set, it may count the rows that pass the filter (see `min_k`).
   */
  float filtering_rate;

  /**
   * How a filtered search traverses the graph (see `cuvsCagraFilterExpansion`).
   * Default: CUVS_CAGRA_FILTER_SCORE_ALL.
   *
   * CUVS_CAGRA_FILTER_PASSING_TWO_HOP is implemented by both MULTI_CTA and SINGLE_CTA (including
   * persistent search). When `algo` is AUTO, it selects MULTI_CTA unless `persistent` is set, or a
   * scan with `min_k`.
   * MULTI_KERNEL ignores it and logs a warning. cuvsCagraSearchParamsCreate leaves `algo` at
   * SINGLE_CTA (0), which runs CUVS_CAGRA_FILTER_PASSING_TWO_HOP directly; set `algo` to MULTI_CTA
   * (or AUTO) for higher throughput at larger `itopk_size` or batch sizes.
   * cuvsCagraSearchMultiPartition always uses CUVS_CAGRA_FILTER_SCORE_ALL. The value has no effect
   * on a search without a filter.
   */
  enum cuvsCagraFilterExpansion filter_expansion;

  /**
   * Per-query filter bitsets for MULTI_CTA search. Not used when 0 (default).
   *
   * When not 0, this is the device address of an array with one pointer per query of the search
   * call. Each pointer is the device address of the 32-bit words of the bitset for that query,
   * with one bit per row of the index: row `i` passes the filter when bit `i % 32` of word
   * `i / 32` is set. A null pointer leaves that query unfiltered. The bitset of the cuvsFilter
   * passed to the search is not read, so queries with different filters can share one search
   * call.
   *
   * Requirements:
   *   - The cuvsFilter passed to the search must be a BITSET filter (standard 32-bit packing).
   *   - `algo` must be MULTI_CTA or AUTO (cuvsCagraSearchParamsCreate leaves it at SINGLE_CTA).
   *     AUTO selects MULTI_CTA unless `persistent` is set. The search fails with any other
   *     algorithm.
   *   - With CUVS_CAGRA_FILTER_SCORE_ALL, `filtering_rate` must be greater than 0, because it is
   *     not calculated from per-query bitsets. CUVS_CAGRA_FILTER_PASSING_TWO_HOP does not need it:
   *     its automatic `two_hop_bridges` samples each query's bitset, except on an index with
   *     source indices, where it takes one number for all queries from `filtering_rate` and
   *     follows every bridge when `filtering_rate` is 0.
   *   - cuvsCagraSearchMultiPartition and cuvsTieredIndexSearch do not support per-query bitsets
   *     and fail when this value is not 0.
   *
   * The array and the bitsets must reside on the device that the search runs on and must remain
   * valid until the work that the search submits to the CUDA stream has completed (see
   * cuvsStreamSync).
   */
  uintptr_t query_bitsets;

  /**
   * Codes the search walks instead of the index's dataset: one of
   * CUVS_CAGRA_TRAVERSAL_*, by default CUVS_CAGRA_TRAVERSAL_DATASET (the
   * dataset). Set with cuvsCagraSearchParamsSetTraversal.
   *
   * The codes need an FP16 index with an L2 metric. Distances are computed, and
   * returned, from the codes. cuvs::neighbors::cagra::search_params::traversal
   * describes the row layouts. The codes and the scales must reside on the
   * device that the search runs on and must remain valid until the work that
   * the search submits to the CUDA stream has completed or, with `persistent`,
   * until the persistent kernel has stopped.
   *
   * cuvsCagraSearchMultiPartition, cuvsTieredIndexSearch, multi-GPU search and
   * VPQ-compressed indexes do not support the codes and fail when this value is
   * not 0.
   */
  uint32_t traversal;
  /** Device address of the codes, aligned to 16 bytes. */
  uintptr_t traversal_data;
  /** Device address of one FP32 scale per row (FP8_E4M3 and INT8), or 0. */
  uintptr_t traversal_row_scales;
  /** Bytes from one row of the codes to the next. */
  uint32_t traversal_row_bytes;
  /** FP32 scale of all the codes. */
  float traversal_scale;
  /** INT8 options (CUVS_CAGRA_TRAVERSAL_INT8_*). Set with
   * cuvsCagraSearchParamsSetTraversalInt8. */
  uint32_t traversal_flags;
  /** Device address of one FP32 scale per dimension (INT8), or 0. Requires
   * CUVS_CAGRA_TRAVERSAL_INT8_CONSTANT_NORM in `traversal_flags`. */
  uintptr_t traversal_dim_scales;

  /**
   * CUVS_CAGRA_FILTER_PASSING_TWO_HOP: how many bridges of a parent node (neighbors that are
   * filtered out) the search follows, reading their graph rows for neighbors that pass the filter.
   *
   * With graph degree `d` and a share `p` of the rows passing the filter, a step that follows `b`
   * bridges reaches about `E(b) = d * p + b * d * p * (1 - p)` rows that pass.
   *
   * - 0 (default): automatic. A query follows its `b` bridges nearest to the query, where `b` is
   *   the multiple of 8 nearest to `(10.5 - d * p) / (d * p * (1 - p))`, at least 8 and at most
   *   the graph degree `d`. `p` is the share of set bits in up to 512 words of the query's bitset
   *   (of the BITSET filter, or its entry in `query_bitsets`), except on an index with source
   *   indices, whose bitset is indexed by source index: there `p` is `1 - filtering_rate`, one
   *   share for all queries, and every bridge is followed when `filtering_rate` is 0. 10.5 and 8
   *   were fitted at graph degree 32.
   * - 1 to graph_degree - 1: that many bridges, the nearest to the query.
   * - graph_degree or more, for example CUVS_CAGRA_TWO_HOP_EVERY_BRIDGE: every bridge, in graph
   *   order.
   *
   * The bridges are ranked with one thread per graph entry: with a `thread_block_size` below the
   * graph degree, the search follows every bridge and logs a warning, once per process.
   *
   * See cuvs::neighbors::cagra::search_params::two_hop_bridges for the cost and the details.
   */
  uint32_t two_hop_bridges;

  /**
   * CUVS_CAGRA_FILTER_PASSING_TWO_HOP: stepping stones, which carry the search across rows that are
   * filtered out. When the search follows only the bridges nearest to the query (see
   * `two_hop_bridges`), a step can also put the nearest bridge of its parent node into the itopk
   * list as a stepping stone, which is sorted with the other nodes, can be selected as a parent
   * node, is removed from the itopk list after its expansion, and is never returned. A step adds at
   * most one stone, and only while the mean number of neighbors that pass the filter per parent
   * node of its thread block, this step's parent node included, is below this value. A search that
   * follows every bridge adds no stones: at graph degree 32 the automatic `two_hop_bridges` follows
   * every bridge for a filter that passes less than about 1.1% of the rows, so a gate above 0 adds
   * no stones there. To use stepping stones with such filters, set `two_hop_bridges` below the
   * graph degree.
   *
   * - 0 (default of cuvsCagraSearchParamsCreate): automatic. The search currently adds no
   *   stepping stones for it.
   * - Above 0, for example 4: the gate described above; stepping stones.
   * - Below 0: never; no stepping stones, whatever an automatic choice would be.
   *
   * A value that is not a number is rejected.
   *
   * This field takes space that was tail padding of the struct before the field existed: a
   * cuvsCagraSearchParams that is not made by cuvsCagraSearchParamsCreate must be zeroed (for
   * example with memset) before its fields are set, so that this field is 0 rather than an
   * indeterminate value.
   *
   * Stepping stones help filters whose passing rows are scattered over the graph, such as filters
   * that pass a few percent of the rows spread uniformly, where the gate is open in nearly every
   * step and the search reaches a given recall in fewer iterations. They cost time on filters whose
   * passing rows are clustered: such a search adds few stones, and a gate above 0 runs a kernel
   * with the code of the stepping stones, which is slower than the kernel without it. Measured at
   * graph degree 32 and recall 0.95, a gate of 4 searched about 2.1, 1.4 and 1.2 times as many
   * queries per second as without stepping stones, each at its best setting, under filters that
   * pass 2%, 4% and 8% of the rows at random, and about 3% to 6% fewer under clustered and partly
   * clustered filters that pass about 4% of the rows; hence no stepping stones by default.
   *
   * The value is used in steps of 1/16. See
   * cuvs::neighbors::cagra::search_params::two_hop_stone_gate for the details.
   */
  float two_hop_stone_gate;

  /**
   * CUVS_CAGRA_FILTER_PASSING_TWO_HOP with MULTI_CTA: plan launches of few queries, such as one
   * query per call, for latency. Default: false, which leaves the plan of every search as it is
   * without this field.
   *
   * A launch is small when its thread blocks, `max(search_width, ceil(itopk_size / 32))` for each
   * query of a batch (`max_queries`, or the queries of the call when that is 0), are at most two
   * per multiprocessor of the GPU. The time of such a launch is set by the number of iterations,
   * and most of the GPU is idle. With true, and with `max_iterations` and `min_iterations` at 0 and
   * no `thread_block_size` above 512, it runs `m` times the thread blocks for about
   * `2 + n / sqrt(m)` iterations instead of `n`, as if a larger `itopk_size` and a smaller
   * `max_iterations` had been given. `m` is the largest number that keeps the launch small, with at
   * most one thread block per 1,024 rows of the index. `itopk_size` remains the knob for recall.
   * The launch also uses at least 512 threads per thread block when `thread_block_size` is 0, and
   * 16 threads per distance for uncompressed rows of up to 256 dimensions when `team_size` is 0
   * (not with a given `thread_block_size` below 512). A given `max_iterations`, `min_iterations`,
   * `thread_block_size` or `team_size` is used as it is. Launches that are not small are planned as
   * with false.
   *
   * Each small launch is planned as if it had the GPU to itself. With many single-query calls in
   * flight at the same time, compare both values, or set `max_queries` to the number of queries in
   * flight.
   *
   * cuvsCagraSearchParamsCreate leaves `algo` at SINGLE_CTA, which ignores this value: set `algo`
   * to MULTI_CTA or AUTO.
   *
   * This field makes the struct larger. A program that makes a cuvsCagraSearchParams without
   * cuvsCagraSearchParamsCreate must be compiled with this header and must zero the struct (for
   * example with memset) before it sets the fields.
   *
   * See cuvs::neighbors::cagra::search_params::two_hop_low_latency for the details.
   */
  bool two_hop_low_latency;

  /**
   * Candidate generation: a query returns at least `min_k` rows near it, in any order, instead of
   * the `k` nearest rows found. This is for a caller that scores the rows again, or selects from
   * them by something else, and has a use for hundreds to a million of them. Default: 0, which is
   * off.
   *
   * With a value above 0, the thread blocks of the search are walks over the graph that write every
   * row that they score near the query straight to the output. No top-k selection follows, and the
   * query ends when its walks have written `min_k` rows. The number of columns of `neighbors` and
   * `distances` is the most rows that a query returns and must be at least `min_k`. Neither has a
   * fixed upper limit, unlike the 1,024 neighbors of a top-k MULTI_CTA search. What bounds them in
   * practice is the memory of the output (8 bytes per column and query, with 32-bit indices), the
   * number of rows that pass the filter, and the 32 bits of `min_k`. The largest measured value is
   * 1,000,000 rows per query.
   *
   * The rows of a query are unique, all pass the filter, and are in no particular order. They are
   * near the query, but those of walks are not the `min_k` nearest rows: a larger `min_k` holds
   * more of the nearest rows. A query has fewer than `min_k` rows only if the filter passes too
   * few, if its walks find no more, which can happen when `min_k` is close to the number of rows
   * that pass or when hardly any row passes, or if a given `max_iterations` ends its walks before.
   * The rows are in the first columns. The columns after them are empty: they hold the index
   * 0xFFFFFFFF, also when `neighbors` has a 64-bit type, and the worst distance for the metric.
   *
   * `itopk_size` has no part in this search. The number of walks per query is planned for the least
   * time of a launch with `max_queries` queries on the GPU of the search, from what the device
   * reports of itself. When several threads search on the same GPU at the same time with few
   * queries each, it can help to set `max_queries` to the number of queries of all of them. A
   * `search_width` above 1 sets the number of walks: with fewer walks the rows are nearer to the
   * query, and a call with few queries takes longer. A given `max_iterations` ends every walk after
   * that many steps.
   *
   * Instead of a top-K search: for large K with CUVS_CAGRA_FILTER_PASSING_TWO_HOP, if the caller
   * can take unordered candidates, consider `min_k` at 10 to 30 times K. It avoids the top-K
   * selection and can be faster at similar or better recall. Measure how many of the exact top K
   * are in the returned rows on your own index.
   *
   * With `algo` = AUTO, the search takes the way that it estimates to be faster: walks over the
   * graph, or a scan of all rows that pass the filter by matrix products. A scan returns the
   * nearest rows, in a time that grows much less with `min_k`. Of many rows, it can miss some of
   * those that are farthest from the query. It is the faster way when many queries ask for more
   * than a few percent of the rows that pass. The estimate needs the fraction of rows that pass. A
   * given `filtering_rate` tells it: the search then counts these rows, and waits for the result,
   * only if it expects to scan. Without one, it does so unless it expects to walk for less than
   * about 0.1 ms. To tell, it expects that the `expected_pass_rate` of the index passes or, if the
   * index has none, every row.
   *
   * It always walks with `algo` = MULTI_CTA, with a `search_width` above 1, with a given
   * `max_iterations`, with `query_bitsets` or `traversal` codes, with a filter other than a BITSET,
   * on compressed rows, with a metric other than L2Expanded, InnerProduct and CosineExpanded, and
   * on a GPU that does not report its memory bandwidth, unless the queries want every row that
   * passes. With L2Expanded, set `algo` to MULTI_CTA or subtract the mean from rows and queries if
   * the rows are about 100 times farther from the origin than from each other: a scan computes
   * their distances from norms and products, which is less exact then.
   *
   * Only cuvsCagraSearch supports it, with `algo` = AUTO or MULTI_CTA and, for a search with a
   * filter, with CUVS_CAGRA_FILTER_PASSING_TWO_HOP. Every other search fails when `min_k` is not 0.
   * cuvsCagraSearchParamsCreate leaves `algo` at SINGLE_CTA and `filter_expansion` at
   * CUVS_CAGRA_FILTER_SCORE_ALL: set `algo` to MULTI_CTA or AUTO, and for a search with a filter
   * also `filter_expansion`.
   *
   * A program that makes a cuvsCagraSearchParams without cuvsCagraSearchParamsCreate must be
   * compiled with this header and must zero the struct before it sets the fields.
   *
   * See cuvs::neighbors::cagra::search_params::min_k for the details.
   */
  uint32_t min_k;
};

typedef struct cuvsCagraSearchParams* cuvsCagraSearchParams_t;

/** @brief Defined when cuvsCagraSearchParams has the `traversal` fields. */
#define CUVS_CAGRA_HAS_QUANTIZED_TRAVERSAL 1

/** @brief Defined when cuvsCagraSearchParams has `two_hop_bridges`. */
#define CUVS_CAGRA_HAS_TWO_HOP_BRIDGES 1

/** @brief Defined when cuvsCagraSearchParams has `two_hop_stone_gate`. */
#define CUVS_CAGRA_HAS_TWO_HOP_STONE_GATE 1

/** @brief Defined when cuvsCagraSearchParams has `two_hop_low_latency`. */
#define CUVS_CAGRA_HAS_TWO_HOP_LOW_LATENCY 1

/** @brief Defined when cuvsCagraSearchParams has `min_k`. */
#define CUVS_CAGRA_HAS_MIN_K 1

/** `two_hop_bridges` value with which CUVS_CAGRA_FILTER_PASSING_TWO_HOP follows every bridge. */
#define CUVS_CAGRA_TWO_HOP_EVERY_BRIDGE 0xFFFFFFFFu

/** Distances from the index's dataset. */
#define CUVS_CAGRA_TRAVERSAL_DATASET 0
/** Distances from per-dimension E4M3 codes. */
#define CUVS_CAGRA_TRAVERSAL_FP8_E4M3 1
/** Distances from E2M1 codes with an E4M3 scale per 16 dimensions. */
#define CUVS_CAGRA_TRAVERSAL_NVFP4 2
/** Distances from signed int8 codes per dimension (int8 query, dp4a). */
#define CUVS_CAGRA_TRAVERSAL_INT8 3

/** INT8 option: every row has the same norm, as inner-product rows augmented to
 * L2 do; see cuvs::neighbors::cagra::search_params::traversal_flags. */
#define CUVS_CAGRA_TRAVERSAL_INT8_CONSTANT_NORM 1u

/**
 * @brief Set the codes that a CAGRA search walks instead of the index's dataset
 *
 * See `cuvsCagraSearchParams::traversal`. This is a function so that a caller
 * can look it up at run time. A `kind` other than CUVS_CAGRA_TRAVERSAL_INT8
 * also clears the INT8 options.
 *
 * @param[in] params CAGRA search params to modify
 * @param[in] kind CUVS_CAGRA_TRAVERSAL_*; CUVS_CAGRA_TRAVERSAL_DATASET selects
 * the dataset
 * @param[in] data device address of the codes, aligned to 16 bytes
 * @param[in] row_bytes bytes from one row of the codes to the next
 * @param[in] scale FP32 scale of all the codes
 * @param[in] row_scales one FP32 scale per row in device memory (FP8_E4M3 and
 * INT8), or NULL
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraSearchParamsSetTraversal(cuvsCagraSearchParams_t params,
                                                          uint32_t kind,
                                                          const void* data,
                                                          uint32_t row_bytes,
                                                          float scale,
                                                          const float* row_scales);

/**
 * @brief Set the options of CUVS_CAGRA_TRAVERSAL_INT8
 *
 * @param[in] params CAGRA search params to modify
 * @param[in] flags 0 or CUVS_CAGRA_TRAVERSAL_INT8_CONSTANT_NORM
 * @param[in] dim_scales one FP32 scale per dimension in device memory, or NULL.
 * Requires CUVS_CAGRA_TRAVERSAL_INT8_CONSTANT_NORM.
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraSearchParamsSetTraversalInt8(cuvsCagraSearchParams_t params,
                                                              uint32_t flags,
                                                              const float* dim_scales);

/**
 * @brief Allocate CAGRA search params, and populate with default values
 *
 * @param[in] params cuvsCagraSearchParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraSearchParamsCreate(cuvsCagraSearchParams_t* params);

/**
 * @brief De-allocate CAGRA search params
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraSearchParamsDestroy(cuvsCagraSearchParams_t params);

/**
 * @}
 */

/**
 * @defgroup cagra_c_index C API for CUDA ANN Graph-based nearest neighbor search
 * @{
 */

/**
 * @brief Struct holding the CAGRA index storage address and vector element dtype (DLPack-style)
 *
 * Matches the usual cuVS C index pattern (`addr` + `dtype`). \p addr points at implementation-owned
 * storage (not always a bare `cagra::index*`); free only via \ref cuvsCagraIndexDestroy. \p dtype
 * describes index vector elements for queries and template dispatch.
 */
typedef struct cuvsCagraIndex {
  uintptr_t addr;
  DLDataType dtype;
} cuvsCagraIndex;

typedef cuvsCagraIndex* cuvsCagraIndex_t;

/**
 * @brief Allocate CAGRA index
 *
 * @param[in] index cuvsCagraIndex_t to allocate
 * @return cagraError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexCreate(cuvsCagraIndex_t* index);

/**
 * @brief De-allocate CAGRA index
 *
 * @param[in] index cuvsCagraIndex_t to de-allocate
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexDestroy(cuvsCagraIndex_t index);

/**
 * @brief Get dimension of the CAGRA index
 *
 * @param[in] index CAGRA index
 * @param[out] dim return dimension of the index
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexGetDims(cuvsCagraIndex_t index, int64_t* dim);

/**
 * @brief Get size of the CAGRA index
 *
 * @param[in] index CAGRA index
 * @param[out] size return number of vectors in the index
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexGetSize(cuvsCagraIndex_t index, int64_t* size);

/**
 * @brief Get graph degree of the CAGRA index
 *
 * @param[in] index CAGRA index
 * @param[out] graph_degree return graph degree
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexGetGraphDegree(cuvsCagraIndex_t index, int64_t* graph_degree);

/**
 * @brief Get the expected pass rate of the CAGRA index
 *
 * This is the `expected_pass_rate` of the cuvsCagraIndexParams that the index was built or merged
 * with. An index that was merged without one has the lowest rate of the input indices, if all of
 * them have one. The index keeps it when a dataset is attached, when it is extended, and in its
 * file.
 *
 * @param[in] index CAGRA index
 * @param[out] expected_pass_rate return the fraction of the rows that the filters are expected to
 *                                pass, or 0 if it was not given
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexGetExpectedPassRate(cuvsCagraIndex_t index,
                                                          float* expected_pass_rate);

/**
 * @brief Returns a view of the CAGRA dataset
 *
 * This function returns a non-owning view of the CAGRA dataset.
 * The output will be referencing device memory that is directly used
 * in CAGRA, without copying the dataset at all. This means that the
 * output is only valid as long as the CAGRA index is alive, and once
 * cuvsCagraIndexDestroy is called on the cagra index - the returned
 * dataset view will be invalid.
 *
 * Note that the DLManagedTensor dataset returned will have an associated
 * 'deleter' function that must be called when the dataset is no longer
 * needed. This will free up host memory that stores the shape of the
 * dataset view.
 *
 * @param[in] index CAGRA index
 * @param[out] dataset the dataset used in cagra
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexGetDataset(cuvsCagraIndex_t index, DLManagedTensor* dataset);

/**
 * @brief Returns a view of the CAGRA graph
 *
 * This function returns a non-owning view of the CAGRA graph.
 * The output will be referencing device memory that is directly used
 * in CAGRA, without copying the graph at all. This means that the
 * output is only valid as long as the CAGRA index is alive, and once
 * cuvsCagraIndexDestroy is called on the cagra index - the returned
 * graph view will be invalid.
 *
 * Note that the DLManagedTensor graph returned will have an associated
 * 'deleter' function that must be called when the graph is no longer
 * needed. This will free up host memory that stores the metadata for the
 * graph view.
 *
 * @param[in] index CAGRA index
 * @param[out] graph the output knn graph.
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexGetGraph(cuvsCagraIndex_t index, DLManagedTensor* graph);

/**
 * @brief Update a CAGRA index with a device-padded or device-PQ dataset.
 *
 * This is the centralized dataset update operation for C callers. The index's opaque handle is
 * rebound to an index over the supplied dataset layout. Device-padded and device-PQ datasets can
 * be attached to any supported index layout. The caller retains ownership of \p dataset and must
 * keep it alive while \p index uses it.
 *
 * @param[in] res      cuvsResources_t opaque C handle
 * @param[in] dataset  owning or non-owning device-padded or device-PQ dataset handle
 * @param[inout] index CAGRA index handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraUpdateDataset(cuvsResources_t res,
                                               cuvsDataset_t dataset,
                                               cuvsCagraIndex_t index);

/**
 * @}
 */

/**
 * @defgroup cagra_c_index_build C API for CUDA ANN Graph-based nearest neighbor search
 * @{
 */

/**
 * @brief Build a CAGRA index from a dataset handle. Acceptable underlying
 *        types are:
 *        1. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32`
 *        2. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 16`
 *        3. `kDLDataType.code == kDLInt` and `kDLDataType.bits = 8`
 *        4. `kDLDataType.code == kDLUInt` and `kDLDataType.bits = 8`
 *
 * The memory space and layout \p dataset was constructed with select the C++ build overload.
 * Build the handle with an owning factory or the matching dataset view factory
 * (`cuvsDatasetMakePaddedView`, `cuvsDatasetMakeStandardView`, or
 * `cuvsDatasetMakeBbqView`).
 *
 * Note that a dataset residing in host memory produces a host-backed index, which
 * must be made search-ready with `cuvsCagraUpdateDataset` (using a device-padded
 * dataset) before calling `cuvsCagraSearch`.
 *
 * @code {.c}
 * #include <cuvs/core/c_api.h>
 * #include <cuvs/neighbors/cagra.h>
 *
 * // Create cuvsResources_t
 * cuvsResources_t res;
 * cuvsError_t res_create_status = cuvsResourcesCreate(&res);
 *
 * // Assume a populated `DLManagedTensor` type here holding a device padded dataset
 * DLManagedTensor dataset;
 *
 * // Wrap it in a non-owning dataset handle
 * cuvsDataset_t dataset_view;
 * cuvsError_t view_create_status = cuvsDatasetMakePaddedView(res, &dataset, &dataset_view);
 *
 * // Create default index params
 * cuvsCagraIndexParams_t params;
 * cuvsError_t params_create_status = cuvsCagraIndexParamsCreate(&params);
 *
 * // Create CAGRA index
 * cuvsCagraIndex_t index;
 * cuvsError_t index_create_status = cuvsCagraIndexCreate(&index);
 *
 * // Build the CAGRA Index
 * cuvsError_t build_status = cuvsCagraBuild(res, params, dataset_view, index);
 *
 * // de-allocate `dataset_view`, `params`, `index` and `res`
 * cuvsError_t view_destroy_status = cuvsDatasetDestroy(dataset_view);
 * cuvsError_t params_destroy_status = cuvsCagraIndexParamsDestroy(params);
 * cuvsError_t index_destroy_status = cuvsCagraIndexDestroy(index);
 * cuvsError_t res_destroy_status = cuvsResourcesDestroy(res);
 * @endcode
 *
 * A `CUVS_DATASET_LAYOUT_PQ` dataset created by `cuvsDatasetMakePQ` builds an iterative CAGRA-Q
 * index. VPQ input requires `L2Expanded` and `ITERATIVE_CAGRA_SEARCH` (or `AUTO_SELECT`), and the
 * VPQ dataset must outlive the index because the index stores a non-owning view.
 * A `CUVS_DATASET_LAYOUT_BBQ` dataset builds a graph-only index; attach a searchable dataset with
 * `cuvsCagraUpdateDataset` before search.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsCagraIndexParams_t used to build CAGRA index
 * @param[in] dataset cuvsDataset_t training dataset or dataset view
 * @param[inout] index cuvsCagraIndex_t Newly built CAGRA index. This index needs to be already
 *                                      created with cuvsCagraIndexCreate.
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraBuild(cuvsResources_t res,
                                       cuvsCagraIndexParams_t params,
                                       cuvsDataset_t dataset,
                                       cuvsCagraIndex_t index);

/**
 * @}
 */

/**
 * @defgroup cagra_c_extend_params C API for CUDA ANN Graph-based nearest neighbor search
 * @{
 */

/**
 * @brief Extend a CAGRA index with a caller-owned pre-concatenated padded dataset.
 *
 * The caller must build `extended_dataset` as `old || new` (size `n_old + n_new`) before calling.
 * Rows `[0, new_start_row)` are the original vectors; rows `[new_start_row, n_rows)` are the
 * additional vectors. `new_start_row` must equal the current index size. The library only extends
 * the graph and rebinds the index to `extended_dataset`; keep that dataset alive for the index
 * lifetime.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsCagraExtendParams_t used to extend CAGRA index
 * @param[in] extended_dataset cuvsDataset_t caller-owned device-padded dataset of old || new
 * @param[in] new_start_row row index where the additional vectors begin
 * @param[in,out] index cuvsCagraIndex_t CAGRA index
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsCagraExtend(cuvsResources_t res,
                            cuvsCagraExtendParams_t params,
                            cuvsDataset_t extended_dataset,
                            int64_t new_start_row,
                            cuvsCagraIndex_t index);

/**
 * @}
 */

/**
 * @defgroup cagra_c_index_search C API for CUDA ANN Graph-based nearest neighbor search
 * @{
 */
/**
 * @brief Search a CAGRA index with a `DLManagedTensor` which has underlying
 *        `DLDeviceType` equal to `kDLCUDA`, `kDLCUDAHost`, `kDLCUDAManaged`.
 *        It is also important to note that the CAGRA Index must have been built
 *        with the same type of `queries`, such that `index.dtype.code ==
 * queries.dl_tensor.dtype.code` Types for input are:
 *        1. `queries`:
 *          a. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32`
 *          b. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 16`
 *          c. `kDLDataType.code == kDLInt` and `kDLDataType.bits = 8`
 *          d. `kDLDataType.code == kDLUInt` and `kDLDataType.bits = 8`
 *        2. `neighbors`: `kDLDataType.code == kDLUInt` and `kDLDataType.bits = 32`
 *                     or `kDLDataType.code == kDLInt`  and `kDLDataType.bits = 64`
 *        3. `distances`: `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32`
 *
 * @code {.c}
 * #include <cuvs/core/c_api.h>
 * #include <cuvs/neighbors/cagra.h>
 *
 * // Create cuvsResources_t
 * cuvsResources_t res;
 * cuvsError_t res_create_status = cuvsResourcesCreate(&res);
 *
 * // Assume a populated `DLManagedTensor` type here
 * DLManagedTensor dataset;
 * DLManagedTensor queries;
 * DLManagedTensor neighbors;
 *
 * // Create default search params
 * cuvsCagraSearchParams_t params;
 * cuvsError_t params_create_status = cuvsCagraSearchParamsCreate(&params);
 *
 * // Search the `index` built using `cuvsCagraBuild`
 * cuvsError_t search_status = cuvsCagraSearch(res, params, index, &queries, &neighbors,
 * &distances);
 *
 * // de-allocate `params` and `res`
 * cuvsError_t params_destroy_status = cuvsCagraSearchParamsDestroy(params);
 * cuvsError_t res_destroy_status = cuvsResourcesDestroy(res);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsCagraSearchParams_t used to search CAGRA index
 * @param[in] index cuvsCagraIndex which has been returned by `cuvsCagraBuild`
 * @param[in] queries DLManagedTensor* queries dataset to search
 * @param[out] neighbors DLManagedTensor* output `k` neighbors for queries
 * @param[out] distances DLManagedTensor* output `k` distances for queries
 * @param[in] filter cuvsFilter input filter that can be used
              to filter queries and neighbors based on the given bitset.
 */
CUVS_EXPORT cuvsError_t cuvsCagraSearch(cuvsResources_t res,
                            cuvsCagraSearchParams_t params,
                            cuvsCagraIndex_t index,
                            DLManagedTensor* queries,
                            DLManagedTensor* neighbors,
                            DLManagedTensor* distances,
                            cuvsFilter filter);

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row, the function searches all partitions in parallel into an internal
 * intermediate buffer, applies per-partition distance post-processing, runs a batched top-k
 * merge across partitions, and writes the final outputs to the caller-supplied device tensors.
 * All work is submitted to the CUDA stream associated with @p res; use @c cuvsStreamSync to
 * wait for completion.
 *
 * The index element type may be float32, float16, int8, or uint8. All partitions must share the
 * same element type, and the queries must use that same type.
 *
 * @param[in]  res            cuvsResources_t opaque C handle
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  num_partitions number of index partitions
 * @param[in]  indices        array of num_partitions cuvsCagraIndex_t pointers, all of the same
 *                            element type
 * @param[in]  queries        DLManagedTensor* (device, same dtype as the indices, [n_queries,
 *                            dim]); the queries matrix is searched against every partition
 * @param[out] partition_ids  DLManagedTensor* (device, uint32, [n_queries, k]); which partition
 *                            each returned neighbor came from
 * @param[out] neighbors      DLManagedTensor* (device, uint32 or int64, [n_queries, k]); ordinal
 *                            in the corresponding partition's dataset
 * @param[out] distances      DLManagedTensor* (device, float32, [n_queries, k]); post-processed
 *                            distance for each (query, neighbor)
 * @param[in]  filters        array of `num_partitions` filters, one per partition (or NULL for a
 *                            fully unfiltered search). `filters[i]` applies to partition `i`: use
 *                            {.type=NO_FILTER, .addr=0} for no filter on that partition, or
 *                            {.type=BITSET, .addr=ptr} where ptr is a uintptr_t-cast
 *                            DLManagedTensor* holding that partition's own bitset (one bit per
 *                            vector in that partition; standard 32-bit packing).
 */
CUVS_EXPORT cuvsError_t cuvsCagraSearchMultiPartition(cuvsResources_t res,
                                                      cuvsCagraSearchParams_t params,
                                                      uint32_t num_partitions,
                                                      cuvsCagraIndex_t* indices,
                                                      DLManagedTensor* queries,
                                                      DLManagedTensor* partition_ids,
                                                      DLManagedTensor* neighbors,
                                                      DLManagedTensor* distances,
                                                      cuvsFilter* filters);

/**
 * @}
 */

/**
 * @defgroup cagra_c_index_serialize CAGRA C-API serialize functions
 * @{
 */
/**
 * Save the CAGRA graph to file without its dataset.
 *
 * This supports dense, PQ-backed, and BBQ-built indexes. The serialized file does not contain
 * vector data. After deserialization the index cannot be searched until a compatible dataset is
 * attached with `cuvsCagraUpdateDataset`.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the file name for saving the graph
 * @param[in] index CAGRA index
 */
CUVS_EXPORT cuvsError_t cuvsCagraSerializeGraph(cuvsResources_t res,
                                                const char* filename,
                                                cuvsCagraIndex_t index);

/**
 * Save the CAGRA graph and its attached dataset to file.
 *
 * The index stores a non-owning dataset view. The caller must keep the memory of the dataset
 * backing that view alive while this function runs. Returns CUVS_ERROR without modifying the
 * destination file if the index has no attached dataset. PQ and BBQ datasets are not serialized
 * by this function.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the file name for saving the graph and dataset
 * @param[in] index CAGRA index with an attached host or device dataset
 */
CUVS_EXPORT cuvsError_t cuvsCagraSerializeGraphAndDataset(cuvsResources_t res,
                                                          const char* filename,
                                                          cuvsCagraIndex_t index);

/**
 * Save the CAGRA index to file in hnswlib format.
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.c}
 * #include <cuvs/core/c_api.h>
 * #include <cuvs/neighbors/cagra.h>
 *
 * // Create cuvsResources_t
 * cuvsResources_t res;
 * cuvsError_t res_create_status = cuvsResourcesCreate(&res);
 *
 * // create an index with `cuvsCagraBuild`
 * cuvsCagraSerializeHnswlib(res, "/path/to/index", index);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 *
 */
CUVS_EXPORT cuvsError_t cuvsCagraSerializeToHnswlib(cuvsResources_t res,
                                        const char* filename,
                                        cuvsCagraIndex_t index);

/**
 * Load the CAGRA graph from file without retaining a serialized dataset.
 *
 * This succeeds whether or not the file contains a dataset. Use cuvsCagraUpdateDataset to attach a
 * caller-owned device-padded or device-PQ dataset before searching the graph-only index.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the name of the file that stores the index
 * @param[inout] index pre-created CAGRA index populated on success and unchanged on failure
 */
CUVS_EXPORT cuvsError_t cuvsCagraDeserializeGraph(cuvsResources_t res,
                                                  const char* filename,
                                                  cuvsCagraIndex_t index);

/**
 * Load the CAGRA graph and dataset from file.
 *
 * The returned owning dataset preserves the serialized host/device memory type and
 * standard/padded layout. The index stores a non-owning view into it, so the caller must keep the
 * dataset alive while the index uses it and destroy it separately with cuvsDatasetDestroy. Only a
 * device-padded result is immediately searchable through the C API; attach a caller-owned
 * device-padded view with cuvsCagraUpdateDataset for any other kind. The output pointer
 * must point to a null handle on entry; deserialization acts as a factory and transfers ownership
 * of the allocated dataset handle on success. Returns CUVS_ERROR when the file has no dataset; the
 * index and output handle are unchanged on failure.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the name of the file that stores the graph and dataset
 * @param[inout] index pre-created CAGRA index populated on success and unchanged on failure
 * @param[out] out_dataset receives the allocated owning dataset handle; must point to null on entry
 */
CUVS_EXPORT cuvsError_t cuvsCagraDeserializeGraphAndDataset(cuvsResources_t res,
                                                            const char* filename,
                                                            cuvsCagraIndex_t index,
                                                            cuvsDataset_t* out_dataset);

/**
 * Load index from a dataset and graph
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] metric cuvsDistanceType to use in the index
 * @param[in] graph the knn graph to use, shape (size, graph_degree)
 * @param[in] dataset the dataset to use, shape (size, dim)
 * @param[inout] index cuvsCagraIndex_t CAGRA index populated with the graph and dataset.
 *                                      This index needs to be already created with
 *                                      cuvsCagraIndexCreate.
 *
 * @code {.c}
 * #include <cuvs/core/c_api.h>
 * #include <cuvs/neighbors/cagra.h>
 *
 * // Create cuvsResources_t
 * cuvsResources_t res;
 * cuvsError_t res_create_status = cuvsResourcesCreate(&res);
 *
 * // Create CAGRA index
 * cuvsCagraIndex_t index;
 * cuvsError_t index_create_status = cuvsCagraIndexCreate(&index);
 *
 * // Assume a populated `DLManagedTensor` type here for the graph and dataset
 * DLManagedTensor dataset;
 * DLManagedTensor graph;
 *
 * cuvsDistanceType metric = L2Expanded;
 *
 * // Build the CAGRA Index from the graph/dataset
 * cuvsError_t status = cuvsCagraIndexFromArgs(res, metric, &graph, &dataset, index);
 *
 * @endcode
 */
CUVS_EXPORT cuvsError_t cuvsCagraIndexFromArgs(cuvsResources_t res,
                                   cuvsDistanceType metric,
                                   DLManagedTensor* graph,
                                   DLManagedTensor* dataset,
                                   cuvsCagraIndex_t index);

/**
 * @}
 */

/**
 * @defgroup cagra_c_index_merge CAGRA C-API merge functions
 * @{
 */

/**
 * @brief Merge multiple CAGRA indices into a single CAGRA index.
 *
 * All input indices must have been built with the same data type (`index.dtype`) and
 * have the same dimensionality (`index.dims`). The merged index uses the output
 * parameters specified in `cuvsCagraIndexParams`. The merge algorithm is selected automatically.
 *
 * Input indices must have:
 *  - `index.dtype.code` and `index.dtype.bits` matching across all indices.
 *  - Supported data types for indices:
 *      a. `kDLFloat` with `bits = 32`
 *      b. `kDLFloat` with `bits = 16`
 *      c. `kDLInt` with `bits = 8`
 *      d. `kDLUInt` with `bits = 8`
 *
 * The resulting output index will have the same data type as the input indices.
 *
 * With an `expected_pass_rate` in `params`, the degrees are chosen as for cuvsCagraBuild. Without
 * one, but with one in every input index, the lowest of these counts as given, and a `graph_degree`
 * of 64 becomes the graph degree of the input indices if that is the same for all of them. The
 * merged index keeps the rate.
 *
 * Example:
 * @code{.c}
 * #include <cuvs/core/c_api.h>
 * #include <cuvs/neighbors/cagra.h>
 *
 * cuvsResources_t res;
 * cuvsError_t res_create_status = cuvsResourcesCreate(&res);
 *
 * cuvsCagraIndex_t index1, index2, merged_index;
 * cuvsCagraIndexCreate(&index1);
 * cuvsCagraIndexCreate(&index2);
 * cuvsCagraIndexCreate(&merged_index);
 *
 * // Assume index1 and index2 have device datasets and were built using cuvsCagraBuild.
 *
 * cuvsCagraIndexParams_t merge_params;
 * cuvsError_t params_create_status = cuvsCagraIndexParamsCreate(&merge_params);
 *
 * cuvsDataset_t merged_dataset;
 * cuvsDatasetCreate(&merged_dataset);
 * cuvsFilter filter = {.type = NO_FILTER, .addr = 0};
 *
 * cuvsError_t merge_status = cuvsCagraMerge(res, merge_params, (cuvsCagraIndex_t[]){index1,
 * index2}, 2, filter, merged_dataset, merged_index);
 *
 * // Use merged_index for search operations
 *
 * cuvsCagraIndexDestroy(merged_index);
 * cuvsDatasetDestroy(merged_dataset);
 * cuvsError_t params_destroy_status = cuvsCagraIndexParamsDestroy(merge_params);
 * cuvsError_t res_destroy_status = cuvsResourcesDestroy(res);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsCagraIndexParams_t parameters for the output index
 * @param[in] indices Array of input cuvsCagraIndex_t handles to merge
 * @param[in] num_indices Number of input indices
 * @param[in] filter Filter that can be used to filter out vectors from the merged index
 * @param[out] merged_dataset Empty owning dataset handle. Merge first attempts to allocate and
 *                            populate device storage with the same layout as the input indices. For
 *                            an unfiltered merge, if device allocation fails, it falls back to host
 *                            storage and returns a host-backed output index. Keep this dataset alive
 *                            while using \p output_index. A host-backed output index must be updated
 *                            with `cuvsCagraUpdateDataset` before device search.
 * @param[out] output_index Output handle that will store the merged index.
 *                          Must be initialized using `cuvsCagraIndexCreate` before use.
 */
CUVS_EXPORT cuvsError_t cuvsCagraMerge(cuvsResources_t res,
                           cuvsCagraIndexParams_t params,
                           cuvsCagraIndex_t* indices,
                           size_t num_indices,
                           cuvsFilter filter,
                           cuvsDataset_t merged_dataset,
                           cuvsCagraIndex_t output_index);

/**
 * @brief Merge multiple CAGRA indices with explicit merge parameters.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsCagraIndexParams_t parameters for the output index
 * @param[in] merge_params cuvsCagraMergeParams_t parameters controlling the merge algorithm, or
 *                         NULL to use AUTO defaults
 * @param[in] indices Array of input cuvsCagraIndex_t handles to merge
 * @param[in] num_indices Number of input indices
 * @param[in] filter Filter that can be used to filter out vectors from the merged index
 * @param[out] merged_dataset Empty owning dataset handle. Merge first attempts to allocate and
 *                            populate device storage with the same layout as the input indices. For
 *                            an unfiltered merge, AUTO and REBUILD can fall back to host storage if
 *                            device allocation fails; explicit FASTENER reports the allocation
 *                            failure instead. Keep this dataset alive while using `output_index`.
 *                            A host-backed output index must be updated with
 *                            `cuvsCagraUpdateDataset` before device search.
 * @param[out] output_index Output handle initialized with `cuvsCagraIndexCreate`
 */
CUVS_EXPORT cuvsError_t cuvsCagraMergeWithParams(cuvsResources_t res,
                                                 cuvsCagraIndexParams_t params,
                                                 cuvsCagraMergeParams_t merge_params,
                                                 cuvsCagraIndex_t* indices,
                                                 size_t num_indices,
                                                 cuvsFilter filter,
                                                 cuvsDataset_t merged_dataset,
                                                 cuvsCagraIndex_t output_index);

/**
 * @}
 */
#ifdef __cplusplus
}
#endif
