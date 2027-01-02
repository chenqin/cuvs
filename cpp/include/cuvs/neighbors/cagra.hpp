/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

#include <cuvs/core/bitset.hpp>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/gpipnn.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/neighbors/nn_descent.hpp>
#include <cuvs/preprocessing/quantize/bbq.hpp>
#include <cuvs/util/file_io.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/mdspan_types.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/integer_utils.hpp>

#include <fcntl.h>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace cagra {

/**
 * @defgroup cagra_cpp_search_params CAGRA index search parameters
 * @{
 */

enum class search_algo {
  /** For large batch sizes. */
  SINGLE_CTA = 0,
  /** For small batch sizes. */
  MULTI_CTA    = 1,
  MULTI_KERNEL = 2,
  AUTO         = 100
};

enum class hash_mode { HASH = 0, SMALL = 1, AUTO = 100 };

enum class internal_dtype { F16 = 0, E5M2 = 1 };

/**
 * @brief Which vectors a search computes its distances from (see `search_params::traversal`)
 */
enum class traversal_codes : uint32_t {
  /** The index's dataset. */
  DATASET = 0,
  /** Per-dimension E4M3 codes with an FP32 scale per index (and optionally per row). */
  FP8_E4M3 = 1,
  /** E2M1 codes with an E4M3 scale per 16 dimensions and an FP32 scale per index. */
  NVFP4 = 2,
  /** Signed int8 codes per dimension with an FP32 scale per index (and optionally per row). */
  INT8 = 3
};

/**
 * Bit of `search_params::traversal_flags` for `traversal_codes::INT8`: every row has the same norm.
 */
inline constexpr uint32_t kTraversalInt8ConstantNorm = 1u;

/**
 * @brief How a filtered CAGRA search traverses the graph
 *
 * - `SCORE_ALL`: The distance is computed for every neighbor of a parent node, whether or not it
 * passes the filter, and a filtered-out node can be selected as a parent node. Filtered-out nodes
 * are removed from the search results. The MULTI_CTA algorithm increases `itopk_size` according to
 * `filtering_rate` to compensate for the filtered-out nodes in the itopk list.
 * - `PASSING_TWO_HOP`: The distance is computed only for nodes that pass the filter, and only these
 * nodes enter the itopk list and are selected as parent nodes, apart from the stepping stones
 * below. The child nodes of a parent node are its neighbors that pass the filter and, for neighbors
 * that are filtered out (bridges), the neighbors of the bridge that pass the filter, up to the
 * child capacity of the result buffer (about `graph_degree` nodes). How many bridges of a parent
 * node are followed is set by `search_params::two_hop_bridges`. By default these are the ones
 * nearest to the query, as many as the share of rows that pass the filter calls for, when that
 * share is known: from each query's bitset, or, on an index with source indices and for other
 * filters, from the filtering rate of the search. Otherwise, and with a `thread_block_size` below
 * the graph degree, every bridge is followed (see the description of `two_hop_bridges`). A step
 * that follows the nearest bridges can also put the nearest one into the itopk list as a stepping
 * stone, which can be selected as a parent node and is never returned
 * (see `search_params::two_hop_stone_gate`). With the default gate, 0 (automatic), the search adds
 * no stepping stones; they help filters whose passing rows are scattered over the graph and cost
 * time on filters whose passing rows are clustered. The initial random seed nodes are random nodes
 * that pass the filter, each the nearest of up to `num_random_samplings` such nodes. The search
 * does not increase `itopk_size` according to `filtering_rate`, and does not compute the filtering
 * rate of a `filtering::bitset_filter`, except with `search_params::min_k` and `algo` = AUTO.
 *
 * `PASSING_TWO_HOP` is intended for filters that pass a small fraction of the dataset, where
 * `SCORE_ALL` computes most distances for nodes that are filtered out. The search only moves
 * between nodes that pass the filter and are at most two hops apart in the graph, so
 * `PASSING_TWO_HOP` is effective when the rows that pass the filter are close to each other in the
 * graph. When fewer than roughly one row in `graph_degree * graph_degree` passes the filter, the
 * search cannot move beyond its initial random seed nodes. When the rows that pass are spread
 * uniformly over the dataset at a rate not far above that, the search converges slowly and needs a
 * much larger `itopk_size` than `SCORE_ALL` for the same recall. Use `SCORE_ALL` or an exact search
 * (`brute_force::search` with a bitset filter) for such filters.
 *
 * - `AUTO`: For a `filtering::bitset_filter`, the search samples rows that pass the filter and
 * counts their graph neighbors that pass it too. It uses `PASSING_TWO_HOP` when such a row has at
 * least 8 passing neighbors on average, which means that the rows that pass are close to each
 * other in the graph, and `SCORE_ALL` otherwise, which includes filters whose passing rows are
 * spread uniformly over the dataset. The estimate costs one small kernel and one synchronization
 * of the stream per search call, as counting the bits of the bitset for `filtering_rate` does.
 * Other filter types, and bitsets without standard 32-bit packing, use `SCORE_ALL`. `AUTO` cannot
 * be combined with `search_params::query_bitsets`. `AUTO` does not depend on the stepping-stone
 * gate, `search_params::two_hop_stone_gate`: it uses `SCORE_ALL` for filters whose passing rows
 * are spread uniformly, also those that stepping stones help, and applies a gate above 0 only to
 * the clustered filters for which it uses `PASSING_TWO_HOP`.
 *
 * The MULTI_CTA and SINGLE_CTA search algorithms implement `PASSING_TWO_HOP` (AUTO selects
 * MULTI_CTA unless `persistent` is set; with `search_params::min_k` it may scan the rows that pass
 * instead). Multi-partition search always uses `SCORE_ALL`.
 */
enum class filter_expansion_mode {
  /** Compute the distance to every neighbor of a parent node; remove filtered-out nodes. */
  SCORE_ALL = 0,
  /** Compute the distance only to nodes that pass the filter, reached through up to two hops. */
  PASSING_TWO_HOP = 1,
  /** Choose between SCORE_ALL and PASSING_TWO_HOP from a sample of the rows that pass the filter.
   */
  AUTO = 100
};

/** `search_params::two_hop_bridges` value with which `PASSING_TWO_HOP` follows every bridge. */
inline constexpr uint32_t kTwoHopEveryBridge = 0xffffffffu;

struct search_params : cuvs::neighbors::search_params {
  /**
   * Maximum number of queries to search at the same time (batch size). Auto select when 0.
   *
   * With MULTI_CTA and MULTI_KERNEL, the hash tables of the queries of one batch must not have more
   * than 2^32 entries in total, and neither must their result buffers; the search fails otherwise.
   * In a multi-partition search, a query has one of each per partition. A smaller value splits the
   * call into more batches.
   */
  size_t max_queries = 0;

  /** Number of intermediate search results retained during the search.
   *
   *  This is the main knob to adjust trade off between accuracy and search speed.
   *  Higher values improve the search accuracy.
   */
  size_t itopk_size = 64;

  /**
   * Upper limit of search iterations. Auto select when 0 (see also `two_hop_low_latency` and
   * `min_k`).
   */
  size_t max_iterations = 0;

  // In the following we list additional search parameters for fine tuning.
  // Reasonable default values are automatically chosen.

  /** Which search implementation to use. */
  search_algo algo = search_algo::AUTO;

  /** Number of threads used to calculate a single distance. 4, 8, 16, or 32. */
  size_t team_size = 0;

  /** Number of graph nodes to select as the starting point for the search in each iteration. aka
   * search width?*/
  size_t search_width = 1;
  /** Lower limit of search iterations. */
  size_t min_iterations = 0;

  /** Thread block size. 0, 64, 128, 256, 512, 1024. Auto selection when 0. */
  size_t thread_block_size = 0;
  /** Hashmap type. Auto selection when AUTO. */
  hash_mode hashmap_mode = hash_mode::AUTO;
  /** Lower limit of hashmap bit length. More than 8. */
  size_t hashmap_min_bitlen = 0;
  /** Upper limit of hashmap fill rate. More than 0.1, less than 0.9.*/
  float hashmap_max_fill_rate = 0.5;

  /** Number of iterations of initial random seed node selection. 1 or more. */
  uint32_t num_random_samplings = 1;
  /** Bit mask used for initial random seed node selection. */
  uint64_t rand_xor_mask = 0x128394;

  /** Whether to use the persistent version of the kernel (only SINGLE_CTA is supported a.t.m.) */
  bool persistent = false;
  /** Persistent kernel: time in seconds before the kernel stops if no requests received. */
  float persistent_lifetime = 2;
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
  float persistent_device_usage = 1.0;

  /**
   * A parameter indicating the rate of nodes to be filtered-out, when filtering is used.
   * The value must be equal to or greater than 0.0 and less than 1.0. Default value is
   * negative, in which case the filtering rate is automatically calculated when possible.
   * For `filtering::udf_filter`, CAGRA uses `udf_filter::filtering_rate` when this value is
   * negative. If both values are negative, CAGRA assumes 0.0 because a UDF's selectivity cannot be
   * inferred from the source string.
   *
   * `PASSING_TWO_HOP` does not increase `itopk_size` by the rate, and does not compute the rate of
   * a bitset filter. Its automatic number of bridges (`two_hop_bridges` = 0) samples each query's
   * bitset, except on an index with source indices and for filters other than a bitset filter with
   * standard 32-bit packing (`filtering::bitset_filter`): there it uses the rate when the rate is
   * in (0, 1), and follows every bridge otherwise (see `two_hop_bridges`).
   *
   * A search with `min_k` and `algo` = AUTO takes the rate for its choice between walks and a scan.
   * If the rate is not given, it may count the rows that pass the filter (see `min_k`).
   */
  float filtering_rate = -1.0;

  /**
   * How a filtered search traverses the graph (see `filter_expansion_mode`).
   *
   * `PASSING_TWO_HOP` is implemented by both MULTI_CTA and SINGLE_CTA (including persistent
   * search). When `algo` is AUTO, it selects MULTI_CTA unless `persistent` is set, or a scan with
   * `min_k`. MULTI_KERNEL ignores it and logs a warning. Multi-partition search always uses
   * `SCORE_ALL`. The value has no effect on a search without a filter.
   */
  filter_expansion_mode filter_expansion = filter_expansion_mode::SCORE_ALL;

  /**
   * PASSING_TWO_HOP: how many bridges of a parent node the search follows.
   *
   * A bridge is a neighbor of the parent node that is filtered out. Following it means reading its
   * graph row and taking its neighbors that pass the filter as child nodes. With graph degree `d`
   * and a share `p` of the rows passing the filter, spread uniformly, a parent node has about
   * `d * p` passing neighbors and `d * (1 - p)` bridges, each with about `d * p` passing
   * neighbors. A step of the search that follows `b` bridges reaches about
   *
   *     E(b) = d * p + b * d * p * (1 - p)
   *
   * passing rows, and each bridge costs `d` graph entries and the filter words they point to. The
   * bridges nearest to the query are followed first (equal distances: in graph order).
   *
   *   - 0 (default): automatic. A query follows its `b` nearest bridges, where `b` is the multiple
   *     of 8 nearest to `(target - d * p) / (d * p * (1 - p))`, at least 8 and at most `d` (`d` when
   *     `p` is 0). Without stepping stones (`two_hop_stone_gate` <= 0), `target` is 10.5 (`E(b)` of
   *     10.5 rows); with stepping stones (`two_hop_stone_gate` > 0), `target` is 6.0 so stepping
   *     stones stay active down to ~0.6% pass rate at graph degree 32 (for example 8 bridges at 2%
   *     and 16 at 1%). These constants and the step of 8 were fitted at graph degree 32; the step
   *     keeps queries whose pass rates are close at the same count. `p` is the share of rows that
   *     pass the query's filter:
   *       - with a `filtering::bitset_filter` (standard 32-bit packing) or `query_bitsets`, on an
   *         index without source indices: the share of set bits in up to 512 words of the query's
   *         bitset (every word of a shorter bitset, otherwise words at evenly spaced positions),
   *         which each thread block of the query reads when it starts, so that all thread blocks
   *         of a query follow the same number of bridges. A query whose `query_bitsets` pointer is
   *         null is not filtered and has no bridges.
   *       - on an index with source indices, whose bitset is indexed by source index, and with
   *         other filters: `1 - r`, one share for all queries, for the filtering rate `r` of the
   *         search (`filtering_rate`, or the rate that the filter provides when that is negative)
   *         if `r` is in (0, 1). Otherwise, or when `b` is then `d`, every bridge is followed, and
   *         the search is planned as with `kTwoHopEveryBridge`.
   *   - 1 to d - 1: the `b` bridges nearest to the query.
   *   - d or more, for example `kTwoHopEveryBridge`: every bridge, in graph order, with no
   *     distance computed for the bridges.
   *
   * Choosing the nearest bridges costs one distance computation per bridge and
   * `graph_degree * sizeof(float) + 4` bytes of shared memory per thread block, which the search
   * reserves for a value from 1 to d - 1, and for 0 unless it follows every bridge as described
   * above. The bridges are ranked with one thread per graph entry: with `thread_block_size = 0`
   * such a search has a thread block of at least `graph_degree` threads, and with a
   * `thread_block_size` below the graph degree it follows every bridge and logs a warning, once
   * per process. The other filter expansion modes and search algorithms ignore this value.
   */
  uint32_t two_hop_bridges = 0;

  /**
   * PASSING_TWO_HOP: stepping stones, which carry the search across rows that are filtered out.
   *
   * When the search follows only the bridges nearest to the query (a `two_hop_bridges` value below
   * the graph degree d, or the automatic number when it is below d), a step can also put the
   * nearest bridge of its parent node into the itopk list, as it puts a child node there: a
   * stepping stone. A stone is filtered out, but it is sorted with the other nodes and can be
   * selected as a parent node, whose passing neighbors and nearest bridges are followed as for any
   * parent node. A stone is removed from the itopk list after its expansion, and the search never
   * returns one. A search that follows every bridge adds no stones; at graph degree 32 the
   * automatic number follows every bridge for a filter that passes less than about 0.6% of the
   * rows with stepping stones (or ~1.1% without them), so a gate above 0 adds no stones there. To
   * use stepping stones with such filters, set `two_hop_bridges` below the graph degree.
   *
   * A step adds at most one stone, and only while the mean number of neighbors that pass the filter
   * per parent node of its thread block, this step's parent node included, is below this value.
   * With a share `p` of the rows passing the filter, spread uniformly, a parent node has about
   * `d * p` passing neighbors; a filter whose passing rows are close to each other in the graph
   * gives a parent node more of them, and its search then adds few stones or none.
   *
   *   - 0 (default): automatic. The search currently adds no stepping stones for it.
   *   - Above 0, for example 4: the gate described above; stepping stones.
   *   - Below 0: never; no stepping stones, whatever an automatic choice would be.
   *
   * A value that is not a number is rejected.
   *
   * Stepping stones help filters whose passing rows are scattered over the graph, such as filters
   * that pass a few percent of the rows spread uniformly: a parent node has about one passing
   * neighbor or fewer, the gate is open in nearly every step, and the search reaches a given recall
   * in fewer iterations. They cost time on filters whose passing rows are clustered or partly
   * clustered: such a search adds few stones, or stones that add little recall, and a gate above 0
   * runs a kernel with the code of the stepping stones, which is slower than the kernel without it.
   * Measured at graph degree 32 and recall 0.95, a gate of 4 searched about 2.1, 1.4 and 1.2 times
   * as many queries per second as without stepping stones, each at its best setting, under filters
   * that pass 2%, 4% and 8% of the rows at random, and about 3% to 6% fewer under clustered and
   * partly clustered filters that pass about 4% of the rows; hence no stepping stones by default.
   * The mode `filter_expansion_mode::AUTO` is not changed by this value: it uses `SCORE_ALL` for
   * filters whose passing rows are spread uniformly, and a gate above 0 applies only to the
   * clustered filters for which it uses `PASSING_TWO_HOP`. To use stepping stones, set the mode
   * to `PASSING_TWO_HOP`.
   *
   * The value is used in steps of 1/16, and with a value above the graph degree the gate is always
   * open. Stepping stones take 8 bytes of shared memory per thread block. The other filter
   * expansion modes, MULTI_KERNEL, and multi-partition search otherwise ignore this value.
   */
  float two_hop_stone_gate = 0.0f;

  /**
   * PASSING_TWO_HOP (also when AUTO selects it) with MULTI_CTA: plan launches of few queries, such
   * as one query per call, for latency. `false` (default) leaves the plan of every search as it is
   * without this parameter.
   *
   * A thread block runs the iterations of its walk one after the other. The time of a launch with
   * few thread blocks is therefore set by the number of iterations, and most of the GPU is idle.
   * With `true`, such a small launch runs more thread blocks for fewer iterations. Launches that
   * are not small are planned as with `false`.
   *
   * A launch is small when its thread blocks, `max(search_width, ceil(itopk_size / 32))` for each
   * query of a batch, are at most two per multiprocessor of the GPU. A batch is `max_queries`
   * queries, or the queries of the call when `max_queries` is 0. A small launch is planned as
   * follows; a given `max_iterations`, `thread_block_size` or `team_size` is used as it is:
   *
   *   - `max_iterations` = 0: the search runs `m` times the thread blocks for about
   *     `2 + n / sqrt(m)` iterations instead of `n`, as if a larger `itopk_size` and a smaller
   *     `max_iterations` had been given. `m` is the largest number that keeps the launch small and
   *     the thread blocks of a query at most one per 1,024 rows of the index. One query with
   *     `itopk_size` 256, on an index of 50 million rows and a GPU with 148 multiprocessors, runs
   *     296 thread blocks for 7 iterations instead of 8 for 26. With a graph degree below 32 a few
   *     iterations are added, because a walk then needs more steps to come near the query.
   *     `itopk_size` remains the knob for recall, and must still be at least k. Not with
   *     `select_topk` = false, where the thread blocks are the columns of the output, not with a
   *     given `min_iterations`, and not with a given `thread_block_size` above 512, because a
   *     multiprocessor runs only one such thread block at a time.
   *   - `thread_block_size` = 0: at least 512 threads.
   *   - `team_size` = 0: 16 threads, for uncompressed rows of up to 256 dimensions. Not with a
   *     given `thread_block_size` below 512.
   *   - The table in which the thread blocks of a query record the nodes they have used gets more
   *     entries, as far as the tables of the launch stay within 1 MiB.
   *
   * The number of iterations was fitted on one index of tens of millions of rows with graph degree
   * 32 and k = 10, on one GPU model: compare recall with `false` and `true` on your own index.
   *
   * Each small launch is planned as if it had the GPU to itself. When many such calls are in flight
   * at the same time, some of their thread blocks wait for others, which costs time and can cost
   * recall: compare both values there, or set `max_queries` to the number of queries in flight,
   * which plans each call as a batch of that size. A composite index, which searches its parts at
   * the same time when the resources have a stream pool, is the same case.
   *
   * A small launch can run another kernel than larger launches, which the first such search of a
   * process links. Run one search before the latency of a call matters.
   *
   * SCORE_ALL (also when AUTO selects it), SINGLE_CTA, MULTI_KERNEL, multi-partition search and
   * searches without a filter ignore this value.
   */
  bool two_hop_low_latency = false;

  /**
   * Per-query filter bitsets for MULTI_CTA search. Not used when null (default).
   *
   * When not null, this is a device array with one pointer per query of the search call. Each
   * pointer is the device address of the 32-bit words of the bitset for that query, with one bit
   * per row of the index: row `i` passes the filter when bit `i % 32` of word `i / 32` is set. A
   * null pointer leaves that query unfiltered. The bitset of the filter object passed to the
   * search is not read, so queries with different filters can share one search call.
   *
   * Requirements:
   *   - The filter passed to the search must be a `filtering::bitset_filter` with standard 32-bit
   *     packing.
   *   - `algo` must be MULTI_CTA or AUTO. AUTO selects MULTI_CTA unless `persistent` is set. The
   *     search fails with any other algorithm.
   *   - With `SCORE_ALL`, `filtering_rate` must be given (not negative), because it is not
   *     calculated from per-query bitsets. `PASSING_TWO_HOP` does not need it: its automatic
   *     `two_hop_bridges` samples each query's own bitset, except on an index with source indices,
   *     where it takes one number for all queries from `filtering_rate` when the rate is in (0, 1)
   *     and follows every bridge otherwise.
   *   - Multi-partition search, tiered index search and dynamic batching do not support per-query
   *     bitsets and fail when this pointer is not null.
   *
   * The array and the bitsets must reside on the device that the search runs on and must remain
   * valid until the work that the search submits to the CUDA stream has completed.
   */
  const uint32_t* const* query_bitsets = nullptr;

  /** Data type of the query vector and codebook table on shared memory. Currently, only VPQ
   * supports FP8. **/
  internal_dtype smem_dtype = internal_dtype::F16;

  /**
   * Codes the search walks instead of the index's dataset (an FP16 index with an L2 metric only;
   * the dataset itself is not read). The search computes every distance, and returns, from the
   * codes: rescore the results from the dataset for exact distances.
   *
   * Row `i` of the codes is the `traversal_row_bytes` bytes at `traversal_data + i *
   * traversal_row_bytes`. `traversal_data` must be aligned to 16 bytes.
   *
   * - FP8_E4M3: one E4M3 code per dimension, zero past the dimensions up to the next multiple of
   *   16. `traversal_row_bytes` is a multiple of 16. Value = code * traversal_scale (*
   *   traversal_row_scales[i] when that pointer is given).
   * - NVFP4: ceil(dim / 16) blocks of 8 bytes (16 E2M1 codes, the even dimension in the low nibble,
   *   zero codes past the dimensions), then one E4M3 scale byte per block. `traversal_row_bytes` is
   *   a multiple of 8. Value = code * block scale * traversal_scale.
   * - INT8: one signed byte per dimension, zero past the dimensions up to the next multiple of 8.
   *   `traversal_row_bytes` is a multiple of 8, and the index has at least 4 dimensions. Value =
   *   code * traversal_scale (* traversal_row_scales[i] when that pointer is given). Each query is
   *   quantized to int8 as well. See `traversal_flags` and `traversal_dim_scales` for its options.
   *
   * Only `cagra::search` of one uncompressed index supports the codes. Multi-partition search,
   * multi-GPU search, VPQ-compressed indexes, tiered indexes and composite indexes of several
   * indexes fail when this is not DATASET.
   *
   * The codes and the scales must reside on the device that the search runs on and must remain
   * valid until the work that the search submits to the CUDA stream has completed or, with
   * `persistent`, until the persistent kernel has stopped.
   */
  traversal_codes traversal = traversal_codes::DATASET;
  /** Device address of the codes. */
  const void* traversal_data = nullptr;
  /** FP8_E4M3 and INT8: one FP32 scale per row in device memory, or null. */
  const float* traversal_row_scales = nullptr;
  /** Bytes from one row of the codes to the next. */
  uint32_t traversal_row_bytes = 0;
  /** FP32 scale of all the codes. */
  float traversal_scale = 1.0f;
  /**
   * INT8 options (other kinds ignore them).
   *
   * - `kTraversalInt8ConstantNorm`: every row has the same norm, as the inner-product rows
   *   augmented to L2 do, so the distance drops the rows' |x|^2 term. The order is unchanged, and
   *   the returned distances are lower by that constant. The codes may then cover only the first
   *   `traversal_row_bytes` dimensions; the query's dimensions past them must be zero.
   */
  uint32_t traversal_flags = 0;
  /**
   * INT8: one FP32 scale per dimension in device memory, or null. The value of code `c` of
   * dimension `d` is then `c * traversal_dim_scales[d]` (times `traversal_scale` and the row scale)
   * plus any per-dimension offset, which changes only a constant per query. Each query is scaled
   * per dimension before it is quantized.
   *
   * Requires `kTraversalInt8ConstantNorm`, because the rows' |x|^2 term is computed from the codes
   * without these scales.
   */
  const float* traversal_dim_scales = nullptr;

  /**
   * Whether the search selects the `k` nearest of its result slots and sorts them by distance.
   *
   * With `true` (default), `neighbors` and `distances` receive the `k` nearest results of each
   * query in order of distance; a MULTI_CTA search supports `k` up to 1024.
   *
   * With `false`, a filtered `PASSING_TWO_HOP` search skips this last step and returns every result
   * slot of the search: an unordered set of candidates for a later ranking or selection step, with
   * no limit of 1024. Only `cagra::search` of a single index supports it, with MULTI_CTA. Every
   * other search fails when this is `false`: no filter, `SCORE_ALL` (also when `AUTO` selects it),
   * another algorithm, `persistent`, multi-partition, multi-GPU, tiered and composite index search,
   * dynamic batching, and the searches of an index build. The C API and the bindings built on it do
   * not have this parameter.
   *
   * Output:
   *   - `neighbors` and `distances` must be `[n_queries, W]` matrices with exactly
   *     `W = 32 * max(search_width, ceil(itopk_size / 32))` columns; the search fails with any
   *     other width. `W` is the size of the search, as with `true`, so it sets recall and cost.
   *   - The rows are not sorted. Each thread block of the search fills its own 32 consecutive
   *     columns, so a slot that could not be filled can be anywhere in the row, not only at its
   *     end.
   *   - An empty slot holds the index `std::numeric_limits<uint32_t>::max()`, also when `neighbors`
   *     has a 64-bit type and when the index has source indices. Its distance is the worst distance
   *     as post-processed for the metric (for example a very large value for L2 and a very large
   *     negative one for InnerProduct, or an infinity). Recognize empty slots by the index.
   *   - The distances are the ones the search computed, as with `true`: with `traversal` set, those
   *     to the codes.
   *   - The row ids of a query are unique and all pass the filter. Most slots are empty when few
   *     rows pass, and some can be empty when more than `W` rows pass.
   *   - To keep only the filled slots, copy those whose index is valid. To get the `k` nearest of
   *     them, select over `distances` (for example with `cuvs::selection::select_k`, which also
   *     takes `k` above 1024): the empty slots come last in this order. The exception is a
   *     CosineExpanded query whose norm is zero: all of its slots have the same distance, so test
   *     the index after the selection too.
   *
   * The automatic `max_iterations` (0) does not grow with the number of columns in this mode, as it
   * does with `k` when this is `true`. It is 32, the number of nodes that a thread block keeps,
   * plus the number of hops needed to reach any row of the index (about 40 for tens of millions of
   * rows). Fewer iterations are faster and find fewer of the nearest rows. More add little when `W`
   * is about 10,000 or larger. With `W` near 1,000 they still find more rows, and `true` with a `k`
   * near `W` runs more of them automatically: set `max_iterations` to get the same depth.
   *
   * The limit of 2^32 hash table entries per batch (see `max_queries`) matters for a wide search:
   * with the automatic `max_iterations` and the default `hashmap_max_fill_rate`, a query with `W` =
   * 100,000 typically has 2^18 entries, which allows 16,384 queries per batch.
   */
  bool select_topk = true;

  /**
   * Candidate generation: a query returns at least `min_k` rows near it, in any order, instead of
   * the `k` nearest rows found. This is for a caller that scores the rows again, or selects from
   * them by something else, and has a use for hundreds to a million of them. 0 (default) is off.
   *
   * The thread blocks of a MULTI_CTA search are walks over the graph. Without `min_k`, each of them
   * returns the 32 nearest rows that it has seen, and a top-k selection over the walks of a query
   * follows. With `min_k` > 0 nothing is selected or sorted, and no walk waits for another:
   *   - The walks of a query share a table of the rows that they have scored, and go on only to
   *     rows that are not in it.
   *   - A walk that has come near the query writes every row that it scores straight to the next
   *     free columns of the output.
   *   - The query ends when its walks have written `min_k` rows.
   *
   * With `algo` = AUTO, the search may also scan the rows instead of walking, see below.
   *
   * Output, with `C` the number of columns of `neighbors` and `distances`. `C` is the most rows
   * that a query returns and must be at least `min_k`. Neither has a fixed upper limit, unlike the
   * 1,024 neighbors of a top-k MULTI_CTA search. What bounds them in practice is the memory of the
   * output (8 bytes per column and query, with 32-bit indices), the number of rows that pass the
   * filter, and the 32 bits of `min_k`. The largest measured value is 1,000,000 rows per query.
   *   - The rows of a query are unique, all pass the filter, and are in no particular order. Their
   *     distances are the ones that the search computed, as without `min_k`.
   *   - A query has fewer than `min_k` rows only if the filter passes too few, if its walks find no
   *     more, which can happen when `min_k` is close to the number of rows that pass or when hardly
   *     any row passes, or if a given `max_iterations` ends its walks before. Columns beyond
   *     `min_k` take the rows of the last steps, which are scored anyway.
   *   - The rows are in the first columns. The columns after them are empty: they hold the index
   *     `std::numeric_limits<uint32_t>::max()` (also when `neighbors` has a 64-bit type and when
   *     the index has source indices) and the worst distance as post-processed for the metric.
   *   - The rows are near the query, but those of walks are not the `min_k` nearest rows. A larger
   *     `min_k` holds more of the nearest rows. To get those in order, select over `distances`, for
   *     example with `cuvs::selection::select_k`: the empty columns come last in that order. The
   *     exception is a CosineExpanded query whose norm is zero: all of its columns have the same
   *     distance, so test the index after the selection too.
   *
   * Other parameters:
   *   - `itopk_size`, `min_iterations`, the `hashmap_*` parameters, `two_hop_bridges` (a step goes
   *     on over the bridges of its parents until it has found 512 rows that pass),
   *     `two_hop_stone_gate` and `two_hop_low_latency` have no part in this search.
   *   - The number of walks per query is planned for the least time of a launch with `max_queries`
   *     queries (automatic: those of the call), on the GPU of the search: from its multiprocessors,
   *     the threads and registers of each, its memory bandwidth, and the size of a row. Few queries
   *     get many walks each, and many queries few. When several threads search on the same GPU at
   *     the same time with few queries each, it can help to set `max_queries` to the number of
   *     queries of all of them: compare both. Leave it at 0 for calls that run one after another:
   *     a call with fewer queries than its launch is planned for takes longer.
   *   - A `search_width` above 1 sets the number of walks per query. With fewer walks each of them
   *     writes more rows, so the rows of the query are nearer to it, and a call with few queries
   *     takes longer.
   *   - `max_iterations` > 0 ends every walk after this many steps, also when the query has fewer
   *     than `min_k` rows then. 0 sets no such limit.
   *   - Memory: a query has a table with a bit per row of the index or, if that is less, 16 to 32
   *     bits per row that its walks are expected to score. In the smaller table rows share bits,
   *     and the walks pass over a few percent of the rows, those whose bit another one has set. A
   *     scan has 4 bytes for each row that passes the filter, and buffers that grow with the L2
   *     cache of the GPU: with 64 MB, up to about 65 MB for a few queries and 135 MB for 1,024, and
   *     more only with rows wider than 8 KB.
   *   - The first search of a process that walks links its kernels, which can take a second or
   *     two. Searches with and without a filter have different ones. Run one search with `algo` =
   *     MULTI_CTA before the latency of a call matters: with AUTO it may be a scan, which links
   *     none of them. The first scan sets up cuBLAS, which takes up to 0.1 s.
   *
   * Instead of a top-K search: for large K with PASSING_TWO_HOP, if the caller can take unordered
   * candidates, consider `min_k` at 10 to 30 times K. It avoids the top-K selection and can be
   * faster at similar or better recall. Measure how many of the exact top K are in the returned
   * rows on your own index.
   *
   * Walks or a scan: with `algo` = AUTO, the search takes the way that it estimates to be faster on
   * its GPU, walks over the graph or a scan of the rows that pass the filter. The scan reads each
   * of those rows once for up to 1,024 queries and computes their distances as matrix products. Its
   * time grows much less with `min_k`, so it is the faster way when many queries ask for more than
   * a few percent of the rows that pass. For few queries, and most of all for a single one, the
   * walks stay ahead for longer.
   *   - A scan returns exactly `min_k` rows for each query, or all rows that pass if there are
   *     fewer. They are the nearest ones, except that a scan of many rows can miss some of those
   *     that are farthest from the query: it learns from a sample how far away the last one is. Of
   *     the nearest 1,000 of 5 million rows it missed about one in ten, and of the nearest 10,000
   *     one or two in a hundred.
   *   - The distances of a scan come from the norms and the products of rows and queries, in 32-bit
   *     floats. With L2Expanded, they and the choice of the rows get less exact than those of walks
   *     when the rows are much farther from the origin than from each other. From about 100 times
   *     as far on, subtract the mean from rows and queries, or set `algo` to MULTI_CTA.
   *   - The estimate needs the fraction of the rows that pass the filter. A given `filtering_rate`
   *     tells it: the search then counts the rows that pass, and waits for the result, only if it
   *     expects to scan. Without one, it does so unless it expects to walk for less than about 0.1
   *     ms, of which the count would be a large part. To tell, it expects that
   *     `index::expected_pass_rate()` of the rows pass or, if the index has none, all of them. So
   *     give `filtering_rate` for calls with few queries whose filters pass hardly any row.
   *   - A scan takes up to 1,024 queries at a time, whatever `max_queries` is. With a `max_queries`
   *     above the queries of the call, the estimates are for that many queries at the same time.
   *   - A search always walks with `algo` = MULTI_CTA, with a `search_width` above 1, with a given
   *     `max_iterations`, with `query_bitsets` or `traversal` codes, with a filter other than a
   *     `filtering::bitset_filter` with standard 32-bit packing, on compressed rows, with a metric
   *     other than L2Expanded, InnerProduct and CosineExpanded, and on a GPU that does not report
   *     its memory bandwidth, unless the queries want every row that passes.
   *
   * Only `cagra::search` of a single index supports `min_k`, with `algo` = AUTO or MULTI_CTA and
   * without a filter or with `PASSING_TWO_HOP` (`filter_expansion` = AUTO selects it). Every other
   * search fails when `min_k` is not 0: `SCORE_ALL` with a filter, another algorithm, `persistent`,
   * `select_topk` = false, multi-partition, multi-GPU, tiered and composite index search, dynamic
   * batching, and the searches of an index build and of k-means.
   */
  uint32_t min_k = 0;
};

/**
 * @}
 */

}  // namespace cagra
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace graph_build_params {
/**
 * Parameters for the iterative CAGRA graph build algorithm.
 *
 * Inherits from cagra::search_params so that all search tuning knobs
 * (search_width, max_iterations, itopk_size, etc.) are available for
 * controlling the search-and-optimize loop during graph construction.
 * The defaults are tuned for the build loop (e.g. search_width=1,
 * max_iterations=8) and may differ from the regular search defaults.
 *
 */
struct iterative_search_params : cuvs::neighbors::cagra::search_params {
  iterative_search_params()
  {
    this->search_width   = 1;
    this->max_iterations = 8;
    // itopk_size controls the search during the *growing* iterations of the build loop.
    // 0 (default) means auto-select per iteration (max(graph_degree + 32, 128)); a nonzero
    // value overrides it for the growing iterations. The final iteration always uses a fixed
    // itopk tied to the output topk, regardless of this value.
    this->itopk_size = 0;
  }
};

/** Specialized parameters for ACE (Augmented Core Extraction) graph build */
struct ace_params {
  /**
   * Number of partitions for ACE (Augmented Core Extraction) partitioned build.
   *
   * When set to 0 (default), the number of partitions is automatically derived
   * based on available host and GPU memory to maximize partition size while
   * ensuring the build fits in memory.
   *
   * Small values might improve recall but potentially degrade performance and
   * increase memory usage. Partitions should not be too small to prevent issues
   * in KNN graph construction. The partition size is on average 2 * (n_rows / npartitions) * dim *
   * sizeof(T). 2 is because of the core and augmented vectors. Please account for imbalance in the
   * partition sizes (up to 3x in our tests).
   *
   * If the specified number of partitions results in partitions that exceed
   * available memory, the value will be automatically increased to fit memory
   * constraints and a warning will be issued.
   */
  size_t npartitions = 0;
  /**
   * The index quality for the ACE build.
   *
   * Bigger values increase the index quality. At some point, increasing this will no longer improve
   * the quality.
   */
  size_t ef_construction = 120;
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
  std::string build_dir = "/tmp/ace_build";
  /**
   * Whether to use disk-based storage for ACE build.
   *
   * When true, enables disk-based operations for memory-efficient graph construction.
   */
  bool use_disk = false;

  /**
   * Maximum host memory to use for ACE build in GiB.
   *
   * When set to 0 (default), uses available host memory.
   * When set to a positive value, limits host memory usage to the specified amount.
   * Useful for testing or when running alongside other memory-intensive processes.
   */
  double max_host_memory_gb = 0;
  /**
   * Maximum GPU memory to use for ACE build in GiB.
   *
   * When set to 0 (default), uses available GPU memory.
   * When set to a positive value, limits GPU memory usage to the specified amount.
   * Useful for testing or when running alongside other memory-intensive processes.
   */
  double max_gpu_memory_gb = 0;

  ace_params() = default;
};

}  // namespace graph_build_params
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace cagra {
// For re-exporting into cagra namespace
namespace graph_build_params = cuvs::neighbors::graph_build_params;
namespace detail {
struct fd_transfer;
}
/**
 * @defgroup cagra_cpp_index_params CAGRA index build parameters
 * @{
 */

using graph_build_params_t = std::variant<std::monostate,
                                          graph_build_params::ivf_pq_params,
                                          graph_build_params::nn_descent_params,
                                          graph_build_params::ace_params,
                                          graph_build_params::iterative_search_params,
                                          graph_build_params::gpipnn_params>;

/**
 * @brief A strategy for selecting the graph build parameters based on similar HNSW index
 * parameters.
 *
 * Define how `cagra::index_params::from_hnsw_params` should construct a graph to construct a graph
 * that is to be converted to (used by) a CPU HNSW index.
 */
enum class hnsw_heuristic_type : uint32_t {
  /**
   * Create a graph that is very similar to an HNSW graph in terms of the number of nodes and
   * search performance.
   * Unlike HNSW, the maximum degree of the graph is not fixed to `2*M`, but is decided according
   * the internal logic (smaller than `2*M`). The edge selection criteria of the
   * two algorithms also differ, so there's always a difference in the performance of the two.
   *
   * This function attempts to produce such a graph that the QPS and recall of the two graphs being
   * searched by HNSW are close for any search parameter combination. The CAGRA-produced graph tends
   * to have a "longer tail" on the low recall side (that is being slightly faster and less
   * precise).
   *
   */
  SIMILAR_SEARCH_PERFORMANCE = 0,
  /**
   * Create a graph that has the same binary size as an HNSW graph with the given parameters
   * (`graph_degree = 2 * M`) while trying to match the search performance as closely as possible.
   *
   * The reference HNSW index and the corresponding from-CAGRA generated HNSW index will NOT produce
   * the same recalls and QPS for the same parameter `ef`. The graphs are different internally. For
   * the same `ef`, the from-CAGRA index likely has a slightly higher recall and slightly lower QPS.
   * However, the Recall-QPS curves should be similar (i.e. the points are just shifted along the
   * curve).
   */
  SAME_GRAPH_FOOTPRINT = 1
};

// Sentinel marking an invalid / absent neighbor in a CAGRA graph. Variable-degree
// graphs (see index_params::variable_graph_degree_fraction) pad unused neighbor
// slots with this value, and consumers should treat it as "end of neighbor list".
template <typename IdxT>
inline constexpr IdxT kInvalidNeighbor = IdxT(-1);

struct index_params : cuvs::neighbors::index_params {
  /** Degree of input graph for pruning. */
  size_t intermediate_graph_degree = 128;
  /** Degree of output graph. */
  size_t graph_degree = 64;
  /**
   * Fraction of output graph_degree to define the minimum output graph degree,
   * allowing variable-degree neighbor graphs.
   *
   * This fraction is used as the target for low-detour edges
   * during the pruning step. Must be in (0, 1]. The default value of 1.0
   * disables variable-degree logic (normal CAGRA behavior). Values < 1.0
   * enable variable-degree graphs: the optimize step finds the minimum detour
   * threshold that covers at least ceil(graph_degree * fraction) edges per node,
   * then lets reverse edges expand the degree further. Unused slots are filled
   * with a sentinel value (`kInvalidNeighbor`).
   *
   * This is intended for the CAGRA-to-HNSW conversion pipeline: the resulting
   * graph, when imported into hnswlib, produces variable-degree neighbor lists
   * similar to natively-built HNSW graphs. Do not use this with CAGRA's native
   * GPU search.
   */
  double variable_graph_degree_fraction = 1.0;
  /** Parameters for graph building.
   *
   * Set ivf_pq_params, nn_descent_params, ace_params, iterative_search_params or gpipnn_params to
   * select the graph build algorithm and control their parameters. The default (std::monostate) is
   * to use a heuristic to decide the algorithm and its parameters.
   *
   * @code{.cpp}
   * cagra::index_params params;
   * // 1. Choose IVF-PQ algorithm
   * params.graph_build_params = cagra::graph_build_params::ivf_pq_params(dataset.extent,
   * params.metric);
   *
   * // 2. Choose NN Descent algorithm for kNN graph construction
   * params.graph_build_params =
   * cagra::graph_build_params::nn_descent_params(params.intermediate_graph_degree);
   *
   * // 3. Choose ACE algorithm for graph construction
   * params.graph_build_params = cagra::graph_build_params::ace_params();
   *
   * // 4. Choose iterative graph building using CAGRA's search() and optimize()  [Experimental]
   * params.graph_build_params =
   * cagra::graph_build_params::iterative_search_params();
   *
   * // 5. Choose GPiPNN, which builds the graph without searching it  [Experimental]
   * params.graph_build_params = cagra::graph_build_params::gpipnn_params();
   * @endcode
   *
   * GPiPNN differs from the others in four ways that affect the parameters around it. It prunes
   * to `graph_degree` itself rather than handing an intermediate graph to `optimize()`, so
   * `intermediate_graph_degree` is unused and `guarantee_connectivity` cannot be honoured; it
   * supports only L2Expanded and CosineExpanded; it takes the dataset exactly as
   * `gpipnn::build_graph` needs it -- device-resident, with contiguous rows and an even number of
   * columns -- and rejects anything else rather than silently copying the dataset into shape on
   * your behalf; and it requires compute capability 8.0 or newer. Asking for it on hardware where
   * it cannot run falls back to NN-descent with a warning rather than failing, since the point of
   * this field is to choose among interchangeable builders.
   */
  graph_build_params_t graph_build_params;
  /**
   * Whether to use MST optimization to guarantee graph connectivity.
   */
  bool guarantee_connectivity = false;

  /**
   * Whether to attach the dataset to the index after graph construction, i.e.:
   *
   *  - `true` (default) means `build` attaches the input dataset as a **non-owning view** to the
   * index. The caller is responsible for keeping the underlying dataset storage alive for as long
   * as the index is used. A device-backed index is ready to search immediately; a host-backed index
   * retains the dataset for operations such as serialization but is not searchable.
   *  - `false` means `build` only builds the graph and the caller is expected to attach a dataset
   * separately via `cuvs::neighbors::cagra::update_dataset` before searching.
   *
   * Unlike the legacy behavior, no copy of the dataset is made: the index always stores a view.
   * Setting `attach_dataset_on_build = false` is useful when the caller needs to apply specific
   * memory placement or transformation (e.g. moving to managed memory) before attaching.
   *
   * Host indexes are not directly searchable. Call the type-changing `update_dataset` with a
   * user-provided device-padded dataset view to obtain a search-ready `device_padded_index`.
   * Disk-based ACE builds manage file-backed dataset state separately and ignore this flag.
   *
   * @code{.cpp}
   *   auto dataset = cuvs::neighbors::make_device_padded_dataset(res, host_matrix.view());
   *   cagra::index_params index_params;
   *   // Build graph only — caller attaches dataset later.
   *   index_params.attach_dataset_on_build = false;
   *   auto index = cagra::build(res, index_params, dataset->view());
   *   // ASSERT(index.size() == 0);  // no dataset yet
   *   // Attach with a view (storage owned by `dataset`).
   *   index = cagra::update_dataset(res, std::move(index), dataset->view());
   *   cagra::search(res, search_params, index, queries, neighbors, distances);
   * @endcode
   */
  bool attach_dataset_on_build = true;

  /**
   * The fraction of the rows that the filters of later searches are expected to pass, in (0, 1], or
   * 0 (default) if it is not given.
   *
   * Set it for an index that serves candidate generation with filters (`search_params::min_k`). The
   * graph degree with which these searches have the most throughput depends on how many rows pass
   * the filter. With this fraction, `build` and `merge` choose the degrees that still have their
   * default values, for the throughput of min_k searches whose filters pass about that fraction:
   *
   *  - `graph_degree`, if it is 64, becomes 32 for a fraction of at least 0.03, and 48 for one of
   *    at least 0.01. Below that it stays at 64. `index::graph_degree()` tells the result.
   *  - `intermediate_graph_degree`, if it is 128, becomes twice the chosen graph degree. If you set
   *    another `graph_degree`, it stays at 128.
   *
   * Other values stay as given. For a graph degree of 64, leave this field at 0 and call
   * `index::update_expected_pass_rate` after the build.
   *
   * The index remembers the fraction, see `index::expected_pass_rate()`. From it, a search with
   * `min_k` and `algo` = AUTO tells whether it is worth to count the rows that pass its filter. The
   * index supports all other searches too, but its degree is not chosen for them. A multi-GPU index
   * has the degree, but does not remember the fraction: its searches do not support `min_k`.
   *
   * @code{.cpp}
   *   index_params.expected_pass_rate = 0.05f;  // the filters pass about 5% of the rows
   *   auto index = cagra::build(res, index_params, dataset->view());
   * @endcode
   */
  float expected_pass_rate = 0.0f;

  /**
   * @brief Select the graph build algorithm and its parameters for a dataset.
   *
   * This is the main CAGRA build heuristic: it chooses between NN-descent and IVF-PQ based on the
   * dataset size and tunes their parameters based on the target intermediate graph degree and the
   * requested build quality. It returns the `graph_build_params` variant only; the caller is
   * responsible for setting `graph_degree` / `intermediate_graph_degree`.
   *
   * @param dataset The shape of the input dataset
   * @param intermediate_graph_degree The intermediate (kNN) graph degree the build should target.
   *  Note: the intermediate graph degree must be not smaller than the output graph degree; a good
   *        practice is to have it 1.5x to 2x of the desired graph_degree and a multiple of 32.
   * @param metric The distance metric to search
   * @param build_quality Higher values increase the build quality (and cost) up to a point.
   *        Any value is valid, but values below 20 are the most practical (default = 7).
   */
  static graph_build_params_t graph_build_heuristic(
    raft::matrix_extent<int64_t> dataset,
    size_t intermediate_graph_degree,
    cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
    size_t build_quality                = 7);

  /**
   * @brief Create CAGRA index parameters heuristically tuned for a dataset.
   *
   * Returns default CAGRA `index_params` with `graph_build_params` selected by
   * `graph_build_heuristic` for the given dataset.
   *
   * @param dataset The shape of the input dataset
   * @param graph_degree Degree of the output graph.
   * @param metric The distance metric to search
   * @param build_quality Higher values increase the build quality (and cost) up to a point.
   *        Any value is valid, but values below 20 are the most practical (default = 7).
   *
   * Usage example:
   * @code{.cpp}
   *   using namespace cuvs::neighbors;
   *   raft::resources res;
   *   auto dataset = raft::make_device_matrix<float, int64_t>(res, N, D);
   *   auto cagra_params = cagra::index_params::from_dataset(dataset.extents());
   *   auto cagra_index = cagra::build(res, cagra_params, dataset);
   * @endcode
   */
  static cagra::index_params from_dataset(
    raft::matrix_extent<int64_t> dataset,
    size_t graph_degree                 = 64,
    cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
    size_t build_quality                = 7);

  /**
   * @brief Create a CAGRA index parameters compatible with HNSW index
   *
   * @param dataset The shape of the input dataset
   * @param M HNSW index parameter M
   * @param ef_construction HNSW index parameter ef_construction
   * @param heuristic The heuristic to use for selecting the graph build parameters
   * @param metric The distance metric to search
   *
   * * IMPORTANT NOTE *
   *
   * The reference HNSW index and the corresponding from-CAGRA generated HNSW index will NOT produce
   * exactly the same recalls and QPS for the same parameter `ef`. The graphs are different
   * internally. Depending on the selected heuristics, the CAGRA-produced graph's QPS-Recall curve
   * may be shifted along the curve right or left. See the heuristics descriptions for more details.
   *
   * Usage example:
   * @code{.cpp}
   *   using namespace cuvs::neighbors;
   *   raft::resources res;
   *   auto dataset = raft::make_device_matrix<float, int64_t>(res, N, D);
   *   auto cagra_params = cagra::index_params::from_hnsw_params(dataset.extents(), M, efc);
   *   auto cagra_index = cagra::build(res, cagra_params, dataset);
   *   auto hnsw_index = hnsw::from_cagra(res, hnsw_params, cagra_index);
   * @endcode
   */
  static cagra::index_params from_hnsw_params(
    raft::matrix_extent<int64_t> dataset,
    int M,
    int ef_construction,
    hnsw_heuristic_type heuristic       = hnsw_heuristic_type::SIMILAR_SEARCH_PERFORMANCE,
    cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded);
};

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_extend_params CAGRA index extend parameters
 * @{
 */

struct extend_params {
  /** The additional dataset is divided into chunks and added to the graph. This is the knob to
   * adjust the tradeoff between the recall and operation throughput. Large chunk sizes can result
   * in high throughput, but use more working memory (O(max_chunk_size*degree^2)). This can also
   * degrade recall because no edges are added between the nodes in the same chunk. Auto select when
   * 0. */
  uint32_t max_chunk_size = 0;
};
/**
 * @}
 */

static_assert(std::is_aggregate_v<index_params>);
static_assert(std::is_aggregate_v<search_params>);

/**
 * @defgroup cagra_cpp_index CAGRA index type
 * @{
 */

/**
 * @brief CAGRA index.
 *
 * The index stores the dataset and a kNN graph in device memory.
 *
 * @tparam T data element type
 * @tparam IdxT the data type used to store the neighbor indices in the  search graph.
 *              It must be large enough to represent values up to dataset.extent(0).
 * @tparam DatasetViewT concrete non-owning dataset view type stored by the index
 *
 */
template <typename T,
          typename IdxT,
          ann_dataset_view DatasetViewT = device_padded_dataset_view<T, int64_t>>
struct CUVS_EXPORT index : cuvs::neighbors::index {
  using index_params_type  = cagra::index_params;
  using search_params_type = cagra::search_params;
  using index_type         = IdxT;
  using value_type         = T;
  using dataset_index_type = int64_t;
  using graph_index_type   = uint32_t;

  static_assert(!raft::is_narrowing_v<uint32_t, IdxT>,
                "IdxT must be able to represent all values of uint32_t");

 public:
  /** Distance metric used for clustering. */
  [[nodiscard]] constexpr inline auto metric() const noexcept -> cuvs::distance::DistanceType
  {
    return metric_;
  }

  /** Total length of the index (number of vectors). */
  [[nodiscard]] constexpr inline auto size() const noexcept -> IdxT
  {
    if (dataset_fd_.has_value() || graph_fd_.has_value()) { return n_rows_; }
    auto data_rows = dataset_.n_rows();
    return data_rows > 0 ? data_rows : graph_view_.extent(0);
  }

  /** Dimensionality of the data. */
  [[nodiscard]] constexpr inline auto dim() const noexcept -> uint32_t
  {
    return dataset_fd_.has_value() ? dim_ : dataset_.dim();
  }
  /** Graph degree */
  [[nodiscard]] constexpr inline auto graph_degree() const noexcept -> uint32_t
  {
    return graph_fd_.has_value() ? graph_degree_ : graph_view_.extent(1);
  }

  /** Number of rows represented by the graph. */
  [[nodiscard]] constexpr inline auto graph_size() const noexcept -> IdxT
  {
    return graph_fd_.has_value() ? static_cast<IdxT>(n_rows_)
                                 : static_cast<IdxT>(graph_view_.extent(0));
  }

  /**
   * The fraction of the rows that the filters of searches are expected to pass.
   *
   * It is 0 if it is not given. See `index_params::expected_pass_rate`.
   */
  [[nodiscard]] constexpr inline auto expected_pass_rate() const noexcept -> float
  {
    return expected_pass_rate_;
  }

  /** Non-owning dataset binding stored by the index. */
  [[nodiscard]] inline auto dataset() const noexcept -> DatasetViewT const& { return dataset_; }

  /** neighborhood graph [size, graph-degree] */
  [[nodiscard]] inline auto graph() const noexcept
    -> raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major>
  {
    return graph_view_;
  }

  /** Mapping from internal graph node indices to the original user-provided indices. */
  [[nodiscard]] inline auto source_indices() const noexcept
    -> std::optional<raft::device_vector_view<const index_type, int64_t>>
  {
    return source_indices_.has_value()
             ? std::optional<raft::device_vector_view<const index_type, int64_t>>(
                 source_indices_->view())
             : std::nullopt;
  }

  /** Get the dataset file descriptor (for disk-backed index) */
  [[nodiscard]] inline auto dataset_fd() const noexcept
    -> const std::optional<cuvs::util::file_descriptor>&
  {
    return dataset_fd_;
  }

  /** Get the graph file descriptor (for disk-backed index) */
  [[nodiscard]] inline auto graph_fd() const noexcept
    -> const std::optional<cuvs::util::file_descriptor>&
  {
    return graph_fd_;
  }

  /** Get the mapping file descriptor (for disk-backed index) */
  [[nodiscard]] inline auto mapping_fd() const noexcept
    -> const std::optional<cuvs::util::file_descriptor>&
  {
    return mapping_fd_;
  }

  /** Dataset norms for cosine distance [size] */
  [[nodiscard]] inline auto dataset_norms() const noexcept
    -> std::optional<raft::device_vector_view<const float, int64_t>>
  {
    if (dataset_norms_.has_value()) { return raft::make_const_mdspan(dataset_norms_->view()); }
    return std::nullopt;
  }

  // Don't allow copying the index for performance reasons (try avoiding copying data)
  /** \cond */
  index(const index&)                    = delete;
  index(index&&)                         = default;
  auto operator=(const index&) -> index& = delete;
  auto operator=(index&&) -> index&      = default;
  ~index()                               = default;
  /** \endcond */

  /** Construct a graph-only index with a zero-row dataset view placeholder. */
  explicit index(raft::resources const& res,
                 cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded)
    requires(cuvs::neighbors::ann_dataset_view<DatasetViewT, int64_t>)
    : cuvs::neighbors::index(),
      metric_(metric),
      graph_(raft::make_device_matrix<graph_index_type, int64_t>(res, 0, 0)),
      dataset_{cuvs::neighbors::detail::make_empty_dataset_view<DatasetViewT>()},
      dataset_norms_(std::nullopt)
  {
  }

  /** Construct an index from a `dataset_view` and knn_graph.
   *
   * Stores a shallow copy of the dataset view. The index stores a **non-owning** view; the caller
   * must keep the underlying host or device storage alive for the index lifetime.
   *
   * Example — **non-owning** `make_device_padded_dataset_view` (wraps an existing device matrix;
   * that matrix must outlive the index):
   * @code{.cpp}
   *   raft::device_matrix_view<const float, int64_t, raft::row_major> dataset = ...;
   *   auto view = cuvs::neighbors::make_device_padded_dataset_view(res, dataset);
   *   auto graph = raft::make_device_matrix_view<const uint32_t, int64_t>(...);
   *   cuvs::neighbors::cagra::device_padded_index<float> idx(res, metric, view,
   *                                                       raft::make_const_mdspan(graph));
   * @endcode
   *
   * Example — **owning** `make_device_padded_dataset` returns owning storage (`std::unique_ptr`).
   * You must
   * **keep that object alive** (e.g. hold the `unique_ptr` in a variable or member) for as long as
   * the index uses the dataset; the index does not take ownership of the buffer.
   * @code{.cpp}
   *   auto padded_owner = cuvs::neighbors::make_device_padded_dataset(res, dataset_mdspan);
   *   auto view         = padded_owner->view();
   *   cuvs::neighbors::cagra::device_padded_index<float> idx(res, metric, view,
   *                                                       raft::make_const_mdspan(graph));
   *   // `padded_owner` must outlive `idx` (do not let it go out of scope while `idx` is used).
   * @endcode
   */
  template <typename graph_accessor>
  index(raft::resources const& res,
        cuvs::distance::DistanceType metric,
        DatasetViewT const& dataset,
        raft::mdspan<const graph_index_type,
                     raft::matrix_extent<int64_t>,
                     raft::row_major,
                     graph_accessor> knn_graph)
    : cuvs::neighbors::index(),
      metric_(metric),
      graph_(raft::make_device_matrix<graph_index_type, int64_t>(res, 0, 0)),
      dataset_(dataset),
      dataset_norms_(std::nullopt)
  {
    RAFT_EXPECTS(dataset.n_rows() == static_cast<int64_t>(knn_graph.extent(0)),
                 "Dataset and knn_graph must have equal number of rows");
    update_graph(res, knn_graph);

    if constexpr (cuvs::neighbors::is_device_dataset_view_v<DatasetViewT>) {
      if (metric_ == cuvs::distance::DistanceType::CosineExpanded && dataset.n_rows() > 0) {
        compute_dataset_norms_(res);
      }
    }

    raft::resource::sync_stream(res);
  }

  /* Construct an index with a new dataset type by moving the old index and passing in a new
   * dataset*/
  template <ann_dataset_view SrcDatasetViewT>
  index(raft::resources const& res, index<T, IdxT, SrcDatasetViewT>&& other, DatasetViewT dataset)
    : metric_(other.metric_),
      graph_(std::move(other.graph_)),
      graph_view_(other.graph_view_),
      dataset_(dataset),
      source_indices_(std::move(other.source_indices_)),
      dataset_norms_(std::nullopt),
      graph_fd_(std::move(other.graph_fd_)),
      mapping_fd_(std::move(other.mapping_fd_)),
      n_rows_(other.n_rows_),
      dim_(other.dim_),
      graph_degree_(other.graph_degree_),
      expected_pass_rate_(other.expected_pass_rate_)
  {
    if constexpr (is_device_dataset_view_v<DatasetViewT>) {
      if (metric() == cuvs::distance::DistanceType::CosineExpanded) {
        if (dataset_.n_rows() > 0) { compute_dataset_norms_(res); }
      }
    }
  }

  /**
   * Replace the graph with a new graph.
   *
   * Since the new graph is a device array, we store a reference to that, and it is
   * the caller's responsibility to ensure that knn_graph stays alive as long as the index.
   */
  void update_graph(
    raft::resources const& res,
    raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major> knn_graph)
  {
    graph_view_ = knn_graph;
  }

  /**
   * Replace the graph by taking ownership of an existing device matrix.
   */
  void update_graph(raft::resources const&,
                    raft::device_matrix<graph_index_type, int64_t, raft::row_major>&& knn_graph)
  {
    graph_      = std::move(knn_graph);
    graph_view_ = graph_.view();
  }

  /**
   * Replace the graph with a new graph.
   *
   * We create a copy of the graph on the device. The index manages the lifetime of this copy.
   */
  void update_graph(
    raft::resources const& res,
    raft::host_matrix_view<const graph_index_type, int64_t, raft::row_major> knn_graph)
  {
    RAFT_LOG_DEBUG("Copying CAGRA knn graph from host to device");

    if ((graph_.extent(0) != knn_graph.extent(0)) || (graph_.extent(1) != knn_graph.extent(1))) {
      // clear existing memory before allocating to prevent OOM errors on large graphs
      if (graph_.size()) {
        graph_ = raft::make_device_matrix<graph_index_type, int64_t>(res, 0, 0);
      }
      graph_ = raft::make_device_matrix<graph_index_type, int64_t>(
        res, knn_graph.extent(0), knn_graph.extent(1));
    }
    raft::copy(graph_.data_handle(),
               knn_graph.data_handle(),
               knn_graph.size(),
               raft::resource::get_cuda_stream(res));
    graph_view_ = graph_.view();
  }

  /**
   * Change the fraction of the rows that the filters of searches are expected to pass.
   *
   * The graph stays as it is. Its degree was chosen when the index was built.
   *
   * @param[in] rate the fraction, in (0, 1], or 0 if it is not given
   */
  void update_expected_pass_rate(float rate)
  {
    RAFT_EXPECTS(rate >= 0.0f && rate <= 1.0f,
                 "expected_pass_rate must be above 0 and at most 1, or 0 if it is not given, but "
                 "it is %f",
                 rate);
    expected_pass_rate_ = rate;
  }

  /**
   * Replace the source indices with a new source indices taking the ownership of the passed vector.
   */
  void update_source_indices(raft::device_vector<index_type, int64_t>&& source_indices)
  {
    RAFT_EXPECTS(source_indices.extent(0) == size(),
                 "Source indices must have the same number of rows as the index");
    source_indices_.emplace(std::move(source_indices));
  }

  /**
   * Copy the provided source indices into the index.
   */
  template <typename Accessor>
  void update_source_indices(
    raft::resources const& res,
    raft::mdspan<const index_type, raft::vector_extent<int64_t>, raft::row_major, Accessor>
      source_indices)
  {
    RAFT_EXPECTS(source_indices.extent(0) == size(),
                 "Source indices must have the same number of rows as the index");
    // Reset the array if it's not compatible to avoid using more memory than necessary.
    // NB: this likely is never triggered because we check the invariant above (but it doesn't
    // hurt).
    if (source_indices_.has_value()) {
      if (source_indices_->extent(0) != source_indices.extent(0)) { source_indices_.reset(); }
    }
    // Allocate the new array if needed.
    if (!source_indices_.has_value()) {
      source_indices_.emplace(
        raft::make_device_vector<index_type, int64_t>(res, source_indices.extent(0)));
    }
    // Copy the data.
    raft::copy(source_indices_->data_handle(),
               source_indices.data_handle(),
               source_indices.extent(0),
               raft::resource::get_cuda_stream(res));
  }

  /**
   * Update the dataset from a disk file using a file descriptor.
   *
   * This method configures the index to use a disk-based dataset.
   * The dataset file should contain a numpy header followed by vectors in row-major format.
   * The number of rows and dimensionality are read from the numpy header.
   *
   * @param[in] res raft resources
   * @param[in] fd File descriptor (will be moved into the index for lifetime management)
   */
  void update_dataset(raft::resources const& res, cuvs::util::file_descriptor&& fd)
  {
    RAFT_EXPECTS(fd.is_valid(), "Invalid file descriptor provided for dataset");

    auto stream = fd.make_istream();
    if (lseek(fd.get(), 0, SEEK_SET) == -1) {
      RAFT_FAIL("Failed to seek to beginning of dataset file");
    }
    auto header = raft::numpy_serializer::read_header(stream);
    RAFT_EXPECTS(header.shape.size() == 2,
                 "Dataset file should be 2D, got %zu dimensions",
                 header.shape.size());

    n_rows_ = header.shape[0];
    dim_    = header.shape[1];

    RAFT_LOG_DEBUG("ACE: Dataset has shape [%zu, %zu]", n_rows_, dim_);

    // Re-open the file descriptor in read-only mode for subsequent operations
    dataset_fd_.emplace(std::move(fd));

    if constexpr (cuvs::neighbors::is_dense_row_major_dataset_view_v<DatasetViewT> ||
                  cuvs::neighbors::is_empty_dataset_view_v<DatasetViewT>) {
      dataset_ = cuvs::neighbors::detail::make_empty_dataset_view<DatasetViewT>(dim_);
    } else {
      RAFT_FAIL("update_dataset(fd): unsupported DatasetViewT for disk-backed dataset");
    }
    dataset_norms_.reset();
  }

  /**
   * Update the graph from a disk file using a file descriptor.
   *
   * This method configures the index to use a disk-based graph.
   * The graph file should contain a numpy header followed by neighbor indices in row-major format.
   * The number of rows and graph degree are read from the numpy header.
   *
   * @param[in] res raft resources
   * @param[in] fd File descriptor (will be moved into the index for lifetime management)
   */
  void update_graph(raft::resources const& res, cuvs::util::file_descriptor&& fd)
  {
    RAFT_EXPECTS(fd.is_valid(), "Invalid file descriptor provided for graph");

    auto stream = fd.make_istream();
    if (lseek(fd.get(), 0, SEEK_SET) == -1) {
      RAFT_FAIL("Failed to seek to beginning of graph file");
    }
    auto header = raft::numpy_serializer::read_header(stream);
    RAFT_EXPECTS(
      header.shape.size() == 2, "Graph file should be 2D, got %zu dimensions", header.shape.size());

    if (dataset_fd_.has_value() && n_rows_ != 0) {
      RAFT_EXPECTS(n_rows_ == header.shape[0],
                   "Graph size (%zu) must match dataset size (%zu)",
                   header.shape[0],
                   n_rows_);
    }

    n_rows_       = header.shape[0];
    graph_degree_ = header.shape[1];

    RAFT_LOG_DEBUG("ACE: Graph has shape [%zu, %zu]", n_rows_, graph_degree_);

    // Re-open the file descriptor in read-only mode for subsequent operations
    graph_fd_.emplace(std::move(fd));

    graph_      = raft::make_device_matrix<IdxT, int64_t>(res, 0, 0);
    graph_view_ = graph_.view();
  }

  /**
   * Update the dataset mapping from a disk file using a file descriptor.
   *
   * This method configures the index to use a disk-based dataset mapping.
   * The mapping file should contain a numpy header followed by index mappings.
   *
   * @param[in] res raft resources
   * @param[in] fd File descriptor (will be moved into the index for lifetime management)
   */
  void update_mapping(raft::resources const& res, cuvs::util::file_descriptor&& fd)
  {
    RAFT_EXPECTS(fd.is_valid(), "Invalid file descriptor provided for mapping");

    // Read header from file using ifstream
    auto stream = fd.make_istream();
    if (lseek(fd.get(), 0, SEEK_SET) == -1) {
      RAFT_FAIL("Failed to seek to beginning of mapping file");
    }
    auto header = raft::numpy_serializer::read_header(stream);
    RAFT_EXPECTS(header.shape.size() == 1,
                 "Mapping file should be 1D, got %zu dimensions",
                 header.shape.size());

    if (dataset_fd_.has_value() && n_rows_ != 0) {
      RAFT_EXPECTS(header.shape[0] == n_rows_,
                   "Mapping size (%zu) must match dataset size (%zu)",
                   header.shape[0],
                   n_rows_);
    }

    RAFT_LOG_DEBUG("ACE: Mapping has %zu elements", header.shape[0]);

    mapping_fd_.emplace(std::move(fd));
  }

 private:
  template <typename, typename, ann_dataset_view>
  friend struct index;

  friend struct detail::fd_transfer;

  [[nodiscard]] inline auto steal_dataset_fd_() noexcept
    -> std::optional<cuvs::util::file_descriptor>
  {
    return std::exchange(dataset_fd_, std::nullopt);
  }

  [[nodiscard]] inline auto steal_graph_fd_() noexcept -> std::optional<cuvs::util::file_descriptor>
  {
    return std::exchange(graph_fd_, std::nullopt);
  }

  [[nodiscard]] inline auto steal_mapping_fd_() noexcept
    -> std::optional<cuvs::util::file_descriptor>
  {
    return std::exchange(mapping_fd_, std::nullopt);
  }

  cuvs::distance::DistanceType metric_;
  raft::device_matrix<graph_index_type, int64_t, raft::row_major> graph_;
  raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major> graph_view_;
  DatasetViewT dataset_;
  // Mapping from internal graph node indices to the original user-provided indices.
  std::optional<raft::device_vector<IdxT, int64_t>> source_indices_;
  // only float distances supported at the moment
  std::optional<raft::device_vector<float, int64_t>> dataset_norms_;
  // File descriptors for disk-backed index components (ACE disk mode)
  std::optional<cuvs::util::file_descriptor> dataset_fd_;
  std::optional<cuvs::util::file_descriptor> graph_fd_;
  std::optional<cuvs::util::file_descriptor> mapping_fd_;

  CUVS_EXPORT void compute_dataset_norms_(raft::resources const& res);
  size_t n_rows_            = 0;
  size_t dim_               = 0;
  size_t graph_degree_      = 0;
  float expected_pass_rate_ = 0.0f;
};

/** CAGRA index with the usual padded device dataset view (graph build output type). */
template <typename T, typename IdxT = uint32_t>
using device_padded_index = index<T, IdxT, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>;

/** CAGRA index with a host-resident padded dataset view (returned by host build path). */
template <typename T, typename IdxT = uint32_t>
using host_padded_index = index<T, IdxT, cuvs::neighbors::host_padded_dataset_view<T, int64_t>>;

/** CAGRA index with a device-resident standard (arbitrary stride) dataset view. */
template <typename T, typename IdxT = uint32_t>
using device_standard_index =
  index<T, IdxT, cuvs::neighbors::device_standard_dataset_view<T, int64_t>>;

/** CAGRA index with a host-resident standard dataset view. */
template <typename T, typename IdxT = uint32_t>
using host_standard_index = index<T, IdxT, cuvs::neighbors::host_standard_dataset_view<T, int64_t>>;

/** CAGRA index with a device-resident VPQ dataset. */
template <typename T, typename IdxT = uint32_t, typename CodebookT = half>
using device_pq_index =
  index<T, IdxT, cuvs::neighbors::device_vpq_dataset_view<CodebookT, int64_t>>;

/** CAGRA index with a device-resident BBQ-quantized dataset. */
template <typename T, typename IdxT = uint32_t>
using device_bbq_index = index<T, IdxT, cuvs::neighbors::device_bbq_dataset_view<T, int64_t>>;

/** Index type returned by `cagra::build(res, params, dataset_view)`. */
template <typename DatasetViewT>
using cagra_index_t =
  std::conditional_t<cuvs::neighbors::is_device_vpq_f16_dataset_view_v<DatasetViewT>,
                     device_pq_index<float>,
                     index<cuvs::neighbors::cagra_view_element_type_t<DatasetViewT>,
                           uint32_t,
                           cuvs::neighbors::dataset_view_type_t<DatasetViewT>>>;

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_index_build CAGRA index build functions
 * @{
 */

/**
 * @brief Build the index from a `dataset_view`.
 *
 * Dense device/host views support the usual graph-build algorithms. A device VPQ view with FP16
 * codebooks is built with iterative CAGRA search and must use L2Expanded, 8-bit PQ codes, and a
 * supported PQ subvector length.
 *
 * When `index_params.attach_dataset_on_build = true` (the default), a dense `dataset` view is
 * stored in the returned index as a **non-owning view** — no copy is made. The caller must keep the
 * underlying storage alive for the lifetime of the index. An index backed by a device view is then
 * ready to search immediately.
 *
 * When `index_params.attach_dataset_on_build = false`, only the search graph is built and the
 * returned index holds no dataset.
 *
 * An index backed by a host view cannot be searched. Call the type-changing `update_dataset` with
 * a user-provided device-padded dataset view to obtain a search-ready `device_padded_index`.
 *
 * Note: disk-based ACE builds (`ace_params::use_disk = true`) always set a file-descriptor
 * dataset internally (also host-typed); `attach_dataset_on_build` is ignored there too.
 *
 * Note: Iterative graph construction requires device-resident input. Dense datasets must be a
 * device-padded dataset view. Iterative CAGRA-Q accepts a device-resident VPQ dataset.
 * Host datasets are not supported by iterative construction.
 */
// Concrete non-template overloads for all supported build dataset view types.
// This keeps the public header explicit and stable while implementation remains shared internally.
/**
 * @brief Build directly from a device VPQ dataset view with FP16 codebooks.
 *
 * A VPQ input can only use iterative CAGRA graph construction. When `graph_build_params` is
 * `std::monostate`, iterative construction is selected automatically; explicitly selecting another
 * graph builder is an error. The metric must be `L2Expanded`, PQ codes must be 8-bit, and the PQ
 * subvector length must be 2, 4, or 8.
 *
 * The returned index accepts float queries and stores a non-owning copy of `dataset` when
 * `attach_dataset_on_build` is true. The owning `device_vpq_dataset` must outlive the index.
 *
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device VPQ dataset view
 * @return built `index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_vpq_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_pq_index<float, uint32_t, half>;

/**
 * @brief Build from a device padded dataset view (`float`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device padded dataset view [n_rows, dim]
 * @return built `device_padded_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_padded_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_padded_index<float, uint32_t>;

/**
 * @brief Build from a device standard dataset view (`float`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device standard dataset view [n_rows, dim]
 * @return built `device_standard_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_standard_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_standard_index<float, uint32_t>;

/**
 * @brief Build from a host padded dataset view (`float`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host padded dataset view [n_rows, dim]
 * @return built `host_padded_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_padded_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_padded_index<float, uint32_t>;

/**
 * @brief Build from a host standard dataset view (`float`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host standard dataset view [n_rows, dim]
 * @return built `host_standard_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_standard_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_standard_index<float, uint32_t>;

/**
 * @brief Build from a device padded dataset view (`half`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device padded dataset view [n_rows, dim]
 * @return built `device_padded_index<half, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_padded_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_padded_index<half, uint32_t>;

/**
 * @brief Build from a device standard dataset view (`half`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device standard dataset view [n_rows, dim]
 * @return built `device_standard_index<half, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_standard_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_standard_index<half, uint32_t>;

/**
 * @brief Build from a host padded dataset view (`half`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host padded dataset view [n_rows, dim]
 * @return built `host_padded_index<half, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_padded_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_padded_index<half, uint32_t>;

/**
 * @brief Build from a host standard dataset view (`half`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host standard dataset view [n_rows, dim]
 * @return built `host_standard_index<half, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_standard_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_standard_index<half, uint32_t>;

/**
 * @brief Build from a device padded dataset view (`int8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device padded dataset view [n_rows, dim]
 * @return built `device_padded_index<int8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>;

/**
 * @brief Build from a device standard dataset view (`int8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device standard dataset view [n_rows, dim]
 * @return built `device_standard_index<int8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_standard_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>;

/**
 * @brief Build from a host padded dataset view (`int8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host padded dataset view [n_rows, dim]
 * @return built `host_padded_index<int8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_padded_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_padded_index<int8_t, uint32_t>;

/**
 * @brief Build from a host standard dataset view (`int8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host standard dataset view [n_rows, dim]
 * @return built `host_standard_index<int8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_standard_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_standard_index<int8_t, uint32_t>;

/**
 * @brief Build from a device padded dataset view (`uint8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device padded dataset view [n_rows, dim]
 * @return built `device_padded_index<uint8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>;

/**
 * @brief Build from a device standard dataset view (`uint8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device standard dataset view [n_rows, dim]
 * @return built `device_standard_index<uint8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_standard_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>;

/**
 * @brief Build from a host padded dataset view (`uint8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host padded dataset view [n_rows, dim]
 * @return built `host_padded_index<uint8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_padded_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_padded_index<uint8_t, uint32_t>;

/**
 * @brief Build from a host standard dataset view (`uint8_t`).
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset host standard dataset view [n_rows, dim]
 * @return built `host_standard_index<uint8_t, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::host_standard_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::host_standard_index<uint8_t, uint32_t>;

/**
 * @brief Build from a device BBQ-quantized dataset view.
 *
 * The kNN graph is built from the quantized codes alone, so the uncompressed vectors are never
 * needed and peak memory is driven by the code size. Only nn-descent graph construction is
 * available (IVF-PQ, iterative CAGRA search, and ACE all read uncompressed vectors), and the
 * metric must be one of L2Expanded, L2SqrtExpanded, CosineExpanded, or InnerProduct and must match
 * the metric the quantizer corrections were generated for.
 *
 * The returned index cannot be searched: CAGRA has no BBQ search kernels. Call the type-changing
 * `update_dataset` with an uncompressed device-padded dataset to search the resulting graph.
 *
 * @param[in] res raft resources
 * @param[in] params CAGRA index build parameters
 * @param[in] dataset device BBQ dataset view [n_rows, dim]
 * @return built `device_bbq_index<float, uint32_t>`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_bbq_index<float, uint32_t>;

/** @copydoc build(raft::resources const& res, const cuvs::neighbors::cagra::index_params& params,
 * cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset) */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<half, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_bbq_index<half, uint32_t>;

/** @copydoc build(raft::resources const& res, const cuvs::neighbors::cagra::index_params& params,
 * cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset) */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<int8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_bbq_index<int8_t, uint32_t>;

/** @copydoc build(raft::resources const& res, const cuvs::neighbors::cagra::index_params& params,
 * cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset) */
auto build(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           cuvs::neighbors::device_bbq_dataset_view<uint8_t, int64_t> dataset)
  -> cuvs::neighbors::cagra::device_bbq_index<uint8_t, uint32_t>;

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_index_extend CAGRA extend functions
 * @{
 */

// Concrete non-template overloads for all supported index types.
// Previously a single template <T, IdxT, DatasetViewT> covered all index types; it has been
// replaced with explicit overloads to maintain a stable non-template ABI. When a new index
// type is added (e.g. a future host_padded_index extend), add a corresponding overload here.
// Index types for which extend is not meaningful (e.g. VPQ — read-only compressed codes)
// are intentionally omitted.

/** @brief Add new vectors to a CAGRA index
 *
 * Note: `extend` does not concatenate datasets. The caller owns the final dataset and must
 * pre-populate a single padded device matrix of size `(n_old + n_new) x dim` (or overallocation
 * with a view whose logical `n_rows` is `n_old + n_new`):
 *   - rows `[0, new_start_row)` hold the original vectors attached to `idx`
 *   - rows `[new_start_row, n_rows)` hold the additional vectors
 * `new_start_row` must equal `idx.size()` today. The library only extends the graph and rebinds
 * the index to `extended_dataset`. Keep that view alive for the index lifetime.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // Build `extended` = old || new on device, padded for CAGRA.
 *   auto extended = make_device_padded_dataset(res, concatenated_view);
 *   auto extended_view = extended->view();
 *
 *   cagra::extend_params params;
 *   int64_t new_start_row = static_cast<int64_t>(index.size());
 *   cagra::extend(res, params, extended_view, new_start_row, index);
 * @endcode
 *
 * @param[in] handle raft resources
 * @param[in] params extend params
 * @param[in] extended_dataset caller-owned device-padded view already containing old || new rows
 * @param[in] new_start_row row index where the additional vectors begin (must equal `idx.size()`)
 * @param[in,out] idx CAGRA index; graph is extended and dataset view is rebound
 */
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<float, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::device_padded_index<float, uint32_t>& idx);

/** @brief Add new vectors to a CAGRA index. See the float overload for the full contract. */
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<half, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::device_padded_index<half, uint32_t>& idx);

/** @brief Add new vectors to a CAGRA index. See the float overload for the full contract. */
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>& idx);

/** @brief Add new vectors to a CAGRA index. See the float overload for the full contract. */
void extend(raft::resources const& handle,
            const cagra::extend_params& params,
            cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> extended_dataset,
            int64_t new_start_row,
            cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>& idx);

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_index_search CAGRA search functions
 * @{
 */

// Concrete non-template overloads for all supported index types.
// Explicit overloads (not a single template) keep a stable link ABI for the C API.
// When a new index type is added, add matching overloads here and in cagra_search_inst.cu.in.

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with uint32_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<float, uint32_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with uint32_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<half, uint32_t>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with uint32_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with uint32_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with int64_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<float, uint32_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with int64_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<half, uint32_t>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with int64_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built device_padded_index with int64_t neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// device_standard_index overloads (uint32_t neighbor indices)
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<float, uint32_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<half, uint32_t>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// device_standard_index overloads (int64_t neighbor indices)
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<float, uint32_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<half, uint32_t>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// FP16-codebook VPQ index overloads (uint32_t neighbor indices)
/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and uint32_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<float, uint32_t, half>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and uint32_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<half, uint32_t, half>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and uint32_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<int8_t, uint32_t, half>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and uint32_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<uint8_t, uint32_t, half>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// FP16-codebook VPQ index overloads (int64_t neighbor indices)
/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and int64_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<float, uint32_t, half>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and int64_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<half, uint32_t, half>& index,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and int64_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<int8_t, uint32_t, half>& index,
            raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Search ANN using the constructed index.
 *
 * See the [cagra::build](#cagra::build) documentation for a usage example.
 *
 * @param[in] res raft resources
 * @param[in] params configure the search
 * @param[in] index pre-built VPQ index with FP16 codebooks and int64_t
 * neighbor indices
 * @param[in] queries a device matrix view to a row-major matrix [n_queries, index.dim()]
 * @param[out] neighbors a device matrix view to the indices of the neighbors in the source dataset
 * [n_queries, k]
 * @param[out] distances a device matrix view to the distances to the selected neighbors [n_queries,
 * k]
 * @param[in] sample_filter an optional device filter function object that greenlights samples
 * for a given query. (none_sample_filter for no filtering).
 */
void search(raft::resources const& res,
            cuvs::neighbors::cagra::search_params const& params,
            const cuvs::neighbors::cagra::device_pq_index<uint8_t, uint32_t, half>& index,
            raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter =
              cuvs::neighbors::filtering::none_sample_filter{});

// TODO: Create an abstraction for multi-partition indices.
// Reference issue: https://github.com/NVIDIA/cuvs/issues/2281
/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<float, uint32_t>*>& indices,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<float, uint32_t>*>& indices,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<half, uint32_t>*>& indices,
  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<half, uint32_t>*>& indices,
  raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<int8_t, uint32_t>*>& indices,
  raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<int8_t, uint32_t>*>& indices,
  raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<uint8_t, uint32_t>*>& indices,
  raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @brief Search multiple CAGRA index partitions concurrently and return the global top-k per
 * query.
 *
 * For each query row in @p queries, the kernel searches all partitions in parallel into an
 * internal intermediate buffer, applies per-partition distance post-processing, runs a batched
 * top-k merge across partitions, and writes the final outputs. The call returns when all work
 * has been submitted to the stream associated with @p res (not necessarily completed); call
 * @c raft::resource::sync_stream on @p res to wait for completion.
 *
 * @note Calling this API with a single partition (@p indices of size 1) still exercises the
 * multi-partition implementation rather than the single-index search overloads above, and the
 * behaviors are not guaranteed to be equivalent.
 *
 * @note All index partitions must use the same distance metric and graph degree; partition sizes
 * may differ. Compressed (VPQ) datasets are not currently supported in multi-partition search, so
 * partitions must be built on in-memory strided datasets.
 *
 * @param[in]  res            raft resources
 * @param[in]  params         search parameters (shared across partitions)
 * @param[in]  indices        CAGRA index objects, one per partition
 * @param[in]  queries        queries matrix, shape [n_queries, dim]; searched against every
 *                            partition
 * @param[out] partition_ids  which partition each neighbor came from, shape [n_queries, k]
 * @param[out] neighbors      ordinal in the corresponding partition's dataset, shape
 *                            [n_queries, k]
 * @param[out] distances      post-processed distance for each (query, neighbor), shape
 *                            [n_queries, k]
 */
void search(
  raft::resources const& res,
  cuvs::neighbors::cagra::search_params const& params,
  const std::vector<const cuvs::neighbors::cagra::index<uint8_t, uint32_t>*>& indices,
  raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets = {});

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_serialize CAGRA serialize functions
 * @{
 */

/** Dataset storage kind recorded in a serialized CAGRA index. */
enum class serialized_dataset_kind : std::uint32_t {
  /** The serialized index does not contain a dataset payload. */
  none = 0,
  /** Device-resident dataset using CAGRA's padded row layout. */
  device_padded = 1,
  /** Device-resident dataset using its standard row layout. */
  device_standard = 2,
  /** Host-resident dataset using CAGRA's padded row layout. */
  host_padded = 3,
  /** Host-resident dataset using its standard row layout. */
  host_standard = 4,
};

/** Current experimental CAGRA serialization format version. */
inline constexpr int cagra_serialization_version = 6;

// Serialize and deserialize are overloaded for device/host and padded/standard dense indexes.
// They use the same strided dataset payload; the serialized dataset kind selects the matching
// owning dataset type during deserialization. To support a new dataset kind, add matching
// overloads here and a corresponding deserialize_<kind> in detail/dataset_serialize.hpp.

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, filename, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 *
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_padded_index<float>& index,
               bool include_dataset = true);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");

 * cuvs::neighbors::cagra::device_padded_index<float> index;
 * cuvs::neighbors::cagra::deserialize(handle, filename, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the file includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_padded_index<float>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>>* out_dataset = nullptr);

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_padded_index<float>& index,
               bool include_dataset = true);

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an input stream
 * std::istream is(std::cin.rdbuf());
 * cuvs::neighbors::cagra::device_padded_index<float> index;
 * cuvs::neighbors::cagra::deserialize(handle, is, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the stream includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_padded_index<float>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>>* out_dataset = nullptr);
/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, filename, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 *
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_padded_index<half>& index,
               bool include_dataset = true);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");

 * cuvs::neighbors::cagra::device_padded_index<half> index;
 * cuvs::neighbors::cagra::deserialize(handle, filename, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the file includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_padded_index<half>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<half, int64_t>>* out_dataset = nullptr);

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_padded_index<half>& index,
               bool include_dataset = true);

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an input stream
 * std::istream is(std::cin.rdbuf());
 * cuvs::neighbors::cagra::device_padded_index<half> index;
 * cuvs::neighbors::cagra::deserialize(handle, is, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the stream includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_padded_index<half>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<half, int64_t>>* out_dataset = nullptr);

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, filename, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
               bool include_dataset = true);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");

 * cuvs::neighbors::cagra::device_padded_index<int8_t> index;
 * cuvs::neighbors::cagra::deserialize(handle, filename, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the file includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_padded_index<int8_t>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
               bool include_dataset = true);

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an input stream
 * std::istream is(std::cin.rdbuf());
 * cuvs::neighbors::cagra::device_padded_index<int8_t> index;
 * cuvs::neighbors::cagra::deserialize(handle, is, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the stream includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_padded_index<int8_t>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);

/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, filename, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
               bool include_dataset = true);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");

 * cuvs::neighbors::cagra::device_padded_index<uint8_t> index;
 * cuvs::neighbors::cagra::deserialize(handle, filename, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the file includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_padded_index<uint8_t>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);

/**
 * Write the index to an output stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] include_dataset Whether or not to write out the dataset to the file.
 */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
               bool include_dataset = true);

/**
 * Load index from input stream
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an input stream
 * std::istream is(std::cin.rdbuf());
 * cuvs::neighbors::cagra::device_padded_index<uint8_t> index;
 * cuvs::neighbors::cagra::deserialize(handle, is, &index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] is input stream
 * @param[out] index the cagra index
 * @param[out] out_dataset if non-null, on success may be set to an owned deserialized dataset
 *            when the stream includes dataset data; may be left unchanged otherwise. Optional; pass
 *            nullptr to ignore.
 */
void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_padded_index<uint8_t>* index,
  std::unique_ptr<cuvs::neighbors::device_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_standard_index<float>& index,
               bool include_dataset = true);

void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_standard_index<float>* index,
  std::unique_ptr<cuvs::neighbors::device_standard_dataset<float, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_standard_index<float>& index,
               bool include_dataset = true);

void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_standard_index<float>* index,
  std::unique_ptr<cuvs::neighbors::device_standard_dataset<float, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_standard_index<half>& index,
               bool include_dataset = true);

void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::device_standard_index<half>* index,
  std::unique_ptr<cuvs::neighbors::device_standard_dataset<half, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_standard_index<half>& index,
               bool include_dataset = true);

void deserialize(
  raft::resources const& handle,
  std::istream& is,
  cuvs::neighbors::cagra::device_standard_index<half>* index,
  std::unique_ptr<cuvs::neighbors::device_standard_dataset<half, int64_t>>* out_dataset = nullptr);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_standard_index<int8_t>& index,
               bool include_dataset = true);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_standard_index<int8_t>* index,
                 std::unique_ptr<cuvs::neighbors::device_standard_dataset<int8_t, int64_t>>*
                   out_dataset = nullptr);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_standard_index<int8_t>& index,
               bool include_dataset = true);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_standard_index<int8_t>* index,
                 std::unique_ptr<cuvs::neighbors::device_standard_dataset<int8_t, int64_t>>*
                   out_dataset = nullptr);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_standard_index<uint8_t>& index,
               bool include_dataset = true);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_standard_index<uint8_t>* index,
                 std::unique_ptr<cuvs::neighbors::device_standard_dataset<uint8_t, int64_t>>*
                   out_dataset = nullptr);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_standard_index<uint8_t>& index,
               bool include_dataset = true);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_standard_index<uint8_t>* index,
                 std::unique_ptr<cuvs::neighbors::device_standard_dataset<uint8_t, int64_t>>*
                   out_dataset = nullptr);

/* FP16-codebook device_pq_index graph-only overloads (CAGRA-Q).
 *
 * These overloads persist the graph and index metadata, but not the attached PQ dataset. Attach a
 * compatible dataset with `update_dataset` after deserialization before searching.
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_pq_index<float>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_pq_index<float>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_pq_index<float>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_pq_index<float>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_pq_index<half>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_pq_index<half>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_pq_index<half>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_pq_index<half>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_pq_index<int8_t>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_pq_index<int8_t>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_pq_index<int8_t>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_pq_index<int8_t>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_pq_index<uint8_t>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_pq_index<uint8_t>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_pq_index<uint8_t>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_pq_index<uint8_t>* index);

/* device_bbq_index graph-only overloads (CAGRA + BBQ).
 *
 * These overloads persist the graph and index metadata, but not the attached BBQ dataset
 * Attach a compatible dataset with `update_dataset` after deserialization before searching.
 */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_bbq_index<float>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_bbq_index<float>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_bbq_index<float>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_bbq_index<float>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_bbq_index<half>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_bbq_index<half>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_bbq_index<half>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_bbq_index<half>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_bbq_index<int8_t>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_bbq_index<int8_t>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_bbq_index<int8_t>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_bbq_index<int8_t>* index);

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::device_bbq_index<uint8_t>& index);

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::cagra::device_bbq_index<uint8_t>* index);

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::device_bbq_index<uint8_t>& index);

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::cagra::device_bbq_index<uint8_t>* index);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_padded_index<float>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_padded_index<float>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_standard_index<float>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_standard_index<float>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_padded_index<half>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_padded_index<half>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_standard_index<half>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_standard_index<half>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
               bool include_dataset = true);

/** @copydoc serialize */
void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
               bool include_dataset = true);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_padded_index<float>* index,
  std::unique_ptr<cuvs::neighbors::host_padded_dataset<float, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_standard_index<float>* index,
  std::unique_ptr<cuvs::neighbors::host_standard_dataset<float, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_padded_index<half>* index,
  std::unique_ptr<cuvs::neighbors::host_padded_dataset<half, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_standard_index<half>* index,
  std::unique_ptr<cuvs::neighbors::host_standard_dataset<half, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_padded_index<int8_t>* index,
  std::unique_ptr<cuvs::neighbors::host_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_standard_index<int8_t>* index,
  std::unique_ptr<cuvs::neighbors::host_standard_dataset<int8_t, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_padded_index<uint8_t>* index,
  std::unique_ptr<cuvs::neighbors::host_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);

/** @copydoc deserialize */
void deserialize(
  raft::resources const& handle,
  const std::string& filename,
  cuvs::neighbors::cagra::host_standard_index<uint8_t>* index,
  std::unique_ptr<cuvs::neighbors::host_standard_dataset<uint8_t, int64_t>>* out_dataset = nullptr);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_padded_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Save a CAGRA build index in hnswlib base-layer-only serialized format
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, filename, index);
 * @endcode
 *
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_padded_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_padded_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Save a CAGRA build index in hnswlib base-layer-only serialized format
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, filename, index);
 * @endcode
 *
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_padded_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Save a CAGRA build index in hnswlib base-layer-only serialized format
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, filename, index);
 * @endcode
 *
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create an output stream
 * std::ostream os(std::cout.rdbuf());
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, os, index);
 * @endcode
 *
 * @param[in] handle the raft handle
 * @param[in] os output stream
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Save a CAGRA build index in hnswlib base-layer-only serialized format
 * NOTE: The saved index can only be read by the hnswlib wrapper in cuVS,
 *       as the serialization format is not compatible with the original hnswlib.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <raft/core/resources.hpp>
 * #include <cuvs/neighbors/cagra.hpp>
 *
 * raft::resources handle;
 *
 * // create a string with a filepath
 * std::string filename("/path/to/index");
 * // create an index with `auto index = cuvs::neighbors::cagra::build(...);`
 * cuvs::neighbors::cagra::serialize_to_hnswlib(handle, filename, index);
 * @endcode
 *
 *
 * @param[in] handle the raft handle
 * @param[in] filename the file name for saving the index
 * @param[in] index CAGRA index
 * @param[in] dataset [optional] host array that stores the dataset, required if the index
 *            does not contain the dataset.
 *
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_standard_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_standard_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_standard_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_standard_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_standard_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_standard_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::device_standard_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::device_standard_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream.
 * Requires `dataset` — host builds do not store vectors in the index.
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_padded_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_padded_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_padded_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_padded_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * Write the CAGRA built index as a base layer HNSW index to an output stream.
 * Requires `dataset` — host builds do not store vectors in the index.
 */
void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_standard_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_standard_index<float>& index,
  std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_standard_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_standard_index<half>& index,
  std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
  std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  std::ostream& os,
  const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

void serialize_to_hnswlib(
  raft::resources const& handle,
  const std::string& filename,
  const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
  std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
    std::nullopt);

/**
 * @}
 */

/**
 * @defgroup cagra_cpp_index_merge CAGRA index build functions
 * @{
 */

enum class merge_algo {
  /** Select Fastener when its complete preflight succeeds, otherwise preserve rebuild behavior. */
  AUTO,
  /** Require Fastener and reject unsupported configurations. */
  FASTENER,
  /** Concatenate datasets and rebuild the graph. */
  REBUILD,
};

/** C++ controls for physical CAGRA index merge. */
struct merge_params {
  merge_algo algo        = merge_algo::AUTO;
  uint32_t levels        = 2;
  uint32_t root_fanout   = 2;
  uint32_t lower_fanout  = 3;
  double leader_fraction = 0.02;
  uint32_t max_leaders   = 1024;
  uint32_t leaf_size     = 256;
  uint32_t leaf_degree   = 4;
};

/** @brief Merge multiple physical CAGRA indices into one.
 *
 * `merge_params` selects the algorithm and defaults to `merge_algo::AUTO`. AUTO runs Fastener only
 * after a non-mutating preflight validates every input and option; otherwise it calls the existing
 * rebuild implementation. It also rebuilds if Fastener fails, for lack of device memory or because
 * the input indices have too low a degree for `index_params::graph_degree`. REBUILD always
 * preserves every input dataset.
 *
 * Fastener supports unfiltered, uncompressed `float`, `half`, `int8_t`, and `uint8_t`
 * indices using L2Expanded and `uint32_t` graph IDs. Fastener uses `root_fanout` at the first
 * split and `lower_fanout` at every later split. Fanouts from 1 through 32, leader fractions in
 * (0, 1], leader caps through 8192, leaf sizes from 1 through 256, and leaf degrees from 1
 * through 8 are supported. The configured spill width times `leaf_degree` must not exceed 255.
 * `index_params::graph_degree` is the final output degree, unless an expected pass rate chooses
 * another one (see below).
 *
 * Fastener copies the input datasets into `merged_dataset` and never mutates the input indices.
 * The caller owns `merged_dataset` and must keep it alive for the lifetime of the returned index,
 * which holds only a view of it.
 *
 * With an `expected_pass_rate` in `params`, the degrees are chosen as in `build`. Without one, but
 * with one in every input index, the lowest of these counts as given, and a `graph_degree` of 64
 * becomes the graph degree of the input indices if that is the same for all of them. The returned
 * index keeps the rate.
 *
 * @note This API only supports physical merge (`merge_strategy = MERGE_STRATEGY_PHYSICAL`).
 * All input indices must use the same dataset layout (device padded or device standard), and must
 * share one row stride.
 *
 * @param[in] res RAFT resources used for the merge.
 * @param[in] params Parameters for the returned CAGRA index.
 * @param[in] indices CAGRA indices to merge.
 * @param[in] merged_dataset Caller-owned storage for the consolidated dataset. Must have one row
 * per retained vector after applying `row_filter`, and the same dimension and stride as the input
 * datasets.
 * @param[in] merge_params Parameters for the merge, including the algorithm selection.
 * @param[in] row_filter Optional row filter. Any filter selects rebuild in AUTO and is rejected by
 * explicit FASTENER.
 * @return The merged physical CAGRA index.
 */
auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_padded_index<float, uint32_t>*>& indices,
           cuvs::neighbors::device_padded_dataset_view<float, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {},
           const cuvs::neighbors::filtering::base_filter& row_filter =
             cuvs::neighbors::filtering::none_sample_filter{})
  -> cuvs::neighbors::cagra::device_padded_index<float, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_standard_index<float, uint32_t>*>& indices,
           cuvs::neighbors::device_standard_dataset_view<float, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {},
           const cuvs::neighbors::filtering::base_filter& row_filter =
             cuvs::neighbors::filtering::none_sample_filter{})
  -> cuvs::neighbors::cagra::device_standard_index<float, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_padded_index<half, uint32_t>*>& indices,
           cuvs::neighbors::device_padded_dataset_view<half, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {},
           const cuvs::neighbors::filtering::base_filter& row_filter =
             cuvs::neighbors::filtering::none_sample_filter{})
  -> cuvs::neighbors::cagra::device_padded_index<half, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_standard_index<half, uint32_t>*>& indices,
           cuvs::neighbors::device_standard_dataset_view<half, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {},
           const cuvs::neighbors::filtering::base_filter& row_filter =
             cuvs::neighbors::filtering::none_sample_filter{})
  -> cuvs::neighbors::cagra::device_standard_index<half, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>*>& indices,
           cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {},
           const cuvs::neighbors::filtering::base_filter& row_filter =
             cuvs::neighbors::filtering::none_sample_filter{})
  -> cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>*>& indices,
           cuvs::neighbors::device_standard_dataset_view<int8_t, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {},
           const cuvs::neighbors::filtering::base_filter& row_filter =
             cuvs::neighbors::filtering::none_sample_filter{})
  -> cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>*>& indices,
           cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {},
           const cuvs::neighbors::filtering::base_filter& row_filter =
             cuvs::neighbors::filtering::none_sample_filter{})
  -> cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>;

auto merge(raft::resources const& res,
           const cuvs::neighbors::cagra::index_params& params,
           std::vector<cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>*>& indices,
           cuvs::neighbors::device_standard_dataset_view<uint8_t, int64_t> merged_dataset,
           const cuvs::neighbors::cagra::merge_params& merge_params = {},
           const cuvs::neighbors::filtering::base_filter& row_filter =
             cuvs::neighbors::filtering::none_sample_filter{})
  -> cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>;

/**
 * @}
 */

/// \defgroup mg_cpp_index_build ANN MG index build

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a row-major matrix on host [n_rows, dim]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_standard_dataset_view<float, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a row-major matrix on host [n_rows, dim]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_standard_dataset_view<half, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a row-major matrix on host [n_rows, dim]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_standard_dataset_view<int8_t, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a row-major matrix on host [n_rows, dim]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_standard_dataset_view<uint8_t, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index from a padded host dataset (`float`).
 *
 * The index takes the padded row width (the row stride of `index_dataset`) as its dimension, so
 * the search queries must be this wide. The padding is zero and does not change the L2, inner
 * product and cosine distances, so zero-pad the queries to the index dimension.
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a padded row-major matrix on host [n_rows, row stride]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_padded_dataset_view<float, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index from a padded host dataset (`half`).
 *
 * The index takes the padded row width (the row stride of `index_dataset`) as its dimension, so
 * the search queries must be this wide. The padding is zero and does not change the L2, inner
 * product and cosine distances, so zero-pad the queries to the index dimension.
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a padded row-major matrix on host [n_rows, row stride]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_padded_dataset_view<half, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index from a padded host dataset (`int8_t`).
 *
 * The index takes the padded row width (the row stride of `index_dataset`) as its dimension, so
 * the search queries must be this wide. The padding is zero and does not change the L2, inner
 * product and cosine distances, so zero-pad the queries to the index dimension.
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a padded row-major matrix on host [n_rows, row stride]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_padded_dataset_view<int8_t, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>;

/// \ingroup mg_cpp_index_build
/**
 * @brief Builds a multi-GPU index from a padded host dataset (`uint8_t`).
 *
 * The index takes the padded row width (the row stride of `index_dataset`) as its dimension, so
 * the search queries must be this wide. The padding is zero and does not change the L2, inner
 * product and cosine distances, so zero-pad the queries to the index dimension.
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index_params configure the index building
 * @param[in] index_dataset a padded row-major matrix on host [n_rows, row stride]
 *
 * @return the constructed CAGRA MG index
 */
auto build(const raft::resources& clique,
           const cuvs::neighbors::mg_index_params<cagra::index_params>& index_params,
           cuvs::neighbors::host_padded_dataset_view<uint8_t, int64_t> index_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>;

/**
 * @brief Consume a standard MG CAGRA index and attach a padded dataset for search.
 *
 * This moves each rank-local CAGRA graph into the returned padded MG index.
 */
auto update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>&& idx,
  cuvs::neighbors::device_padded_dataset_view<float, int64_t> padded_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>;

auto update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>&& idx,
  cuvs::neighbors::device_padded_dataset_view<half, int64_t> padded_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>;

auto update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&& idx,
  cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> padded_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>;

auto update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>&&
    idx,
  cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> padded_dataset)
  -> cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>;

/**
 * @brief Update an existing padded MG CAGRA index with a padded dataset of the same layout.
 */
void update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>& idx,
  cuvs::neighbors::device_padded_dataset_view<float, int64_t> padded_dataset);

void update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>& idx,
  cuvs::neighbors::device_padded_dataset_view<half, int64_t> padded_dataset);

void update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>& idx,
  cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> padded_dataset);

void update_dataset(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>& idx,
  cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> padded_dataset);

/// \defgroup mg_cpp_index_extend ANN MG index extend

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>& index,
  cuvs::neighbors::host_padded_dataset_view<float, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>& index,
  cuvs::neighbors::host_standard_dataset_view<float, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>& index,
  cuvs::neighbors::host_padded_dataset_view<half, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/** @copydoc extend */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>& index,
  cuvs::neighbors::host_standard_dataset_view<half, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>& index,
  cuvs::neighbors::host_padded_dataset_view<int8_t, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/** @copydoc extend */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  cuvs::neighbors::host_standard_dataset_view<int8_t, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \ingroup mg_cpp_index_extend
/**
 * @brief Extends a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::cagra::extend(clique, index, new_vectors, std::nullopt);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] new_vectors host dataset view [n_rows, dim]
 * @param[in] new_indices optional vector on host [n_rows],
 * `std::nullopt` means default continuous range `[0...n_rows)`
 *
 */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  cuvs::neighbors::host_padded_dataset_view<uint8_t, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/** @copydoc extend */
void extend(
  const raft::resources& clique,
  cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  cuvs::neighbors::host_standard_dataset_view<uint8_t, int64_t> new_vectors,
  std::optional<raft::host_vector_view<const uint32_t, int64_t>> new_indices);

/// \defgroup mg_cpp_index_search ANN MG index search

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const float, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const float, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const half, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const half, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const int8_t, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const int8_t, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const uint8_t, int64_t, row_major> queries,
  raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(const raft::resources& clique,
            const cuvs::neighbors::
              mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>& index,
            const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
            raft::host_matrix_view<const uint8_t, int64_t, row_major> queries,
            raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,
            raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const float, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const float, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const half, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const half, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const int8_t, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const int8_t, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/// \ingroup mg_cpp_index_search
/**
 * @brief Searches a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * cuvs::neighbors::mg_search_params<cagra::search_params> search_params;
 * cuvs::neighbors::cagra::search(clique, index, search_params, queries, neighbors,
 * distances);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] search_params configure the index search
 * @param[in] queries a row-major matrix on host [n_rows, dim]
 * @param[out] neighbors a row-major matrix on host [n_rows, n_neighbors]
 * @param[out] distances a row-major matrix on host [n_rows, n_neighbors]
 *
 */
void search(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
  raft::host_matrix_view<const uint8_t, int64_t, row_major> queries,
  raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
  raft::host_matrix_view<float, int64_t, row_major> distances);

/** @copydoc search */
void search(const raft::resources& clique,
            const cuvs::neighbors::
              mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>& index,
            const cuvs::neighbors::mg_search_params<cagra::search_params>& search_params,
            raft::host_matrix_view<const uint8_t, int64_t, row_major> queries,
            raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,
            raft::host_matrix_view<float, int64_t, row_major> distances);

/// \defgroup mg_cpp_serialize ANN MG index serialization

/// \ingroup mg_cpp_serialize
/**
 * @brief Serializes a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] filename path to the file to be serialized
 *
 */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>&
    index,
  const std::string& filename);

/** @copydoc serialize */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>&
    index,
  const std::string& filename);

/// \ingroup mg_cpp_serialize
/**
 * @brief Serializes a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] filename path to the file to be serialized
 *
 */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>&
    index,
  const std::string& filename);

/** @copydoc serialize */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>&
    index,
  const std::string& filename);

/// \ingroup mg_cpp_serialize
/**
 * @brief Serializes a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] filename path to the file to be serialized
 *
 */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const std::string& filename);

/** @copydoc serialize */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>&
    index,
  const std::string& filename);

/// \ingroup mg_cpp_serialize
/**
 * @brief Serializes a multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] index the pre-built index
 * @param[in] filename path to the file to be serialized
 *
 */
void serialize(
  const raft::resources& clique,
  const cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>&
    index,
  const std::string& filename);

/** @copydoc serialize */
void serialize(const raft::resources& clique,
               const cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>,
                                               uint8_t,
                                               uint32_t>& index,
               const std::string& filename);

/// \defgroup mg_cpp_deserialize ANN MG index deserialization

/// \ingroup mg_cpp_deserialize
/**
 * @brief Deserializes a CAGRA multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::mg_index_params<cagra::index_params> index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "mg_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, index, filename);
 * cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>
 *   new_index(clique, REPLICATED);
 * cuvs::neighbors::cagra::deserialize(clique, filename, &new_index);
 *
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] filename path to the file to be deserialized
 *
 */
void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>* index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>*
    index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>*
    index);

void deserialize(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>*
    index);

/// \defgroup mg_cpp_distribute ANN MG local index distribution

/// \ingroup mg_cpp_distribute
/**
 * @brief Replicates a locally built and serialized CAGRA index to all GPUs to form a distributed
 * multi-GPU index
 *
 * Usage example:
 * @code{.cpp}
 * raft::device_resources_snmg clique;
 * cuvs::neighbors::cagra::index_params index_params;
 * auto index = cuvs::neighbors::cagra::build(clique, index_params, index_dataset);
 * const std::string filename = "local_index.cuvs";
 * cuvs::neighbors::cagra::serialize(clique, filename, index);
 * cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>
 *   distributed_index(clique, REPLICATED);
 * cuvs::neighbors::cagra::distribute(clique, filename, &distributed_index);
 *
 * @endcode
 *
 * @param[in] clique a `raft::resources` object specifying the NCCL clique configuration
 * @param[in] filename path to the file to be deserialized : a local index
 *
 */
void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<float, uint32_t>, float, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<float, uint32_t>, float, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<half, uint32_t>, half, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<half, uint32_t>, half, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<int8_t, uint32_t>, int8_t, uint32_t>* index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<int8_t, uint32_t>, int8_t, uint32_t>*
    index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_padded_index<uint8_t, uint32_t>, uint8_t, uint32_t>*
    index);

void distribute(
  const raft::resources& clique,
  const std::string& filename,
  cuvs::neighbors::mg_index<cagra::device_standard_index<uint8_t, uint32_t>, uint8_t, uint32_t>*
    index);

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // raft::host_matrix_view<const float, int64_t, raft::row_major> dataset;
 *   auto metric       = cuvs::distance::DistanceType::L2Expanded;
 *   auto build_params = cagra::graph_build_params::ivf_pq_params(dataset.extents(), metric);
 *   auto knn_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 64);
 *   cagra::helpers::optimize(res, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto dataset_view = make_host_standard_dataset_view(dataset);
 *   auto index = cagra::host_standard_index<float, uint32_t>(
 *     res, metric, dataset_view, raft::make_const_mdspan(optimized_graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params ivf-pq parameters for graph build
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     cuvs::neighbors::cagra::graph_build_params::ivf_pq_params build_params);

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // raft::host_matrix_view<const half, int64_t, raft::row_major> dataset;
 *   auto metric       = cuvs::distance::DistanceType::L2Expanded;
 *   auto build_params = cagra::graph_build_params::ivf_pq_params(dataset.extents(), metric);
 *   auto knn_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 64);
 *   cagra::helpers::optimize(res, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto dataset_view = make_host_standard_dataset_view(dataset);
 *   auto index = cagra::host_standard_index<half, uint32_t>(
 *     res, metric, dataset_view, raft::make_const_mdspan(optimized_graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params ivf-pq parameters for graph build
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     cuvs::neighbors::cagra::graph_build_params::ivf_pq_params build_params);

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // raft::host_matrix_view<const int8_t, int64_t, raft::row_major> dataset;
 *   auto metric       = cuvs::distance::DistanceType::L2Expanded;
 *   auto build_params = cagra::graph_build_params::ivf_pq_params(dataset.extents(), metric);
 *   auto knn_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 64);
 *   cagra::helpers::optimize(res, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto dataset_view = make_host_standard_dataset_view(dataset);
 *   auto index = cagra::host_standard_index<int8_t, uint32_t>(
 *     res, metric, dataset_view, raft::make_const_mdspan(optimized_graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params ivf-pq parameters for graph build
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     cuvs::neighbors::cagra::graph_build_params::ivf_pq_params build_params);

/**
 * @brief Build a kNN graph using IVF-PQ.
 *
 * The kNN graph is the first building block for CAGRA index.
 *
 * The output is a dense matrix that stores the neighbor indices for each point in the dataset.
 * Each point has the same number of neighbors.
 *
 * See [cagra::build](#cagra::build) for an alternative method.
 *
 * The following distance metrics are supported:
 * - L2Expanded
 * - InnerProduct
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   // raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> dataset;
 *   auto metric       = cuvs::distance::DistanceType::L2Expanded;
 *   auto build_params = cagra::graph_build_params::ivf_pq_params(dataset.extents(), metric);
 *   auto knn_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 128);
 *   // create knn graph
 *   cagra::build_knn_graph(res, dataset, knn_graph.view(), build_params);
 *   auto optimized_graph = raft::make_host_matrix<uint32_t, int64_t>(dataset.extent(0), 64);
 *   cagra::helpers::optimize(res, knn_graph.view(), optimized_graph.view());
 *   // Construct an index from dataset and optimized knn_graph
 *   auto dataset_view = make_host_standard_dataset_view(dataset);
 *   auto index = cagra::host_standard_index<uint8_t, uint32_t>(
 *     res, metric, dataset_view, raft::make_const_mdspan(optimized_graph.view()));
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] dataset a matrix view (host or device) to a row-major matrix [n_rows, dim]
 * @param[out] knn_graph a host matrix view to store the output knn graph [n_rows, graph_degree]
 * @param[in] build_params ivf-pq parameters for graph build
 */
void build_knn_graph(raft::resources const& res,
                     raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
                     raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
                     cuvs::neighbors::cagra::graph_build_params::ivf_pq_params build_params);

namespace detail {

/**
 * @brief Internal helper to transfer ACE disk FDs between CAGRA indexes.
 *
 * @internal
 */
struct fd_transfer {
  template <typename T,
            typename IdxT,
            cuvs::neighbors::ann_dataset_view SrcDatasetViewT,
            cuvs::neighbors::ann_dataset_view DstDatasetViewT>
  static inline void steal_disk_fds_to(raft::resources const& res,
                                       index<T, IdxT, SrcDatasetViewT>& src,
                                       index<T, IdxT, DstDatasetViewT>& dst)
  {
    if (src.dataset_fd().has_value()) {
      dst.update_dataset(res, std::move(*src.steal_dataset_fd_()));
    }
    if (src.graph_fd().has_value()) { dst.update_graph(res, std::move(*src.steal_graph_fd_())); }
    if (src.mapping_fd().has_value()) {
      dst.update_mapping(res, std::move(*src.steal_mapping_fd_()));
    }
  }
};

}  // namespace detail

/**
 * @brief Convert a standard-device index into a padded-device index and attach padded dataset.
 *
 * CAGRA search requires padded device layout. This helper copies graph/source-indices from
 * `standard_idx` into a new `device_padded_index` and attaches `padded_dataset`.
 *
 * @param[in] res             RAFT resources
 * @param[in] standard_idx    index returned by `build` with a standard device dataset view
 * @param[in] padded_dataset  device padded dataset view (caller owns underlying memory)
 * @return device padded index with graph and dataset ready for search
 */
template <typename T, typename IdxT>
auto convert_standard_to_padded_index(
  raft::resources const& res,
  index<T, IdxT, cuvs::neighbors::device_standard_dataset_view<T, int64_t>> const& standard_idx,
  cuvs::neighbors::device_padded_dataset_view<T, int64_t> padded_dataset)
  -> device_padded_index<T, IdxT>
{
  RAFT_EXPECTS(padded_dataset.n_rows() == standard_idx.size(),
               "Padded dataset row count must match the index size");

  using GraphIndexType =
    typename index<T, IdxT, cuvs::neighbors::device_standard_dataset_view<T, int64_t>>::
      graph_index_type;
  auto graph_host = raft::make_host_matrix<GraphIndexType, int64_t>(standard_idx.graph().extent(0),
                                                                    standard_idx.graph().extent(1));
  if (standard_idx.graph().size() > 0) {
    raft::copy(graph_host.data_handle(),
               standard_idx.graph().data_handle(),
               standard_idx.graph().size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }
  device_padded_index<T, IdxT> out(
    res, standard_idx.metric(), padded_dataset, raft::make_const_mdspan(graph_host.view()));
  if (standard_idx.source_indices().has_value()) {
    out.update_source_indices(res, standard_idx.source_indices().value());
  }
  out.update_expected_pass_rate(standard_idx.expected_pass_rate());
  return out;
}

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, host_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_standard_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, host_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_standard_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_standard_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_standard_dataset_view<half, int64_t>>&& cagra_index,
                    device_standard_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_standard_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_standard_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_standard_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, host_padded_dataset_view<float, int64_t>>&& cagra_index,
                    device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_padded_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_padded_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_padded_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<half, uint32_t, device_standard_dataset_view<half, int64_t>>&& cagra_index,
  device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_standard_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_standard_dataset_view<float, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<half, uint32_t, device_standard_dataset_view<half, int64_t>>&& cagra_index,
  device_standard_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_standard_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_standard_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_standard_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_padded_dataset_view<float, int64_t>>&& cagra_index,
  device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_padded_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, host_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_standard_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, host_padded_dataset_view<float, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, host_padded_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, host_padded_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, host_padded_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_standard_dataset_view<float, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<half, uint32_t, device_standard_dataset_view<half, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_standard_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_standard_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<float, uint32_t, device_padded_dataset_view<float, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_padded_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;
auto update_dataset(raft::resources const& res,
                    index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, device_bbq_dataset_view<float, int64_t>>&& cagra_index,
                    device_padded_dataset_view<float, int64_t> dataset)
  -> index<float, uint32_t, device_padded_dataset_view<float, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_bbq_dataset_view<half, int64_t>>&& cagra_index,
                    device_padded_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_padded_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<int8_t, uint32_t, device_bbq_dataset_view<int8_t, int64_t>>&& cagra_index,
                    device_padded_dataset_view<int8_t, int64_t> dataset)
  -> index<int8_t, uint32_t, device_padded_dataset_view<int8_t, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_bbq_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_padded_dataset_view<uint8_t, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_padded_dataset_view<uint8_t, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<float, uint32_t, device_bbq_dataset_view<float, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<half, uint32_t, device_bbq_dataset_view<half, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<half, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(raft::resources const& res,
                    index<int8_t, uint32_t, device_bbq_dataset_view<int8_t, int64_t>>&& cagra_index,
                    device_vpq_dataset_view<half, int64_t> dataset)
  -> index<int8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

auto update_dataset(
  raft::resources const& res,
  index<uint8_t, uint32_t, device_bbq_dataset_view<uint8_t, int64_t>>&& cagra_index,
  device_vpq_dataset_view<half, int64_t> dataset)
  -> index<uint8_t, uint32_t, device_vpq_dataset_view<half, int64_t>>;

}  // namespace cagra
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace cagra {
namespace helpers {

/** Calculates the workspace for graph optimization
 *
 * @param[in] n_rows number of rows in the dataset (or number of points in the graph)
 * @param[in] graph_degree degree of the output graph
 * @param[in] intermediate_graph_degree degree of the input graph for the optimization process
 * @param[in] index_size
 * @param[in] mst_optimize whether to use MST optimization
 * @return tuple of [host_size, device_size, host_fixed_size, device_fixed_size] memory sizes in
 * bytes
 */
std::tuple<size_t, size_t, size_t, size_t> optimize_workspace_size(size_t n_rows,
                                                                   size_t graph_degree,
                                                                   size_t intermediate_degree,
                                                                   size_t index_size,
                                                                   bool mst_optimize = false);

/**
 * Calculate memory usage of CAGRA build.
 *
 * @param[in] res raft resource
 * @param[in] dataset shape of the dataset
 * @param[in] dtype element type of the dataset
 *            (e.g. `CUDA_R_32F`, `CUDA_R_16F`, `CUDA_R_8I`, `CUDA_R_8U`)
 * @param[in] cparams CAGRA index building parameters
 *
 * @return pair of [host_size, device_size] memory sizes in bytes
 */
std::pair<size_t, size_t> cagra_build_mem_usage(raft::resources const& res,
                                                raft::matrix_extent<int64_t> dataset,
                                                cudaDataType_t dtype,
                                                cuvs::neighbors::cagra::index_params cparams);

/**
 * @brief Optimize a KNN graph into a CAGRA graph.
 *
 * This function optimizes a host-side k-NN graph to create a CAGRA graph.
 * The input/output graphs must be on host memory.
 *
 * Usage example:
 * @code{.cpp}
 *   raft::resources res;
 *   auto h_knn = raft::make_host_matrix<uint32_t, int64_t>(N, K_in);
 *   // Fill h_knn with KNN graph
 *   auto h_out = raft::make_host_matrix<uint32_t, int64_t>(N, K_out);
 *   cuvs::neighbors::cagra::helpers::optimize(res, h_knn.view(), h_out.view());
 * @endcode
 *
 * @param[in] handle RAFT resources
 * @param[in] knn_graph Input KNN graph on host [n_rows, k_in]
 * @param[out] new_graph Output CAGRA graph on host [n_rows, k_out]
 * @param[in] guarantee_connectivity Run the MST pass so the pruned graph is guaranteed
 *            to be connected
 */
void optimize(raft::resources const& handle,
              raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
              raft::host_matrix_view<uint32_t, int64_t, raft::row_major> new_graph,
              bool guarantee_connectivity = false);

/**
 * @brief Optimize a KNN graph into a CAGRA graph.
 *
 * This function optimizes a device-side k-NN graph to create a CAGRA graph.
 * The input/output graphs must be on device memory.
 *
 * Usage example:
 * @code{.cpp}
 *   raft::resources res;
 *   auto d_knn = raft::make_device_matrix<uint32_t, int64_t>(res, N, K_in);
 *   // Fill d_knn with the KNN graph
 *   auto d_out = raft::make_device_matrix<uint32_t, int64_t>(res, N, K_out);
 *   cuvs::neighbors::cagra::helpers::optimize(res, d_knn.view(), d_out.view());
 * @endcode
 *
 * @param[in] handle RAFT resources
 * @param[in] knn_graph Input KNN graph on device [n_rows, k_in]
 * @param[out] new_graph Output CAGRA graph on device [n_rows, k_out]
 * @param[in] guarantee_connectivity Run the MST pass so the pruned graph is guaranteed
 *            to be connected
 */
void optimize(raft::resources const& handle,
              raft::device_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
              raft::device_matrix_view<uint32_t, int64_t, raft::row_major> new_graph,
              bool guarantee_connectivity = false);

}  // namespace helpers
}  // namespace cagra
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
