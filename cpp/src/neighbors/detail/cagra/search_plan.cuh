/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

#include "hashmap.hpp"
#include "search_multi_cta_min_k.hpp"
#include "search_multi_cta_min_k_device.hpp"
#include "search_multi_cta_small_launch.hpp"
#include "search_multi_cta_traversed_nodes.hpp"

#include <cuda/stream>
#include <cuvs/neighbors/common.hpp>
#include <neighbors/detail/cagra/compute_distance-ext.cuh>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
// #include "topk_for_cagra/topk.h"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resources.hpp>

#include <cuvs/distance/distance.hpp>

#include <cuvs/neighbors/cagra.hpp>
#include <raft/util/pow2_utils.cuh>

#include <algorithm>
#include <cmath>
#include <optional>
#include <tuple>
#include <variant>

namespace cuvs::neighbors::cagra::detail {

/**
 * A lightweight version of rmm::device_uvector.
 * This version avoids calling cudaSetDevice / cudaGetDevice, and therefore it is required that
 * the current cuda device does not change during the lifetime of this object. This is expected
 * to be useful in multi-threaded scenarios where we want to minimize overhead due to
 * thread sincronization during cuda API calls.
 * If the size stays at zero, this struct never calls any CUDA driver / RAFT resource functions.
 */
template <typename T>
struct lightweight_uvector {
 private:
  using raft_res_type            = const raft::resources*;
  using rmm_res_type             = std::tuple<rmm::device_async_resource_ref, cuda::stream_ref>;
  static constexpr size_t kAlign = 256;

  std::variant<raft_res_type, rmm_res_type> res_;
  T* ptr_;
  size_t size_;

 public:
  explicit lightweight_uvector(const raft::resources& res) : res_(&res), ptr_{nullptr}, size_{0} {}

  [[nodiscard]] auto data() noexcept -> T* { return ptr_; }
  [[nodiscard]] auto data() const noexcept -> const T* { return ptr_; }
  [[nodiscard]] auto size() const noexcept -> size_t { return size_; }

  void resize(size_t new_size)
  {
    if (new_size == size_) { return; }
    if (std::holds_alternative<raft_res_type>(res_)) {
      auto& h = std::get<raft_res_type>(res_);
      res_    = rmm_res_type{raft::resource::get_workspace_resource_ref(*h),
                          raft::resource::get_cuda_stream(*h)};
    }
    auto& [r, s] = std::get<rmm_res_type>(res_);
    T* new_ptr   = nullptr;
    if (new_size > 0) {
      new_ptr = reinterpret_cast<T*>(r.allocate(s, new_size * sizeof(T), kAlign));
    }
    auto copy_size = std::min(size_, new_size);
    if (copy_size > 0) {
      cudaMemcpyAsync(new_ptr, ptr_, copy_size * sizeof(T), cudaMemcpyDefault, s.get());
    }
    if (size_ > 0) { r.deallocate(s, ptr_, size_ * sizeof(T), kAlign); }
    ptr_  = new_ptr;
    size_ = new_size;
  }

  void resize(size_t new_size, cuda::stream_ref stream)
  {
    if (new_size == size_) { return; }
    if (std::holds_alternative<raft_res_type>(res_)) {
      auto& h = std::get<raft_res_type>(res_);
      res_    = rmm_res_type{raft::resource::get_workspace_resource_ref(*h), stream};
    } else {
      std::get<cuda::stream_ref>(std::get<rmm_res_type>(res_)) = stream;
    }
    resize(new_size);
  }

  ~lightweight_uvector() noexcept
  {
    if (size_ > 0) {
      auto& [r, s] = std::get<rmm_res_type>(res_);
      r.deallocate(s, ptr_, size_ * sizeof(T), kAlign);
    }
  }
};

/**
 * What is wrong with those parameters whose valid values are the same for every search, or an empty
 * string. search_plan_impl::check_params() checks the others.
 */
inline std::string invalid_params(const search_params& params)
{
  std::string error_message = "";
  if (params.thread_block_size != 0 && params.thread_block_size != 64 &&
      params.thread_block_size != 128 && params.thread_block_size != 256 &&
      params.thread_block_size != 512 && params.thread_block_size != 1024) {
    error_message += "`thread_block_size` must be 0, 64, 128, 256 or 512. " +
                     std::to_string(params.thread_block_size) + " has been given.";
  }
  if (std::isnan(params.two_hop_stone_gate)) {
    // 0: automatic, above 0: the gate, below 0: no stepping stones.
    error_message += "`two_hop_stone_gate` must be a number, not NaN.";
  }
  if (params.hashmap_min_bitlen > 20) {
    error_message += "`hashmap_min_bitlen` must be equal to or smaller than 20. " +
                     std::to_string(params.hashmap_min_bitlen) + " has been given.";
  }
  if (params.hashmap_max_fill_rate < 0.1 || params.hashmap_max_fill_rate >= 0.9) {
    error_message +=
      "`hashmap_max_fill_rate` must be equal to or greater than 0.1 and smaller than 0.9. " +
      std::to_string(params.hashmap_max_fill_rate) + " has been given.";
  }
  return error_message;
}

struct search_plan_impl_base : public search_params {
  int64_t dataset_size;
  int64_t dim;
  int64_t graph_degree;
  uint32_t topk;
  search_plan_impl_base(
    search_params params, int64_t dim, int64_t dataset_size, int64_t graph_degree, uint32_t topk)
    : search_params(params),
      dim(dim),
      dataset_size(dataset_size),
      graph_degree(graph_degree),
      topk(topk)
  {
    if (persistent) {
      if (algo == search_algo::AUTO) {
        algo = search_algo::SINGLE_CTA;
        RAFT_LOG_DEBUG("Auto strategy: persistent enabled, selecting single-cta");
      } else if (algo != search_algo::SINGLE_CTA) {
        RAFT_LOG_WARN(
          "CAGRA persistent kernel is only supported with SINGLE_CTA search (algo=%d); "
          "persistent will have no effect",
          static_cast<int>(algo));
      }
    } else if (algo == search_algo::AUTO) {
      const size_t num_sm = raft::getMultiProcessorCount();
      // Only MULTI_CTA has the kernel of search_params::min_k.
      if (min_k == 0 && itopk_size <= 512 && search_params::max_queries >= num_sm * 2lu) {
        algo = search_algo::SINGLE_CTA;
        RAFT_LOG_DEBUG("Auto strategy: selecting single-cta");
      } else {
        algo = search_algo::MULTI_CTA;
        RAFT_LOG_DEBUG("Auto strategy: selecting multi-cta");
      }
    }
  }
};

template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SAMPLE_FILTER_T,
          typename SourceIndexT = IndexT,
          typename OutputIndexT = SourceIndexT>
struct search_plan_impl : public search_plan_impl_base {
  using DATA_T     = DataT;
  using INDEX_T    = IndexT;
  using DISTANCE_T = DistanceT;

  int64_t hash_bitlen;

  size_t small_hash_bitlen;
  size_t small_hash_reset_interval;
  size_t hashmap_size;  // number of entries of the hash tables of max_queries queries
  uint32_t result_buffer_size;

  uint32_t smem_size;
  uint32_t num_seeds;

  // With search_params::min_k: the plan of the launch (see search_multi_cta_min_k.hpp), and the
  // number of elements from one query to the next.
  multi_cta_search::min_k_plan min_k_launch;
  uint32_t query_row_stride;

  lightweight_uvector<INDEX_T> hashmap;
  lightweight_uvector<uint32_t> num_executed_iterations;  // device or managed?
  lightweight_uvector<INDEX_T> dev_seed;
  dataset_descriptor_host<DataT, IndexT, DistanceT> dataset_desc;

  search_plan_impl(raft::resources const& res,
                   search_params params,
                   const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
                   int64_t dim,
                   int64_t dataset_size,
                   int64_t graph_degree,
                   uint32_t topk)
    : search_plan_impl_base(params, dim, dataset_size, graph_degree, topk),
      hashmap(res),
      num_executed_iterations(res),
      dev_seed(res),
      num_seeds(0),
      query_row_stride(static_cast<uint32_t>(dim)),
      dataset_desc(dataset_desc)
  {
    adjust_search_params(res);
    check_params();
    calc_hashmap_params(res);
    if (!persistent) {  // Persistent kernel does not provide this functionality
      num_executed_iterations.resize(max_queries, raft::resource::get_cuda_stream(res));
    }
    RAFT_LOG_DEBUG("# algo = %d", static_cast<int>(algo));
  }

  virtual ~search_plan_impl() {}

  virtual void operator()(
    raft::resources const& res,
    raft::device_matrix_view<const INDEX_T, int64_t, raft::row_major> graph,
    std::optional<raft::device_vector_view<const SourceIndexT, int64_t>> source_indices,
    OutputIndexT* const result_indices_ptr,  // [num_queries, topk]
    DISTANCE_T* const result_distances_ptr,  // [num_queries, topk]
    const DATA_T* const queries_ptr,         // [num_queries, dataset_dim]
    const std::uint32_t num_queries,
    const INDEX_T* dev_seed_ptr,                   // [num_queries, num_seeds]
    std::uint32_t* const num_executed_iterations,  // [num_queries]
    uint32_t topk,
    SAMPLE_FILTER_T sample_filter) {};

  void adjust_search_params(raft::resources const& res)
  {
    if (use_min_k_plan()) {
      // calc_hashmap_params() plans the launch. itopk_size has no part in it.
      team_size = dataset_desc.team_size;
      return;
    }
    // Increase itopk_size to compensate for the filtered-out nodes in the itopk list. Not needed
    // for PASSING_TWO_HOP, whose itopk list only holds nodes that pass the filter.
    if (algo == search_algo::MULTI_CTA &&
        filter_expansion != filter_expansion_mode::PASSING_TWO_HOP &&
        (0.0 < filtering_rate && filtering_rate < 1.0)) {
      size_t adjusted_itopk_size =
        (size_t)((float)topk / (1.0 - filtering_rate) +
                 (float)(itopk_size - topk) / std::sqrt(1.0 - filtering_rate));
      if (adjusted_itopk_size % 32) { adjusted_itopk_size += 32 - (adjusted_itopk_size % 32); }
      if (itopk_size < adjusted_itopk_size) {
        RAFT_LOG_DEBUG(
          "# internal_topk is increased from %lu to %lu, considering fintering rate %f.",
          itopk_size,
          adjusted_itopk_size,
          filtering_rate);
        itopk_size = adjusted_itopk_size;
      }
    }
    uint32_t _max_iterations = max_iterations;
    if (max_iterations == 0) {
      if (algo == search_algo::MULTI_CTA) {
        constexpr size_t mc_itopk_size  = 32;
        const size_t minimum_depth      = 16;
        const auto effective_itopk_size = raft::ceildiv(itopk_size, mc_itopk_size) * mc_itopk_size;
        // In multi-CTA algo, search_width and itopk are both knobs on num_ctas
        const auto num_ctas = max(search_width, raft::ceildiv(effective_itopk_size, mc_itopk_size));

        // Shrink max_iterations when num_ctas is large. In multi-CTA algo, larger num_ctas implies
        // both more width and depth
        _max_iterations = minimum_depth + raft::ceildiv(mc_itopk_size - minimum_depth, num_ctas);
        // Compensate for the difficult case of large topk
        _max_iterations += raft::ceildiv(static_cast<size_t>(topk), mc_itopk_size);
        // Without a top-k selection, topk is the number of result slots, so the terms above would
        // give one iteration per thread block. All slots are returned, so what counts is that every
        // thread block completes its own list: one iteration for each of its nodes as the parent,
        // whatever the number of thread blocks. A walk ends by itself when no parent is left, and
        // more iterations add little recall to a search with hundreds of thread blocks.
        if (!select_topk) { _max_iterations = mc_itopk_size; }
      } else {
        _max_iterations = itopk_size / search_width;
      }
      int64_t num_reachable_nodes = 1;
      while (num_reachable_nodes < dataset_size) {
        num_reachable_nodes *= max((int64_t)2, graph_degree / 2);
        _max_iterations += 1;
      }
      // A small launch, such as one query per call, leaves most multiprocessors idle, and its time
      // is the number of iterations. With search_params::two_hop_low_latency it gets more thread
      // blocks, through a larger itopk_size, and fewer iterations (widen_small_launch). The launch
      // is taken to be max_queries queries, the batch size that the buffers of the plan are
      // allocated for, so a caller that sets a large max_queries keeps buffers of the size it had.
      // Not without a top-k selection, where the thread blocks are the columns of the output, not
      // with a given min_iterations, which replaces the automatic number of iterations below, and
      // not with a given thread_block_size above 512, of which a multiprocessor runs only one at a
      // time. An itopk_size below k is not widened either: it stays an error (check()), as in a
      // batch.
      if (use_low_latency_plan() && select_topk && min_iterations == 0 &&
          thread_block_size <= multi_cta_search::kSmallLaunchBlockSize) {
        constexpr uint64_t mc_itopk_size = 32;
        const uint64_t num_ctas =
          std::max<uint64_t>(search_width, raft::ceildiv<uint64_t>(itopk_size, mc_itopk_size));
        const auto wide = multi_cta_search::widen_small_launch(
          max_queries,
          num_ctas,
          _max_iterations,
          static_cast<uint32_t>(raft::resource::get_device_properties(res).multiProcessorCount),
          static_cast<uint64_t>(dataset_size),
          static_cast<uint64_t>(graph_degree));
        if (wide.num_cta_per_query > num_ctas && num_ctas * mc_itopk_size >= topk) {
          RAFT_LOG_DEBUG(
            "# small launch: %lu thread blocks and %lu iterations instead of %lu and %u.",
            static_cast<unsigned long>(wide.num_cta_per_query),
            static_cast<unsigned long>(wide.max_iterations),
            static_cast<unsigned long>(num_ctas),
            _max_iterations);
          itopk_size      = wide.num_cta_per_query * mc_itopk_size;
          _max_iterations = static_cast<uint32_t>(wide.max_iterations);
        }
      }
    }
    if (max_iterations < min_iterations) { _max_iterations = min_iterations; }
    if (max_iterations < _max_iterations) {
      RAFT_LOG_DEBUG(
        "# max_iterations is increased from %lu to %u.", max_iterations, _max_iterations);
      max_iterations = _max_iterations;
    }
    if (itopk_size % 32) {
      uint32_t itopk32 = itopk_size;
      itopk32 += 32 - (itopk_size % 32);
      RAFT_LOG_DEBUG("# internal_topk is increased from %lu to %u, as it must be multiple of 32.",
                     itopk_size,
                     itopk32);
      itopk_size = itopk32;
    }
    team_size = dataset_desc.team_size;
  }

  // Whether search_params::min_k applies to this search: a MULTI_CTA search without a filter, or
  // with PASSING_TWO_HOP, which scores only nodes that pass the filter. check_params rejects min_k
  // in every other search.
  inline bool use_min_k_plan() const
  {
    constexpr bool has_filter =
      !std::is_same_v<SAMPLE_FILTER_T, cuvs::neighbors::filtering::none_sample_filter>;
    return min_k > 0 && algo == search_algo::MULTI_CTA && !persistent &&
           (!has_filter || filter_expansion == filter_expansion_mode::PASSING_TWO_HOP);
  }

  // The bytes that the search reads to score a row: of the dataset, or of the codes that it walks.
  inline uint32_t scored_row_bytes() const
  {
    if (traversal != traversal_codes::DATASET) { return traversal_row_bytes; }
    if (dataset_desc.is_vpq && dataset_desc.pq_len > 0) {
      const auto num_codes =
        (static_cast<uint32_t>(dim) + dataset_desc.pq_len - 1) / dataset_desc.pq_len;
      return static_cast<uint32_t>(sizeof(uint32_t)) + num_codes * dataset_desc.pq_bits / 8;
    }
    return static_cast<uint32_t>(dim * sizeof(DataT));
  }

  // Plans the launch of a search with search_params::min_k, for max_queries queries.
  inline void plan_min_k_launch(raft::resources const& res)
  {
    min_k_launch = multi_cta_search::plan_min_k(multi_cta_search::make_min_k_request(
      static_cast<const search_params&>(*this),
      static_cast<uint64_t>(dataset_size),
      static_cast<uint32_t>(graph_degree),
      scored_row_bytes(),
      filter_expansion == filter_expansion_mode::PASSING_TWO_HOP,
      multi_cta_search::get_min_k_device(res)));
    RAFT_LOG_DEBUG(
      "# min_k = %u: %u walks per query of %u threads with %u registers, %u words of scored rows.",
      min_k,
      min_k_launch.num_walks,
      min_k_launch.block_size,
      min_k_launch.registers,
      min_k_launch.scored_words);
    max_iterations            = min_k_launch.max_iterations;
    hash_bitlen               = 0;
    small_hash_bitlen         = 0;
    small_hash_reset_interval = 0;
    hashmap_size              = 0;  // see set_min_k_params()
  }

  // Whether search_params::two_hop_low_latency applies to this search: only MULTI_CTA searches with
  // PASSING_TWO_HOP have that plan (see search_multi_cta_small_launch.hpp).
  inline bool use_low_latency_plan() const
  {
    return two_hop_low_latency && algo == search_algo::MULTI_CTA &&
           filter_expansion == filter_expansion_mode::PASSING_TWO_HOP;
  }

  // Whether the launch, with `num_cta_per_query` thread blocks for each of max_queries queries, is
  // a small one of such a search. All other launches are planned as without that parameter.
  inline bool is_low_latency_launch(raft::resources const& res, uint64_t num_cta_per_query) const
  {
    return use_low_latency_plan() &&
           multi_cta_search::is_small_launch(
             max_queries,
             num_cta_per_query,
             static_cast<uint32_t>(
               raft::resource::get_device_properties(res).multiProcessorCount));
  }

  // Whether the search may insert stepping stones: PASSING_TWO_HOP with a stone gate above 0 that
  // may follow fewer bridges than the graph degree (only a step that ranks its bridges offers a
  // stone; see search_params::two_hop_stone_gate).
  inline bool may_insert_stepping_stones() const
  {
    return filter_expansion == filter_expansion_mode::PASSING_TWO_HOP &&
           two_hop_stone_gate > 0.0f && static_cast<int64_t>(two_hop_bridges) < graph_degree;
  }

  // defines hash_bitlen, small_hash_bitlen, small_hash_reset interval, hash_size
  inline void calc_hashmap_params(raft::resources const& res)
  {
    if (min_k > 0) {
      plan_min_k_launch(res);
      return;
    }
    // Determine hash size (bit length)
    hashmap_size              = 0;
    hash_bitlen               = 0;
    small_hash_bitlen         = 0;
    small_hash_reset_interval = 1024 * 1024;
    float max_fill_rate       = hashmap_max_fill_rate;
    if (algo == search_algo::MULTI_CTA) {
      const uint32_t mc_itopk_size = 32;
      const uint32_t mc_num_cta_per_query =
        max(search_width, raft::ceildiv(itopk_size, (size_t)mc_itopk_size));
      RAFT_LOG_DEBUG("# mc_itopk_size: %u", mc_itopk_size);
      RAFT_LOG_DEBUG("# mc_num_cta_per_query: %u", mc_num_cta_per_query);
      //
      // [visited_hash_table]
      // In the multi CTA algo, which node has been visited is managed in a hash
      // table that each CTA has in the shared memory. This hash table is not
      // shared among CTAs. This hash table is reset and restored in each iteration.
      //
      // With PASSING_TWO_HOP, the second-hop child nodes are also registered in this table. The
      // kernel checks whether the child part of the result buffer is full once per round of the
      // second hop (see compute_distance_to_passing_child_nodes_jit), so child nodes can still be
      // registered after it has become full. kTwoHopExtraVisitedNodes entries are added for them.
      // The value is an empirical allowance: it is not derived from the number of graph entries
      // that the kernel examines per round (kSlotsPerRound), and it is not an upper bound. When
      // the table is full, the insertion fails and the kernel drops the child node.
      constexpr uint32_t kTwoHopExtraVisitedNodes = 128;
      const uint32_t max_visited_nodes =
        mc_itopk_size + (graph_degree * 2) +
        (filter_expansion == filter_expansion_mode::PASSING_TWO_HOP ? kTwoHopExtraVisitedNodes : 0);
      constexpr size_t max_small_hash_bitlen = 14;  // 16K
      small_hash_bitlen                      = 8;   // 256
      // Stop at the supported maximum rather than growing without bound: hashmap::get_size()
      // is 1U << bitlen, which is undefined (and wraps to a small value) once bitlen reaches
      // 32, so an unbounded loop would never satisfy its exit condition again.
      while (small_hash_bitlen <= max_small_hash_bitlen &&
             max_visited_nodes > hashmap::get_size(small_hash_bitlen) * max_fill_rate) {
        small_hash_bitlen += 1;
      }
      RAFT_EXPECTS(small_hash_bitlen <= max_small_hash_bitlen,
                   "small_hash_bitlen cannot be largen than 14 (16K)");
      //
      // [traversed_hash_table]
      // Whether a node has ever been used as the starting point for a traversal
      // in each iteration is managed in a separate hash table, which is shared
      // among the CTAs.
      //
      // The number of nodes to hold: see multi_cta_search::max_traversed_nodes.
      const bool low_latency         = is_low_latency_launch(res, mc_num_cta_per_query);
      const auto max_traversed_nodes = multi_cta_search::max_traversed_nodes(
        mc_num_cta_per_query,
        mc_itopk_size,
        max_iterations,
        low_latency || may_insert_stepping_stones());
      unsigned min_bitlen                  = 11;  // 2K
      constexpr int64_t max_hash_bitlen_mc = 25;  // 32M
      if (min_bitlen < hashmap_min_bitlen) { min_bitlen = hashmap_min_bitlen; }
      hash_bitlen = min_bitlen;
      while (hash_bitlen <= max_hash_bitlen_mc &&
             max_traversed_nodes > hashmap::get_size(hash_bitlen) * max_fill_rate) {
        hash_bitlen += 1;
      }
      RAFT_EXPECTS(hash_bitlen <= max_hash_bitlen_mc, "hash_bitlen cannot be largen than 25 (32M)");
      // With the low-latency plan, a small launch gets a larger table (kSmallLaunchTableExtraBits).
      if (low_latency) {
        hash_bitlen = multi_cta_search::small_launch_table_bitlen(
          static_cast<uint32_t>(hash_bitlen), max_queries);
      }
    } else {
      while (hashmap_mode == hash_mode::AUTO || hashmap_mode == hash_mode::SMALL) {
        //
        // The small-hash reduces hash table size by initializing the hash table
        // for each iteration and re-registering only the nodes that should not be
        // re-visited in that iteration. Therefore, the size of small-hash should
        // be determined based on the internal topk size and the number of nodes
        // visited per iteration.
        //
        const auto max_visited_nodes = itopk_size + (search_width * graph_degree * 1);
        unsigned min_bitlen          = 8;   // 256
        unsigned max_bitlen          = 13;  // 8K
        if (min_bitlen < hashmap_min_bitlen) { min_bitlen = hashmap_min_bitlen; }
        hash_bitlen = min_bitlen;
        while (hash_bitlen <= max_bitlen &&
               max_visited_nodes > hashmap::get_size(hash_bitlen) * max_fill_rate) {
          hash_bitlen += 1;
        }
        if (hash_bitlen > max_bitlen) {
          // Switch to normal hash if hashmap_mode is AUTO, otherwise exit.
          if (hashmap_mode == hash_mode::AUTO) {
            hash_bitlen = 0;
            break;
          } else {
            RAFT_FAIL(
              "small-hash cannot be used because the required hash size exceeds the limit (%u)",
              hashmap::get_size(max_bitlen));
          }
        }
        small_hash_bitlen = hash_bitlen;
        //
        // Sincc the hash table size is limited to a power of 2, the requirement,
        // the maximum fill rate, may be satisfied even if the frequency of hash
        // table reset is reduced to once every 2 or more iterations without
        // changing the hash table size. In that case, reduce the reset frequency.
        //
        small_hash_reset_interval = 1;
        while (1) {
          const auto max_visited_nodes =
            itopk_size + (search_width * graph_degree * (small_hash_reset_interval + 1));
          if (max_visited_nodes > hashmap::get_size(hash_bitlen) * max_fill_rate) { break; }
          small_hash_reset_interval += 1;
        }
        break;
      }
      if (hash_bitlen == 0) {
        //
        // The size of hash table is determined based on the maximum number of
        // nodes that may be visited before the search is completed and the
        // maximum fill rate of the hash table.
        //
        constexpr uint32_t kTwoHopExtraVisitedNodes = 128;
        const uint32_t per_iter_nodes =
          search_width * graph_degree +
          (filter_expansion == filter_expansion_mode::PASSING_TWO_HOP
             ? search_width * kTwoHopExtraVisitedNodes
             : 0);
        uint32_t max_visited_nodes = itopk_size + (per_iter_nodes * max_iterations);
        unsigned min_bitlen        = 11;         // 2K
        constexpr int64_t max_hash_bitlen = 20;  // 1M
        if (min_bitlen < hashmap_min_bitlen) { min_bitlen = hashmap_min_bitlen; }
        hash_bitlen = min_bitlen;
        while (hash_bitlen <= max_hash_bitlen &&
               max_visited_nodes > hashmap::get_size(hash_bitlen) * max_fill_rate) {
          hash_bitlen += 1;
        }
        RAFT_EXPECTS(hash_bitlen <= max_hash_bitlen,
                     "hash_bitlen cannot be largen than 20 (1M). You can decrease itopk_size, "
                     "search_width or max_iterations to reduce the required hashmap size.");
      }
    }
    RAFT_LOG_DEBUG("# internal topK = %lu", itopk_size);
    RAFT_LOG_DEBUG("# parent size = %lu", search_width);
    RAFT_LOG_DEBUG("# min_iterations = %lu", min_iterations);
    RAFT_LOG_DEBUG("# max_iterations = %lu", max_iterations);
    RAFT_LOG_DEBUG("# max_queries = %lu", max_queries);
    RAFT_LOG_DEBUG("# hashmap mode = %s%s-%u",
                   (small_hash_bitlen > 0 ? "small-" : ""),
                   "hash",
                   hashmap::get_size(hash_bitlen));
    if (small_hash_bitlen > 0) {
      RAFT_LOG_DEBUG("# small_hash_reset_interval = %lu", small_hash_reset_interval);
    }
    hashmap_size                = max_queries * hashmap::get_size(hash_bitlen);
    const size_t hashmap_nbytes = sizeof(INDEX_T) * hashmap_size;
    RAFT_LOG_DEBUG("# hashmap size: %lu", hashmap_nbytes);
    if (hashmap_nbytes >= 1024 * 1024 * 1024) {
      RAFT_LOG_DEBUG(" (%.2f GiB)", (double)hashmap_nbytes / (1024 * 1024 * 1024));
    } else if (hashmap_nbytes >= 1024 * 1024) {
      RAFT_LOG_DEBUG(" (%.2f MiB)", (double)hashmap_nbytes / (1024 * 1024));
    } else if (hashmap_nbytes >= 1024) {
      RAFT_LOG_DEBUG(" (%.2f KiB)", (double)hashmap_nbytes / (1024));
    }
  }

  /**
   * The MULTI_CTA and MULTI_KERNEL kernels compute the position of a hash table entry, and of an
   * entry of the result buffer, over all rows of a launch in 32 bits. Larger launches would make
   * queries share the memory of others.
   *
   * @param result_buffer_row_size entries of the result buffer per row
   * @param max_launch_rows rows of the largest launch of the search: queries, times partitions in a
   * multi-partition search. `max_queries` can be larger than the number of queries.
   */
  void check_launch_size(uint64_t result_buffer_row_size, uint64_t max_launch_rows) const
  {
    constexpr uint64_t max_positions = uint64_t{1} << 32;
    const uint64_t hash_size         = hashmap::get_size(hash_bitlen);
    RAFT_EXPECTS(std::max(hash_size, result_buffer_row_size) * max_launch_rows <= max_positions,
                 "%lu hash table entries and %lu result slots per query exceed 2^32 positions for "
                 "the %lu queries (times partitions) of a batch. Set a smaller "
                 "search_params::max_queries; the search then runs the queries in more batches.",
                 static_cast<unsigned long>(hash_size),
                 static_cast<unsigned long>(result_buffer_row_size),
                 static_cast<unsigned long>(max_launch_rows));
  }

  virtual void check(const uint32_t topk)
  {
    // For single-CTA and multi kernel
    RAFT_EXPECTS(
      topk <= itopk_size, "topk = %u must be smaller than itopk_size = %lu", topk, itopk_size);
  }

  inline void check_params()
  {
    std::string error_message = invalid_params(*this);

    if (itopk_size > 1024) {
      if ((algo == search_algo::MULTI_CTA) || (algo == search_algo::MULTI_KERNEL)) {
      } else {
        error_message += std::string("- `internal_topk` (" + std::to_string(itopk_size) +
                                     ") must be smaller or equal to 1024");
      }
    }
    if (algo != search_algo::SINGLE_CTA && algo != search_algo::MULTI_CTA &&
        algo != search_algo::MULTI_KERNEL) {
      error_message += "An invalid kernel mode has been given: " + std::to_string((int)algo) + "";
    }
    if (filter_expansion != filter_expansion_mode::SCORE_ALL &&
        filter_expansion != filter_expansion_mode::PASSING_TWO_HOP) {
      error_message += "An invalid filter expansion mode has been given: " +
                       std::to_string(static_cast<int>(filter_expansion)) + "";
    }
    if (query_bitsets != nullptr && algo != search_algo::MULTI_CTA) {
      // Only the MULTI_CTA kernel reads query_bitsets. The other kernels would apply the bitset
      // of the filter object to every query instead.
      error_message += "`query_bitsets` is only supported with the MULTI_CTA search algorithm.";
    }
    if (!select_topk) {
      // Only the single-partition MULTI_CTA search can return its result slots without selecting
      // the top-k, and only PASSING_TWO_HOP leaves nothing but passing nodes in them. Reject every
      // other search here, where the algorithm and the filter expansion are resolved.
      constexpr bool has_filter =
        !std::is_same_v<SAMPLE_FILTER_T, cuvs::neighbors::filtering::none_sample_filter>;
      if (!has_filter || filter_expansion != filter_expansion_mode::PASSING_TWO_HOP ||
          algo != search_algo::MULTI_CTA || persistent) {
        error_message +=
          std::string(
            "`select_topk` = false is only supported by a filtered search that uses "
            "filter_expansion PASSING_TWO_HOP with the MULTI_CTA algorithm and without "
            "the persistent kernel; this search has ") +
          (!has_filter ? "no filter"
           : filter_expansion != filter_expansion_mode::PASSING_TWO_HOP
             ? "filter_expansion SCORE_ALL (set, or selected by AUTO)"
           : persistent ? "`persistent` set"
                        : "another algorithm (algo = " + std::to_string((int)algo) + ")") +
          ".";
      }
    }
    if (min_k > 0) {
      if (!use_min_k_plan()) {
        error_message +=
          std::string(
            "`min_k` is only supported with the MULTI_CTA algorithm, without the persistent "
            "kernel, and, if the search has a filter, with filter_expansion PASSING_TWO_HOP; this "
            "search has ") +
          (persistent                       ? "`persistent` set"
           : algo != search_algo::MULTI_CTA ? "algo = " + std::to_string((int)algo)
                                            : "filter_expansion SCORE_ALL") +
          ".";
      }
      if (!select_topk) {
        error_message +=
          "`min_k` cannot be combined with `select_topk` = false, which returns all result slots.";
      }
      if (min_k > topk) {
        error_message += "`min_k` (" + std::to_string(min_k) +
                         ") must not be larger than the number of result columns (" +
                         std::to_string(topk) + ").";
      }
    }
    if constexpr (!std::is_same<SAMPLE_FILTER_T,
                                cuvs::neighbors::filtering::none_sample_filter>::value) {
      if (hashmap_mode == hash_mode::SMALL) {
        error_message += "`SMALL` hash is not available when filtering";
      } else {
        hashmap_mode = hash_mode::HASH;
      }
    }
    if (algo == search_algo::MULTI_CTA) {
      if (hashmap_mode == hash_mode::SMALL) {
        error_message += "`small_hash` is not available when 'search_mode' is \"multi-cta\"";
      } else {
        hashmap_mode = hash_mode::HASH;
      }
    }

    if (error_message.length() != 0) { THROW("[CAGRA Error] %s", error_message.c_str()); }
  }
};

}  // namespace cuvs::neighbors::cagra::detail
