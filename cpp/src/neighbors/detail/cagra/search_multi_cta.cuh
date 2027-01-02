/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */
#pragma once

#include "../neighbors_device_intrinsics.cuh"
#include "bitonic.hpp"
#include "device_memory_ops.hpp"
#include "hashmap.hpp"
#include "jit_lto_kernels/cagra_filter_payload.cuh"
#include "jit_lto_kernels/search_multi_cta_entry_points.hpp"
#include "search_multi_cta_kernel.cuh"
#include "search_multi_cta_min_k.hpp"
#include "search_multi_cta_small_launch.hpp"
#include "search_plan.cuh"
#include "topk_for_cagra/topk.h"  // TODO replace with raft topk if possible
#include "utils.hpp"
#include <neighbors/detail/cagra/compute_distance-ext.cuh>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resources.hpp>

#include <cuvs/distance/distance.hpp>

#include <raft/linalg/map.cuh>

// TODO: This shouldn't be invoking anything in spatial/knn
#include "../ann_utils.cuh"

#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>  // RAFT_CUDA_TRY_NOT_THROW is used TODO(tfeher): consider moving this to cuda_rt_essentials.hpp

#include <raft/core/resource/device_memory_resource.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cassert>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <vector>

namespace cuvs::neighbors::cagra::detail {
namespace multi_cta_search {

/**
 * Logs that a `thread_block_size` below the graph degree makes a PASSING_TWO_HOP search that could
 * follow fewer bridges than the graph degree follow every bridge (see search::set_params). A plan
 * is built for every search call, so the warning is logged once per process, not for every call.
 */
inline void warn_two_hop_thread_block_below_degree(uint32_t block_size, uint32_t graph_degree)
{
  static std::once_flag once;
  std::call_once(once, [&] {
    RAFT_LOG_WARN(
      "thread_block_size %u is smaller than the graph degree %u: PASSING_TWO_HOP follows every "
      "bridge (see search_params::two_hop_bridges). This warning is logged once.",
      block_size,
      graph_degree);
  });
}

template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SAMPLE_FILTER_T,
          typename SourceIndexT = IndexT,
          typename OutputIndexT = SourceIndexT>
struct search
  : public search_plan_impl<DataT, IndexT, DistanceT, SAMPLE_FILTER_T, SourceIndexT, OutputIndexT> {
  using base_type =
    search_plan_impl<DataT, IndexT, DistanceT, SAMPLE_FILTER_T, SourceIndexT, OutputIndexT>;
  using DATA_T     = typename base_type::DATA_T;
  using INDEX_T    = typename base_type::INDEX_T;
  using DISTANCE_T = typename base_type::DISTANCE_T;

  using base_type::algo;
  using base_type::filter_expansion;
  using base_type::hashmap_max_fill_rate;
  using base_type::hashmap_min_bitlen;
  using base_type::hashmap_mode;
  using base_type::itopk_size;
  using base_type::max_iterations;
  using base_type::max_queries;
  using base_type::min_iterations;
  using base_type::min_k;
  using base_type::num_random_samplings;
  using base_type::rand_xor_mask;
  using base_type::search_width;
  using base_type::select_topk;
  using base_type::team_size;
  using base_type::thread_block_size;
  using base_type::two_hop_bridges;

  using base_type::dim;
  using base_type::graph_degree;
  using base_type::topk;

  using base_type::hash_bitlen;
  using base_type::min_k_launch;
  using base_type::query_row_stride;

  using base_type::dataset_size;
  using base_type::hashmap_size;
  using base_type::result_buffer_size;
  using base_type::small_hash_bitlen;
  using base_type::small_hash_reset_interval;

  using base_type::smem_size;

  using base_type::dataset_desc;
  using base_type::dev_seed;
  using base_type::hashmap;
  using base_type::num_executed_iterations;
  using base_type::num_seeds;

  constexpr static bool kNeedIndexCopy = sizeof(INDEX_T) != sizeof(OutputIndexT);

  uint32_t num_cta_per_query;
  rmm::device_uvector<INDEX_T> intermediate_indices;
  rmm::device_uvector<float> intermediate_distances;
  size_t topk_workspace_size;
  rmm::device_uvector<uint32_t> topk_workspace;

  search(raft::resources const& res,
         search_params params,
         const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
         int64_t dim,
         int64_t dataset_size,
         int64_t graph_degree,
         uint32_t topk,
         uint64_t max_launch_rows)
    : base_type(res, params, dataset_desc, dim, dataset_size, graph_degree, topk),
      intermediate_indices(
        0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res)),
      intermediate_distances(
        0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res)),
      topk_workspace(
        0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res))
  {
    set_params(res, params, max_launch_rows);
  }

  void set_params(raft::resources const& res, const search_params& params, uint64_t max_launch_rows)
  {
    if (min_k > 0) {
      set_min_k_params(res, max_launch_rows);
      return;
    }
    size_t global_itopk_size                = itopk_size;
    constexpr unsigned multi_cta_itopk_size = 32;
    this->itopk_size                        = multi_cta_itopk_size;
    search_width                            = 1;
    RAFT_LOG_DEBUG("params.itopk_size: %lu", (uint64_t)params.itopk_size);
    RAFT_LOG_DEBUG("global_itopk_size: %lu", (uint64_t)global_itopk_size);
    num_cta_per_query =
      max(params.search_width, raft::ceildiv(global_itopk_size, (size_t)multi_cta_itopk_size));
    if (!select_topk) { check_all_slots_output(); }
    base_type::check_launch_size(static_cast<uint64_t>(num_cta_per_query) * itopk_size,
                                 max_launch_rows);
    result_buffer_size = itopk_size + (search_width * graph_degree);
    typedef raft::Pow2<32> AlignBytes;
    unsigned result_buffer_size_32 = AlignBytes::roundUp(result_buffer_size);
    // constexpr unsigned max_result_buffer_size = 256;
    RAFT_EXPECTS(result_buffer_size_32 <= 256, "Result buffer size cannot exceed 256");

    // A PASSING_TWO_HOP search that may follow only the bridges nearest to the query
    // (two_hop_bridges below the graph degree; see set_two_hop_bridge_flags) ranks them with one
    // thread per graph entry and keeps their distances and their number in shared memory.
    // cagra::search has set two_hop_bridges to kTwoHopEveryBridge where no such number can apply
    // (see planned_two_hop_bridges).
    const uint32_t two_hop_min_block =
      two_hop_min_block_size(filter_expansion == filter_expansion_mode::PASSING_TWO_HOP,
                             two_hop_bridges,
                             static_cast<uint32_t>(graph_degree));
    smem_size =
      dataset_desc.smem_ws_size_in_bytes +
      (sizeof(INDEX_T) + sizeof(DISTANCE_T)) * (result_buffer_size_32) +
      sizeof(INDEX_T) * hashmap::get_size(small_hash_bitlen) +  // local_visited_hashmap_ptr
      sizeof(INDEX_T) * search_width +                          // parent_indices_buffer
      sizeof(int);                                              // result_position
    if (filter_expansion == filter_expansion_mode::PASSING_TWO_HOP) {
      smem_size += sizeof(INDEX_T) * graph_degree;  // bridges
      if (two_hop_min_block > 0) {
        // The distances of the bridges and their number.
        smem_size += sizeof(DISTANCE_T) * graph_degree + sizeof(uint32_t);
      }
    }
    RAFT_LOG_DEBUG("# smem_size: %u", smem_size);

    //
    // Determine the thread block size
    //
    constexpr unsigned min_block_size = 64;
    constexpr unsigned max_block_size = 1024;
    uint32_t block_size               = thread_block_size;
    if (block_size == 0) {
      block_size = min_block_size;

      // Increase block size according to shared memory requirements.
      // If block size is 32, upper limit of shared memory size per
      // thread block is set to 4096. This is GPU generation dependent.
      constexpr unsigned ulimit_smem_size_cta32 = 4096;
      while (smem_size > ulimit_smem_size_cta32 / 32 * block_size) {
        block_size *= 2;
      }

      // Increase block size to improve GPU occupancy when total number of
      // CTAs (= num_cta_per_query * max_queries) is small.
      cudaDeviceProp deviceProp = raft::resource::get_device_properties(res);
      RAFT_LOG_DEBUG("# multiProcessorCount: %d", deviceProp.multiProcessorCount);
      const bool is_two_hop = (filter_expansion == filter_expansion_mode::PASSING_TWO_HOP);
      const uint32_t small_threads_per_sm =
        multi_cta_search::kSmallBlockMaxThreads * multi_cta_search::kSmallBlockMinBlocksPerSm;
      const bool small_residency_ok =
        is_two_hop &&
        static_cast<uint32_t>(deviceProp.maxThreadsPerMultiProcessor) >= small_threads_per_sm &&
        deviceProp.maxThreadsPerMultiProcessor >= 2048;
      // PASSING_TWO_HOP scans multiple bridge rows in the second hop, so thread blocks up to
      // kSmallBlockMaxThreads (256) keep second-hop unroll at 1 without shrinking occupancy below
      // the 6-block/SM small-kernel cap.
      const uint32_t target_block_work =
        is_two_hop ? std::max<uint32_t>(graph_degree * search_width * team_size,
                                        multi_cta_search::kSmallBlockMaxThreads)
                   : (graph_degree * search_width * team_size);
      while ((block_size < max_block_size) && (target_block_work >= block_size * 2)) {
        const uint32_t next_block = block_size * 2;
        const uint32_t threads_per_sm =
          (small_residency_ok && next_block <= multi_cta_search::kSmallBlockMaxThreads)
            ? small_threads_per_sm
            : 1024u;
        if (num_cta_per_query * max_queries >
            (threads_per_sm / next_block) * deviceProp.multiProcessorCount) {
          break;
        }
        block_size = next_block;
      }

      // With search_params::two_hop_low_latency, a small launch runs large thread blocks whatever
      // the team size and the graph degree (see search_multi_cta_small_launch.hpp).
      if (block_size < kSmallLaunchBlockSize &&
          base_type::is_low_latency_launch(res, num_cta_per_query)) {
        block_size = kSmallLaunchBlockSize;
      }
    }
    // Ranking the bridges (two_hop_min_block above): an automatic block size is raised to the
    // graph degree, and with a smaller thread_block_size the search follows every bridge.
    if (block_size < two_hop_min_block) {
      if (thread_block_size == 0) {
        while (block_size < two_hop_min_block && block_size < max_block_size) {
          block_size *= 2;
        }
      } else {
        warn_two_hop_thread_block_below_degree(block_size, two_hop_min_block);
      }
    }
    RAFT_LOG_DEBUG("# thread_block_size: %u", block_size);
    RAFT_EXPECTS(block_size >= min_block_size,
                 "block_size cannot be smaller than min_block size, %u",
                 min_block_size);
    RAFT_EXPECTS(block_size <= max_block_size,
                 "block_size cannot be larger than max_block size %u",
                 max_block_size);
    thread_block_size = block_size;

    //
    // Allocate memory for intermediate buffer and workspace.
    //
    uint32_t num_intermediate_results = num_cta_per_query * itopk_size;
    if (!select_topk) {
      // The thread blocks write to the output matrices of the caller. Only output indices that are
      // wider than the graph indices need an intermediate buffer.
      hashmap.resize(hashmap_size, raft::resource::get_cuda_stream(res));
      if constexpr (kNeedIndexCopy) {
        intermediate_indices.resize(num_intermediate_results * max_queries,
                                    raft::resource::get_cuda_stream(res));
      }
      topk_workspace_size = 0;
      return;
    }
    // With output indices that are wider than the graph indices, the top-k selection writes its
    // topk indices per query after the intermediate results.
    intermediate_indices.resize(
      (num_intermediate_results + (kNeedIndexCopy ? static_cast<size_t>(topk) : 0)) * max_queries,
      raft::resource::get_cuda_stream(res));
    intermediate_distances.resize(num_intermediate_results * max_queries,
                                  raft::resource::get_cuda_stream(res));

    hashmap.resize(hashmap_size, raft::resource::get_cuda_stream(res));

    topk_workspace_size = _cuann_find_topk_bufferSize(
      topk, max_queries, num_intermediate_results, utils::get_cuda_data_type<DATA_T>());
    RAFT_LOG_DEBUG("# topk_workspace_size: %lu", topk_workspace_size);
    topk_workspace.resize(topk_workspace_size, raft::resource::get_cuda_stream(res));
  }

  /**
   * With search_params::min_k: the walks write to the output matrices of the caller, so the search
   * needs memory only for the counters and the tables of scored rows of the queries (hashmap), and
   * for output indices that are wider than the graph indices.
   */
  void set_min_k_params(raft::resources const& res, uint64_t max_launch_rows)
  {
    num_cta_per_query  = min_k_launch.num_walks;
    thread_block_size  = min_k_launch.block_size;
    result_buffer_size = kMinKListSize + kMinKStepRows;
    smem_size          = dataset_desc.smem_ws_size_in_bytes +
                min_k_smem_size(static_cast<uint32_t>(graph_degree),
                                filter_expansion == filter_expansion_mode::PASSING_TWO_HOP);
    // max_queries, which the walks are planned for, can be more queries than this call has.
    const auto stream = raft::resource::get_cuda_stream(res);
    hashmap_size      = max_launch_rows * min_k_query_words(min_k_launch.scored_words);
    hashmap.resize(hashmap_size, stream);
    if constexpr (kNeedIndexCopy) {
      intermediate_indices.resize(static_cast<size_t>(topk) * max_launch_rows, stream);
    }
  }

  /**
   * With `select_topk = false` the output matrices receive every result slot of the search, so
   * they must have one column per slot.
   */
  void check_all_slots_output() const
  {
    const uint64_t num_slots = static_cast<uint64_t>(num_cta_per_query) * itopk_size;
    RAFT_EXPECTS(topk == num_slots,
                 "search_params::select_topk = false returns all result slots of the search: "
                 "neighbors and distances must have exactly "
                 "W = 32 * max(search_width, ceil(itopk_size / 32)) = %lu columns (got %u).",
                 static_cast<unsigned long>(num_slots),
                 topk);
  }

  void check(const uint32_t topk) override
  {
    if (min_k > 0) { return; }  // see check_params()
    RAFT_EXPECTS(num_cta_per_query * 32 >= topk,
                 "`num_cta_per_query` (%u) * 32 must be equal to or greater than "
                 "`topk` (%u) when 'search_mode' is \"multi-cta\". "
                 "(`num_cta_per_query`=max(`search_width`, ceildiv(`itopk_size`, 32)))",
                 num_cta_per_query,
                 topk);
  }

  ~search() {}

  /**
   * With `select_topk = true`, `topk_indices_ptr` / `topk_distances_ptr` receive the `topk` nearest
   * of the result slots. With `select_topk = false`, `topk` is the number of result slots per query
   * (see check_all_slots_output()) and they receive the slots as the thread blocks wrote them. With
   * search_params::min_k they receive the rows that the walks scored (see search_min_k_jit).
   */
  void operator()(
    raft::resources const& res,
    raft::device_matrix_view<const INDEX_T, int64_t, raft::row_major> graph,
    std::optional<raft::device_vector_view<const SourceIndexT, int64_t>> source_indices,
    OutputIndexT* const topk_indices_ptr,  // [num_queries, topk]
    DISTANCE_T* const topk_distances_ptr,  // [num_queries, topk]
    const DATA_T* const queries_ptr,       // [num_queries, dataset_dim]
    const uint32_t num_queries,
    const INDEX_T* dev_seed_ptr,              // [num_queries, num_seeds]
    uint32_t* const num_executed_iterations,  // [num_queries,]
    uint32_t topk,
    SAMPLE_FILTER_T sample_filter)
  {
    auto source_indices_ptr = source_indices.has_value() ? source_indices->data_handle() : nullptr;
    cudaStream_t stream     = raft::resource::get_cuda_stream(res).get();
    if (min_k > 0) {
      INDEX_T* row_indices_ptr =
        kNeedIndexCopy ? intermediate_indices.data() : reinterpret_cast<INDEX_T*>(topk_indices_ptr);
      min_k_kernel_params launch{};
      launch.rand_xor_mask   = rand_xor_mask;
      launch.query_stride    = query_row_stride;
      launch.num_distilation = num_random_samplings;
      launch.graph_degree    = static_cast<uint32_t>(graph_degree);
      launch.min_k           = min_k;
      launch.num_columns     = topk;
      launch.max_parents     = min_k_launch.max_parents;
      launch.scored_words    = min_k_launch.scored_words;
      launch.scored_shift    = min_k_launch.scored_shift;
      launch.max_iterations  = min_k_launch.max_iterations;
      select_and_run_min_k(dataset_desc,
                           graph,
                           source_indices_ptr,
                           row_indices_ptr,
                           topk_distances_ptr,
                           queries_ptr,
                           num_queries,
                           num_executed_iterations,
                           *this,
                           launch,
                           min_k_launch,
                           smem_size,
                           reinterpret_cast<uint32_t*>(hashmap.data()),
                           sample_filter,
                           stream);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      if constexpr (kNeedIndexCopy) {
        raft::linalg::map(
          res,
          raft::make_device_matrix_view<OutputIndexT, int64_t>(topk_indices_ptr, num_queries, topk),
          raft::cast_op<OutputIndexT>{},
          raft::make_device_matrix_view<const IndexT, int64_t>(row_indices_ptr, num_queries, topk));
      }
      return;
    }
    // Where the thread blocks write their result slots, a matrix of shape
    // [num_queries, num_cta_per_query * itopk_size]
    INDEX_T* slot_indices_ptr = (select_topk || kNeedIndexCopy)
                                  ? intermediate_indices.data()
                                  : reinterpret_cast<INDEX_T*>(topk_indices_ptr);
    DISTANCE_T* slot_distances_ptr =
      select_topk ? intermediate_distances.data() : topk_distances_ptr;
    select_and_run(dataset_desc,
                   graph,
                   source_indices_ptr,
                   slot_indices_ptr,
                   slot_distances_ptr,
                   queries_ptr,
                   num_queries,
                   dev_seed_ptr,
                   num_executed_iterations,
                   *this,
                   topk,
                   thread_block_size,
                   result_buffer_size,
                   smem_size,
                   small_hash_bitlen,
                   hash_bitlen,
                   hashmap.data(),
                   num_cta_per_query,
                   num_seeds,
                   sample_filter,
                   stream);
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    INDEX_T* output_indices_ptr = slot_indices_ptr;
    if (select_topk) {
      // Select the top-k results from the intermediate results
      const uint32_t num_intermediate_results = num_cta_per_query * itopk_size;
      output_indices_ptr                      = kNeedIndexCopy
                                                  ? intermediate_indices.data() + num_intermediate_results * max_queries
                                                  : reinterpret_cast<INDEX_T*>(topk_indices_ptr);
      _cuann_find_topk(topk,
                       num_queries,
                       num_intermediate_results,
                       intermediate_distances.data(),
                       num_intermediate_results,
                       intermediate_indices.data(),
                       num_intermediate_results,
                       topk_distances_ptr,
                       topk,
                       output_indices_ptr,
                       topk,
                       topk_workspace.data(),
                       true,
                       NULL,
                       stream);
    }
    if (source_indices_ptr != nullptr) {
      raft::linalg::map(
        res,
        raft::make_device_matrix_view<OutputIndexT, int64_t>(topk_indices_ptr, num_queries, topk),
        [source_indices_ptr] __device__(IndexT x) {
          // A slot that the search could not fill holds an all-ones index: it stays as it is.
          return x == ~IndexT{0} ? static_cast<OutputIndexT>(x)
                                 : static_cast<OutputIndexT>(source_indices_ptr[x]);
        },
        raft::make_device_matrix_view<const IndexT, int64_t>(
          output_indices_ptr, num_queries, topk));
    } else if constexpr (kNeedIndexCopy) {
      raft::linalg::map(
        res,
        raft::make_device_matrix_view<OutputIndexT, int64_t>(topk_indices_ptr, num_queries, topk),
        raft::cast_op<OutputIndexT>{},
        raft::make_device_matrix_view<const IndexT, int64_t>(
          output_indices_ptr, num_queries, topk));
    }
  }

  /**
   * Multi-partition search. Drives `search_kernel_mp` across all partitions in one fused
   * launch. Each partition's data (dataset_desc, graph, graph_degree) is read by the kernel
   * from partition_descs[blockIdx.z]; smem and the result buffer are sized for the max
   * graph_degree across partitions.
   *
   * No per-partition top-k merge is performed here — the kernel emits
   * num_cta_per_query * itopk_size candidates per (query, partition) into the caller's
   * intermediate buffer (laid out [num_partitions, num_queries, num_cta_per_query * itopk_size]
   * partition-major). The cross-partition select_k in cagra::detail::search_multi_partition
   * consolidates everything into the final global top-k in one shot.
   */
  template <typename SampleFilterT_>
  void run_multi_partition(
    raft::resources const& res,
    const multi_partition_desc_t<DATA_T, INDEX_T, DISTANCE_T>* partition_descs,
    uint32_t num_partitions,
    uint32_t max_graph_degree,
    const DATA_T* queries_ptr,
    uint32_t num_queries,
    INDEX_T*
      intermediate_indices_ptr,  // [num_partitions, num_queries, num_cta_per_query * itopk_size]
    DISTANCE_T* intermediate_distances_ptr,
    SampleFilterT_ sample_filter)
  {
    cudaStream_t stream = raft::resource::get_cuda_stream(res).get();

    // Scale the cross-CTA traversed hashmap to (num_queries * num_partitions) rows.
    const size_t traversed_hash_size = hashmap::get_size(hash_bitlen);
    hashmap.resize(traversed_hash_size * static_cast<size_t>(num_queries) * num_partitions, stream);

    select_and_run_mp<DATA_T, INDEX_T, DISTANCE_T, INDEX_T, SampleFilterT_>(
      dataset_desc,
      partition_descs,
      num_partitions,
      max_graph_degree,
      intermediate_indices_ptr,
      intermediate_distances_ptr,
      queries_ptr,
      num_queries,
      /* search_params */ *this,
      thread_block_size,
      result_buffer_size,
      smem_size,
      small_hash_bitlen,
      hash_bitlen,
      hashmap.data(),
      num_cta_per_query,
      sample_filter,
      stream);
  }
};

}  // namespace multi_cta_search
}  // namespace cuvs::neighbors::cagra::detail
