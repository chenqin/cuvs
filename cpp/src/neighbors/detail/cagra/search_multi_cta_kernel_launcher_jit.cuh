/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

#include "../smem_utils.cuh"

// Include tags header before any other includes that might open namespaces
#include <cuvs/detail/jit_lto/cagra/cagra_fragments.hpp>

#include "compute_distance.hpp"  // For dataset_descriptor_host
#include "jit_lto_kernels/cagra_jit_launcher_factory.hpp"
#include "jit_lto_kernels/kernel_def.hpp"
#include "multi_partition_desc.hpp"
#include "sample_filter_utils.cuh"  // For CagraSampleFilterWithQueryIdOffset
#include "search_multi_cta_resident_variant.hpp"
#include "search_plan.cuh"          // For search_params
#include "set_value_batch.cuh"      // For set_value_batch
#include "shared_launcher_jit.hpp"  // For shared JIT helper functions
#include <cuvs/distance/distance.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/kernel_launch.hpp>
#include <rtcx/algorithm_launcher.hpp>

#include <cstddef>
#include <cuda_runtime.h>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

// Host: set the kCagraFilter* flags of `payload` (see cagra_filter_payload.cuh) from the search
// parameters and the type of the filter that `sample_filter` wraps:
//   - kCagraFilterPassingTwoHop: `ps.filter_expansion` is PASSING_TWO_HOP, with any filter type.
//   - kCagraFilterBitsetWords:   PASSING_TWO_HOP with a bitset_filter whose bitset is not null and
//                                uses standard 32-bit packing, and no `ps.query_bitsets`.
//   - kCagraFilterQueryBitsets:  `ps.query_bitsets` is given. It replaces `payload.filter_data`
//                                and requires a bitset_filter that uses standard 32-bit packing.
// With the default search parameters no flag is set, and the kernel filters with the linked
// sample_filter only.
template <typename SourceIndexT, typename SampleFilterT>
void set_multi_cta_filter_flags(cagra_sample_filter<SourceIndexT>& payload,
                                const SampleFilterT& sample_filter,
                                const search_params& ps)
{
  if constexpr (requires {
                  sample_filter.filter;
                  sample_filter.offset;
                }) {
    using inner_t      = std::decay_t<decltype(sample_filter.filter)>;
    const bool two_hop = ps.filter_expansion == filter_expansion_mode::PASSING_TWO_HOP;
    if constexpr (is_bitset_filter<inner_t>::value) {
      const auto view = sample_filter.filter.view();
      // The kernel tests bit `i % 32` of word `i / 32`, which matches bitset_view::test() only
      // for standard 32-bit packing (32-bit elements, original_nbits 0 or 32).
      const bool standard_packing =
        sizeof(*view.data()) == sizeof(uint32_t) &&
        (view.get_original_nbits() == 0 || view.get_original_nbits() == 32);
      if (ps.query_bitsets != nullptr) {
        RAFT_EXPECTS(standard_packing,
                     "search_params::query_bitsets requires a bitset_filter that uses standard "
                     "32-bit packing");
        payload.filter_data = const_cast<void*>(static_cast<const void*>(ps.query_bitsets));
        payload.flags |= kCagraFilterQueryBitsets;
      } else if (two_hop && standard_packing && payload.filter_data != nullptr &&
                 view.data() != nullptr) {
        payload.flags |= kCagraFilterBitsetWords;
      }
    } else {
      RAFT_EXPECTS(ps.query_bitsets == nullptr,
                   "search_params::query_bitsets requires a bitset_filter");
    }
    // The flag is set for every filter type, not only for bitsets: the search plan has already
    // set itopk_size and sized the visited hash table and the shared memory from
    // `ps.filter_expansion`, so the kernel has to run in the same mode.
    if (two_hop) { payload.flags |= kCagraFilterPassingTwoHop; }
  } else {
    RAFT_EXPECTS(ps.query_bitsets == nullptr,
                 "search_params::query_bitsets requires a bitset_filter");
  }
}

// Host: set the kCagraFilterBridgeCount* flags of `payload` (see cagra_filter_payload.cuh) for a
// PASSING_TWO_HOP search whose `ps.two_hop_bridges` is below the graph degree. The search plan has
// then added the distances of the bridges and their number to the shared memory (see smem_size in
// search_multi_cta.cuh). The number of bridges the search follows:
//   - two_hop_bridges in [1, graph_degree): that number.
//   - 0 with bitset words (kCagraFilterBitsetWords or kCagraFilterQueryBitsets) and no source
//     indices: kCagraFilterBridgeCountFromBitset, the kernel computes it for each query from its
//     bitset. With source indices the bitset is indexed by source index: its words do not give the
//     share of the graph's nodes that pass, and it can have fewer bits than the graph has nodes.
//   - 0 otherwise: two_hop_bridge_count() of 1 - ps.filtering_rate for a rate above 0.
// Otherwise, or when the number reaches the graph degree, no flag is set and the search follows
// every bridge.
template <typename SourceIndexT>
void set_two_hop_bridge_flags(cagra_sample_filter<SourceIndexT>& payload,
                              const search_params& ps,
                              uint32_t graph_degree,
                              bool has_source_indices)
{
  if ((payload.flags & kCagraFilterPassingTwoHop) == 0 || ps.two_hop_bridges >= graph_degree) {
    return;
  }
  if (ps.two_hop_bridges == 0 && !has_source_indices &&
      (payload.flags & (kCagraFilterBitsetWords | kCagraFilterQueryBitsets)) != 0) {
    payload.flags |= kCagraFilterBridgeCountFromBitset;
    return;
  }
  uint32_t count = ps.two_hop_bridges;
  if (count == 0) {
    count = ps.filtering_rate > 0.0f && ps.filtering_rate < 1.0f
              ? two_hop_bridge_count(1.0f - ps.filtering_rate, graph_degree)
              : graph_degree;
  }
  constexpr uint32_t kMaxCount = kCagraFilterBridgeCountMask >> kCagraFilterBridgeCountShift;
  if (count < graph_degree && count <= kMaxCount) {
    payload.flags |= count << kCagraFilterBridgeCountShift;
  }
}

// Host: set the kCagraFilterStoneGate bits of `payload` (see cagra_filter_payload.cuh) for a
// PASSING_TWO_HOP search that follows only the nearest bridges (set_two_hop_bridge_flags), whose
// thread block ranks them (at least `graph_degree` threads), and that has stepping stones
// (`ps.two_hop_stone_gate` above 0; 0, automatic, adds none for now, and a negative gate none
// ever). Returns the bytes of shared memory that the thread block needs for them, or 0.
template <typename SourceIndexT>
uint32_t set_two_hop_stone_flags(cagra_sample_filter<SourceIndexT>& payload,
                                 const search_params& ps,
                                 uint32_t graph_degree,
                                 uint32_t block_size)
{
  if ((payload.flags & kCagraFilterPassingTwoHop) == 0 ||
      (payload.flags & kCagraFilterNearestBridges) == 0 || block_size < graph_degree) {
    return 0;
  }
  const uint32_t bits = two_hop_stone_gate_bits(ps.two_hop_stone_gate, graph_degree);
  payload.flags |= bits;
  return bits != 0 ? static_cast<uint32_t>(kTwoHopStoneStateWords * sizeof(int)) : 0u;
}

// Whether select_and_run() launches a small entry point (search_multi_cta_small_score_all,
// search_multi_cta_small_two_hop or search_multi_cta_small_stones). It does for thread blocks of
// at most kSmallBlockMaxThreads threads, if the multiprocessors of the current device hold
// kSmallBlockMinBlocksPerSm such thread blocks. Their default register cap is chosen for that many
// resident thread blocks; on GPUs whose multiprocessors hold fewer threads (compute capability
// 7.5) at most 4 fit whatever the registers, so the cap would only cost spills.
inline bool use_small_block_entry_point(uint32_t block_size)
{
  if (block_size > kSmallBlockMaxThreads) { return false; }
  int device             = 0;
  int max_threads_per_sm = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(
    cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device));
  return static_cast<uint32_t>(max_threads_per_sm) >=
         kSmallBlockMinBlocksPerSm * kSmallBlockMaxThreads;
}

template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterT>
void select_and_run(const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
                    raft::device_matrix_view<const IndexT, int64_t, raft::row_major> graph,
                    const SourceIndexT* source_indices_ptr,
                    IndexT* topk_indices_ptr,       // [num_queries, num_cta_per_query, itopk_size]
                    DistanceT* topk_distances_ptr,  // [num_queries, num_cta_per_query, itopk_size]
                    const DataT* queries_ptr,       // [num_queries, dataset_dim]
                    uint32_t num_queries,
                    const IndexT* dev_seed_ptr,         // [num_queries, num_seeds]
                    uint32_t* num_executed_iterations,  // [num_queries,]
                    const search_params& ps,
                    uint32_t topk,
                    // multi_cta_search (params struct)
                    uint32_t block_size,  //
                    uint32_t result_buffer_size,
                    uint32_t smem_size,
                    uint32_t visited_hash_bitlen,
                    int64_t traversed_hash_bitlen,
                    IndexT* traversed_hashmap_ptr,
                    uint32_t num_cta_per_query,
                    uint32_t num_seeds,
                    SampleFilterT sample_filter,
                    cudaStream_t stream)
{
  auto filter_payload = extract_cagra_sample_filter<SourceIndexT>(sample_filter, stream);
  set_multi_cta_filter_flags(filter_payload, sample_filter, ps);
  set_two_hop_bridge_flags(
    filter_payload, ps, static_cast<uint32_t>(graph.extent(1)), source_indices_ptr != nullptr);
  // Stepping stones: their shared memory is added after the search plan chose the thread block
  // size from smem_size, so that they do not change the thread block size.
  smem_size +=
    set_two_hop_stone_flags(filter_payload, ps, static_cast<uint32_t>(graph.extent(1)), block_size);
  const uint32_t query_id_offset = filter_payload.query_id_offset;

  // PASSING_TWO_HOP has its own kernel entry points (search_core's kPassingTwoHop) and runs only
  // without seed nodes: seed nodes given by the caller are not filtered, so a search with seed
  // nodes uses the SCORE_ALL traversal, which removes the filtered-out nodes from the results.
  const bool two_hop =
    (filter_payload.flags & kCagraFilterPassingTwoHop) != 0 && dev_seed_ptr == nullptr;
  // Stepping stones (set_two_hop_stone_flags) have PASSING_TWO_HOP entry points of their own
  // (search_core's kStones), so that a search without them runs a kernel without their code.
  const bool stones = two_hop && (filter_payload.flags & kCagraFilterStoneGateMask) != 0;

  const bool small   = use_small_block_entry_point(block_size);
  auto make_launcher = [&](bool resident) {
    return make_cagra_multi_cta_jit_launcher<DataT,
                                             IndexT,
                                             DistanceT,
                                             SourceIndexT,
                                             sample_filter_jit_tag_t<SampleFilterT>>(
      dataset_desc,
      make_cagra_sample_filter_udf_fragment<SourceIndexT>(sample_filter),
      small,
      resident,
      two_hop,
      stones);
  };
  std::shared_ptr<rtcx::algorithm_launcher> launcher = make_launcher(/*resident=*/false);

  if (!launcher) { RAFT_FAIL("Failed to get JIT launcher"); }

  // The small entry point has a resident variant with fewer registers per thread, so more thread
  // blocks per multiprocessor (see search_multi_cta_resident_variant.hpp). It is used only when it
  // runs the grid in fewer waves: a grid that the default variant already runs at once, the usual
  // case for small batches and on GPUs with many multiprocessors, keeps the default variant and its
  // fewer spills.
  if (small && resident_variant_enabled(two_hop, stones)) {
    auto resident_launcher = select_resident_launcher(
      launcher,
      [&] { return make_launcher(/*resident=*/true); },
      static_cast<uint64_t>(num_cta_per_query) * num_queries,
      block_size,
      smem_size);
    if (resident_launcher) { launcher = std::move(resident_launcher); }
  }

  uint32_t max_elements{};
  if (result_buffer_size <= 64) {
    max_elements = 64;
  } else if (result_buffer_size <= 128) {
    max_elements = 128;
  } else if (result_buffer_size <= 256) {
    max_elements = 256;
  } else {
    THROW("Result buffer size %u larger than max buffer size %u", result_buffer_size, 256);
  }

  // Initialize hash table
  const uint32_t traversed_hash_size = hashmap::get_size(traversed_hash_bitlen);
  set_value_batch(traversed_hashmap_ptr,
                  traversed_hash_size,
                  ~static_cast<IndexT>(0),
                  traversed_hash_size,
                  num_queries,
                  stream);

  dim3 block_dims(block_size, 1, 1);
  dim3 grid_dims(num_cta_per_query, num_queries, 1);

  // Get the device descriptor pointer
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dev_desc_base =
    dataset_desc.dev_ptr(stream);
  const auto* dev_desc = dev_desc_base;

  // Note: dataset_desc is passed by const reference, so it stays alive for the duration of this
  // function The descriptor's state is managed by a shared_ptr internally, so no need to explicitly
  // keep it alive

  // These arguments are wider than the kernel parameters they feed; the casts record the
  // intentional narrowing. graph.extent() and traversed_hash_bitlen are int64_t, and
  // ps.itopk_size / ps.min_iterations / ps.max_iterations are size_t.
  const uint32_t graph_degree_u32          = static_cast<uint32_t>(graph.extent(1));
  const uint32_t traversed_hash_bitlen_u32 = static_cast<uint32_t>(traversed_hash_bitlen);
  const uint32_t itopk_size_u32            = static_cast<uint32_t>(ps.itopk_size);
  const uint32_t min_iterations_u32        = static_cast<uint32_t>(ps.min_iterations);
  const uint32_t max_iterations_u32        = static_cast<uint32_t>(ps.max_iterations);

  using kernel_t =
    multi_cta_search::search_multi_cta_kernel_func_t<DataT, IndexT, DistanceT, SourceIndexT>;
  auto kernel = raft::kernel_ref<kernel_t>{launcher->get_kernel()};

  cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<kernel_t>(
    smem_size,
    [&] {
      raft::launch_kernel({stream, smem_size},
                          grid_dims,
                          block_dims,
                          kernel,
                          topk_indices_ptr,
                          topk_distances_ptr,
                          dev_desc,
                          queries_ptr,
                          graph.data_handle(),
                          max_elements,
                          graph_degree_u32,
                          source_indices_ptr,
                          ps.num_random_samplings,
                          ps.rand_xor_mask,
                          dev_seed_ptr,
                          num_seeds,
                          visited_hash_bitlen,
                          traversed_hashmap_ptr,
                          traversed_hash_bitlen_u32,
                          itopk_size_u32,
                          min_iterations_u32,
                          max_iterations_u32,
                          num_executed_iterations,
                          static_cast<IndexT>(graph.extent(0)),
                          query_id_offset,
                          filter_payload);
    },
    kernel.handle);
}

// Multi-partition launcher. Drives `search_multi_cta_mp` with a 3D grid
// (num_cta_per_query, num_queries, num_partitions). `ref_dataset_desc` is used only for JIT tag
// dispatch (metric / vpq / team_size / block_dim) and must be representative of every
// partition's descriptor. Per-partition device descriptors are read from `partition_descs` by
// the kernel itself.
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterT>
void select_and_run_mp(const dataset_descriptor_host<DataT, IndexT, DistanceT>& ref_dataset_desc,
                       const multi_partition_desc_t<DataT, IndexT, DistanceT>* partition_descs,
                       uint32_t num_partitions,
                       uint32_t max_graph_degree,
                       IndexT* intermediate_indices_ptr,
                       DistanceT* intermediate_distances_ptr,
                       const DataT* queries_ptr,
                       uint32_t num_queries,
                       const search_params& ps,
                       uint32_t block_size,
                       uint32_t result_buffer_size,
                       uint32_t smem_size,
                       uint32_t visited_hash_bitlen,
                       int64_t traversed_hash_bitlen,
                       IndexT* traversed_hashmap_ptr,
                       uint32_t num_cta_per_query,
                       SampleFilterT sample_filter,
                       cudaStream_t stream)
{
  // The per-partition bitset views live in the partition descriptors (filled in cagra_search.cuh).
  const uint32_t query_id_offset = cagra_filter_query_id_offset(sample_filter);

  std::shared_ptr<rtcx::algorithm_launcher> launcher =
    make_cagra_multi_cta_mp_jit_launcher<DataT,
                                         IndexT,
                                         DistanceT,
                                         SourceIndexT,
                                         sample_filter_jit_tag_t<SampleFilterT>>(ref_dataset_desc);

  if (!launcher) { RAFT_FAIL("Failed to get JIT launcher"); }

  uint32_t max_elements{};
  if (result_buffer_size <= 64) {
    max_elements = 64;
  } else if (result_buffer_size <= 128) {
    max_elements = 128;
  } else if (result_buffer_size <= 256) {
    max_elements = 256;
  } else {
    THROW("Result buffer size %u larger than max buffer size %u", result_buffer_size, 256);
  }

  const uint32_t traversed_hash_size = hashmap::get_size(traversed_hash_bitlen);
  set_value_batch(traversed_hashmap_ptr,
                  traversed_hash_size,
                  ~static_cast<IndexT>(0),
                  traversed_hash_size,
                  static_cast<std::size_t>(num_queries) * num_partitions,
                  stream);

  dim3 block_dims(block_size, 1, 1);
  dim3 grid_dims(num_cta_per_query, num_queries, num_partitions);

  // traversed_hash_bitlen is int64_t and the ps iteration counts are size_t; the casts record the
  // intentional narrowing to the kernel's uint32_t parameters.
  const uint32_t traversed_hash_bitlen_u32 = static_cast<uint32_t>(traversed_hash_bitlen);
  const uint32_t itopk_size_u32            = static_cast<uint32_t>(ps.itopk_size);
  const uint32_t min_iterations_u32        = static_cast<uint32_t>(ps.min_iterations);
  const uint32_t max_iterations_u32        = static_cast<uint32_t>(ps.max_iterations);

  using kernel_t =
    multi_cta_search::search_multi_cta_mp_kernel_func_t<DataT, IndexT, DistanceT, SourceIndexT>;
  auto kernel = raft::kernel_ref<kernel_t>{launcher->get_kernel()};

  cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<kernel_t>(
    smem_size,
    [&] {
      raft::launch_kernel({stream, smem_size},
                          grid_dims,
                          block_dims,
                          kernel,
                          partition_descs,
                          intermediate_indices_ptr,
                          intermediate_distances_ptr,
                          queries_ptr,
                          max_elements,
                          max_graph_degree,
                          ps.num_random_samplings,
                          ps.rand_xor_mask,
                          visited_hash_bitlen,
                          traversed_hashmap_ptr,
                          traversed_hash_bitlen_u32,
                          itopk_size_u32,
                          min_iterations_u32,
                          max_iterations_u32,
                          query_id_offset);
    },
    kernel.handle);
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
