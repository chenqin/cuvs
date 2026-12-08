/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

// Device-only helpers - split out to avoid pulling host launcher code into JIT translation units
#include "search_single_cta_device_helpers.cuh"

// neighbors_device_intrinsics / memory_ops come via search_single_cta_device_helpers.cuh
#include "../hashmap.hpp"
#include "../multi_partition_desc.hpp"
#include "../topk_by_radix.cuh"
#include "../utils.hpp"

#include <raft/util/integer_utils.hpp>  // For raft::round_up_safe
#include <raft/util/pow2_utils.cuh>

#include <cuda/atomic>
#include <cuda/std/atomic>

#include <cassert>  // For assert()

#ifdef _CLK_BREAKDOWN
#include <cstdio>  // For printf() in debug mode
#endif

// Include extern function declarations before namespace so they're available to kernel definitions
#include "cagra_filter_payload.cuh"
#include "extern_device_functions.cuh"
// Include shared JIT device functions
#include "device_common_jit.cuh"
#include "two_hop_jit.cuh"

namespace cuvs::neighbors::cagra::detail::single_cta_search {

// Sample filter extern function
// sample_filter is declared in extern_device_functions.cuh
using cuvs::neighbors::detail::sample_filter;

// JIT versions of compute_distance_to_random_nodes and compute_distance_to_child_nodes
// are now shared in device_common_jit.cuh - use fully qualified names
using cuvs::neighbors::cagra::detail::device::compute_distance_to_child_nodes_jit;
using cuvs::neighbors::cagra::detail::device::compute_distance_to_random_nodes_jit;

// JIT search_core - setup_workspace/compute_distance via function pointers
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          bool kPassingTwoHop = false,
          bool kStones        = false,
          typename BitsetT    = cagra_bitset<SourceIndexT>>
RAFT_DEVICE_INLINE_FUNCTION void search_core(
  uintptr_t result_indices_ptr,
  DistanceT* const result_distances_ptr,
  const std::uint32_t top_k,
  const DataT* const queries_ptr,
  const IndexT* const knn_graph,
  const std::uint32_t graph_degree,
  const SourceIndexT* source_indices_ptr,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* seed_ptr,
  const uint32_t num_seeds,
  IndexT* const visited_hashmap_ptr,
  const std::uint32_t max_candidates,
  const std::uint32_t max_itopk,
  const std::uint32_t internal_topk,
  const std::uint32_t search_width,
  const std::uint32_t min_iteration,
  const std::uint32_t max_iteration,
  std::uint32_t* const num_executed_iterations,
  const std::uint32_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  const std::uint32_t small_hash_reset_interval,
  const std::uint32_t query_id,
  const std::uint32_t query_id_offset,  // Offset to add to query_id when calling filter
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  cagra_sample_filter<SourceIndexT> filter_payload,
  const IndexT graph_size = 0)  // Original number of bits
{
  using LOAD_T = device::LOAD_128BIT_T;

  constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
  const IndexT invalid_index        = utils::get_max_value<IndexT>();

  // Maps a graph node id to its source index (for output and filtering). The multi-partition bit
  // offset is NOT folded in here — it applies only to the bitset test below, not to output indices.
  static_assert(kPassingTwoHop || !kStones, "stepping stones are part of PASSING_TWO_HOP");

  auto to_source_index = [source_indices_ptr](IndexT x) {
    return source_indices_ptr == nullptr ? static_cast<SourceIndexT>(x) : source_indices_ptr[x];
  };

  const uint32_t* filter_words = nullptr;
  if (filter_payload.flags & kCagraFilterBitsetWords) {
    filter_words = static_cast<const BitsetT*>(filter_payload.filter_data)->bitset_ptr;
  }
  auto passes = [&](const IndexT node) -> bool {
    const auto source = to_source_index(node);
    if (filter_words != nullptr) { return (filter_words[source >> 5] >> (source & 31u)) & 1u; }
    return sample_filter<SourceIndexT>(
      query_id + query_id_offset, source, filter_payload.sample_filter_data());
  };
  const uint32_t* const node_filter_words =
    (source_indices_ptr == nullptr) ? filter_words : nullptr;

#ifdef _CLK_BREAKDOWN
  std::uint64_t clk_init                 = 0;
  std::uint64_t clk_compute_1st_distance = 0;
  std::uint64_t clk_topk                 = 0;
  std::uint64_t clk_reset_hash           = 0;
  std::uint64_t clk_pickup_parents       = 0;
  std::uint64_t clk_restore_hash         = 0;
  std::uint64_t clk_compute_distance     = 0;
  std::uint64_t clk_start;
#define _CLK_START() clk_start = clock64()
#define _CLK_REC(V)  V += clock64() - clk_start;
#else
#define _CLK_START()
#define _CLK_REC(V)
#endif
  _CLK_START();

  extern __shared__ uint8_t smem[];

  // Layout of result_buffer
  const auto result_buffer_size    = internal_topk + (search_width * graph_degree);
  const auto result_buffer_size_32 = raft::round_up_safe<uint32_t>(result_buffer_size, 32);
  const auto small_hash_size       = hashmap::get_size(small_hash_bitlen);

  // Get dim and smem_ws_size directly from base descriptor
  uint32_t dim                   = dataset_desc->args.dim;
  uint32_t smem_ws_size_in_bytes = dataset_desc->smem_ws_size_in_bytes();

  auto smem_desc =
    setup_workspace<DataT, IndexT, DistanceT>(dataset_desc, smem, queries_ptr, query_id);

  auto* __restrict__ result_indices_buffer =
    reinterpret_cast<IndexT*>(smem + smem_ws_size_in_bytes);
  auto* __restrict__ result_distances_buffer =
    reinterpret_cast<DistanceT*>(result_indices_buffer + result_buffer_size_32);
  auto* __restrict__ visited_hash_buffer =
    reinterpret_cast<IndexT*>(result_distances_buffer + result_buffer_size_32);
  auto* __restrict__ parent_list_buffer =
    reinterpret_cast<IndexT*>(visited_hash_buffer + small_hash_size);
  auto* __restrict__ topk_ws = reinterpret_cast<std::uint32_t*>(parent_list_buffer + search_width);
  auto* terminate_flag     = reinterpret_cast<std::uint32_t*>(topk_ws + 3);
  auto* result_position    = reinterpret_cast<int*>(terminate_flag + 1);
  auto* __restrict__ bridges = reinterpret_cast<IndexT*>(result_position + 1);
  auto* __restrict__ bridge_dist =
    reinterpret_cast<DistanceT*>(bridges + graph_degree);
  auto* __restrict__ bridge_count = reinterpret_cast<uint32_t*>(bridge_dist + graph_degree);
  auto* __restrict__ stone_state  = reinterpret_cast<int*>(bridge_count + 1);

  std::uint32_t* __restrict__ smem_work_ptr = reinterpret_cast<std::uint32_t*>(terminate_flag + 1);
  if constexpr (kPassingTwoHop) {
    uintptr_t next_smem = reinterpret_cast<uintptr_t>(bridges + graph_degree);
    if ((filter_payload.flags & kCagraFilterNearestBridges) != 0) {
      next_smem = reinterpret_cast<uintptr_t>(bridge_count + 1);
      if constexpr (kStones) { next_smem += sizeof(int) * kTwoHopStoneStateWords; }
    }
    smem_work_ptr = reinterpret_cast<std::uint32_t*>(next_smem);
  }

  // Set when the filter has removed an entry of the itopk list. It shares its word with
  // terminate_flag: it is only read before pickup_next_parents, which overwrites the word.
  auto filter_flag = terminate_flag;

  const IndexT* const local_seed_ptr = seed_ptr ? seed_ptr + (num_seeds * query_id) : nullptr;

  auto may_hold_filtered_out = [&]() -> bool {
    if constexpr (!kPassingTwoHop) {
      return true;
    } else if constexpr (kStones) {
      return local_seed_ptr != nullptr ||
             ((filter_payload.flags & kCagraFilterStoneGateMask) != 0 && stone_state[1] != 0);
    } else {
      return local_seed_ptr != nullptr;
    }
  };

  auto count_from_bitset = [&]() {
    return (filter_payload.flags & kCagraFilterBridgeCountFromBitset) != 0 &&
           filter_words != nullptr;
  };
  uint32_t sampled_passing = 0;
  if (kPassingTwoHop && count_from_bitset()) {
    const uint64_t num_rows    = graph_size > 0 ? graph_size : smem_desc->size;
    const uint32_t num_words   = static_cast<uint32_t>((num_rows + 31) / 32);
    const uint32_t num_samples = two_hop_sample_count(num_words);
    for (uint32_t i = threadIdx.x; i < num_samples; i += blockDim.x) {
      const uint32_t w = two_hop_sample_position(i, num_words);
      sampled_passing += __popc(two_hop_sample_masked(filter_words[w], w, num_words, num_rows));
    }
  }

  if (threadIdx.x == 0) {
    terminate_flag[0] = 0;
    topk_ws[0]        = ~0u;
    if constexpr (kPassingTwoHop) {
      if ((filter_payload.flags & kCagraFilterNearestBridges) != 0) {
        *bridge_count =
          (filter_payload.flags & kCagraFilterBridgeCountFromBitset) != 0
            ? (count_from_bitset() ? 0u : graph_degree)
            : (filter_payload.flags & kCagraFilterBridgeCountMask) >> kCagraFilterBridgeCountShift;
      }
      if constexpr (kStones) {
        if ((filter_payload.flags & kCagraFilterStoneGateMask) != 0) {
          stone_state[0] = 0;
          stone_state[1] = 0;
        }
      }
    }
  }

  for (uint32_t i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {
    result_indices_buffer[i]   = invalid_index;
    result_distances_buffer[i] = utils::get_max_value<DistanceT>();
  }
  // Init hashmap
  IndexT* local_visited_hashmap_ptr;
  if (small_hash_bitlen) {
    local_visited_hashmap_ptr = visited_hash_buffer;
  } else {
    // The hash tables of all queries of a launch can have more than 2^32 entries.
    local_visited_hashmap_ptr =
      visited_hashmap_ptr + (static_cast<size_t>(hashmap::get_size(hash_bitlen)) * blockIdx.y);
  }
  hashmap::init(local_visited_hashmap_ptr, hash_bitlen, 0);
  __syncthreads();
  if constexpr (kPassingTwoHop) {
    if (sampled_passing != 0) { atomicAdd(bridge_count, sampled_passing); }
  }
  _CLK_REC(clk_init);

  // compute distance to randomly selecting nodes using JIT version
  _CLK_START();
  // Get dataset_size directly from base descriptor
  IndexT dataset_size = smem_desc->size;
  if constexpr (kPassingTwoHop) {
    if (local_seed_ptr == nullptr) {
      device::compute_distance_to_random_passing_nodes_jit<IndexT, DistanceT, DataT>(
        result_indices_buffer,
        result_distances_buffer,
        smem_desc,
        result_buffer_size,
        num_distilation,
        rand_xor_mask,
        local_visited_hashmap_ptr,
        hash_bitlen,
        static_cast<IndexT*>(nullptr),
        0u,
        query_id,
        gridDim.y,
        graph_size > 0 ? graph_size : dataset_size,
        node_filter_words,
        passes);
    } else {
      compute_distance_to_random_nodes_jit<IndexT, DistanceT, DataT>(result_indices_buffer,
                                                                     result_distances_buffer,
                                                                     smem_desc,
                                                                     result_buffer_size,
                                                                     num_distilation,
                                                                     rand_xor_mask,
                                                                     local_seed_ptr,
                                                                     num_seeds,
                                                                     local_visited_hashmap_ptr,
                                                                     hash_bitlen,
                                                                     (IndexT*)nullptr,
                                                                     0,
                                                                     0,
                                                                     1,
                                                                     graph_size);
    }
  } else {
    compute_distance_to_random_nodes_jit<IndexT, DistanceT, DataT>(result_indices_buffer,
                                                                   result_distances_buffer,
                                                                   smem_desc,
                                                                   result_buffer_size,
                                                                   num_distilation,
                                                                   rand_xor_mask,
                                                                   local_seed_ptr,
                                                                   num_seeds,
                                                                   local_visited_hashmap_ptr,
                                                                   hash_bitlen,
                                                                   (IndexT*)nullptr,
                                                                   0,
                                                                   0,
                                                                   1,
                                                                   graph_size);
  }
  __syncthreads();
  if constexpr (kPassingTwoHop) {
    if (count_from_bitset() && threadIdx.x == 0) {
      const uint64_t num_rows = graph_size > 0 ? graph_size : smem_desc->size;
      const uint64_t num_bits = two_hop_sample_rows(num_rows);
      *bridge_count           = two_hop_bridge_count(
        static_cast<float>(*bridge_count) / static_cast<float>(num_bits), graph_degree, kStones);
    }
  }
  _CLK_REC(clk_compute_1st_distance);

  std::uint32_t iter = 0;
  while (1) {
    // The search ends after this sort. Filter the nodes that have not been used as parents (the
    // others have been filtered already) before the sort: the itopk list and the candidate list
    // have no node in common here, and the removed entries end up after all others.
    if (iter + 1 == max_iteration && may_hold_filtered_out()) {
      for (unsigned i = threadIdx.x; i < result_buffer_size; i += blockDim.x) {
        const auto node_id = result_indices_buffer[i];
        if (node_id != invalid_index && (node_id & index_msb_1_mask) == 0 && !passes(node_id)) {
          result_distances_buffer[i] = utils::get_max_value<DistanceT>();
          result_indices_buffer[i]   = invalid_index;
          if (i < internal_topk) { *filter_flag = 1; }
        }
      }
      __syncthreads();
    }
    const bool itopk_filtered = *filter_flag != 0;

    // sort
    if constexpr (TOPK_BY_BITONIC_SORT) {
      assert(blockDim.x >= 64);
      const bool bitonic_sort_and_full_multi_warps = (max_candidates > 128) ? true : false;

      // reset small-hash table.
      if ((iter + 1) % small_hash_reset_interval == 0) {
        _CLK_START();
        unsigned hash_start_tid;
        if (blockDim.x == 32) {
          hash_start_tid = 0;
        } else if (blockDim.x == 64) {
          if (bitonic_sort_and_full_multi_warps || BITONIC_SORT_AND_MERGE_MULTI_WARPS) {
            hash_start_tid = 0;
          } else {
            hash_start_tid = 32;
          }
        } else {
          if (bitonic_sort_and_full_multi_warps || BITONIC_SORT_AND_MERGE_MULTI_WARPS) {
            hash_start_tid = 64;
          } else {
            hash_start_tid = 32;
          }
        }
        hashmap::init(local_visited_hashmap_ptr, hash_bitlen, hash_start_tid);
        _CLK_REC(clk_reset_hash);
      }

      // topk with bitonic sort
      _CLK_START();
      if (itopk_filtered) {
        // The merge below needs a sorted itopk list.
        move_invalid_to_end_of_list(result_indices_buffer, result_distances_buffer, internal_topk);
        __syncthreads();
      }
      topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
        result_distances_buffer,
        result_indices_buffer,
        max_itopk,
        internal_topk,
        result_distances_buffer + internal_topk,
        result_indices_buffer + internal_topk,
        max_candidates,
        search_width * graph_degree,
        topk_ws,
        (iter == 0));
      __syncthreads();
      _CLK_REC(clk_topk);
    } else {
      _CLK_START();
      if (itopk_filtered) {
        // The hint is the largest distance of the itopk list after the last sort. It is no upper
        // bound any more when entries have been removed.
        if (threadIdx.x == 0) { topk_ws[0] = ~0u; }
        __syncthreads();
      }
      // topk with radix block sort
      topk_by_radix_sort<IndexT>{}(max_itopk,
                                   internal_topk,
                                   result_buffer_size,
                                   reinterpret_cast<std::uint32_t*>(result_distances_buffer),
                                   result_indices_buffer,
                                   reinterpret_cast<std::uint32_t*>(result_distances_buffer),
                                   result_indices_buffer,
                                   nullptr,
                                   topk_ws,
                                   true,
                                   smem_work_ptr);
      _CLK_REC(clk_topk);

      // reset small-hash table
      if ((iter + 1) % small_hash_reset_interval == 0) {
        _CLK_START();
        hashmap::init(local_visited_hashmap_ptr, hash_bitlen);
        _CLK_REC(clk_reset_hash);
      }
    }
    __syncthreads();

    if (iter + 1 == max_iteration) { break; }

    // pick up next parents
    if (threadIdx.x < 32) {
      _CLK_START();
      pickup_next_parents<TOPK_BY_BITONIC_SORT, IndexT>(
        terminate_flag, parent_list_buffer, result_indices_buffer, internal_topk, search_width);
      _CLK_REC(clk_pickup_parents);
    }

    // restore small-hash table by putting internal-topk indices in it
    if ((iter + 1) % small_hash_reset_interval == 0) {
      const unsigned first_tid = ((blockDim.x <= 32) ? 0 : 32);
      _CLK_START();
      hashmap_restore(
        local_visited_hashmap_ptr, hash_bitlen, result_indices_buffer, internal_topk, first_tid);
      _CLK_REC(clk_restore_hash);
    }
    __syncthreads();

    if (*terminate_flag && iter >= min_iteration) { break; }

    __syncthreads();
    // compute the norms between child nodes and query node using JIT version
    _CLK_START();
    if constexpr (kPassingTwoHop) {
      if (threadIdx.x == 0) { result_position[0] = static_cast<int>(result_buffer_size); }
      __syncthreads();
      const uint32_t nearest_bridges =
        (filter_payload.flags & kCagraFilterNearestBridges) != 0 ? *bridge_count : 0u;
      const int stone_gate = static_cast<int>(
        (filter_payload.flags & kCagraFilterStoneGateMask) >> kCagraFilterStoneGateShift);
      for (uint32_t p = 0; p < search_width; p++) {
        const IndexT parent_slot = parent_list_buffer[p];
        if (parent_slot == invalid_index) { break; }
        if (result_position[0] <= static_cast<int>(internal_topk)) { break; }
        const IndexT parent_id = result_indices_buffer[parent_slot] & ~index_msb_1_mask;
        device::expand_passing_children_jit<IndexT, DistanceT, DataT, kStones>(
          result_indices_buffer,
          smem_desc,
          knn_graph,
          graph_degree,
          local_visited_hashmap_ptr,
          hash_bitlen,
          static_cast<IndexT*>(nullptr),
          0u,
          parent_id,
          bridges,
          result_position,
          static_cast<int>(internal_topk),
          node_filter_words,
          passes,
          nearest_bridges,
          bridge_dist,
          stone_state,
          stone_gate);
      }
      device::finalize_passing_child_distances_jit<true>(result_indices_buffer,
                                                         result_distances_buffer,
                                                         smem_desc,
                                                         result_position,
                                                         static_cast<int>(internal_topk),
                                                         static_cast<int>(result_buffer_size));
      if (threadIdx.x == 0) { *filter_flag = 0; }
    } else {
      compute_distance_to_child_nodes_jit<IndexT, DistanceT, DataT>(
        result_indices_buffer + internal_topk,
        result_distances_buffer + internal_topk,
        smem_desc,
        knn_graph,
        graph_degree,
        local_visited_hashmap_ptr,
        hash_bitlen,
        (IndexT*)nullptr,
        0u,
        parent_list_buffer,
        result_indices_buffer,
        search_width);
      if (threadIdx.x == 0) { *filter_flag = 0; }
    }
    // Critical: __syncthreads() must be reached by ALL threads
    // If any thread is stuck in compute_distance_to_child_nodes_jit, this will hang
    __syncthreads();
    _CLK_REC(clk_compute_distance);

    if (may_hold_filtered_out()) {
      for (unsigned p = threadIdx.x; p < search_width; p += blockDim.x) {
        if (parent_list_buffer[p] != invalid_index) {
          const auto parent_id = result_indices_buffer[parent_list_buffer[p]] & ~index_msb_1_mask;
          if (!passes(parent_id)) {
            result_distances_buffer[parent_list_buffer[p]] = utils::get_max_value<DistanceT>();
            result_indices_buffer[parent_list_buffer[p]]   = invalid_index;
            *filter_flag                                   = 1;
          }
        }
      }
      __syncthreads();
    }

    iter++;
  }

  // NB: The indices pointer is tagged with its element size.
  const uint32_t index_element_tag = result_indices_ptr & 0x3;
  result_indices_ptr ^= index_element_tag;
  auto write_indices =
    index_element_tag == 3
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint64_t*>(ptr)[i] = static_cast<uint64_t>(x); }
    : index_element_tag == 2
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint32_t*>(ptr)[i] = static_cast<uint32_t>(x); }
    : index_element_tag == 1
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint16_t*>(ptr)[i] = static_cast<uint16_t>(x); }
      : [](uintptr_t ptr, uint32_t i, SourceIndexT x) {
          reinterpret_cast<uint8_t*>(ptr)[i] = static_cast<uint8_t>(x);
        };
  for (std::uint32_t i = threadIdx.x; i < top_k; i += blockDim.x) {
    unsigned j  = i + (top_k * query_id);
    unsigned ii = i;
    if constexpr (TOPK_BY_BITONIC_SORT) { ii = device::swizzling(i); }
    if (result_distances_ptr != nullptr) { result_distances_ptr[j] = result_distances_buffer[ii]; }

    auto internal_index =
      result_indices_buffer[ii] & ~index_msb_1_mask;  // clear most significant bit
    // A slot that the search could not fill has no source index.
    const bool no_source =
      source_indices_ptr != nullptr && internal_index == (invalid_index & ~index_msb_1_mask);
    auto source_index =
      no_source ? static_cast<SourceIndexT>(invalid_index) : to_source_index(internal_index);
    write_indices(result_indices_ptr, j, source_index);
  }
  if (threadIdx.x == 0 && num_executed_iterations != nullptr) {
    num_executed_iterations[query_id] = iter + 1;
  }
#ifdef _CLK_BREAKDOWN
  if ((threadIdx.x == 0 || threadIdx.x == blockDim.x - 1) && ((query_id * 3) % gridDim.y < 3)) {
    printf(
      "%s:%d "
      "query, %d, thread, %d"
      ", init, %lu"
      ", 1st_distance, %lu"
      ", topk, %lu"
      ", reset_hash, %lu"
      ", pickup_parents, %lu"
      ", restore_hash, %lu"
      ", distance, %lu"
      "\n",
      __FILE__,
      __LINE__,
      query_id,
      threadIdx.x,
      clk_init,
      clk_compute_1st_distance,
      clk_topk,
      clk_reset_hash,
      clk_pickup_parents,
      clk_restore_hash,
      clk_compute_distance);
  }
#endif
}

// JIT device implementation - called from extern "C" __global__ entry in generated .cu
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          bool kPassingTwoHop = false,
          bool kStones        = false>
__device__ void search_kernel_jit(
  uintptr_t result_indices_ptr,
  DistanceT* const result_distances_ptr,
  const std::uint32_t top_k,
  const DataT* const queries_ptr,
  const IndexT* const knn_graph,
  const std::uint32_t graph_degree,
  const SourceIndexT* source_indices_ptr,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* seed_ptr,
  const uint32_t num_seeds,
  IndexT* const visited_hashmap_ptr,
  const std::uint32_t max_candidates,
  const std::uint32_t max_itopk,
  const std::uint32_t internal_topk,
  const std::uint32_t search_width,
  const std::uint32_t min_iteration,
  const std::uint32_t max_iteration,
  std::uint32_t* const num_executed_iterations,
  const std::uint32_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  const std::uint32_t small_hash_reset_interval,
  const std::uint32_t query_id_offset,  // Offset to add to query_id when calling filter
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  const IndexT graph_size,
  cagra_sample_filter<SourceIndexT> filter_payload)
{
  const auto query_id = blockIdx.y;
  search_core<TOPK_BY_BITONIC_SORT,
              BITONIC_SORT_AND_MERGE_MULTI_WARPS,
              DataT,
              IndexT,
              DistanceT,
              SourceIndexT,
              kPassingTwoHop,
              kStones>(result_indices_ptr,
                            result_distances_ptr,
                            top_k,
                            queries_ptr,
                            knn_graph,
                            graph_degree,
                            source_indices_ptr,
                            num_distilation,
                            rand_xor_mask,
                            seed_ptr,
                            num_seeds,
                            visited_hashmap_ptr,
                            max_candidates,
                            max_itopk,
                            internal_topk,
                            search_width,
                            min_iteration,
                            max_iteration,
                            num_executed_iterations,
                            hash_bitlen,
                            small_hash_bitlen,
                            small_hash_reset_interval,
                            query_id,
                            query_id_offset,
                            dataset_desc,
                            filter_payload,
                            graph_size);
}

// JIT persistent device implementation - called from extern "C" __global__ entry in generated .cu
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          bool kPassingTwoHop = false,
          bool kStones        = false>
__device__ void search_single_cta_p_impl(
  worker_handle_t* worker_handles,
  job_desc_t<job_desc_traits<DataT, IndexT, DistanceT>>* job_descriptors,
  uint32_t* completion_counters,
  const IndexT* const knn_graph,  // [dataset_size, graph_degree]
  const std::uint32_t graph_degree,
  const SourceIndexT* source_indices_ptr,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* seed_ptr,  // [num_queries, num_seeds]
  const uint32_t num_seeds,
  IndexT* const visited_hashmap_ptr,  // [num_queries, 1 << hash_bitlen]
  const std::uint32_t max_candidates,
  const std::uint32_t max_itopk,
  const std::uint32_t internal_topk,
  const std::uint32_t search_width,
  const std::uint32_t min_iteration,
  const std::uint32_t max_iteration,
  std::uint32_t* const num_executed_iterations,  // [num_queries]
  const std::uint32_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  const std::uint32_t small_hash_reset_interval,
  const std::uint32_t query_id_offset,  // Offset to add to query_id when calling filter
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  const IndexT graph_size,
  cagra_sample_filter<SourceIndexT> filter_payload)
{
  using job_desc_type = job_desc_t<job_desc_traits<DataT, IndexT, DistanceT>>;
  __shared__ typename job_desc_type::input_t job_descriptor;
  __shared__ worker_handle_t::data_t worker_data;

  auto& worker_handle = worker_handles[blockIdx.y].data;
  uint32_t job_ix;

  while (true) {
    // wait the writing phase
    if (threadIdx.x == 0) {
      worker_handle_t::data_t worker_data_local;
      do {
        worker_data_local = worker_handle.load(cuda::memory_order_relaxed);
      } while (worker_data_local.handle == kWaitForWork);
      if (worker_data_local.handle != kNoMoreWork) {
        worker_handle.store({kWaitForWork}, cuda::memory_order_relaxed);
      }
      job_ix = worker_data_local.value.desc_id;
      cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
      worker_data = worker_data_local;
    }
    if (threadIdx.x < raft::WarpSize) {
      // Sync one warp and copy descriptor data
      static_assert(job_desc_type::kBlobSize <= raft::WarpSize);
      constexpr uint32_t kMaxJobsNum = 8192;
      job_ix                         = raft::shfl(job_ix, 0);
      if (threadIdx.x < job_desc_type::kBlobSize && job_ix < kMaxJobsNum) {
        job_descriptor.blob[threadIdx.x] = job_descriptors[job_ix].input.blob[threadIdx.x];
      }
    }
    __syncthreads();
    if (worker_data.handle == kNoMoreWork) { break; }

    // reading phase
    auto result_indices_ptr    = job_descriptor.value.result_indices_ptr;
    auto* result_distances_ptr = job_descriptor.value.result_distances_ptr;
    auto* queries_ptr          = job_descriptor.value.queries_ptr;
    auto top_k                 = job_descriptor.value.top_k;
    auto n_queries             = job_descriptor.value.n_queries;
    auto query_id              = worker_data.value.query_id;

    // work phase - use JIT search_core
    search_core<TOPK_BY_BITONIC_SORT,
                BITONIC_SORT_AND_MERGE_MULTI_WARPS,
                DataT,
                IndexT,
                DistanceT,
                SourceIndexT,
                kPassingTwoHop,
                kStones>(result_indices_ptr,
                              result_distances_ptr,
                              top_k,
                              queries_ptr,
                              knn_graph,
                              graph_degree,
                              source_indices_ptr,
                              num_distilation,
                              rand_xor_mask,
                              seed_ptr,
                              num_seeds,
                              visited_hashmap_ptr,
                              max_candidates,
                              max_itopk,
                              internal_topk,
                              search_width,
                              min_iteration,
                              max_iteration,
                              num_executed_iterations,
                              hash_bitlen,
                              small_hash_bitlen,
                              small_hash_reset_interval,
                              query_id,
                              query_id_offset,
                              dataset_desc,
                              filter_payload,
                              graph_size);

    // make sure all writes are visible even for the host
    //     (e.g. when result buffers are in pinned memory)
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);

    // arrive to mark the end of the work phase
    __syncthreads();
    if (threadIdx.x == 0) {
      auto completed_count = atomicInc(completion_counters + job_ix, n_queries - 1) + 1;
      if (completed_count >= n_queries) {
        job_descriptors[job_ix].completion_flag.store(true, cuda::memory_order_relaxed);
      }
    }
  }
}

// Multi-partition variant of search_kernel_jit. Grid is (1, num_queries, num_partitions); each
// CTA handles one (query, partition) pair via search_core with that partition's dataset_desc,
// graph, and graph_degree. Hashmap is partition-major [num_partitions, num_queries, hash_size];
// result buffers are partition-major [num_partitions, num_queries, top_k].
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT>
__device__ void search_single_cta_mp_impl(
  const multi_partition_desc_t<DataT, IndexT, DistanceT>* partitions,
  const DataT* queries_ptr,
  IndexT* intermediate_neighbors_ptr,
  DistanceT* intermediate_distances_ptr,
  const std::uint32_t top_k,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const std::uint32_t num_seeds,
  IndexT* visited_hashmap_ptr,
  const std::uint32_t max_candidates,
  const std::uint32_t max_itopk,
  const std::uint32_t internal_topk,
  const std::uint32_t search_width,
  const std::uint32_t min_iteration,
  const std::uint32_t max_iteration,
  std::uint32_t* num_executed_iterations,
  const std::uint32_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  const std::uint32_t small_hash_reset_interval,
  const std::uint32_t query_id_offset)
{
  const uint32_t query_id = blockIdx.y;
  const uint32_t part_id  = blockIdx.z;
  const auto& part        = partitions[part_id];

  // Each partition carries its own bitset (a view into the combined buffer); test it with the plain
  // bitset sample_filter fragment at partition-local indices.
  cagra_bitset<SourceIndexT> part_bitset{part.bitset_ptr,
                                         static_cast<SourceIndexT>(part.bitset_len),
                                         static_cast<SourceIndexT>(part.original_nbits)};
  cagra_sample_filter<SourceIndexT> filter_payload{};
  filter_payload.filter_data = (part.bitset_ptr != nullptr) ? &part_bitset : nullptr;

  IndexT* part_hashmap_ptr = (visited_hashmap_ptr != nullptr)
                               ? visited_hashmap_ptr + part_id * static_cast<size_t>(gridDim.y) *
                                                         hashmap::get_size(hash_bitlen)
                               : nullptr;

  const size_t partition_offset    = static_cast<size_t>(part_id) * gridDim.y * top_k;
  IndexT* part_result_indices      = intermediate_neighbors_ptr + partition_offset;
  DistanceT* part_result_distances = intermediate_distances_ptr + partition_offset;

  constexpr uintptr_t kTag           = raft::Pow2<sizeof(IndexT)>::Log2;
  const uintptr_t tagged_indices_ptr = reinterpret_cast<uintptr_t>(part_result_indices) | kTag;

  search_core<TOPK_BY_BITONIC_SORT,
              BITONIC_SORT_AND_MERGE_MULTI_WARPS,
              DataT,
              IndexT,
              DistanceT,
              SourceIndexT>(tagged_indices_ptr,
                            part_result_distances,
                            top_k,
                            queries_ptr,
                            part.graph,
                            part.graph_degree,
                            static_cast<const SourceIndexT*>(nullptr),
                            num_distilation,
                            rand_xor_mask,
                            static_cast<const IndexT*>(nullptr),
                            num_seeds,
                            part_hashmap_ptr,
                            max_candidates,
                            max_itopk,
                            internal_topk,
                            search_width,
                            min_iteration,
                            max_iteration,
                            num_executed_iterations,
                            hash_bitlen,
                            small_hash_bitlen,
                            small_hash_reset_interval,
                            query_id,
                            query_id_offset,
                            part.dataset_desc,
                            filter_payload,
                            /*graph_size=*/IndexT{0});
}

}  // namespace cuvs::neighbors::cagra::detail::single_cta_search
