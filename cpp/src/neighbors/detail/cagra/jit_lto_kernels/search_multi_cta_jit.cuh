/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

#include "../hashmap.hpp"
#include "../utils.hpp"

#include <neighbors/detail/cagra/multi_partition_desc.hpp>
#include <neighbors/detail/cagra/search_multi_cta_helpers.cuh>

#include <raft/util/integer_utils.hpp>

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

#ifdef _CLK_BREAKDOWN
#include <cstdio>
#endif

#include "cagra_filter_payload.cuh"
#include "device_common_jit.cuh"
#include "two_hop_jit.cuh"
#include "extern_device_functions.cuh"

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

using cuvs::neighbors::cagra::detail::device::compute_distance_to_child_nodes_jit;
using cuvs::neighbors::cagra::detail::device::compute_distance_to_random_nodes_jit;
using cuvs::neighbors::detail::sample_filter;

using cuvs::neighbors::cagra::detail::device::compute_distance_to_passing_child_nodes_jit;
using cuvs::neighbors::cagra::detail::device::compute_distance_to_random_passing_nodes_jit;

// Shared MULTI_CTA search body for both single-partition and multi-partition kernels.
//
// The multi-partition launch is a strict generalization of the single-partition one: it adds a
// partition axis on blockIdx.z. The single-partition kernel launches a 2D grid (gridDim.z == 1,
// blockIdx.z == 0), so `row` collapses to `query_id` and `num_blocks` collapses to the 2D form.
// Per-partition differences are passed in as parameters:
//   - graph_degree:        per-partition degree used for traversal
//   - buffer_graph_degree: degree used to size result_buffer (max across partitions for mp, so the
//                          smem layout is uniform across the grid; == graph_degree
//                          single-partition)
//   - source_indices_ptr / seed_ptr / num_seeds / num_executed_iterations / graph_size:
//                          single-partition passes real values; mp passes nullptr / 0
//   - the filter payload carries this partition's own bitset (multi_partition_desc_t::bitset_ptr),
//     tested at partition-local indices
//
// kPassingTwoHop selects the traversal at compile time: PASSING_TWO_HOP (true) or SCORE_ALL (false,
// the default), and kStones, with PASSING_TWO_HOP, the stepping stones (see
// compute_distance_to_passing_child_nodes_jit). Each combination has its own kernel entry points
// (search_multi_cta_kernel.cu.in), so that no kernel holds the code of another; select_and_run()
// chooses the entry point. The kernel with stepping stones also holds the two filtering steps of
// SCORE_ALL, which it runs only in a walk that has inserted a stone (may_hold_filtered_out below).
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          bool kPassingTwoHop = false,
          bool kStones        = false,
          typename BitsetT    = cagra_bitset<SourceIndexT>>
RAFT_DEVICE_INLINE_FUNCTION void search_core(
  IndexT* const result_indices_ptr,       // [num_queries, num_cta_per_query, itopk_size]
  DistanceT* const result_distances_ptr,  // [num_queries, num_cta_per_query, itopk_size]
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  const DataT* const queries_ptr,  // [num_queries, dataset_dim]
  const IndexT* const knn_graph,   // [dataset_size, graph_degree]
  const uint32_t max_elements,
  const uint32_t graph_degree,
  const uint32_t buffer_graph_degree,
  const SourceIndexT* source_indices_ptr,  // [num_queries, search_width]
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* seed_ptr,  // [num_queries, num_seeds]
  const uint32_t num_seeds,
  const uint32_t visited_hash_bitlen,
  IndexT* const traversed_hashmap_ptr,  // [num_queries, 1 << traversed_hash_bitlen]
  const uint32_t traversed_hash_bitlen,
  const uint32_t itopk_size,
  const uint32_t min_iteration,
  const uint32_t max_iteration,
  uint32_t* const num_executed_iterations, /* stats */
  const IndexT graph_size,
  const uint32_t query_id_offset,  // Offset to add to query_id when calling filter
  cagra_sample_filter<SourceIndexT> filter_payload)
{
  using DATA_T     = DataT;
  using INDEX_T    = IndexT;
  using DISTANCE_T = DistanceT;

  // Maps a graph node id to its source index (for output and filtering). The multi-partition bit
  // offset is NOT folded in here — it applies only to the bitset test below, not to output indices.
  auto to_source_index = [source_indices_ptr](INDEX_T x) {
    return source_indices_ptr == nullptr ? static_cast<SourceIndexT>(x) : source_indices_ptr[x];
  };

  const auto num_queries       = gridDim.y;
  const auto query_id          = blockIdx.y;
  const auto num_cta_per_query = gridDim.x;
  const auto cta_id            = blockIdx.x;  // local CTA ID
  const auto partition_id      = blockIdx.z;
  // Generalized row index: single-partition launches gridDim.z == 1 so row == query_id.
  const auto row = partition_id * num_queries + query_id;

  // PASSING_TWO_HOP is used only without seed nodes (seed_ptr == nullptr): select_and_run()
  // launches the PASSING_TWO_HOP entry points for kCagraFilterPassingTwoHop without seed nodes.
  // Seed nodes supplied by the caller are not filtered, so a search with seed nodes uses the
  // SCORE_ALL traversal, which removes the filtered-out nodes from the result buffer. The host does
  // not pass seed nodes to this kernel at present.
  constexpr bool passing_two_hop = kPassingTwoHop;
  static_assert(passing_two_hop || !kStones, "stepping stones are part of PASSING_TWO_HOP");

  // Filter setup (see the kCagraFilter* flags in cagra_filter_payload.cuh):
  //   - kCagraFilterQueryBitsets: filter_words is the bitset of this query. A null pointer means
  //                               that the query is not filtered.
  //   - kCagraFilterBitsetWords:  filter_words is the bitset of the filter object.
  //   - otherwise:                filter_words is null and `passes` calls the linked
  //                               sample_filter.
  const bool has_query_bitsets = (filter_payload.flags & kCagraFilterQueryBitsets) != 0;
  const uint32_t* filter_words = nullptr;
  if (has_query_bitsets) {
    filter_words =
      static_cast<const uint32_t* const*>(filter_payload.filter_data)[query_id + query_id_offset];
  } else if (filter_payload.flags & kCagraFilterBitsetWords) {
    filter_words = static_cast<const BitsetT*>(filter_payload.filter_data)->bitset_ptr;
  }
  auto passes = [&](const INDEX_T node) -> bool {
    const auto source = to_source_index(node);
    if (filter_words != nullptr) { return (filter_words[source >> 5] >> (source & 31u)) & 1u; }
    if (has_query_bitsets) { return true; }
    return sample_filter<SourceIndexT>(
      query_id + query_id_offset, source, filter_payload.sample_filter_data());
  };
  // filter_words is indexed by source index. It can be indexed by graph node id only when the
  // two are identical, i.e. when there is no source index mapping (source_indices_ptr == nullptr).
  const uint32_t* const node_filter_words =
    (source_indices_ptr == nullptr) ? filter_words : nullptr;

#ifdef _CLK_BREAKDOWN
  uint64_t clk_init                 = 0;
  uint64_t clk_compute_1st_distance = 0;
  uint64_t clk_topk                 = 0;
  uint64_t clk_pickup_parents       = 0;
  uint64_t clk_compute_distance     = 0;
  uint64_t clk_start;
#define _CLK_START() clk_start = clock64()
#define _CLK_REC(V)  V += clock64() - clk_start;
#else
#define _CLK_START()
#define _CLK_REC(V)
#endif
  _CLK_START();

  extern __shared__ uint8_t smem[];

  // Layout of result_buffer
  // +----------------+---------+---------------------------+
  // | internal_top_k | padding | neighbors of parent nodes |
  // | <itopk_size>   | upto 32 | <graph_degree>            |
  // +----------------+---------+---------------------------+
  // |<---        result_buffer_size_32                 --->|
  const auto result_buffer_size    = itopk_size + buffer_graph_degree;
  const auto result_buffer_size_32 = raft::round_up_safe<uint32_t>(result_buffer_size, 32);
  assert(result_buffer_size_32 <= max_elements);

  // Get smem_ws_size_in_bytes directly from base descriptor
  uint32_t smem_ws_size_in_bytes = dataset_desc->smem_ws_size_in_bytes();

  auto smem_desc =
    setup_workspace<DataT, IndexT, DistanceT>(dataset_desc, smem, queries_ptr, query_id);

  auto* __restrict__ result_indices_buffer =
    reinterpret_cast<INDEX_T*>(smem + smem_ws_size_in_bytes);
  auto* __restrict__ result_distances_buffer =
    reinterpret_cast<DISTANCE_T*>(result_indices_buffer + result_buffer_size_32);
  auto* __restrict__ local_visited_hashmap_ptr =
    reinterpret_cast<INDEX_T*>(result_distances_buffer + result_buffer_size_32);
  auto* __restrict__ parent_indices_buffer =
    reinterpret_cast<INDEX_T*>(local_visited_hashmap_ptr + hashmap::get_size(visited_hash_bitlen));
  auto* __restrict__ result_position = reinterpret_cast<int*>(parent_indices_buffer + 1);
  // [graph_degree] Neighbors of the parent that are filtered out (bridges). The host adds this
  // buffer to the shared memory only for PASSING_TWO_HOP (see smem_size in search_multi_cta.cuh).
  auto* __restrict__ bridges = reinterpret_cast<INDEX_T*>(result_position + 1);
  // [graph_degree] Distances of the bridges, then the number of bridges that the second hop
  // follows. The host adds them to the shared memory when the search may follow only the nearest
  // bridges (kCagraFilterNearestBridges; see smem_size in search_multi_cta.cuh).
  auto* __restrict__ bridge_dist  = reinterpret_cast<DISTANCE_T*>(bridges + buffer_graph_degree);
  auto* __restrict__ bridge_count = reinterpret_cast<uint32_t*>(bridge_dist + buffer_graph_degree);
  // [kTwoHopStoneStateWords] Stepping stones (kCagraFilterStoneGateMask): the walk's balance and
  // whether the walk has inserted a stone (see compute_distance_to_passing_child_nodes_jit). The
  // host adds them to the shared memory only for a search with stepping stones (select_and_run).
  auto* __restrict__ stone_state = reinterpret_cast<int*>(bridge_count + 1);
  // Whether the result buffer can hold nodes that are filtered out, which the two filtering steps
  // below remove: always for SCORE_ALL; for PASSING_TWO_HOP only with stepping stones, in a walk
  // that has inserted one.
  auto may_hold_filtered_out = [&]() -> bool {
    if constexpr (!passing_two_hop) {
      return true;
    } else if constexpr (kStones) {
      return (filter_payload.flags & kCagraFilterStoneGateMask) != 0 && stone_state[1] != 0;
    } else {
      return false;
    }
  };
  // kCagraFilterBridgeCountFromBitset with a bitset for this query (a query whose query_bitsets
  // pointer is null is not filtered and has no bridges): every thread block of the query counts the
  // set bits in the same words of the bitset (two_hop_sample_position), so that all of them follow
  // the same number of bridges. The host sets the flag only for an index without source indices,
  // whose bitset is indexed by graph node id.
  auto count_from_bitset = [&]() {
    return (filter_payload.flags & kCagraFilterBridgeCountFromBitset) != 0 &&
           filter_words != nullptr;
  };
  uint32_t sampled_passing = 0;
  if (passing_two_hop && count_from_bitset()) {
    const uint64_t num_rows    = graph_size > 0 ? graph_size : smem_desc->size;
    const uint32_t num_words   = static_cast<uint32_t>((num_rows + 31) / 32);
    const uint32_t num_samples = two_hop_sample_count(num_words);
    for (uint32_t i = threadIdx.x; i < num_samples; i += blockDim.x) {
      const uint32_t w = two_hop_sample_position(i, num_words);
      sampled_passing += __popc(two_hop_sample_masked(filter_words[w], w, num_words, num_rows));
    }
  }

  INDEX_T* const local_traversed_hashmap_ptr =
    traversed_hashmap_ptr + (hashmap::get_size(traversed_hash_bitlen) * row);

  constexpr INDEX_T invalid_index    = ~static_cast<INDEX_T>(0);
  constexpr INDEX_T index_msb_1_mask = utils::gen_index_msb_1_mask<INDEX_T>::value;

  for (unsigned i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {
    result_indices_buffer[i]   = invalid_index;
    result_distances_buffer[i] = utils::get_max_value<DISTANCE_T>();
  }
  hashmap::init<INDEX_T>(local_visited_hashmap_ptr, visited_hash_bitlen);
  if (passing_two_hop && (filter_payload.flags & kCagraFilterNearestBridges) != 0 &&
      threadIdx.x == 0) {
    *bridge_count =
      (filter_payload.flags & kCagraFilterBridgeCountFromBitset) != 0
        ? (count_from_bitset() ? 0u : graph_degree)
        : (filter_payload.flags & kCagraFilterBridgeCountMask) >> kCagraFilterBridgeCountShift;
  }
  if constexpr (kStones) {
    if ((filter_payload.flags & kCagraFilterStoneGateMask) != 0 && threadIdx.x == 0) {
      stone_state[0] = 0;
      stone_state[1] = 0;
    }
  }
  __syncthreads();
  if (sampled_passing != 0) { atomicAdd(bridge_count, sampled_passing); }
  _CLK_REC(clk_init);

  // compute distance to randomly selecting nodes using JIT version
  _CLK_START();
  const INDEX_T* const local_seed_ptr = seed_ptr ? seed_ptr + (num_seeds * query_id) : nullptr;
  uint32_t block_id                   = cta_id + (num_cta_per_query * row);
  uint32_t num_blocks                 = num_cta_per_query * num_queries * gridDim.z;

  if constexpr (passing_two_hop) {
    compute_distance_to_random_passing_nodes_jit<IndexT, DistanceT, DataT>(
      result_indices_buffer,
      result_distances_buffer,
      smem_desc,
      graph_degree,
      num_distilation,
      rand_xor_mask,
      local_visited_hashmap_ptr,
      visited_hash_bitlen,
      local_traversed_hashmap_ptr,
      traversed_hash_bitlen,
      block_id,
      num_blocks,
      graph_size > 0 ? graph_size : smem_desc->size,
      node_filter_words,
      passes);
  } else {
    compute_distance_to_random_nodes_jit<IndexT, DistanceT, DataT>(result_indices_buffer,
                                                                   result_distances_buffer,
                                                                   smem_desc,
                                                                   graph_degree,
                                                                   num_distilation,
                                                                   rand_xor_mask,
                                                                   local_seed_ptr,
                                                                   num_seeds,
                                                                   local_visited_hashmap_ptr,
                                                                   visited_hash_bitlen,
                                                                   local_traversed_hashmap_ptr,
                                                                   traversed_hash_bitlen,
                                                                   block_id,
                                                                   num_blocks,
                                                                   graph_size);
  }
  __syncthreads();
  if (passing_two_hop && count_from_bitset() && threadIdx.x == 0) {
    // The share of rows that pass the query's filter, from the bits counted above.
    const uint64_t num_rows = graph_size > 0 ? graph_size : smem_desc->size;
    const uint64_t num_bits = two_hop_sample_rows(num_rows);
    *bridge_count           = two_hop_bridge_count(
      static_cast<float>(*bridge_count) / static_cast<float>(num_bits), graph_degree, kStones);
  }
  _CLK_REC(clk_compute_1st_distance);

  uint32_t iter = 0;
  while (1) {
    _CLK_START();
    if (threadIdx.x < 32) {
      // [1st warp] Topk with bitonic sort
      if constexpr (std::is_same_v<INDEX_T, uint32_t>) {
        // use a non-template wrapper function to avoid pre-inlining the topk_by_bitonic_sort
        // function (vs post-inlining, this impacts register pressure)
        if (max_elements <= 64) {
          topk_by_bitonic_sort_wrapper_64(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        } else if (max_elements <= 128) {
          topk_by_bitonic_sort_wrapper_128(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        } else {
          assert(max_elements <= 256);
          topk_by_bitonic_sort_wrapper_256(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        }
      } else {
        if (max_elements <= 64) {
          topk_by_bitonic_sort<64, INDEX_T>(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        } else if (max_elements <= 128) {
          topk_by_bitonic_sort<128, INDEX_T>(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        } else {
          assert(max_elements <= 256);
          topk_by_bitonic_sort<256, INDEX_T>(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        }
      }
    }
    __syncthreads();
    _CLK_REC(clk_topk);

    if (iter + 1 >= max_iteration) { break; }

    _CLK_START();
    if (threadIdx.x < 32) {
      // [1st warp] Pick up a next parent
      pickup_next_parent<INDEX_T, DISTANCE_T>(parent_indices_buffer,
                                              result_indices_buffer,
                                              result_distances_buffer,
                                              local_traversed_hashmap_ptr,
                                              traversed_hash_bitlen);
    } else {
      // [Other warps] Reset visited hashmap
      hashmap::init<INDEX_T>(local_visited_hashmap_ptr, visited_hash_bitlen, 32);
    }
    __syncthreads();
    _CLK_REC(clk_pickup_parents);

    if ((parent_indices_buffer[0] == invalid_index) && (iter >= min_iteration)) { break; }

    _CLK_START();
    for (unsigned i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {
      INDEX_T index = result_indices_buffer[i];
      if (index == invalid_index) { continue; }
      if ((i >= itopk_size) && (index & index_msb_1_mask)) {
        // Remove nodes kicked out of the itopk list from the traversed hash table.
        hashmap::remove<INDEX_T>(
          local_traversed_hashmap_ptr, traversed_hash_bitlen, index & ~index_msb_1_mask);
        result_indices_buffer[i]   = invalid_index;
        result_distances_buffer[i] = utils::get_max_value<DISTANCE_T>();
      } else {
        // Restore visited hashmap by putting nodes on result buffer in it.
        index &= ~index_msb_1_mask;
        hashmap::insert(local_visited_hashmap_ptr, visited_hash_bitlen, index);
      }
    }
    // Initialize buffer for compute_distance_to_child_nodes.
    if (threadIdx.x == blockDim.x - 1) { result_position[0] = result_buffer_size_32; }
    __syncthreads();

    // Compute the norms between child nodes and query node using JIT version
    if constexpr (passing_two_hop) {
      const INDEX_T parent_slot = parent_indices_buffer[0];
      const INDEX_T parent_id   = (parent_slot != invalid_index)
                                    ? (result_indices_buffer[parent_slot] & ~index_msb_1_mask)
                                    : invalid_index;
      compute_distance_to_passing_child_nodes_jit<IndexT, DistanceT, DataT, kStones>(
        result_indices_buffer,
        result_distances_buffer,
        smem_desc,
        knn_graph,
        graph_degree,
        local_visited_hashmap_ptr,
        visited_hash_bitlen,
        local_traversed_hashmap_ptr,
        traversed_hash_bitlen,
        parent_id,
        bridges,
        result_position,
        static_cast<int>(itopk_size),
        static_cast<int>(result_buffer_size_32),
        node_filter_words,
        passes,
        (filter_payload.flags & kCagraFilterNearestBridges) != 0 ? *bridge_count : 0u,
        bridge_dist,
        stone_state,
        static_cast<int>((filter_payload.flags & kCagraFilterStoneGateMask) >>
                         kCagraFilterStoneGateShift));
    } else {
      compute_distance_to_child_nodes_jit<IndexT, DistanceT, DataT, 0>(result_indices_buffer,
                                                                       result_distances_buffer,
                                                                       smem_desc,
                                                                       knn_graph,
                                                                       graph_degree,
                                                                       local_visited_hashmap_ptr,
                                                                       visited_hash_bitlen,
                                                                       local_traversed_hashmap_ptr,
                                                                       traversed_hash_bitlen,
                                                                       parent_indices_buffer,
                                                                       result_indices_buffer,
                                                                       1,
                                                                       result_position,
                                                                       result_buffer_size_32);
    }
    __syncthreads();

    // Check the state of the nodes in the result buffer which were not updated
    // by the compute_distance_to_child_nodes above, and if it cannot be used as
    // a parent node, it is deactivated.
    for (uint32_t i = threadIdx.x; i < result_position[0]; i += blockDim.x) {
      INDEX_T index = result_indices_buffer[i];
      if (index == invalid_index || index & index_msb_1_mask) { continue; }
      if (hashmap::search<INDEX_T, 1>(local_traversed_hashmap_ptr, traversed_hash_bitlen, index)) {
        result_indices_buffer[i]   = invalid_index;
        result_distances_buffer[i] = utils::get_max_value<DISTANCE_T>();
      }
    }
    __syncthreads();
    _CLK_REC(clk_compute_distance);

    // Filtering - remove the parent from the result buffer if it is filtered out. PASSING_TWO_HOP
    // needs it only in a walk that has inserted a stepping stone (may_hold_filtered_out): a stone
    // leaves the result buffer after its expansion, and every other node in it passes the filter.
    if (may_hold_filtered_out()) {
      for (unsigned p = threadIdx.x; p < 1; p += blockDim.x) {
        if (parent_indices_buffer[p] != invalid_index) {
          const auto parent_id =
            result_indices_buffer[parent_indices_buffer[p]] & ~index_msb_1_mask;
          if (!passes(parent_id)) {
            // If the parent must not be in the resulting top-k list, remove from the parent list
            result_distances_buffer[parent_indices_buffer[p]] = utils::get_max_value<DISTANCE_T>();
            result_indices_buffer[parent_indices_buffer[p]]   = invalid_index;
          }
        }
      }
      __syncthreads();
    }

    iter++;
  }

  // Filtering - remove the filtered-out nodes from the result buffer: for PASSING_TWO_HOP, the
  // stepping stones that were not expanded (see above).
  if (may_hold_filtered_out()) {
    for (uint32_t i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {
      INDEX_T index = result_indices_buffer[i];
      if (index == invalid_index) { continue; }
      index &= ~index_msb_1_mask;
      if (!passes(index)) {
        result_indices_buffer[i]   = invalid_index;
        result_distances_buffer[i] = utils::get_max_value<DISTANCE_T>();
      }
    }
    __syncthreads();
  }

  // Output search results (1st warp only).
  if (threadIdx.x < 32) {
    uint32_t offset = 0;
    for (uint32_t i = threadIdx.x; i < result_buffer_size_32; i += 32) {
      INDEX_T index = result_indices_buffer[i];
      bool is_valid = false;
      if (index != invalid_index) {
        if (index & index_msb_1_mask) {
          is_valid = true;
          index &= ~index_msb_1_mask;
        } else if ((offset < itopk_size) &&
                   hashmap::insert<INDEX_T, 1>(
                     local_traversed_hashmap_ptr, traversed_hash_bitlen, index)) {
          // If a node that is not used as a parent can be inserted into
          // the traversed hash table, it is considered a valid result.
          is_valid = true;
        }
      }
      const auto mask = __ballot_sync(0xffffffff, is_valid);
      if (is_valid) {
        const auto j = offset + __popc(mask & ((1 << threadIdx.x) - 1));
        if (j < itopk_size) {
          uint32_t k            = j + (itopk_size * (cta_id + (num_cta_per_query * row)));
          result_indices_ptr[k] = index & ~index_msb_1_mask;
          if (result_distances_ptr != nullptr) {
            DISTANCE_T dist         = result_distances_buffer[i];
            result_distances_ptr[k] = dist;
          }
        } else {
          // If it is valid and registered in the traversed hash table but is
          // not output as a result, it is removed from the hash table.
          hashmap::remove<INDEX_T>(local_traversed_hashmap_ptr, traversed_hash_bitlen, index);
        }
      }
      offset += __popc(mask);
    }
    // If the number of outputs is insufficient, fill in with invalid results.
    for (uint32_t i = offset + threadIdx.x; i < itopk_size; i += 32) {
      uint32_t k            = i + (itopk_size * (cta_id + (num_cta_per_query * row)));
      result_indices_ptr[k] = invalid_index;
      if (result_distances_ptr != nullptr) {
        result_distances_ptr[k] = utils::get_max_value<DISTANCE_T>();
      }
    }
  }

  if (threadIdx.x == 0 && cta_id == 0 && num_executed_iterations != nullptr) {
    num_executed_iterations[query_id] = iter + 1;
  }

#ifdef _CLK_BREAKDOWN
  if ((threadIdx.x == 0 || threadIdx.x == blockDim.x - 1) && (blockIdx.x == 0) &&
      ((query_id * 3) % gridDim.y < 3)) {
    printf(
      "%s:%d "
      "query, %d, thread, %d"
      ", init, %lu"
      ", 1st_distance, %lu"
      ", topk, %lu"
      ", pickup_parents, %lu"
      ", distance, %lu"
      "\n",
      __FILE__,
      __LINE__,
      query_id,
      threadIdx.x,
      clk_init,
      clk_compute_1st_distance,
      clk_topk,
      clk_pickup_parents,
      clk_compute_distance);
  }
#endif
}

// Single-partition MULTI_CTA kernel. Thin wrapper over search_core: passes the single dataset
// descriptor/graph directly, real seeds and stats, and the standard cagra_bitset filter.
// kPassingTwoHop, kStones: the traversal (see search_core).
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          bool kPassingTwoHop = false,
          bool kStones        = false>
__device__ void search_kernel_jit(
  IndexT* const result_indices_ptr,       // [num_queries, num_cta_per_query, itopk_size]
  DistanceT* const result_distances_ptr,  // [num_queries, num_cta_per_query, itopk_size]
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  const DataT* const queries_ptr,  // [num_queries, dataset_dim]
  const IndexT* const knn_graph,   // [dataset_size, graph_degree]
  const uint32_t max_elements,
  const uint32_t graph_degree,
  const SourceIndexT* source_indices_ptr,  // [num_queries, search_width]
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const IndexT* seed_ptr,  // [num_queries, num_seeds]
  const uint32_t num_seeds,
  const uint32_t visited_hash_bitlen,
  IndexT* const traversed_hashmap_ptr,  // [num_queries, 1 << traversed_hash_bitlen]
  const uint32_t traversed_hash_bitlen,
  const uint32_t itopk_size,
  const uint32_t min_iteration,
  const uint32_t max_iteration,
  uint32_t* const num_executed_iterations, /* stats */
  const IndexT graph_size,
  const uint32_t query_id_offset,  // Offset to add to query_id when calling filter
  cagra_sample_filter<SourceIndexT> filter_payload)
{
  search_core<DataT, IndexT, DistanceT, SourceIndexT, kPassingTwoHop, kStones>(
    result_indices_ptr,
    result_distances_ptr,
    dataset_desc,
    queries_ptr,
    knn_graph,
    max_elements,
    graph_degree,
    /*buffer_graph_degree=*/graph_degree,
    source_indices_ptr,
    num_distilation,
    rand_xor_mask,
    seed_ptr,
    num_seeds,
    visited_hash_bitlen,
    traversed_hashmap_ptr,
    traversed_hash_bitlen,
    itopk_size,
    min_iteration,
    max_iteration,
    num_executed_iterations,
    graph_size,
    query_id_offset,
    filter_payload);
}

// Multi-partition variant of search_kernel_jit. Grid is (num_cta_per_query, num_queries,
// num_partitions); per-partition data (dataset_desc, graph, graph_degree) is read from
// partition_descs[blockIdx.z]. Cross-CTA traversed_hashmap is per-(query, partition), indexed
// by row = partition_id * num_queries + query_id (computed inside search_core). Outputs land in
// [num_partitions, num_queries, num_cta_per_query, itopk_size] partition-major. Result buffers are
// sized by max_graph_degree so the smem layout is uniform across partitions. There are no per-query
// seeds, source-index remapping, or iteration stats in multi-partition search. The traversal is
// search_core's default, SCORE_ALL: multi-partition search does not implement PASSING_TWO_HOP.
template <typename DataT, typename IndexT, typename DistanceT, typename SourceIndexT>
__device__ void search_multi_cta_mp_jit(
  const multi_partition_desc_t<DataT, IndexT, DistanceT>* partition_descs,
  IndexT* const result_indices_ptr,
  DistanceT* const result_distances_ptr,
  const DataT* const queries_ptr,
  const uint32_t max_elements,
  const uint32_t max_graph_degree,
  const unsigned num_distilation,
  const uint64_t rand_xor_mask,
  const uint32_t visited_hash_bitlen,
  IndexT* const traversed_hashmap_ptr,
  const uint32_t traversed_hash_bitlen,
  const uint32_t itopk_size,
  const uint32_t min_iteration,
  const uint32_t max_iteration,
  const uint32_t query_id_offset)
{
  const auto& part = partition_descs[blockIdx.z];

  // Each partition carries its own bitset (a view into the combined buffer); test it with the plain
  // bitset sample_filter fragment at partition-local indices.
  cagra_bitset<SourceIndexT> part_bitset{part.bitset_ptr,
                                         static_cast<SourceIndexT>(part.bitset_len),
                                         static_cast<SourceIndexT>(part.original_nbits)};
  cagra_sample_filter<SourceIndexT> filter_payload{};
  filter_payload.filter_data = (part.bitset_ptr != nullptr) ? &part_bitset : nullptr;

  search_core<DataT, IndexT, DistanceT, SourceIndexT>(result_indices_ptr,
                                                      result_distances_ptr,
                                                      part.dataset_desc,
                                                      queries_ptr,
                                                      part.graph,
                                                      max_elements,
                                                      /*graph_degree=*/part.graph_degree,
                                                      /*buffer_graph_degree=*/max_graph_degree,
                                                      /*source_indices_ptr=*/nullptr,
                                                      num_distilation,
                                                      rand_xor_mask,
                                                      /*seed_ptr=*/nullptr,
                                                      /*num_seeds=*/0,
                                                      visited_hash_bitlen,
                                                      traversed_hashmap_ptr,
                                                      traversed_hash_bitlen,
                                                      itopk_size,
                                                      min_iteration,
                                                      max_iteration,
                                                      /*num_executed_iterations=*/nullptr,
                                                      /*graph_size=*/0,
                                                      query_id_offset,
                                                      filter_payload);
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
