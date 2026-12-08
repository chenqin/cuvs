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
#include "extern_device_functions.cuh"

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

using cuvs::neighbors::cagra::detail::device::compute_distance_to_child_nodes_jit;
using cuvs::neighbors::cagra::detail::device::compute_distance_to_random_nodes_jit;
using cuvs::neighbors::detail::sample_filter;

// PASSING_TWO_HOP version of compute_distance_to_random_nodes_jit: the initial random seed nodes
// are selected only among the nodes that pass the filter.
//
// Each of the `num_pickup` entries of the result is the nearest of up to `num_distilation` random
// nodes that pass the filter. Such a node is searched for in at most kRounds * kWide attempts:
//   - filter_words != nullptr: read a random word of the bitset and, if it is not zero, take one
//     of its set bits. The bitset must be indexed by graph node id (see node_filter_words in
//     search_core).
//   - filter_words == nullptr: pick a random node and test it with `passes`.
// An entry stays invalid if no node that passes the filter is found.
template <typename IndexT, typename DistanceT, typename DataT, typename PassT>
RAFT_DEVICE_INLINE_FUNCTION void compute_distance_to_random_passing_nodes_jit(
  IndexT* __restrict__ result_indices_ptr,       // [num_pickup]
  DistanceT* __restrict__ result_distances_ptr,  // [num_pickup]
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* smem_desc,
  const uint32_t num_pickup,
  const uint32_t num_distilation,
  const uint64_t rand_xor_mask,
  IndexT* __restrict__ visited_hash_ptr,
  const uint32_t visited_hash_bitlen,
  IndexT* __restrict__ traversed_hash_ptr,
  const uint32_t traversed_hash_bitlen,
  const uint32_t block_id,
  const uint32_t num_blocks,
  const IndexT seed_index_limit,
  const uint32_t* __restrict__ filter_words,
  PassT passes)
{
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);
  constexpr uint32_t kRounds     = 8;  // max rounds of attempts to find one random node
  constexpr uint32_t kWide       = 4;  // attempts per round (bitset words loaded together)
  // Multiplied by the attempt number and added to gid, so that every attempt uses a different
  // random number (2^64 / golden ratio).
  constexpr uint64_t kTryIncrement = 0x9E3779B97F4A7C15ull;

  const uint32_t team_size_bits = smem_desc->team_size_bitshift_from_smem();
  const auto args_load          = smem_desc->args.load();
  const auto max_i = raft::round_up_safe<uint32_t>(num_pickup, device::warp_size >> team_size_bits);
  const uint32_t num_words =
    static_cast<uint32_t>((static_cast<uint64_t>(seed_index_limit) + 31) / 32);
  // The word a random number picks: 32 of its bits above the low 8 scaled to [0, num_words) by a
  // multiply-high (a 64-bit modulo here was a software division call in the SASS).
  auto pick_word = [num_words](uint64_t r) -> uint32_t {
    return static_cast<uint32_t>(
      (static_cast<uint64_t>(static_cast<uint32_t>(r >> 8)) * num_words) >> 32);
  };

  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i; i += (blockDim.x >> team_size_bits)) {
    const bool valid_i = (i < num_pickup);

    IndexT best_index_team_local    = raft::upper_bound<IndexT>();
    DistanceT best_norm2_team_local = raft::upper_bound<DistanceT>();
    for (uint32_t j = 0; j < num_distilation; j++) {
      // Every thread of a team derives the same node, which compute_distance relies on.
      IndexT seed_index = invalid_index;
      if (valid_i) {
        const uint64_t gid =
          block_id + (static_cast<uint64_t>(num_blocks) * (i + (num_pickup * j)));
        for (uint32_t round = 0; round < kRounds && seed_index == invalid_index; round++) {
          uint64_t r[kWide];
          for (uint32_t u = 0; u < kWide; u++) {
            r[u] = cuvs::neighbors::detail::device::xorshift64(
              (gid + kTryIncrement * (round * kWide + u + 1)) ^ rand_xor_mask);
          }
          // The low bits of a random number choose the bit within a word; the word (or the
          // node) is chosen by the bits above them.
          if (filter_words != nullptr) {
            uint32_t word[kWide];
            for (uint32_t u = 0; u < kWide; u++) {
              word[u] = filter_words[pick_word(r[u])];
            }
            for (uint32_t u = 0; u < kWide && seed_index == invalid_index; u++) {
              if (word[u] == 0) { continue; }
              // Take the first set bit at or above bit `rot`, wrapping around, so that the
              // lowest set bit of a word is not always the one that is selected.
              const uint32_t rot     = static_cast<uint32_t>(r[u]) & 31u;
              const uint32_t rotated = (word[u] >> rot) | (word[u] << ((32u - rot) & 31u));
              const uint32_t bit     = (static_cast<uint32_t>(__ffs(rotated)) - 1u + rot) & 31u;
              const uint64_t node    = static_cast<uint64_t>(pick_word(r[u])) * 32ull + bit;
              if (node < seed_index_limit) { seed_index = static_cast<IndexT>(node); }
            }
          } else {
            for (uint32_t u = 0; u < kWide && seed_index == invalid_index; u++) {
              const IndexT node = static_cast<IndexT>((r[u] >> 8) % seed_index_limit);
              if (passes(node)) { seed_index = node; }
            }
          }
        }
      }
      const bool valid_seed = valid_i && (seed_index != invalid_index);

      const auto norm2 = cuvs::neighbors::cagra::detail::compute_distance<DataT, IndexT, DistanceT>(
        args_load, valid_seed ? seed_index : 0, valid_seed, team_size_bits);

      if (valid_seed && (norm2 < best_norm2_team_local)) {
        best_norm2_team_local = norm2;
        best_index_team_local = seed_index;
      }
    }

    const unsigned lane_id = threadIdx.x & ((1u << team_size_bits) - 1u);
    if (valid_i && lane_id == 0) {
      if (best_index_team_local != raft::upper_bound<IndexT>()) {
        if (hashmap::insert(visited_hash_ptr, visited_hash_bitlen, best_index_team_local) == 0) {
          // Deactivate this entry as insertion into visited hash table has failed.
          best_norm2_team_local = raft::upper_bound<DistanceT>();
          best_index_team_local = raft::upper_bound<IndexT>();
        } else if (hashmap::search<IndexT, 1>(
                     traversed_hash_ptr, traversed_hash_bitlen, best_index_team_local)) {
          // Deactivate this entry as it has been already used by others.
          best_norm2_team_local = raft::upper_bound<DistanceT>();
          best_index_team_local = raft::upper_bound<IndexT>();
        }
      }
      result_distances_ptr[i] = best_norm2_team_local;
      result_indices_ptr[i]   = best_index_team_local;
    }
  }
}

// PASSING_TWO_HOP, following only the nearest bridges: computes the distance between the query and
// each of the knn_k entries of `bridges` (an entry that is not a bridge, invalid_index, gets the
// largest distance) and moves the `num_kept` nearest to the front of `bridges`, the nearest first
// (equal distances: the lower position first). Requires knn_k <= blockDim.x. With `offer_nearest`
// (stepping stones), the thread that holds the nearest bridge passes it to `offer_nearest` before
// the barrier that ends the function.
template <typename IndexT, typename DistanceT, typename DataT, typename OfferT = std::nullptr_t>
RAFT_DEVICE_INLINE_FUNCTION void keep_nearest_bridges_jit(
  IndexT* __restrict__ bridges,         // [knn_k], shared memory
  DistanceT* __restrict__ bridge_dist,  // [knn_k], shared memory
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* smem_desc,
  const uint32_t knn_k,
  const uint32_t num_kept,
  OfferT offer_nearest = nullptr)
{
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);
  const auto team_size_bits      = smem_desc->team_size_bitshift_from_smem();
  const auto max_i     = raft::round_up_safe<uint32_t>(knn_k, device::warp_size >> team_size_bits);
  const auto args      = smem_desc->args.load();
  const bool lead_lane = (threadIdx.x & ((1u << team_size_bits) - 1u)) == 0;
  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i; i += blockDim.x >> team_size_bits) {
    const bool valid_i = (i < knn_k);
    const auto node_id = valid_i ? bridges[i] : invalid_index;
    const auto per_thread =
      (node_id != invalid_index)
        ? cuvs::neighbors::cagra::detail::compute_distance_per_thread<DataT, IndexT, DistanceT>(
            args, node_id)
        : (lead_lane ? raft::upper_bound<DistanceT>() : 0);
    const DistanceT dist = device::team_sum(per_thread, team_size_bits);
    __syncwarp();
    if (valid_i && lead_lane) { bridge_dist[i] = dist; }
  }
  __syncthreads();

  // The rank of an entry is the number of entries that are nearer, or as near and at a lower
  // position, so the ranks are a permutation of [0, knn_k).
  IndexT node_id = invalid_index;
  uint32_t rank  = knn_k;
  if (threadIdx.x < knn_k) {
    const uint32_t i     = threadIdx.x;
    node_id              = bridges[i];
    const DistanceT dist = bridge_dist[i];
    rank                 = 0;
    for (uint32_t j = 0; j < knn_k; j++) {
      const DistanceT other = bridge_dist[j];
      rank += (other < dist || (other == dist && j < i)) ? 1u : 0u;
    }
  }
  __syncthreads();
  if (rank < num_kept) { bridges[rank] = node_id; }
  if constexpr (!std::is_same_v<OfferT, std::nullptr_t>) {
    if (rank == 0 && node_id != invalid_index) { offer_nearest(node_id); }
  }
  __syncthreads();
}

// PASSING_TWO_HOP version of compute_distance_to_child_nodes_jit, for one parent node. The child
// nodes of the parent are
//   - first hop: the neighbors of the parent that pass the filter, and
//   - second hop: for the neighbors of the parent that are filtered out ("bridges"), all of them or
//     the `num_nearest_bridges` nearest to the query, the neighbors of the bridge that pass the
//     filter.
// Distances are computed for the child nodes only; a filtered-out node is never written to the
// result buffer, except for a stepping stone.
//
// kStones (stepping stones, see search_params::two_hop_stone_gate): when the bridges are ranked
// (keep_nearest_bridges_jit), the nearest one is offered to the result buffer before the second
// hop, while the walk's balance stone_state[0] is negative, and is taken as a child node is
// (visited hash table, traversed hash table, a child slot). The balance is the sum over the walk's
// steps, this one included, of kTwoHopStoneGateScale times the number of neighbors of the parent
// that pass the filter, minus `stone_gate`: it is negative while the mean number of passing
// neighbors per step is below the gate. A walk that inserts a stone sets stone_state[1], and
// search_core then removes the filtered-out nodes from its result buffer (a parent after its
// expansion, all of them before the output). Only the kernel of the entry points with stepping
// stones (search_core's kStones) runs this function with them.
//
// The child nodes are written to `result_indices_ptr` / `result_distances_ptr` from position
// `max_result_position - 1` downwards, and never below `min_result_position`. The first hop is
// completed before the second hop starts, and child nodes that do not fit are dropped.
// `result_position[0]` must be `max_result_position` on entry. On return, it is the lowest
// position that holds a child node (`max_result_position` if there is none).
template <typename IndexT, typename DistanceT, typename DataT, bool kStones, typename PassT>
RAFT_DEVICE_INLINE_FUNCTION void compute_distance_to_passing_child_nodes_jit(
  IndexT* __restrict__ result_indices_ptr,
  DistanceT* __restrict__ result_distances_ptr,
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* smem_desc,
  const IndexT* __restrict__ knn_graph,
  const uint32_t knn_k,
  IndexT* __restrict__ visited_hashmap_ptr,
  const uint32_t visited_hash_bitlen,
  IndexT* __restrict__ traversed_hashmap_ptr,
  const uint32_t traversed_hash_bitlen,
  const IndexT parent_id,
  IndexT* __restrict__ bridges,  // [knn_k], shared memory
  int* __restrict__ result_position,
  const int min_result_position,
  const int max_result_position,
  const uint32_t* __restrict__ filter_words,  // indexed by graph node id, or nullptr
  PassT passes,
  const uint32_t num_nearest_bridges,   // 0: every bridge, in graph order
  DistanceT* __restrict__ bridge_dist,  // [knn_k], shared memory, if num_nearest_bridges != 0
  int* __restrict__ stone_state,        // kStones: [kTwoHopStoneStateWords], shared memory
  const int stone_gate)                 // kStones: the gate, in units of 1 / kTwoHopStoneGateScale
{
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);

  // Add `child` to the child nodes unless it cannot be inserted into the visited hash table of
  // this CTA (it is already registered, or the table is full) or a CTA of the same query has
  // already used it as a parent. A child node that does not fit in the result buffer is dropped.
  auto take = [&](const IndexT child) {
    if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, child) == 0) { return; }
    if (hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen, child)) { return; }
    const int j = atomicSub(result_position, 1) - 1;
    if (j >= min_result_position) { result_indices_ptr[j] = child; }
  };

  // First hop: a neighbor of the parent that passes the filter becomes a child node. A neighbor
  // that is filtered out is stored in `bridges`; its neighbors are examined in the second hop.
  [[maybe_unused]] bool passed = false;  // kStones: a neighbor of this thread passes the filter
  for (uint32_t i = threadIdx.x; i < knn_k; i += blockDim.x) {
    IndexT bridge = invalid_index;
    if (parent_id != invalid_index) {
      const IndexT child = knn_graph[i + (static_cast<int64_t>(knn_k) * parent_id)];
      if (child != invalid_index) {
        if (passes(child)) {
          if constexpr (kStones) { passed = true; }
          take(child);
        } else {
          bridge = child;
        }
      }
    }
    bridges[i] = bridge;
  }
  if constexpr (kStones) {
    // The walk's balance (see above). The count is exact for knn_k <= blockDim.x (one neighbor per
    // thread), which the ranking of the bridges, and so every stone, requires.
    const int num_passed = __syncthreads_count(passed);
    if (threadIdx.x == 0) {
      stone_state[0] += num_passed * static_cast<int>(kTwoHopStoneGateScale) - stone_gate;
    }
  } else {
    __syncthreads();
  }

  // Second hop: examine the neighbors of the bridges until the child part of the result buffer is
  // full. With num_nearest_bridges in [1, knn_k), and knn_k at most the thread block size, only the
  // graph rows of that many bridges are examined, the nearest to the query first
  // (keep_nearest_bridges_jit); otherwise the rows of every bridge, in graph order.
  //
  // Slot `s` is entry `s % knn_k` of the graph row of `bridges[s / knn_k]`. In one round (one
  // iteration of the loop below) a thread handles `unroll` slots. It first loads all their graph
  // entries, then (when filter_words is given) all their bitset words, and only then tests them,
  // so that the loads of each step are independent of each other. `unroll` is
  // kSlotsPerRound / blockDim.x, limited to the range [1, kMaxUnroll]: the thread block handles
  // kSlotsPerRound slots per round, or one slot per thread when it has more than kSlotsPerRound
  // threads.
  //
  // A thread checks whether the buffer is full once per round, and reads `result_position[0]`
  // without synchronization for that. This is safe: the value only decreases, so a stale value
  // only delays the exit, and take() drops the child nodes that do not fit. The child nodes that
  // are registered in the visited hash table in the meantime are the reason for the extra entries
  // that search_plan.cuh adds to it (kTwoHopExtraVisitedNodes). When the table is full, take()
  // drops the child node.
  constexpr uint32_t kSlotsPerRound = 256;  // slots per round for the thread block
  constexpr uint32_t kMaxUnroll     = 4;    // max slots per round for a thread
  // result_position[0] has not changed since the barrier after the first hop, so every thread
  // takes the same branch.
  uint32_t num_bridges = knn_k;
  if (num_nearest_bridges != 0 && num_nearest_bridges < knn_k && knn_k <= blockDim.x &&
      result_position[0] > min_result_position) {
    if constexpr (kStones) {
      // The stepping stone (see above): offered by the thread that holds the nearest bridge.
      auto offer_stone = [&](const IndexT stone) {
        if (stone_state[0] >= 0) { return; }
        if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, stone) == 0) { return; }
        if (hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen, stone)) {
          return;
        }
        const int j = atomicSub(result_position, 1) - 1;
        if (j >= min_result_position) {
          result_indices_ptr[j] = stone;
          stone_state[1]        = 1;
        }
      };
      keep_nearest_bridges_jit<IndexT, DistanceT, DataT>(
        bridges, bridge_dist, smem_desc, knn_k, num_nearest_bridges, offer_stone);
    } else {
      keep_nearest_bridges_jit<IndexT, DistanceT, DataT>(
        bridges, bridge_dist, smem_desc, knn_k, num_nearest_bridges);
    }
    num_bridges = num_nearest_bridges;
  }
  const uint32_t num_slots = num_bridges * knn_k;
  // The slot's row and column by shifts when the degree is a power of two (knn_k is a runtime
  // value, so s / knn_k was an emulated u32 divide, ~7% of the kernel's stall samples).
  const bool degree_pow2          = (knn_k & (knn_k - 1)) == 0;
  const uint32_t degree_shift     = static_cast<uint32_t>(__ffs(static_cast<int>(knn_k))) - 1u;
  const uint32_t slots_per_thread = kSlotsPerRound / blockDim.x;
  const uint32_t unroll =
    slots_per_thread < 1 ? 1u : (slots_per_thread > kMaxUnroll ? kMaxUnroll : slots_per_thread);
  for (uint32_t s0 = threadIdx.x; s0 < num_slots; s0 += blockDim.x * unroll) {
    if (result_position[0] <= min_result_position) { break; }
    IndexT child[kMaxUnroll];
    for (uint32_t u = 0; u < kMaxUnroll; u++) {
      const uint32_t s    = s0 + (blockDim.x * u);
      const uint32_t row  = degree_pow2 ? (s >> degree_shift) : (s / knn_k);
      const IndexT bridge = (u < unroll && s < num_slots) ? bridges[row] : invalid_index;
      child[u]            = (bridge != invalid_index)
                              ? knn_graph[(s - row * knn_k) + (static_cast<int64_t>(knn_k) * bridge)]
                              : invalid_index;
    }
    if (filter_words != nullptr) {
      uint32_t word[kMaxUnroll];
      for (uint32_t u = 0; u < kMaxUnroll; u++) {
        word[u] = (child[u] != invalid_index) ? filter_words[child[u] >> 5] : 0u;
      }
      for (uint32_t u = 0; u < kMaxUnroll; u++) {
        if ((word[u] >> (child[u] & 31u)) & 1u) { take(child[u]); }
      }
    } else {
      for (uint32_t u = 0; u < kMaxUnroll; u++) {
        if (child[u] != invalid_index && passes(child[u])) { take(child[u]); }
      }
    }
  }
  __syncthreads();

  // Compute the distances of the child nodes, as compute_distance_to_child_nodes_jit does.
  const auto team_size_bits = smem_desc->team_size_bitshift_from_smem();
  const int first =
    result_position[0] < min_result_position ? min_result_position : result_position[0];
  const auto max_i =
    raft::round_up_safe<uint32_t>(static_cast<uint32_t>(max_result_position - min_result_position),
                                  device::warp_size >> team_size_bits);
  const auto args      = smem_desc->args.load();
  const bool lead_lane = (threadIdx.x & ((1u << team_size_bits) - 1u)) == 0;

  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i; i += blockDim.x >> team_size_bits) {
    const int j         = static_cast<int>(i) + first;
    const bool valid_i  = (j < max_result_position);
    const auto child_id = valid_i ? result_indices_ptr[j] : invalid_index;

    const auto per_thread =
      (child_id != invalid_index)
        ? cuvs::neighbors::cagra::detail::compute_distance_per_thread<DataT, IndexT, DistanceT>(
            args, child_id)
        : (lead_lane ? raft::upper_bound<DistanceT>() : 0);
    const DistanceT child_dist = device::team_sum(per_thread, team_size_bits);
    __syncwarp();

    if (valid_i && lead_lane) { result_distances_ptr[j] = child_dist; }
  }
  // take() decrements result_position[0] even when a child node does not fit, so it can be below
  // min_result_position. Set it to the lowest position that holds a child node, which is what
  // the caller expects.
  if (threadIdx.x == 0) { result_position[0] = first; }
}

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
      static_cast<float>(*bridge_count) / static_cast<float>(num_bits), graph_degree);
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
