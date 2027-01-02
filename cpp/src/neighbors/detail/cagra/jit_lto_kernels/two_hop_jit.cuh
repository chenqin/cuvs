/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include "../../neighbors_device_intrinsics.cuh"
#include "../hashmap.hpp"
#include "../utils.hpp"
#include "cagra_filter_payload.cuh"
#include "device_common_jit.cuh"
#include "extern_device_functions.cuh"

#include <raft/util/integer_utils.hpp>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail::device {

// One of the bits that are set in `word`, each as likely as the others, for 24 random bits. 0 if
// none is set.
RAFT_DEVICE_INLINE_FUNCTION uint32_t random_set_bit(uint32_t word, const uint32_t random)
{
  for (uint32_t skip = (random * static_cast<uint32_t>(__popc(word))) >> 24; skip > 0; skip--) {
    word &= word - 1u;  // without the lowest one
  }
  return word & (0u - word);
}

// PASSING_TWO_HOP version of compute_distance_to_random_nodes_jit: the initial random seed nodes
// are selected only among the nodes that pass the filter. Shared between single_cta and multi_cta.
// From a word of the filter it takes the first passing node after a random one, so of several that
// are next to each other nearly always the same. With kEvenPick each of them is as likely.
template <typename IndexT,
          typename DistanceT,
          typename DataT,
          bool kEvenPick = false,
          typename PassT>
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
  const IndexT graph_size,
  const uint32_t* __restrict__ filter_words,  // indexed by graph node id, or nullptr
  PassT passes)
{
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);
  const uint32_t team_size_bits  = smem_desc->team_size_bitshift_from_smem();
  const uint32_t team_size       = 1u << team_size_bits;
  const uint32_t warp_lane       = threadIdx.x & (warp_size - 1u);
  const uint32_t team_base       = warp_lane & ~(team_size - 1u);
  const uint32_t team_mask =
    (team_size_bits >= 5) ? 0xffffffffu : (((1u << team_size) - 1u) << team_base);
  const IndexT dataset_size     = smem_desc->size;
  const auto args_load          = smem_desc->args.load();
  const auto max_i              = raft::round_up_safe<uint32_t>(num_pickup, warp_size >> team_size_bits);
  const IndexT seed_index_limit = graph_size > 0 ? graph_size : dataset_size;
  const uint32_t num_words      = static_cast<uint32_t>((seed_index_limit + 31) / 32);

  constexpr uint32_t kWide         = 4;
  constexpr uint32_t kWordRounds   = 64;
  constexpr uint32_t kNoWordRounds = 128;
  constexpr uint64_t kTryIncrement = 0x9e3779b97f4a7c15ull;
  const uint32_t max_rounds        = (filter_words != nullptr) ? kWordRounds : kNoWordRounds;
  auto pick_word                   = [num_words](uint64_t r) -> uint32_t {
    return static_cast<uint32_t>(
      (static_cast<uint64_t>(static_cast<uint32_t>(r >> 8)) * num_words) >> 32);
  };

  const unsigned lane_id = threadIdx.x & (team_size - 1u);
  for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i; i += (blockDim.x >> team_size_bits)) {
    const bool valid_i = (i < num_pickup) && (seed_index_limit > 0);

    IndexT best_index_team_local    = raft::upper_bound<IndexT>();
    DistanceT best_norm2_team_local = raft::upper_bound<DistanceT>();
    for (uint32_t j = 0; j < num_distilation; j++) {
      IndexT seed_index  = invalid_index;
      const uint64_t gid = block_id + (static_cast<uint64_t>(num_blocks) * (i + (num_pickup * j)));
      for (uint32_t round = 0;
           round < max_rounds && __any_sync(0xffffffffu, valid_i && seed_index == invalid_index);
           round++) {
        for (uint32_t u = 0;
             u < kWide && __any_sync(0xffffffffu, valid_i && seed_index == invalid_index);
             u++) {
          const bool need = valid_i && (seed_index == invalid_index);
          IndexT cand     = invalid_index;
          if (need) {
            const uint64_t step =
              static_cast<uint64_t>(round * kWide + u) * team_size + lane_id + 1ull;
            const uint64_t r = cuvs::neighbors::detail::device::xorshift64(
              (gid + kTryIncrement * step) ^ rand_xor_mask);
            if (filter_words != nullptr) {
              const uint32_t widx = pick_word(r);
              const uint32_t all  = filter_words[widx];
              // The number of the word comes from other bits of r.
              const uint32_t word =
                kEvenPick ? random_set_bit(all, static_cast<uint32_t>(r >> 40)) : all;
              if (word != 0) {
                const uint32_t rot     = static_cast<uint32_t>(r) & 31u;
                const uint32_t rotated = (word >> rot) | (word << ((32u - rot) & 31u));
                const uint32_t bit     = (static_cast<uint32_t>(__ffs(rotated)) - 1u + rot) & 31u;
                const uint64_t node    = static_cast<uint64_t>(widx) * 32ull + bit;
                if (node < seed_index_limit) { cand = static_cast<IndexT>(node); }
              }
            } else {
              const IndexT node = static_cast<IndexT>((r >> 8) % seed_index_limit);
              if (passes(node)) { cand = node; }
            }
          }
          const uint32_t warp_hits = __ballot_sync(0xffffffffu, cand != invalid_index);
          const uint32_t m         = warp_hits & team_mask;
          const int src_lane       = (m != 0) ? (__ffs(m) - 1) : static_cast<int>(warp_lane);
          const IndexT picked      = static_cast<IndexT>(
            __shfl_sync(0xffffffffu, static_cast<unsigned long long>(cand), src_lane));
          if (need && m != 0) { seed_index = picked; }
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

    if (valid_i && lane_id == 0) {
      if (best_index_team_local != raft::upper_bound<IndexT>()) {
        if (hashmap::insert(visited_hash_ptr, visited_hash_bitlen, best_index_team_local) == 0) {
          best_norm2_team_local = raft::upper_bound<DistanceT>();
          best_index_team_local = raft::upper_bound<IndexT>();
        } else if ((traversed_hash_ptr != nullptr) &&
                   hashmap::search<IndexT, 1>(
                     traversed_hash_ptr, traversed_hash_bitlen, best_index_team_local)) {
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
// each of the knn_k entries of `bridges` and moves the `num_kept` nearest to the front.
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
  const auto max_i     = raft::round_up_safe<uint32_t>(knn_k, warp_size >> team_size_bits);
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
    const DistanceT dist = team_sum(per_thread, team_size_bits);
    __syncwarp();
    if (valid_i && lead_lane) { bridge_dist[i] = dist; }
  }
  __syncthreads();

  IndexT node_id = invalid_index;
  uint32_t rank  = knn_k;
  if (threadIdx.x < knn_k) {
    const uint32_t i     = threadIdx.x;
    node_id              = bridges[i];
    const DistanceT dist = bridge_dist[i];
    rank                 = 0;
#pragma unroll 4
    for (uint32_t j = 0; j < knn_k; j++) {
      const DistanceT other = bridge_dist[j];
      rank += (other < dist || (other == dist && j < i)) ? 1u : 0u;
    }
  }
  if (knn_k <= warp_size) {
    __syncwarp();
  } else {
    __syncthreads();
  }
  if (rank < num_kept) { bridges[rank] = node_id; }
  if constexpr (!std::is_same_v<OfferT, std::nullptr_t>) {
    if (rank == 0 && node_id != invalid_index) { offer_nearest(node_id); }
  }
  __syncthreads();
}

// First hop + second hop for one parent node (PASSING_TWO_HOP). Adds passing child/grandchild
// nodes (and optionally a stepping stone) into `result_indices_ptr` from `max_result_position - 1`
// downwards toward `min_result_position` via `result_position[0]`. Ends with a __syncthreads().
template <typename IndexT, typename DistanceT, typename DataT, bool kStones, typename PassT>
RAFT_DEVICE_INLINE_FUNCTION void expand_passing_children_jit(
  IndexT* __restrict__ result_indices_ptr,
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
  const uint32_t* __restrict__ filter_words,  // indexed by graph node id, or nullptr
  PassT passes,
  const uint32_t num_nearest_bridges,   // 0: every bridge, in graph order
  DistanceT* __restrict__ bridge_dist,  // [knn_k], shared memory, if num_nearest_bridges != 0
  int* __restrict__ stone_state,        // kStones: [kTwoHopStoneStateWords], shared memory
  const int stone_gate)
{
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);

  auto take = [&](const IndexT child) {
    if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, child) == 0) { return; }
    if ((traversed_hashmap_ptr != nullptr) &&
        hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen, child)) {
      return;
    }
    const int j = atomicSub(result_position, 1) - 1;
    if (j >= min_result_position) { result_indices_ptr[j] = child; }
  };

  [[maybe_unused]] bool passed = false;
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
    const int num_passed = __syncthreads_count(passed);
    if (threadIdx.x == 0) {
      stone_state[0] += num_passed * static_cast<int>(kTwoHopStoneGateScale) - stone_gate;
    }
  } else {
    __syncthreads();
  }

  constexpr uint32_t kSlotsPerRound = 256;
  constexpr uint32_t kMaxUnroll     = 4;
  uint32_t num_bridges              = knn_k;
  if (num_nearest_bridges != 0 && num_nearest_bridges < knn_k && knn_k <= blockDim.x &&
      result_position[0] > min_result_position) {
    if constexpr (kStones) {
      auto offer_stone = [&](const IndexT stone) {
        if (stone_state[0] >= 0) { return; }
        if (hashmap::insert(visited_hashmap_ptr, visited_hash_bitlen, stone) == 0) { return; }
        if ((traversed_hashmap_ptr != nullptr) &&
            hashmap::search<IndexT, 1>(traversed_hashmap_ptr, traversed_hash_bitlen, stone)) {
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
  const uint32_t num_slots        = num_bridges * knn_k;
  const bool degree_pow2          = (knn_k & (knn_k - 1)) == 0;
  const uint32_t degree_shift     = static_cast<uint32_t>(__ffs(static_cast<int>(knn_k))) - 1u;
  const uint32_t slots_per_thread = kSlotsPerRound / blockDim.x;
  const uint32_t unroll =
    slots_per_thread < 1 ? 1u : (slots_per_thread > kMaxUnroll ? kMaxUnroll : slots_per_thread);
  if (unroll == 1u) {
    for (uint32_t s = threadIdx.x; s < num_slots; s += blockDim.x) {
      if (result_position[0] <= min_result_position) { break; }
      const uint32_t row  = degree_pow2 ? (s >> degree_shift) : (s / knn_k);
      const IndexT bridge = bridges[row];
      const IndexT child  = (bridge != invalid_index)
                              ? knn_graph[(s - row * knn_k) + (static_cast<int64_t>(knn_k) * bridge)]
                              : invalid_index;
      if (child != invalid_index && passes(child)) { take(child); }
    }
  } else {
    for (uint32_t s0 = threadIdx.x; s0 < num_slots; s0 += blockDim.x * unroll) {
      if (result_position[0] <= min_result_position) { break; }
      IndexT child[kMaxUnroll];
      for (uint32_t u = 0; u < kMaxUnroll; u++) {
        const uint32_t s    = s0 + (blockDim.x * u);
        const uint32_t row  = degree_pow2 ? (s >> degree_shift) : (s / knn_k);
        const IndexT bridge = (u < unroll && s < num_slots) ? bridges[row] : invalid_index;
        child[u] =
          (bridge != invalid_index)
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
  }
  __syncthreads();
}

// Compute distances for child slots [first, max_result_position), and (when
// kClearUnfilledCandidates is true, for SINGLE_CTA) reset unused slots [min_result_position, first)
// to invalid_index / max distance. Clamps result_position[0] to `first`.
template <bool kClearUnfilledCandidates, typename IndexT, typename DistanceT, typename DataT>
RAFT_DEVICE_INLINE_FUNCTION void finalize_passing_child_distances_jit(
  IndexT* __restrict__ result_indices_ptr,
  DistanceT* __restrict__ result_distances_ptr,
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* smem_desc,
  int* __restrict__ result_position,
  const int min_result_position,
  const int max_result_position)
{
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);
  const int first =
    result_position[0] < min_result_position ? min_result_position : result_position[0];
  if constexpr (kClearUnfilledCandidates) {
    for (int j = min_result_position + static_cast<int>(threadIdx.x); j < first;
         j += static_cast<int>(blockDim.x)) {
      result_indices_ptr[j]   = invalid_index;
      result_distances_ptr[j] = utils::get_max_value<DistanceT>();
    }
  }
  if (first < max_result_position) {
    const auto team_size_bits = smem_desc->team_size_bitshift_from_smem();
    const auto max_i =
      raft::round_up_safe<uint32_t>(static_cast<uint32_t>(max_result_position - first),
                                    warp_size >> team_size_bits);
    const auto args      = smem_desc->args.load();
    const bool lead_lane = (threadIdx.x & ((1u << team_size_bits) - 1u)) == 0;

    for (uint32_t i = threadIdx.x >> team_size_bits; i < max_i; i += blockDim.x >> team_size_bits) {
      const int j         = static_cast<int>(i) + first;
      const bool valid_i  = (j < max_result_position);
      const auto child_id = valid_i ? result_indices_ptr[j] : invalid_index;

      const auto per_thread =
        valid_i
          ? cuvs::neighbors::cagra::detail::compute_distance_per_thread<DataT, IndexT, DistanceT>(
              args, child_id)
          : (lead_lane ? raft::upper_bound<DistanceT>() : 0);
      const DistanceT child_dist = team_sum(per_thread, team_size_bits);
      __syncwarp();

      if (valid_i && lead_lane) { result_distances_ptr[j] = child_dist; }
    }
  }
  if (threadIdx.x == 0) { result_position[0] = first; }
}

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
  IndexT* __restrict__ bridges,
  int* __restrict__ result_position,
  const int min_result_position,
  const int max_result_position,
  const uint32_t* __restrict__ filter_words,
  PassT passes,
  const uint32_t num_nearest_bridges,
  DistanceT* __restrict__ bridge_dist,
  int* __restrict__ stone_state,
  const int stone_gate)
{
  expand_passing_children_jit<IndexT, DistanceT, DataT, kStones>(result_indices_ptr,
                                                                 smem_desc,
                                                                 knn_graph,
                                                                 knn_k,
                                                                 visited_hashmap_ptr,
                                                                 visited_hash_bitlen,
                                                                 traversed_hashmap_ptr,
                                                                 traversed_hash_bitlen,
                                                                 parent_id,
                                                                 bridges,
                                                                 result_position,
                                                                 min_result_position,
                                                                 filter_words,
                                                                 passes,
                                                                 num_nearest_bridges,
                                                                 bridge_dist,
                                                                 stone_state,
                                                                 stone_gate);
  finalize_passing_child_distances_jit<false>(
    result_indices_ptr,
    result_distances_ptr,
    smem_desc,
    result_position,
    min_result_position,
    max_result_position);
}

}  // namespace cuvs::neighbors::cagra::detail::device
