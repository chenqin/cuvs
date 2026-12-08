/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */
#pragma once

#include <cmath>
#include <cstdint>

namespace cuvs::neighbors::cagra::detail {

// Flags stored in cagra_sample_filter::flags. The single-partition MULTI_CTA and SINGLE_CTA
// launchers set them (see set_cagra_filter_flags, set_two_hop_bridge_flags and
// set_two_hop_stone_flags). For every other kernel `flags` is 0 and the filter is evaluated by
// the linked sample_filter.

/// `search_params::filter_expansion` is PASSING_TWO_HOP.
inline constexpr std::uint32_t kCagraFilterPassingTwoHop = 1u << 0;
/// `filter_data` points to a `bitset_filter_data_t` with standard 32-bit packing: row `i` passes
/// the filter when bit `i % 32` of `bitset_ptr[i / 32]` is set. The kernel tests the words
/// directly instead of calling the linked `sample_filter`. Set only together with
/// `kCagraFilterPassingTwoHop`.
inline constexpr std::uint32_t kCagraFilterBitsetWords = 1u << 1;
/// `filter_data` is `search_params::query_bitsets`: an array of `const std::uint32_t*` indexed by
/// `query_id + query_id_offset`. Each pointer is the bitset of one query (standard 32-bit
/// packing), or null if the query is not filtered. The linked `sample_filter` is not called.
inline constexpr std::uint32_t kCagraFilterQueryBitsets = 1u << 2;
/// PASSING_TWO_HOP follows only the bridges nearest to the query (see
/// `search_params::two_hop_bridges`), as many as the kernel computes for each query from a sample
/// of the words of its bitset (two_hop_bridge_count). Set only together with
/// `kCagraFilterBitsetWords` or `kCagraFilterQueryBitsets`.
inline constexpr std::uint32_t kCagraFilterBridgeCountFromBitset = 1u << 3;
/// PASSING_TWO_HOP follows only the bridges nearest to the query, as many as these bits hold
/// (1 to graph_degree - 1).
inline constexpr std::uint32_t kCagraFilterBridgeCountShift = 8;
inline constexpr std::uint32_t kCagraFilterBridgeCountMask  = 0xffu << kCagraFilterBridgeCountShift;
/// Either way of following only the nearest bridges. The thread block then also keeps the
/// distances of the bridges and their number in shared memory. With neither, every bridge is
/// followed.
inline constexpr std::uint32_t kCagraFilterNearestBridges =
  kCagraFilterBridgeCountFromBitset | kCagraFilterBridgeCountMask;
/// PASSING_TWO_HOP that follows only the nearest bridges, with stepping stones (see
/// `search_params::two_hop_stone_gate`): these bits hold the gate in units of
/// 1 / kTwoHopStoneGateScale. 0: no stepping stones. Set only together with one of the
/// kCagraFilterNearestBridges flags.
inline constexpr std::uint32_t kCagraFilterStoneGateShift = 16;
inline constexpr std::uint32_t kCagraFilterStoneGateMask  = 0xffffu << kCagraFilterStoneGateShift;
inline constexpr std::uint32_t kTwoHopStoneGateScale      = 16;
/// Stepping stones: the ints of shared memory per thread block (the walk's balance and whether the
/// walk has inserted a stone; see compute_distance_to_passing_child_nodes_jit).
inline constexpr std::uint32_t kTwoHopStoneStateWords = 2;

/// Host: the kCagraFilterStoneGate bits for the gate `gate` (search_params::two_hop_stone_gate) at
/// graph degree `graph_degree`: the gate rounded to a multiple of 1 / kTwoHopStoneGateScale, at
/// least that unit for a gate above 0, and at most graph_degree + 1 (a gate above the degree is
/// always open). 0 for a gate of 0 or below, or one that is not a number.
inline std::uint32_t two_hop_stone_gate_bits(float gate, std::uint32_t graph_degree)
{
  if (!(gate > 0.0f)) { return 0; }
  const float max_gate = static_cast<float>(graph_degree) + 1.0f;
  const float units    = std::floor(
    (gate < max_gate ? gate : max_gate) * static_cast<float>(kTwoHopStoneGateScale) + 0.5f);
  constexpr std::uint32_t kMaxUnits = kCagraFilterStoneGateMask >> kCagraFilterStoneGateShift;
  const std::uint32_t count         = units < 1.0f ? 1u
                                      : units >= static_cast<float>(kMaxUnits)
                                        ? kMaxUnits
                                        : static_cast<std::uint32_t>(units);
  return count << kCagraFilterStoneGateShift;
}

/// PASSING_TWO_HOP with graph degree d and a share p of the rows passing the filter: a step that
/// follows b bridges reaches about E(b) = d p + b d p (1 - p) passing rows, and E(b) reaches
/// kTwoHopTargetReach at b = (kTwoHopTargetReach - d p) / (d p (1 - p)). The automatic number of
/// bridges is the multiple of kTwoHopBridgeStep nearest to that b, at least kTwoHopBridgeStep and
/// at most d (every bridge). The step keeps queries whose pass rates are close at the same number,
/// so that the thread blocks of a launch do similar work. Both constants were fitted at graph
/// degree 32.
inline constexpr float kTwoHopTargetReach        = 10.5f;
inline constexpr float kTwoHopStoneTargetReach   = 6.0f;
inline constexpr std::uint32_t kTwoHopBridgeStep = 8;

/// The automatic number of bridges for the pass rate `pass_rate` (see kTwoHopTargetReach). With
/// stepping stones (`stones`), the walk advances through the nearest bridge too, so a lower target
/// reach (kTwoHopStoneTargetReach) suffices. A pass rate of 0, or one that is not a number, gives
/// graph_degree.
__host__ __device__ inline std::uint32_t two_hop_bridge_count(float pass_rate,
                                                              std::uint32_t graph_degree,
                                                              bool stones = false)
{
  if (!(pass_rate > 0.0f)) { return graph_degree; }
  const float target_reach = stones ? kTwoHopStoneTargetReach : kTwoHopTargetReach;
  const float first_hop    = static_cast<float>(graph_degree) * pass_rate;  // d p
  const float per_bridge   = first_hop * (1.0f - pass_rate);                // d p (1 - p)
  std::uint32_t count      = kTwoHopBridgeStep;
  if (per_bridge > 0.0f && first_hop < target_reach) {
    // Steps of kTwoHopBridgeStep bridges, rounded to the nearest.
    const float steps = floorf((target_reach - first_hop) /
                                 (per_bridge * static_cast<float>(kTwoHopBridgeStep)) +
                               0.5f);
    if (steps * static_cast<float>(kTwoHopBridgeStep) > static_cast<float>(count)) {
      count = steps * static_cast<float>(kTwoHopBridgeStep) >= static_cast<float>(graph_degree)
                ? graph_degree
                : static_cast<std::uint32_t>(steps) * kTwoHopBridgeStep;
    }
  }
  return count < graph_degree ? count : graph_degree;
}

/// kCagraFilterBridgeCountFromBitset: every thread block of a query estimates the share of rows
/// that pass the query's filter from the set bits of up to kTwoHopSampleWords 32-bit words of the
/// query's bitset: every word of a bitset of at most kTwoHopSampleWords words, otherwise words at
/// evenly spaced positions. All thread blocks of a query read the same words, so they follow the
/// same number of bridges. The functions below give those words; the tests use them too.
inline constexpr std::uint32_t kTwoHopSampleWords = 512;

/// The number of words read from a bitset of `num_words` words.
__host__ __device__ __forceinline__ std::uint32_t two_hop_sample_count(std::uint32_t num_words)
{
  return num_words < kTwoHopSampleWords ? num_words : kTwoHopSampleWords;
}

/// The position of the `i`-th word read from a bitset of `num_words` words.
__host__ __device__ __forceinline__ std::uint32_t two_hop_sample_position(std::uint32_t i,
                                                                          std::uint32_t num_words)
{
  return num_words <= kTwoHopSampleWords
           ? i
           : static_cast<std::uint32_t>((static_cast<std::uint64_t>(i) * num_words) /
                                        kTwoHopSampleWords);
}

/// `word`, read at position `w` of the bitset of `num_rows` rows (`num_words` words), without its
/// bits past the last row. Only the last word of a bitset whose number of rows is not a multiple of
/// 32 has such bits, and it is read only from a bitset of at most kTwoHopSampleWords words.
__host__ __device__ __forceinline__ std::uint32_t two_hop_sample_masked(std::uint32_t word,
                                                                        std::uint32_t w,
                                                                        std::uint32_t num_words,
                                                                        std::uint64_t num_rows)
{
  if (w + 1 == num_words && (num_rows & 31) != 0) {
    word &= (1u << static_cast<std::uint32_t>(num_rows & 31)) - 1u;
  }
  return word;
}

/// The number of rows that the words read from a bitset of `num_rows` rows cover. The estimated
/// share of rows that pass is the number of set bits in those words divided by this number.
__host__ __device__ __forceinline__ std::uint64_t two_hop_sample_rows(std::uint64_t num_rows)
{
  return (num_rows + 31) / 32 <= kTwoHopSampleWords ? num_rows
                                                    : std::uint64_t{kTwoHopSampleWords} * 32;
}

/// Host: the smallest thread block of a search. A PASSING_TWO_HOP search that follows only the
/// nearest bridges (`two_hop_bridges` below the graph degree) ranks the bridges of a parent node
/// with one thread per graph entry, so its thread block has at least `graph_degree` threads. 0 for
/// other searches.
inline std::uint32_t two_hop_min_block_size(bool passing_two_hop,
                                            std::uint32_t two_hop_bridges,
                                            std::uint32_t graph_degree)
{
  return passing_two_hop && two_hop_bridges < graph_degree ? graph_degree : 0;
}

/// Device payload for linked CAGRA sample filters plus query offset for wrapped filters.
template <typename SourceIndexT>
struct cagra_sample_filter {
  void* filter_data{nullptr};
  std::uint32_t query_id_offset{0};
  std::uint32_t flags{0};  // Bitwise OR of kCagraFilter* flags

  __device__ __forceinline__ void* sample_filter_data() { return filter_data; }
};

}  // namespace cuvs::neighbors::cagra::detail
