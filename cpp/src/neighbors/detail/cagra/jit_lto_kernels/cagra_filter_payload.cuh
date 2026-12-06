/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cmath>
#include <cstdint>

namespace cuvs::neighbors::cagra::detail {

// Flags stored in cagra_sample_filter::flags. Only the single-partition MULTI_CTA launcher sets
// them (see set_multi_cta_filter_flags and set_two_hop_bridge_flags). For every other kernel
// `flags` is 0 and the filter is evaluated by the linked sample_filter.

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

/// PASSING_TWO_HOP with graph degree d and a share p of the rows passing the filter: a step that
/// follows b bridges reaches about E(b) = d p + b d p (1 - p) passing rows, and E(b) reaches
/// kTwoHopTargetReach at b = (kTwoHopTargetReach - d p) / (d p (1 - p)). The automatic number of
/// bridges is the multiple of kTwoHopBridgeStep nearest to that b, at least kTwoHopBridgeStep and
/// at most d (every bridge). The step keeps queries whose pass rates are close at the same number:
/// a batch whose walks follow different numbers of bridges runs at the pace of its slowest walks.
inline constexpr float kTwoHopTargetReach        = 10.5f;
inline constexpr std::uint32_t kTwoHopBridgeStep = 8;

/// The automatic number of bridges for the pass rate `pass_rate` (see kTwoHopTargetReach). A pass
/// rate of 0, or one that is not a number, gives graph_degree.
__host__ __device__ inline std::uint32_t two_hop_bridge_count(float pass_rate,
                                                              std::uint32_t graph_degree)
{
  if (!(pass_rate > 0.0f)) { return graph_degree; }
  const float first_hop  = static_cast<float>(graph_degree) * pass_rate;  // d p
  const float per_bridge = first_hop * (1.0f - pass_rate);                // d p (1 - p)
  std::uint32_t count    = kTwoHopBridgeStep;
  if (per_bridge > 0.0f && first_hop < kTwoHopTargetReach) {
    // Steps of kTwoHopBridgeStep bridges, rounded to the nearest.
    const float steps = floorf((kTwoHopTargetReach - first_hop) /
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

/// Device payload for linked CAGRA sample filters plus query offset for wrapped filters.
template <typename SourceIndexT>
struct cagra_sample_filter {
  void* filter_data{nullptr};
  std::uint32_t query_id_offset{0};
  std::uint32_t flags{0};  // Bitwise OR of kCagraFilter* flags

  __device__ __forceinline__ void* sample_filter_data() { return filter_data; }
};

}  // namespace cuvs::neighbors::cagra::detail
