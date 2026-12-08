/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include "jit_lto_kernels/cagra_filter_payload.cuh"
#include "sample_filter_utils.cuh"
#include "search_plan.cuh"

#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail {

template <typename SourceIndexT, typename SampleFilterT>
inline void set_cagra_filter_flags(cagra_sample_filter<SourceIndexT>& payload,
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
    if (two_hop) { payload.flags |= kCagraFilterPassingTwoHop; }
  } else {
    RAFT_EXPECTS(ps.query_bitsets == nullptr,
                 "search_params::query_bitsets requires a bitset_filter");
  }
}

template <typename SourceIndexT>
inline void set_two_hop_bridge_flags(cagra_sample_filter<SourceIndexT>& payload,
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
    count =
      ps.filtering_rate > 0.0f && ps.filtering_rate < 1.0f
        ? two_hop_bridge_count(
            1.0f - ps.filtering_rate, graph_degree, ps.two_hop_stone_gate > 0.0f)
        : graph_degree;
  }
  constexpr uint32_t kMaxCount = kCagraFilterBridgeCountMask >> kCagraFilterBridgeCountShift;
  if (count < graph_degree && count <= kMaxCount) {
    payload.flags |= count << kCagraFilterBridgeCountShift;
  }
}

template <typename SourceIndexT>
inline uint32_t set_two_hop_stone_flags(cagra_sample_filter<SourceIndexT>& payload,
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

}  // namespace cuvs::neighbors::cagra::detail
