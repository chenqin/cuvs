/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

#include "cagra_planner_base.hpp"
#include <cuvs/detail/jit_lto/cagra/cagra_fragments.hpp>
#include <cuvs/distance/distance.hpp>
#include <string>

namespace cuvs::neighbors::cagra::detail::single_cta_search {

template <typename DataTag,
          typename IndexTag,
          typename DistanceTag,
          typename SourceIndexTag,
          typename QueryTag,
          typename CodebookTag,
          typename SampleFilterJitTag>
struct CagraSingleCtaSearchPlanner
  : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag> {
  static inline rtcx::launcher_jit_cache launcher_jit_cache{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_two_hop{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_stones{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_p{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_p_two_hop{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_p_stones{};

  static rtcx::launcher_jit_cache& launcher_cache(bool persistent, bool two_hop, bool stones)
  {
    if (persistent) {
      return two_hop ? (stones ? launcher_jit_cache_p_stones : launcher_jit_cache_p_two_hop)
                     : launcher_jit_cache_p;
    }
    return two_hop ? (stones ? launcher_jit_cache_stones : launcher_jit_cache_two_hop)
                   : launcher_jit_cache;
  }

  /// Each entry point has its own launcher cache because `score_all`, `two_hop`, and `stones`
  /// link the same static fragment tags.
  CagraSingleCtaSearchPlanner(cuvs::distance::DistanceType /*metric*/,
                              bool /*topk_by_bitonic_sort*/,
                              bool /*bitonic_sort_and_merge_multi_warps*/,
                              uint32_t /*team_size*/,
                              uint32_t /*dataset_block_dim*/,
                              bool /*is_vpq*/,
                              uint32_t /*pq_bits*/,
                              uint32_t /*pq_len*/,
                              bool persistent = false,
                              bool two_hop    = false,
                              bool stones     = false)
    : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag>(
        single_cta_entry_point(persistent, two_hop, stones),
        launcher_cache(persistent, two_hop, stones))
  {
    this->linktime_extra_options.push_back("-kernels-used=" + this->entrypoint);
  }

  static const char* single_cta_entry_point(bool persistent, bool two_hop, bool stones)
  {
    if (persistent) {
      return two_hop ? (stones ? "search_single_cta_p_stones" : "search_single_cta_p_two_hop")
                     : "search_single_cta_p_score_all";
    }
    return two_hop ? (stones ? "search_single_cta_stones" : "search_single_cta_two_hop")
                   : "search_single_cta_score_all";
  }

  void add_search_kernel_fragment(bool topk_by_bitonic_sort,
                                  bool bitonic_sort_and_merge_multi_warps,
                                  bool persistent)
  {
    if (persistent) {
      if (topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
        this->template add_static_fragment<fragment_tag_search_single_cta_p<DataTag,
                                                                            SourceIndexTag,
                                                                            IndexTag,
                                                                            DistanceTag,
                                                                            true,
                                                                            true>>();
      } else if (topk_by_bitonic_sort && !bitonic_sort_and_merge_multi_warps) {
        this->template add_static_fragment<fragment_tag_search_single_cta_p<DataTag,
                                                                            SourceIndexTag,
                                                                            IndexTag,
                                                                            DistanceTag,
                                                                            true,
                                                                            false>>();
      } else if (!topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
        this->template add_static_fragment<fragment_tag_search_single_cta_p<DataTag,
                                                                            SourceIndexTag,
                                                                            IndexTag,
                                                                            DistanceTag,
                                                                            false,
                                                                            true>>();
      } else {
        this->template add_static_fragment<fragment_tag_search_single_cta_p<DataTag,
                                                                            SourceIndexTag,
                                                                            IndexTag,
                                                                            DistanceTag,
                                                                            false,
                                                                            false>>();
      }
    } else {
      if (topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
        this->template add_static_fragment<fragment_tag_search_single_cta<DataTag,
                                                                          SourceIndexTag,
                                                                          IndexTag,
                                                                          DistanceTag,
                                                                          true,
                                                                          true>>();
      } else if (topk_by_bitonic_sort && !bitonic_sort_and_merge_multi_warps) {
        this->template add_static_fragment<fragment_tag_search_single_cta<DataTag,
                                                                          SourceIndexTag,
                                                                          IndexTag,
                                                                          DistanceTag,
                                                                          true,
                                                                          false>>();
      } else if (!topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
        this->template add_static_fragment<fragment_tag_search_single_cta<DataTag,
                                                                          SourceIndexTag,
                                                                          IndexTag,
                                                                          DistanceTag,
                                                                          false,
                                                                          true>>();
      } else {
        this->template add_static_fragment<fragment_tag_search_single_cta<DataTag,
                                                                          SourceIndexTag,
                                                                          IndexTag,
                                                                          DistanceTag,
                                                                          false,
                                                                          false>>();
      }
    }
  }
};

template <typename DataTag,
          typename IndexTag,
          typename DistanceTag,
          typename SourceIndexTag,
          typename QueryTag,
          typename CodebookTag,
          typename SampleFilterJitTag>
struct CagraSingleCtaMpSearchPlanner
  : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag> {
  static inline rtcx::launcher_jit_cache launcher_jit_cache{};

  CagraSingleCtaMpSearchPlanner(cuvs::distance::DistanceType /*metric*/,
                                bool /*topk_by_bitonic_sort*/,
                                bool /*bitonic_sort_and_merge_multi_warps*/,
                                uint32_t /*team_size*/,
                                uint32_t /*dataset_block_dim*/,
                                bool /*is_vpq*/,
                                uint32_t /*pq_bits*/,
                                uint32_t /*pq_len*/)
    : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag>(
        "search_single_cta_mp", launcher_jit_cache)
  {
  }

  void add_search_kernel_fragment(bool topk_by_bitonic_sort,
                                  bool bitonic_sort_and_merge_multi_warps)
  {
    if (topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
      this->template add_static_fragment<fragment_tag_search_single_cta_mp<DataTag,
                                                                           SourceIndexTag,
                                                                           IndexTag,
                                                                           DistanceTag,
                                                                           true,
                                                                           true>>();
    } else if (topk_by_bitonic_sort && !bitonic_sort_and_merge_multi_warps) {
      this->template add_static_fragment<fragment_tag_search_single_cta_mp<DataTag,
                                                                           SourceIndexTag,
                                                                           IndexTag,
                                                                           DistanceTag,
                                                                           true,
                                                                           false>>();
    } else if (!topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
      this->template add_static_fragment<fragment_tag_search_single_cta_mp<DataTag,
                                                                           SourceIndexTag,
                                                                           IndexTag,
                                                                           DistanceTag,
                                                                           false,
                                                                           true>>();
    } else {
      this->template add_static_fragment<fragment_tag_search_single_cta_mp<DataTag,
                                                                           SourceIndexTag,
                                                                           IndexTag,
                                                                           DistanceTag,
                                                                           false,
                                                                           false>>();
    }
  }
};

}  // namespace cuvs::neighbors::cagra::detail::single_cta_search
