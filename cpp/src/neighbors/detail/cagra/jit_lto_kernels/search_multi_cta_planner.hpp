/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

#include "cagra_planner_base.hpp"
#include "search_multi_cta_entry_points.hpp"
#include <cuvs/detail/jit_lto/cagra/cagra_fragments.hpp>
#include <cuvs/distance/distance.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

template <typename DataTag,
          typename IndexTag,
          typename DistanceTag,
          typename SourceIndexTag,
          typename QueryTag,
          typename CodebookTag,
          typename SampleFilterJitTag>
struct CagraMultiCtaSearchPlanner
  : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag> {
  static inline rtcx::launcher_jit_cache launcher_jit_cache{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_small{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_small_resident{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_two_hop{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_small_two_hop{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_small_resident_two_hop{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_stones{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_small_stones{};
  static inline rtcx::launcher_jit_cache launcher_jit_cache_small_resident_stones{};
  // search_params::min_k: by traversal (min_k_entry_point()) and by register cap (kMinKRegisters).
  static inline rtcx::launcher_jit_cache launcher_jit_caches_min_k[2][kMinKRegisters.size()]{};

  /// `small` selects a small entry point, which is used only for thread blocks of at most
  /// `kSmallBlockMaxThreads` threads; with `resident` as well, its resident variant, linked with
  /// the lower register cap kSmallResidentMaxRegisters (see search_multi_cta_resident_variant.hpp).
  /// `two_hop` selects a PASSING_TWO_HOP entry point of that size, with `stones` as well the one
  /// with stepping stones, otherwise the SCORE_ALL one (multi_cta_entry_point(),
  /// search_multi_cta_entry_points.hpp). Each entry point and variant has its own launcher cache:
  /// they are linked from the same fragments, and a cache reuses the linked kernel for a fragment
  /// key. With `min_k_registers`, one of kMinKRegisters, it is an entry point of a search with
  /// search_params::min_k (min_k_entry_point()), whose fragment is another one, linked with that
  /// register cap; `small`, `resident` and `stones` are false then.
  CagraMultiCtaSearchPlanner(cuvs::distance::DistanceType /*metric*/,
                             uint32_t /*team_size*/,
                             uint32_t /*dataset_block_dim*/,
                             bool /*is_vpq*/,
                             uint32_t /*pq_bits*/,
                             uint32_t /*pq_len*/,
                             bool small               = false,
                             bool resident            = false,
                             bool two_hop             = false,
                             bool stones              = false,
                             uint32_t min_k_registers = 0)
    : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag>(
        std::string(min_k_registers > 0 ? min_k_entry_point(two_hop)
                                        : multi_cta_entry_point(small, two_hop, stones)),
        min_k_registers > 0 ? min_k_launcher_cache(min_k_registers, two_hop)
                            : launcher_cache(small, resident, two_hop, stones)),
      min_k(min_k_registers > 0)
  {
    auto& options = this->linktime_extra_options;
    // The base class added the options for every CAGRA entry point and this entry point's own
    // (CUVS_CAGRA_JIT_LINK_OPTIONS_<entry point>). Those for all six multi-CTA entry points
    // (CUVS_CAGRA_JIT_LINK_OPTIONS_search_multi_cta) and for the three small ones
    // (CUVS_CAGRA_JIT_LINK_OPTIONS_search_multi_cta_small) apply as well, in this order: general,
    // all six, own; for a small entry point all six, general, small ones, own.
    const auto own = this->link_options_from_env("CUVS_CAGRA_JIT_LINK_OPTIONS_" + this->entrypoint);
    const auto shared =
      this->link_options_from_env(small ? "CUVS_CAGRA_JIT_LINK_OPTIONS_search_multi_cta_small"
                                        : "CUVS_CAGRA_JIT_LINK_OPTIONS_search_multi_cta");
    options.insert(
      options.end() - static_cast<std::ptrdiff_t>(own.size()), shared.begin(), shared.end());
    if (small) {
      const auto all = this->link_options_from_env("CUVS_CAGRA_JIT_LINK_OPTIONS_search_multi_cta");
      options.insert(options.begin(), all.begin(), all.end());
    }
    // The fragment holds the six entry points (search_multi_cta_kernel.cu.in) and the launcher
    // runs one, so the link compiles that one only: no other entry point name contains its name
    // (kMultiCtaEntryPoints), and -kernels-used keeps the kernels whose names contain it.
    options.push_back("-kernels-used=" + this->entrypoint);
    // No entry point has __launch_bounds__ (see search_multi_cta_kernel.cu.in), so the link sets
    // the register cap. The last -maxrregcount given wins. Without one, the cap is what launch
    // bounds would allow: 64 registers for blocks of up to 1,024 threads, and kSmallMaxRegisters
    // for the small entry points (kSmallResidentMaxRegisters for their resident variants, which the
    // launcher does not select when the environment gives a cap).
    auto is_cap = [](const std::string& option) { return option.rfind("-maxrregcount", 0) == 0; };
    auto last   = std::find_if(options.rbegin(), options.rend(), is_cap);
    if (last == options.rend()) {
      uint32_t cap = 64;
      if (small) { cap = resident ? kSmallResidentMaxRegisters : kSmallMaxRegisters; }
      if (min_k) { cap = min_k_registers; }
      options.push_back("-maxrregcount=" + std::to_string(cap));
    } else {
      std::string cap = *last;
      options.erase(std::remove_if(options.begin(), options.end(), is_cap), options.end());
      options.push_back(cap);
    }
  }

  /// The launcher cache of an entry point and variant.
  static rtcx::launcher_jit_cache& launcher_cache(bool small,
                                                  bool resident,
                                                  bool two_hop,
                                                  bool stones)
  {
    if (two_hop && stones) {
      if (!small) { return launcher_jit_cache_stones; }
      return resident ? launcher_jit_cache_small_resident_stones : launcher_jit_cache_small_stones;
    }
    if (!small) { return two_hop ? launcher_jit_cache_two_hop : launcher_jit_cache; }
    if (resident) {
      return two_hop ? launcher_jit_cache_small_resident_two_hop
                     : launcher_jit_cache_small_resident;
    }
    return two_hop ? launcher_jit_cache_small_two_hop : launcher_jit_cache_small;
  }

  static rtcx::launcher_jit_cache& min_k_launcher_cache(uint32_t registers, bool two_hop)
  {
    const auto cap = std::find(kMinKRegisters.begin(), kMinKRegisters.end(), registers);
    RAFT_EXPECTS(cap != kMinKRegisters.end(), "no kernel is linked for %u registers", registers);
    return launcher_jit_caches_min_k[two_hop ? 1 : 0][cap - kMinKRegisters.begin()];
  }

  /// The register cap of the small entry points without a -maxrregcount option: the most registers
  /// a thread can have when kSmallBlockMinBlocksPerSm blocks of kSmallBlockMaxThreads threads share
  /// a multiprocessor's 65,536 registers, rounded down to the 8-register allocation unit
  /// (65,536 / (6 x 256) = 42, so 40).
  static constexpr uint32_t kSmallMaxRegisters =
    (65536u / (kSmallBlockMinBlocksPerSm * kSmallBlockMaxThreads)) / 8u * 8u;
  static_assert(kSmallMaxRegisters == 40);

  bool min_k;

  void add_search_multi_cta_kernel_fragment()
  {
    if (min_k) {
      this->template add_static_fragment<
        fragment_tag_search_multi_cta_min_k<DataTag, SourceIndexTag, IndexTag, DistanceTag>>();
      return;
    }
    this->template add_static_fragment<
      fragment_tag_search_multi_cta<DataTag, SourceIndexTag, IndexTag, DistanceTag>>();
  }
};

template <typename DataTag,
          typename IndexTag,
          typename DistanceTag,
          typename SourceIndexTag,
          typename QueryTag,
          typename CodebookTag,
          typename SampleFilterJitTag>
struct CagraMultiCtaMpSearchPlanner
  : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag> {
  static inline rtcx::launcher_jit_cache launcher_jit_cache{};

  CagraMultiCtaMpSearchPlanner(cuvs::distance::DistanceType /*metric*/,
                               uint32_t /*team_size*/,
                               uint32_t /*dataset_block_dim*/,
                               bool /*is_vpq*/,
                               uint32_t /*pq_bits*/,
                               uint32_t /*pq_len*/)
    : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag>(
        "search_multi_cta_mp", launcher_jit_cache)
  {
  }

  void add_search_multi_cta_kernel_fragment()
  {
    this->template add_static_fragment<
      fragment_tag_search_multi_cta_mp<DataTag, SourceIndexTag, IndexTag, DistanceTag>>();
  }
};

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
