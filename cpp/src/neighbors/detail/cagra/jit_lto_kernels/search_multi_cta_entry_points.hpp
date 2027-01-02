/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

// The kernel entry points of the multi-CTA search and the limits of the small ones. Kept out of
// kernel_def.hpp, which includes this file, so that the multi-CTA planner does not depend on the
// headers of the device code.

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

/// The kernel entry points of the multi-CTA search (search_multi_cta_kernel.cu.in), one for each
/// traversal (SCORE_ALL, PASSING_TWO_HOP, and PASSING_TWO_HOP with stepping stones) and thread
/// block size; see multi_cta_entry_point(). The planner links the entry point that the launcher
/// runs with -kernels-used=<entry point>, and nvJitLink keeps every kernel whose name contains the
/// given name, so no name may contain another.
inline constexpr std::array<std::string_view, 6> kMultiCtaEntryPoints{
  "search_multi_cta_score_all",
  "search_multi_cta_small_score_all",
  "search_multi_cta_two_hop",
  "search_multi_cta_small_two_hop",
  "search_multi_cta_stones",
  "search_multi_cta_small_stones"};

/// Whether no name of `names` contains another.
template <std::size_t N>
constexpr bool no_name_contains_another(const std::array<std::string_view, N>& names)
{
  for (std::size_t i = 0; i < names.size(); i++) {
    for (std::size_t j = 0; j < names.size(); j++) {
      if (i != j && names[j].find(names[i]) != std::string_view::npos) { return false; }
    }
  }
  return true;
}
static_assert(
  no_name_contains_another(kMultiCtaEntryPoints),
  "-kernels-used=<entry point> would also keep the entry points whose names contain it");

/// The multi-CTA entry point for thread blocks of at most kSmallBlockMaxThreads threads (`small`)
/// or of up to 1024, and for the PASSING_TWO_HOP traversal (`two_hop`), with stepping stones
/// (`stones` as well, search_params::two_hop_stone_gate) or without, or SCORE_ALL.
constexpr std::string_view multi_cta_entry_point(bool small, bool two_hop, bool stones = false)
{
  return kMultiCtaEntryPoints[(two_hop ? (stones ? 4 : 2) : 0) + (small ? 1 : 0)];
}

/// The kernel entry points of the multi-CTA search with search_params::min_k
/// (search_multi_cta_min_k_kernel.cu.in), one for each traversal. They have a fragment of their
/// own, and serve thread blocks of every size.
inline constexpr std::array<std::string_view, 2> kMinKEntryPoints{
  "search_multi_cta_min_k_score_all", "search_multi_cta_min_k_two_hop"};
static_assert(
  no_name_contains_another(kMinKEntryPoints),
  "-kernels-used=<entry point> would also keep the entry points whose names contain it");

/// The entry point for a search with min_k: with PASSING_TWO_HOP, or without a filter.
constexpr std::string_view min_k_entry_point(bool two_hop)
{
  return kMinKEntryPoints[two_hop ? 1 : 0];
}

/// The register caps that these entry points are linked with. With 96 registers a thread has all
/// its values in registers, with 64 twice as many thread blocks of 256 threads run at the same time
/// on a multiprocessor with 65,536 registers. Fewer make a walk so much slower that more of them do
/// not make up for it. The plan chooses the cap for each launch (search_multi_cta_min_k.hpp).
inline constexpr std::array<std::uint32_t, 2> kMinKRegisters{96, 64};

/// Maximum thread block size of the small multi-CTA entry points: the block size their default
/// register cap is chosen for, and the largest thread block size for which the launcher selects
/// them.
inline constexpr std::uint32_t kSmallBlockMaxThreads = 256;

/// Minimum number of resident thread blocks per multiprocessor for the small entry points. Their
/// planner limits the registers per thread at link time (-maxrregcount) so that this many thread
/// blocks of `kSmallBlockMaxThreads` threads fit on a multiprocessor. On GPUs whose
/// multiprocessors hold fewer threads than that (compute capability 7.5) the cap would cost spills
/// without adding resident blocks, and the launcher does not select them.
inline constexpr std::uint32_t kSmallBlockMinBlocksPerSm = 6;

/// Register cap of the resident variant of the small entry points: the most registers a thread
/// can have when 2,048 threads, the most a multiprocessor of compute capability 8.0, 9.0 or 10.0
/// holds, share its 65,536 registers (65,536 / 2,048 = 32). Such a multiprocessor then holds 32
/// blocks of 64 threads, against 24 at the default cap of 40. The launcher selects the variant per
/// launch (see search_multi_cta_resident_variant.hpp).
inline constexpr std::uint32_t kSmallResidentMaxRegisters = 65536u / 2048u;
static_assert(kSmallResidentMaxRegisters == 32);

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
