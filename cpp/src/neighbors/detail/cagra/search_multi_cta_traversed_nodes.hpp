/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include <cstdint>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

/**
 * The number of nodes that the thread blocks of one query may register in the traversed hash
 * table of a MULTI_CTA search, from which the search plan sizes that table (calc_hashmap_params in
 * search_plan.cuh). A thread block registers its parent nodes, at most one per iteration, and at
 * the end the nodes of its result list of `cta_itopk_size` entries that are not parents. Usually
 * these overlap, as the parents stay in the result list, and the larger of the two bounds them.
 *
 * A search with stepping stones (`stepping_stones`, see search_params::two_hop_stone_gate)
 * registers both in full: a stone is a parent that leaves the result list after its expansion, and
 * a thread block that inserts stones finds a parent in every iteration until `max_iterations`.
 * With the smaller bound the table filled up, and the linear probing of a nearly full table in
 * global memory made such searches several times slower than the same search without stones.
 */
constexpr std::uint64_t max_traversed_nodes(std::uint64_t num_cta_per_query,
                                            std::uint64_t cta_itopk_size,
                                            std::uint64_t max_iterations,
                                            bool stepping_stones)
{
  const std::uint64_t per_cta =
    stepping_stones ? cta_itopk_size + max_iterations
                    : (cta_itopk_size > max_iterations ? cta_itopk_size : max_iterations);
  return num_cta_per_query * per_cta;
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
