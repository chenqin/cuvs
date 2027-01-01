/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include <cstdint>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

/**
 * The number of nodes from which the search plan sizes the traversed hash table of a query in a
 * MULTI_CTA search (calc_hashmap_params in search_plan.cuh, with its maximum fill rate). A thread
 * block registers its parent nodes, at most one per iteration, and at the end the nodes of its
 * result list of `cta_itopk_size` entries that are not parents. In a SCORE_ALL search these usually
 * overlap, as the parents stay in the result list, and the larger of the two is taken. This is not
 * a strict maximum: the output step registers the nodes of the result buffer 32 at a time and can
 * register up to 31 more than it returns, which it then removes again but whose slots stay used.
 * The fill rate leaves room for them.
 *
 * With `parents_leave_list` both are counted in full. A parent that leaves the result list keeps
 * its slot in the table. A stepping stone (search_params::two_hop_stone_gate) leaves the list right
 * after its expansion, and a thread block that inserts stones finds a parent in every iteration
 * until `max_iterations`. Without stones, the parents of a PASSING_TWO_HOP search leave it too: a
 * step brings up to a result list of new nodes that all pass the filter, so the nodes it has
 * expanded are soon replaced by nearer ones. With the smaller number the table fills up, most of
 * all where that number is half of a power of two (32, 64, 128 or 256 thread blocks per query), and
 * the linear probing of a full table in global memory makes such searches slower: several times
 * with stones, up to twice without.
 *
 * The search plan sets it for searches with stepping stones and, with
 * search_params::two_hop_low_latency, for small PASSING_TWO_HOP launches
 * (search_multi_cta_small_launch.hpp). Any other search without stones keeps the smaller table.
 */
constexpr std::uint64_t max_traversed_nodes(std::uint64_t num_cta_per_query,
                                            std::uint64_t cta_itopk_size,
                                            std::uint64_t max_iterations,
                                            bool parents_leave_list)
{
  const std::uint64_t per_cta =
    parents_leave_list ? cta_itopk_size + max_iterations
                       : (cta_itopk_size > max_iterations ? cta_itopk_size : max_iterations);
  return num_cta_per_query * per_cta;
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
