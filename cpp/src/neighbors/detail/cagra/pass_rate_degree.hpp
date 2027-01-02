/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include <cstdint>

// The graph degree that index_params::expected_pass_rate stands for.
//
// A search with search_params::min_k and a filter returns rows near the query that pass. A graph
// with a smaller degree gives a walk fewer neighbors to read and to score for the next row that it
// returns, so the search takes less time. But with fewer neighbors, and the fewer of them pass the
// filter, its rows are farther from the query. So the degree grows where few rows pass.
//
// Measured on one GPU with degrees from 16 to 64, 5 million rows of 256 dimensions in clusters,
// filters that pass 0.5% to 100% of the rows, evenly or in whole clusters, and min_k from 1,000 to
// 100,000. The order of the degrees did not depend on min_k. At a pass rate of 4% to 10%, searches
// with degree 32 took 10% to 30% less time than with 48, and 13% to 34% less than with 64. Degree
// 16 took still less, but returned far fewer of the nearest rows. Below 1%, most batches are
// scanned (min_k_choice.hpp) and do not read the graph.
//
// This header includes only standard headers, so that the rule can be tested on any host.

namespace cuvs::neighbors::cagra::detail {

/** A graph degree, and the lowest pass rate for which it is chosen. */
struct pass_rate_degree {
  float min_pass_rate;
  uint32_t graph_degree;
};

/** From high to low pass rates. */
inline constexpr pass_rate_degree kPassRateDegrees[] = {
  {0.03f, 32},
  {0.01f, 48},
  {0.0f, 64},
};

/** The graph degree for filters that pass this fraction of the rows, in (0, 1]. */
constexpr uint32_t graph_degree_for_pass_rate(float pass_rate)
{
  uint32_t graph_degree = 0;
  for (const auto& choice : kPassRateDegrees) {
    graph_degree = choice.graph_degree;
    if (pass_rate >= choice.min_pass_rate) { break; }
  }
  return graph_degree;
}

}  // namespace cuvs::neighbors::cagra::detail
