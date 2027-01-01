/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include <cstdint>

// The plan of a small PASSING_TWO_HOP launch of the MULTI_CTA search, used with
// search_params::two_hop_low_latency (off by default).
//
// A MULTI_CTA search runs `max_iterations` steps one after the other in every thread block, and a
// step is a chain of memory reads that depend on each other. A launch with few thread blocks, such
// as one query per call, leaves most multiprocessors idle: its time is the length of that chain
// times the number of iterations, and it does not change with the number of thread blocks until
// they fill the GPU. With that parameter such a launch is planned differently:
//
//   - Thread blocks of kSmallLaunchBlockSize threads, which run the entry point without the
//     register cap of the small ones and examine twice as many second-hop entries per round, and
//     distance teams of kSmallLaunchTeamSize threads, which read a row of up to 256 dimensions in
//     one round (small_launch_team_size, is_small_launch).
//   - With the automatic `max_iterations`: more thread blocks for fewer iterations, see
//     widen_small_launch.
//   - A larger traversed hash table, see kSmallLaunchTableExtraBits.
//
// A launch that fills the GPU is planned as without that parameter: small thread blocks with few
// registers are what lets a multiprocessor hold many of them, and its tables are sized for many
// queries.
//
// The number of queries of a launch, `launch_rows` below, is the batch size of the search plan:
// search_params::max_queries, or the number of queries of the call when that is automatic. The
// buffers of a plan are allocated for that many queries, so a call with fewer queries than a given
// max_queries is planned, and its buffers sized, as that batch.

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

/// Thread block size of a small launch (with the automatic `thread_block_size`).
inline constexpr std::uint32_t kSmallLaunchBlockSize = 512;

/// Team size of a small launch (with the automatic `team_size`), for rows of at most
/// kSmallLaunchTeamMaxDim dimensions: the dataset block of this team size, which it then reads
/// in one round.
inline constexpr std::uint32_t kSmallLaunchTeamSize   = 16;
inline constexpr std::uint32_t kSmallLaunchTeamMaxDim = 256;

/// Expansions that more thread blocks do not replace (widen_small_launch).
inline constexpr std::uint64_t kSmallLaunchFixedExpansions = 1;

/// The graph degree of the index that the iterations of widen_small_launch were fitted on.
inline constexpr std::uint64_t kSmallLaunchFittedDegree = 32;

/// The traversed hash table of a query in a small launch has this many more bits, which is four
/// times the entries that the search plan gives it otherwise (calc_hashmap_params in
/// search_plan.cuh). At the end of a search every thread block registers the nodes of its result
/// list in that table, so that the thread blocks of a query return a node once. In a small launch
/// the thread blocks of a query end at the same time, and at the usual fill rate their insertions
/// meet in the same probe sequences, two atomic operations per occupied entry.
inline constexpr std::uint32_t kSmallLaunchTableExtraBits = 2;

/// The tables of the queries of a small launch are not enlarged beyond this many entries together
/// (2^18, 1 MiB): the search plan allocates them for every call, and larger allocations take
/// longer than the larger table saves.
inline constexpr std::uint32_t kSmallLaunchTableMaxBitlen = 18;

/// Rows of the dataset per thread block below which a small launch is not widened: the result
/// lists of the thread blocks of a query, 32 entries each, then hold at most 1 row in 32.
inline constexpr std::uint64_t kSmallLaunchRowsPerBlock = 1024;

/**
 * The most thread blocks of a small launch on `num_sms` multiprocessors: two for each. That many
 * thread blocks of kSmallLaunchBlockSize threads run at the same time on a multiprocessor: their
 * entry point is linked with at most 64 registers per thread, and two such blocks then take its
 * 65,536 registers. It is also the limit up to which the automatic thread block size of a MULTI_CTA
 * search grows to 512 threads.
 */
constexpr std::uint64_t small_launch_max_blocks(std::uint32_t num_sms)
{
  return std::uint64_t{2} * num_sms;
}

/**
 * Whether a launch of `launch_rows` queries with `num_cta_per_query` thread blocks each is small
 * on a GPU with `num_sms` multiprocessors.
 */
constexpr bool is_small_launch(std::uint64_t launch_rows,
                               std::uint64_t num_cta_per_query,
                               std::uint32_t num_sms)
{
  return launch_rows > 0 && num_cta_per_query > 0 &&
         num_cta_per_query <= small_launch_max_blocks(num_sms) / launch_rows;
}

/**
 * The team size to select the dataset descriptor with (0: the automatic choice by the number of
 * dimensions) for a PASSING_TWO_HOP search of `launch_rows` queries per launch with
 * `num_cta_per_query` thread blocks each, of rows with `dim` dimensions: kSmallLaunchTeamSize for
 * a small launch of rows that one dataset block of that team size covers, when the caller left
 * `team_size` at 0. Not with a given `thread_block_size` below kSmallLaunchBlockSize, whose few
 * teams of that size would compute the distances of a step in more rounds.
 */
constexpr std::uint32_t small_launch_team_size(std::uint32_t team_size,
                                               std::uint32_t thread_block_size,
                                               std::uint64_t launch_rows,
                                               std::uint64_t num_cta_per_query,
                                               std::uint32_t num_sms,
                                               std::uint64_t dim)
{
  const bool few_teams = thread_block_size != 0 && thread_block_size < kSmallLaunchBlockSize;
  if (team_size != 0 || few_teams || dim > kSmallLaunchTeamMaxDim ||
      !is_small_launch(launch_rows, num_cta_per_query, num_sms)) {
    return team_size;
  }
  return kSmallLaunchTeamSize;
}

/** Thread blocks per query and iterations of a search. */
struct launch_depth {
  std::uint64_t num_cta_per_query;
  std::uint64_t max_iterations;
};

/**
 * Steps in which a walk can reach any of `dataset_size` rows, when each step reaches half the graph
 * degree times as many nodes as the one before, at least twice as many. The search plan adds that
 * many iterations to the automatic `max_iterations` (adjust_search_params in search_plan.cuh).
 */
constexpr std::uint64_t steps_to_reach_rows(std::uint64_t dataset_size, std::uint64_t graph_degree)
{
  const std::uint64_t growth = graph_degree / 2 > 2 ? graph_degree / 2 : 2;
  std::uint64_t steps        = 0;
  for (std::uint64_t reached = 1; reached < dataset_size; reached *= growth) {
    steps++;
  }
  return steps;
}

/**
 * More thread blocks for fewer iterations in a small launch.
 *
 * `num_cta_per_query` and `max_iterations` are what the search plan chose for a query: thread
 * blocks from `itopk_size` and `search_width`, and the automatic number of iterations. A thread
 * block expands one parent node in every iteration but the last, which only sorts its list:
 * `max_iterations - 1` expansions. When the launch could hold `m >= 2` times as many thread blocks
 * and still be small, the query gets `m * num_cta_per_query` of them and
 *
 *   kSmallLaunchFixedExpansions + ceil((max_iterations - 1) / sqrt(m))
 *
 * expansions, one iteration more than that: at one query per call, four times the thread blocks
 * reach the same recall in about half the expansions, apart from one that every walk needs. The
 * rule is empirical. It was fitted on an index of tens of millions of rows (graph degree 32,
 * k = 10) so that searches under random filters passing 10% and 1% of the rows and under label
 * filters, with and without stepping stones, find at least as many of the nearest rows as with the
 * given thread blocks and iterations; the 1% filter with stepping stones needs the most iterations
 * and sets the rule.
 *
 * With a graph degree below kSmallLaunchFittedDegree a walk needs more steps to come near the
 * query, which more thread blocks do not replace: the steps that it needs more than at that degree
 * (steps_to_reach_rows) are added in full. In a simulation at degree 16, under a filter that passes
 * every row, the rule without them stopped too early at an `itopk_size` of up to 128.
 *
 * `m` is limited by small_launch_max_blocks and by `dataset_size`: a thread block per
 * kSmallLaunchRowsPerBlock rows. Returns the arguments unchanged when m < 2 or when that would not
 * be fewer iterations.
 */
constexpr launch_depth widen_small_launch(std::uint64_t launch_rows,
                                          std::uint64_t num_cta_per_query,
                                          std::uint64_t max_iterations,
                                          std::uint32_t num_sms,
                                          std::uint64_t dataset_size,
                                          std::uint64_t graph_degree)
{
  const launch_depth unchanged{num_cta_per_query, max_iterations};
  if (launch_rows == 0 || num_cta_per_query == 0 || max_iterations == 0) { return unchanged; }
  const std::uint64_t by_launch = small_launch_max_blocks(num_sms) / launch_rows;
  const std::uint64_t by_rows   = dataset_size / kSmallLaunchRowsPerBlock;
  const std::uint64_t m         = (by_launch < by_rows ? by_launch : by_rows) / num_cta_per_query;
  if (m < 2) { return unchanged; }
  // The smallest n with n * sqrt(m) >= expansions, in integers.
  const std::uint64_t expansions = max_iterations - 1;
  std::uint64_t n                = 0;
  while (n * n * m < expansions * expansions) {
    n++;
  }
  const std::uint64_t more_steps =
    graph_degree < kSmallLaunchFittedDegree
      ? steps_to_reach_rows(dataset_size, graph_degree) -
          steps_to_reach_rows(dataset_size, kSmallLaunchFittedDegree)
      : 0;
  const std::uint64_t iterations = kSmallLaunchFixedExpansions + n + more_steps + 1;
  if (iterations >= max_iterations) { return unchanged; }
  return launch_depth{m * num_cta_per_query, iterations};
}

/**
 * The size, in bits, of the traversed hash table of a query in a small PASSING_TWO_HOP launch of
 * `launch_rows` queries, from the size `bitlen` that the search plan chose for the nodes that the
 * thread blocks of a query register: kSmallLaunchTableExtraBits more, as far as the tables of the
 * launch stay within 2^kSmallLaunchTableMaxBitlen entries. Never less than `bitlen`.
 */
constexpr std::uint32_t small_launch_table_bitlen(std::uint32_t bitlen, std::uint64_t launch_rows)
{
  const std::uint64_t max_entries = std::uint64_t{1} << kSmallLaunchTableMaxBitlen;
  for (std::uint32_t extra = 0; extra < kSmallLaunchTableExtraBits; extra++) {
    if (bitlen + 1 > kSmallLaunchTableMaxBitlen || (launch_rows << (bitlen + 1)) > max_entries) {
      break;
    }
    bitlen++;
  }
  return bitlen;
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
