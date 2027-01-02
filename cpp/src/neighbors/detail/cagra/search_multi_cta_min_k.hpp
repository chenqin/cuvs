/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include "jit_lto_kernels/search_multi_cta_entry_points.hpp"
#include "search_multi_cta_small_launch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

// The plan of a MULTI_CTA search with search_params::min_k, and what the plan and the kernel
// (search_min_k_jit) share.
//
// Every thread block is a walk of its own. It starts at random rows, goes to the nearest rows it
// finds, and from there writes every row that it scores to the result columns of its query, until
// the walks of the query have written min_k rows together. Nothing is selected or sorted over the
// walks, so the work of a query is the number of rows it returns plus the way of each walk to the
// query, and no step waits for another walk. That leaves three choices, made here:
//
//   - The number of walks per query. More walks share the rows among them, which takes fewer steps
//     after another, but each has its own way to the query, which returns nothing.
//   - The threads of a walk, and the registers of each thread. With more of them a walk is faster,
//     but fewer walks run at the same time.
//   - The size of the table of scored rows that the walks of a query share.

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

/** The rows that a walk keeps to choose its next parents from, and the random rows it starts at. */
inline constexpr uint32_t kMinKListSize = 32;
/**
 * The most rows that a step scores, and with PASSING_TWO_HOP the most rows that pass the filter
 * among which it looks for them. Others have scored most of those before.
 */
inline constexpr uint32_t kMinKStepRows  = 96;
inline constexpr uint32_t kMinKFoundRows = 512;
/**
 * The most parents that a walk expands per step, and the value for a step at random rows. With
 * PASSING_TWO_HOP, a step has at most kMinKBridgeSlots graph entries of parents, or those of one.
 */
inline constexpr uint32_t kMinKMaxParents  = 16;
inline constexpr uint32_t kMinKRandomRows  = ~uint32_t{0};
inline constexpr uint32_t kMinKBridgeSlots = 512;
/**
 * With PASSING_TWO_HOP, a step has at most as many parents as lead to kMinKFoundRows rows that
 * pass, or at most this many if that is more. Further parents would cost reads for rows that have
 * no room. But if about half of all rows pass, a single parent and its bridges can lead to half of
 * kMinKFoundRows rows or more, and most of these are not new.
 */
inline constexpr uint32_t kMinKFewParents = 8;

/**
 * The memory of a query, all 0 at the start: 32-bit counters (the rows written and the walks that
 * have ended), and then the table of scored rows.
 */
inline constexpr uint32_t kMinKCounters    = 4;
inline constexpr uint32_t kMinKRowsWritten = 0;
inline constexpr uint32_t kMinKWalksEnded  = 1;

/** The fewest bits that the smaller table of scored rows has for each of them (see plan_min_k). */
inline constexpr uint64_t kMinKBitsPerRow = 16;

/**
 * The bit of `row` in the table of scored rows. With a `shift` of 0 it is the row's own. Otherwise
 * the table has 2^(32 - shift) bits, and rows share them. But rows that a filter can pass together
 * share few:
 *   - Of consecutive rows, as many as half of the bits, no two share one. A block of as many rows
 *     as there are bits, from a multiple of that number on, has each bit once, and its first half
 *     has those of the first half.
 *   - Rows of several ranges, rows at the same places of several files, or rows at a fixed
 *     distance from each other such as every 32nd or every 227th share hardly more than random
 *     ones, whichever row is the first: each half of a block has its rows in an order of its own.
 *
 * An order that only flips or adds bits is not enough. It keeps every 32nd row at every 32nd bit,
 * and two blocks can then have all of these bits in common. Nor is one multiplier that depends on
 * the half: halves a power of two apart could have the same. So both depend on it, on different
 * bits of its scrambled number.
 */
constexpr uint32_t min_k_scored_bit(uint32_t row, uint32_t shift)
{
  if (shift == 0) { return row; }
  constexpr uint32_t kGolden = 0x9e3779b1u;  // 2^32 times 0.618
  const uint32_t half        = uint32_t{1} << (31 - shift);
  uint32_t random            = (row >> (31 - shift)) * kGolden;
  random ^= random >> 15;
  uint32_t order = (row ^ (random >> 9)) & (half - 1);
  order          = ((order ^ (order >> 5)) * (kGolden ^ (random >> 16 << 1))) & (half - 1);
  order          = (order ^ (order >> 7)) * (random | 1u);
  return (row & half) | (order & (half - 1));
}

/** 32-bit words of memory per query. */
constexpr std::size_t min_k_query_words(uint32_t scored_words)
{
  return std::size_t{kMinKCounters} + scored_words;
}

/** The parameters of a launch that are the same for all its walks. */
struct min_k_kernel_params {
  uint64_t rand_xor_mask;
  uint32_t query_stride;  // elements from one query to the next
  uint32_t num_distilation;
  uint32_t query_id_offset;
  uint32_t graph_degree;
  uint32_t min_k;         // a query ends when its walks have written this many rows
  uint32_t num_columns;   // result columns per query, at least min_k
  uint32_t max_parents;   // per step, at most kMinKMaxParents
  uint32_t scored_words;  // the size of the table of scored rows
  uint32_t scored_shift;  // see min_k_scored_bit()
  uint32_t max_iterations;
};

/** What the threads of a walk share beside its rows, in shared memory. */
struct min_k_walk_state {
  // By the parity of the step, so that a warp can prepare the next step while others finish this
  // one: the first entry with a row of the step, and with PASSING_TWO_HOP the rows that its parents
  // led to, whether they were scored before or not.
  int32_t position[2];
  uint32_t num_found[2];
  uint32_t num_parents;  // of the next step, or kMinKRandomRows; 0 ends the walk
  uint32_t column;       // the first one for the rows of this step
  uint32_t arrived;
  uint32_t enough;  // the query has min_k rows
};

/** Entries for the neighbors of the parents of a step, with PASSING_TWO_HOP. */
constexpr uint32_t min_k_bridge_slots(uint32_t graph_degree)
{
  return graph_degree > kMinKBridgeSlots ? graph_degree : kMinKBridgeSlots;
}

/** Bytes of shared memory per thread block after the workspace of the distance computation. */
constexpr uint32_t min_k_smem_size(uint32_t graph_degree, bool two_hop)
{
  return (kMinKListSize + kMinKStepRows) * (sizeof(uint32_t) + sizeof(float)) +  // rows
         sizeof(min_k_walk_state) +
         (kMinKMaxParents + kMinKFoundRows + (two_hop ? min_k_bridge_slots(graph_degree) : 0)) *
           sizeof(uint32_t);
}

/**
 * What a GPU can do at a time, as the device itself reports it. Chips of one architecture differ in
 * it: Blackwell multiprocessors run 1,536 or 2,048 threads, and the share of the memory bandwidth
 * that one of them has is more than five times larger on one chip than on another.
 */
struct min_k_device {
  uint32_t num_sms          = 1;
  uint32_t threads_per_sm   = 1024;
  uint32_t registers_per_sm = 65536;
  double bytes_per_us       = 0;  // the peak memory bandwidth, or 0 if it is not known

  /** The thread blocks that run at the same time, with `registers` registers for each thread. */
  [[nodiscard]] constexpr uint64_t resident_blocks(uint32_t block_size, uint32_t registers) const
  {
    const uint32_t blocks =
      std::min(threads_per_sm / block_size, registers_per_sm / (registers * block_size));
    return uint64_t{num_sms} * std::max(1u, blocks);
  }
};

/** What the plan of a launch depends on. 0 stands for an automatic value where one is marked so. */
struct min_k_request {
  uint64_t num_queries    = 1;
  uint64_t min_k          = 1;
  uint64_t dataset_size   = 1;
  uint32_t row_bytes      = 512;  // that are read to score a row
  uint32_t graph_degree   = 32;
  bool two_hop            = false;
  uint32_t num_walks      = 0;  // automatic
  uint32_t block_size     = 0;  // automatic
  uint64_t max_iterations = 0;  // automatic
  min_k_device device;
};

/**
 * The request of a search with the search_params `params`, for launches of params.max_queries
 * queries. A template, since the kernel does without the header of search_params.
 */
template <typename SearchParams>
min_k_request make_min_k_request(const SearchParams& params,
                                 uint64_t dataset_size,
                                 uint32_t graph_degree,
                                 uint32_t row_bytes,
                                 bool two_hop,
                                 const min_k_device& device)
{
  min_k_request request;
  request.num_queries    = params.max_queries;
  request.min_k          = params.min_k;
  request.dataset_size   = dataset_size;
  request.row_bytes      = row_bytes;
  request.graph_degree   = graph_degree;
  request.two_hop        = two_hop;
  request.num_walks      = params.search_width > 1 ? static_cast<uint32_t>(params.search_width) : 0;
  request.block_size     = static_cast<uint32_t>(params.thread_block_size);
  request.max_iterations = params.max_iterations;
  request.device         = device;
  return request;
}

/** The plan of a launch. See min_k_kernel_params for the members that the kernel reads. */
struct min_k_plan {
  uint32_t num_walks      = 0;  // per query
  uint32_t block_size     = 0;
  uint32_t registers      = 0;  // for each thread, one of kMinKRegisters
  uint32_t max_parents    = 0;
  uint32_t scored_words   = 0;
  uint32_t scored_shift   = 0;
  uint32_t max_iterations = 0;
};

/**
 * What the time of a launch is made of, for a walk in a thread block of 256 threads with 64
 * registers each. Fitted to launches of 1 to 1,000 queries with 300 to 100,000 rows for each, of 64
 * to 768 float16 dimensions, on a GPU with 82 multiprocessors. With a filter, a walk also reads the
 * graph to find rows that pass.
 */
struct min_k_costs {
  double way_us;           // the way to the query
  double way_rows;         // the rows that are read on it
  double row_us;           // to find and score a row, beside
  double row_us_per_byte;  // the time to read it
  double graph_bytes;      // that are read for a row
};
inline constexpr min_k_costs kMinKCosts{20.2, 144, 0.0335, 7.1e-05, 0};
inline constexpr min_k_costs kMinKCostsTwoHop{29.3, 69, 0.094, 2.4e-05, 322};
/** What the slowest query of a launch takes longer than the others, as a share of a walk. */
inline constexpr double kMinKSlowestQuery = 0.15;

/**
 * The speed of a walk by its thread block. Twice the threads score rows at the same time, but the
 * way from one step to the next stays as long. And with 64 registers a thread keeps some of its
 * values in memory.
 */
inline double min_k_speed(uint32_t block_size, uint32_t registers)
{
  return std::pow(block_size / 256.0, 0.33) * (registers >= kMinKRegisters[0] ? 1.14 : 1.0);
}

/**
 * The estimated time of a launch in microseconds, without what is the same for every launch.
 *
 * Each walk finds its way to the query, and then writes its part of the rows. A launch runs in
 * rounds of as many walks as the GPU holds at the same time, and those that are left over take
 * another round, however few they are. A round takes the time of a walk, or the time in which the
 * memory delivers the rows that all its walks read, those on their ways as well: about that of the
 * longer of the two. At the end the launch waits for the slowest query, which more rounds of
 * shorter walks make shorter.
 */
inline double min_k_time_us(const min_k_request& request,
                            uint32_t block_size,
                            uint32_t registers,
                            uint64_t num_walks)
{
  const min_k_costs& cost = request.two_hop ? kMinKCostsTwoHop : kMinKCosts;
  const uint64_t at_once  = request.device.resident_blocks(block_size, registers);
  const uint64_t launch   = std::max<uint64_t>(1, request.num_queries) * num_walks;
  const double rows =
    static_cast<double>(request.min_k) / static_cast<double>(std::min(num_walks, at_once));
  const double walk_us =
    (cost.way_us + rows * (cost.row_us + cost.row_us_per_byte * request.row_bytes)) /
    min_k_speed(block_size, registers);
  const double read_us = request.device.bytes_per_us > 0
                           ? (cost.way_rows + rows) * (request.row_bytes + cost.graph_bytes) /
                               request.device.bytes_per_us
                           : 0;
  const auto round_us  = [&](uint64_t walks) {
    const double all_read_us = static_cast<double>(walks) * read_us;
    return walks > 0 ? std::sqrt(walk_us * walk_us + all_read_us * all_read_us) : 0.0;
  };
  return static_cast<double>(launch / at_once) * round_us(at_once) + round_us(launch % at_once) +
         kMinKSlowestQuery * walk_us;
}

/**
 * The plan considers the most walks that fit into each number of rounds (see min_k_time_us) up to
 * this one, and so many walks for each query whatever the number of rounds.
 */
inline constexpr uint64_t kMinKMaxRounds = 8;
inline constexpr uint64_t kMinKFewWalks  = 5;

/** Steps from random rows to the query: as many as the graph needs to reach all rows. */
constexpr uint32_t min_k_approach_steps(uint64_t dataset_size, uint32_t graph_degree)
{
  const uint64_t fanout = std::max<uint64_t>(2, graph_degree / 2);
  uint32_t steps        = 1;
  for (uint64_t reached = fanout; reached < dataset_size; reached *= fanout) {
    steps++;
  }
  return steps;
}

/** Plans a launch of `request.num_queries` queries. */
inline min_k_plan plan_min_k(const min_k_request& request)
{
  min_k_plan plan;
  plan.max_parents =
    request.two_hop ? std::clamp<uint32_t>(
                        kMinKBridgeSlots / std::max(1u, request.graph_degree), 1, kMinKMaxParents)
                    : kMinKMaxParents;

  // The launch with the least estimated time, among all that the request leaves open. A walk writes
  // kMinKListSize rows when it arrives, so with more walks than one for each of that many rows,
  // some would have nothing left to write. And the walks of a query run at the same time.
  const uint64_t queries = std::max<uint64_t>(1, request.num_queries);
  double least           = std::numeric_limits<double>::infinity();
  for (const uint32_t automatic : {512u, 256u}) {
    const uint32_t block_size = request.block_size > 0 ? request.block_size : automatic;
    for (const uint32_t registers : kMinKRegisters) {
      // A given block size of 1,024 threads fits into a multiprocessor only with 64 registers each.
      if (registers > kMinKRegisters.back() &&
          uint64_t{block_size} * registers > request.device.registers_per_sm) {
        continue;
      }
      const auto consider = [&](uint64_t num_walks) {
        const double time = min_k_time_us(request, block_size, registers, num_walks);
        if (time < least) {
          least           = time;
          plan.num_walks  = static_cast<uint32_t>(num_walks);
          plan.block_size = block_size;
          plan.registers  = registers;
        }
      };
      if (request.num_walks > 0) {
        consider(request.num_walks);
        continue;
      }
      // Up to one round, and then the most walks for each number of rounds.
      const uint64_t at_once = request.device.resident_blocks(block_size, registers);
      const uint64_t most    = std::min(at_once, request.min_k / kMinKListSize + 1);
      const uint64_t round   = std::clamp<uint64_t>(at_once / queries, 1, most);
      for (uint64_t num_walks = 1; num_walks < round; num_walks += 1 + num_walks / 8) {
        consider(num_walks);
      }
      consider(round);
      for (uint64_t rounds = 2; rounds <= kMinKMaxRounds; rounds++) {
        const uint64_t num_walks = rounds * at_once / queries;
        if (num_walks > most) { break; }
        if (num_walks > round) { consider(num_walks); }
      }
      // A batch of more queries than run at the same time can end with a round for a few of them.
      // With more walks for each query, that round has shorter walks.
      for (uint64_t num_walks = round + 1; num_walks <= std::min(most, kMinKFewWalks);
           num_walks++) {
        consider(num_walks);
      }
    }
  }

  // The table of scored rows has a bit per row of the dataset or, if that is less, kMinKBitsPerRow
  // times as many bits as rows that the walks score: those that the query returns, those on the
  // ways to it, and those of the last steps. In the smaller table rows share bits, so a walk takes
  // a few percent of the rows for scored that are not, and the query does without them.
  const uint64_t approach = min_k_approach_steps(request.dataset_size, request.graph_degree);
  const uint64_t expected =
    request.min_k + plan.num_walks * (kMinKListSize + (approach + 3) * kMinKListSize);
  uint32_t bitlen = 10;
  while (bitlen < 32 && (uint64_t{1} << bitlen) < kMinKBitsPerRow * expected) {
    bitlen++;
  }
  uint64_t bits = uint64_t{1} << bitlen;
  if (bits < request.dataset_size) {
    plan.scored_shift = 32 - bitlen;
  } else {
    plan.scored_shift = 0;
    bits              = std::max<uint64_t>(1, request.dataset_size);
  }
  plan.scored_words = static_cast<uint32_t>((bits + 31) / 32);

  // A walk ends by itself: every step but the last ones expands a row that was not scored before.
  plan.max_iterations = static_cast<uint32_t>(std::min<uint64_t>(
    request.max_iterations > 0 ? request.max_iterations : bits + 2, uint64_t{1} << 30));
  return plan;
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
