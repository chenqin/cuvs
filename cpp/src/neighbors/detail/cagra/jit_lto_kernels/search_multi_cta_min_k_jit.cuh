/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include "../bitonic.hpp"
#include "../hashmap.hpp"
#include "../search_multi_cta_min_k.hpp"
#include "../utils.hpp"
#include "cagra_filter_payload.cuh"
#include "device_common_jit.cuh"
#include "extern_device_functions.cuh"
#include "two_hop_jit.cuh"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

using cuvs::neighbors::detail::sample_filter;

// The rows that the walks of a query have scored (see plan_min_k). Only the walk that claims a row
// keeps it. One access to memory per row, whatever the number of rows in the table.
template <typename IndexT>
struct scored_rows {
  uint32_t* words;
  uint32_t shift;

  RAFT_DEVICE_INLINE_FUNCTION bool claim(const IndexT row) const
  {
    const uint32_t at  = min_k_scored_bit(static_cast<uint32_t>(row), shift);
    const uint32_t bit = 1u << (at & 31u);
    return (atomicOr(words + (at >> 5), bit) & bit) == 0;
  }

  // Gives back a row that this walk has claimed, so that another walk can score and return it.
  RAFT_DEVICE_INLINE_FUNCTION void release(const IndexT row) const
  {
    const uint32_t at = min_k_scored_bit(static_cast<uint32_t>(row), shift);
    atomicAnd(words + (at >> 5), ~(1u << (at & 31u)));
  }
};

// Claims `row` for an entry of this step. position[0] goes down by one for each row that is new; it
// gets below 0 when they are more than the step has entries for, and those go back.
template <typename IndexT>
RAFT_DEVICE_INLINE_FUNCTION void claim_entry(IndexT* __restrict__ rows,
                                             int32_t* __restrict__ position,
                                             const IndexT row,
                                             const scored_rows<IndexT> scored)
{
  if (!scored.claim(row)) { return; }
  const int32_t entry = atomicSub(position, 1) - 1;
  if (entry >= 0) {
    rows[entry] = row;
  } else {
    scored.release(row);
  }
}

// The start of a walk: kMinKListSize random rows, and of these the ones that no walk of the query
// has scored yet, to the last entries of `rows`, with their distances. Each entry has the nearest
// of `num_distilation` rows. The caller waits for all threads afterwards.
// Out of line, because a walk starts once or twice: inlined, this would take registers from every
// step, and the threads of this kernel have few.
template <bool kPassingTwoHop, typename DataT, typename IndexT, typename DistanceT, typename PassT>
__device__ __noinline__ void score_random_rows(
  IndexT* __restrict__ rows,
  DistanceT* __restrict__ distances,
  int32_t* __restrict__ position,
  IndexT* __restrict__ found,  // a hash table for the rows that this start draws twice
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* smem_desc,
  const uint32_t num_distilation,
  const uint64_t rand_xor_mask,
  const uint32_t block_id,
  const uint32_t num_blocks,
  const IndexT graph_size,
  const scored_rows<IndexT> scored,
  const uint32_t* __restrict__ node_filter_words,
  const PassT passes)
{
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);
  constexpr uint32_t first       = kMinKStepRows - kMinKListSize;
  constexpr uint32_t own_bitlen  = 6;
  static_assert((1u << own_bitlen) <= kMinKFoundRows && (1u << own_bitlen) >= 2 * kMinKListSize);
  hashmap::init(found, own_bitlen);
  __syncthreads();
  if constexpr (kPassingTwoHop) {
    device::compute_distance_to_random_passing_nodes_jit<IndexT, DistanceT, DataT, true>(
      rows + first,
      distances + first,
      smem_desc,
      kMinKListSize,
      num_distilation,
      rand_xor_mask,
      found,
      own_bitlen,
      static_cast<IndexT*>(nullptr),
      0u,
      block_id,
      num_blocks,
      graph_size,
      node_filter_words,
      passes);
  } else {
    device::compute_distance_to_random_nodes_jit<IndexT, DistanceT, DataT>(
      rows + first,
      distances + first,
      smem_desc,
      kMinKListSize,
      num_distilation,
      rand_xor_mask,
      static_cast<const IndexT*>(nullptr),
      0u,
      found,
      own_bitlen,
      static_cast<IndexT*>(nullptr),
      0u,
      block_id,
      num_blocks,
      graph_size);
  }
  __syncthreads();
  for (uint32_t i = first + threadIdx.x; i < kMinKStepRows; i += blockDim.x) {
    if (rows[i] != invalid_index && !scored.claim(rows[i])) {
      rows[i]      = invalid_index;
      distances[i] = utils::get_max_value<DistanceT>();
    }
  }
  if (threadIdx.x == 0) { *position = static_cast<int32_t>(first); }
}

// The neighbors of `parents` that no walk of the query has scored yet, to `rows` from
// position[0] - 1 downwards: at most kMinKStepRows of them. Ends with a __syncthreads().
template <typename IndexT>
RAFT_DEVICE_INLINE_FUNCTION void claim_children(IndexT* __restrict__ rows,
                                                int32_t* __restrict__ position,
                                                const IndexT* __restrict__ parents,
                                                const uint32_t num_parents,
                                                const IndexT* __restrict__ knn_graph,
                                                const uint32_t graph_degree,
                                                const scored_rows<IndexT> scored)
{
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);
  const uint32_t num_children    = graph_degree * num_parents;
  for (uint32_t i = threadIdx.x; i < num_children; i += blockDim.x) {
    const uint32_t p = i / graph_degree;
    const IndexT child =
      knn_graph[static_cast<size_t>(graph_degree) * parents[p] + (i - p * graph_degree)];
    if (child != invalid_index) { claim_entry(rows, position, child, scored); }
  }
  __syncthreads();
}

// As claim_children() for PASSING_TWO_HOP: the neighbors of `parents` that pass the filter, and
// those of the neighbors that do not pass (the bridges).
//
// The time of a step is that of the reads which wait for another. So a thread has the reads of up
// to kReadsInFlight entries of the graph under way at the same time, and then those of their filter
// words, and the rows that pass are gathered (`found`) before any of them is claimed. Most of them
// are not new, as the neighbors of neighbors have much in common, so they can be many more than the
// step has entries for.
template <typename IndexT, typename PassT>
RAFT_DEVICE_INLINE_FUNCTION void claim_passing_children(
  IndexT* __restrict__ rows,
  int32_t* __restrict__ position,
  uint32_t* __restrict__ num_found,
  const IndexT* __restrict__ parents,
  const uint32_t num_parents,
  IndexT* __restrict__ bridges,  // [min_k_bridge_slots(graph_degree)], shared memory
  IndexT* __restrict__ found,    // [kMinKFoundRows], shared memory
  const IndexT* __restrict__ knn_graph,
  const uint32_t graph_degree,
  const scored_rows<IndexT> scored,
  const uint32_t* __restrict__ filter_words,  // indexed by graph node id, or nullptr
  PassT passes)
{
  constexpr IndexT invalid_index    = ~static_cast<IndexT>(0);
  constexpr uint32_t kReadsInFlight = 8;
  const uint32_t num_bridges        = graph_degree * num_parents;

  for (uint32_t i = threadIdx.x; i < num_bridges; i += blockDim.x) {
    const uint32_t p = i / graph_degree;
    const IndexT child =
      knn_graph[static_cast<size_t>(graph_degree) * parents[p] + (i - p * graph_degree)];
    IndexT bridge = invalid_index;
    if (child != invalid_index) {
      if (passes(child)) {
        const uint32_t at = atomicAdd(num_found, 1u);
        if (at < kMinKFoundRows) { found[at] = child; }
      } else {
        bridge = child;
      }
    }
    bridges[i] = bridge;
  }
  __syncthreads();

  const uint32_t num_entries = num_bridges * graph_degree;
  for (uint32_t i = threadIdx.x; i < num_entries; i += blockDim.x * kReadsInFlight) {
    if (*const_cast<const volatile uint32_t*>(num_found) >= kMinKFoundRows) { break; }
    IndexT child[kReadsInFlight];
    for (uint32_t u = 0; u < kReadsInFlight; u++) {
      const uint32_t entry = i + blockDim.x * u;
      const uint32_t b     = entry / graph_degree;
      const IndexT bridge  = entry < num_entries ? bridges[b] : invalid_index;
      child[u] =
        bridge != invalid_index
          ? knn_graph[static_cast<size_t>(graph_degree) * bridge + (entry - b * graph_degree)]
          : invalid_index;
    }
    uint32_t hits = 0;
    if (filter_words != nullptr) {
      uint32_t word[kReadsInFlight];
      for (uint32_t u = 0; u < kReadsInFlight; u++) {
        word[u] = child[u] != invalid_index ? filter_words[child[u] >> 5] : 0u;
      }
      for (uint32_t u = 0; u < kReadsInFlight; u++) {
        hits |= ((word[u] >> (child[u] & 31u)) & 1u) << u;
      }
    } else {
      for (uint32_t u = 0; u < kReadsInFlight; u++) {
        if (child[u] != invalid_index && passes(child[u])) { hits |= 1u << u; }
      }
    }
    if (hits != 0) {
      uint32_t at = atomicAdd(num_found, static_cast<uint32_t>(__popc(hits)));
      for (uint32_t u = 0; u < kReadsInFlight; u++) {
        if (((hits >> u) & 1u) != 0) {
          if (at < kMinKFoundRows) { found[at] = child[u]; }
          at++;
        }
      }
    }
  }
  __syncthreads();

  const uint32_t num_rows = *num_found < kMinKFoundRows ? *num_found : kMinKFoundRows;
  for (uint32_t i = threadIdx.x; i < num_rows; i += blockDim.x) {
    claim_entry(rows, position, found[i], scored);
  }
  __syncthreads();
}

// MULTI_CTA search with search_params::min_k. A thread block is a walk, as without min_k, but the
// walks of a query do not each return a list of their nearest rows for a top-k selection: they
// write the rows that they score to the result columns as they go.
//
//   - The walks of a query share one table of the rows that they have claimed. A walk writes only
//     rows that it has claimed, so no row is written twice. A step over the graph claims its rows
//     before it scores them. One at random rows scores first, and drops those that are claimed.
//   - A walk keeps the nearest rows that it has scored and not expanded, and expands the nearest of
//     them in every step: as many as lead to about kMinKStepRows new rows.
//   - It starts at random rows. On the way to the query it writes nothing. It has arrived when its
//     nearest row is expanded, so that the last step found nothing nearer. It then writes the rows
//     that it keeps, and from there every row that it scores. A walk that has no row left to expand
//     starts again at random rows, and ends when two starts in a row find none that is new.
//   - A counter per query gives the walks their columns. It also ends the query: a walk stops when
//     the counter has reached `min_k`. No walk waits for another.
//   - The walk of a query that ends last marks the columns without a row as empty.
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          bool kPassingTwoHop>
__device__ void search_min_k_jit(
  IndexT* const result_indices_ptr,       // [num_queries, num_columns]
  DistanceT* const result_distances_ptr,  // [num_queries, num_columns]
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dataset_desc,
  const DataT* const queries_ptr,  // [num_queries, params.query_stride]
  const IndexT* const knn_graph,   // [dataset_size, graph_degree]
  const SourceIndexT* source_indices_ptr,
  uint32_t* const query_memory_ptr,  // [num_queries, min_k_query_words()], 0 at the start
  uint32_t* const num_executed_iterations,
  const IndexT graph_size,
  const min_k_kernel_params params,
  cagra_sample_filter<SourceIndexT> filter_payload)
{
  static_assert(std::is_same_v<IndexT, uint32_t>, "the kernel is built for 32-bit graph indices");
  constexpr IndexT invalid_index = ~static_cast<IndexT>(0);
  // Marks a kept row that the walk has expanded on its way to the query.
  constexpr IndexT expanded_bit  = utils::gen_index_msb_1_mask<IndexT>::value;
  constexpr uint32_t all_lanes   = 0xffffffffu;
  constexpr uint32_t rows_a_lane = (kMinKListSize + kMinKStepRows) / 32;
  static_assert(kMinKListSize == 32, "a lane of the 1st warp holds one of the rows that are kept");

  const uint32_t query_id     = blockIdx.y;
  const uint32_t walk_id      = blockIdx.x;
  const uint32_t num_walks    = gridDim.x;
  const uint32_t lane         = threadIdx.x & 31u;
  const bool first_warp       = threadIdx.x < 32;
  const uint32_t graph_degree = params.graph_degree;

  // The filter, as in search_core (search_multi_cta_jit.cuh). Every row that a PASSING_TWO_HOP walk
  // scores passes it, and a search without PASSING_TWO_HOP has none.
  auto to_source_index = [source_indices_ptr](IndexT x) {
    return source_indices_ptr == nullptr ? static_cast<SourceIndexT>(x) : source_indices_ptr[x];
  };
  const uint32_t filter_query  = query_id + params.query_id_offset;
  const bool has_query_bitsets = (filter_payload.flags & kCagraFilterQueryBitsets) != 0;
  const uint32_t* filter_words = nullptr;
  if (has_query_bitsets) {
    filter_words = static_cast<const uint32_t* const*>(filter_payload.filter_data)[filter_query];
  } else if (filter_payload.flags & kCagraFilterBitsetWords) {
    filter_words =
      static_cast<const cagra_bitset<SourceIndexT>*>(filter_payload.filter_data)->bitset_ptr;
  }
  void* const filter_data = filter_payload.sample_filter_data();
  // It holds copies: with references, the call of score_random_rows() would keep them in memory.
  auto passes = [=](const IndexT node) -> bool {
    const auto source = to_source_index(node);
    if (filter_words != nullptr) { return (filter_words[source >> 5] >> (source & 31u)) & 1u; }
    if (has_query_bitsets) { return true; }
    return sample_filter<SourceIndexT>(filter_query, source, filter_data);
  };
  const uint32_t* const node_filter_words =
    (source_indices_ptr == nullptr) ? filter_words : nullptr;

  // What the walks of the query share.
  const size_t first_column      = static_cast<size_t>(query_id) * params.num_columns;
  IndexT* const out_indices      = result_indices_ptr + first_column;
  DistanceT* const out_distances = result_distances_ptr + first_column;
  uint32_t* const query_memory =
    query_memory_ptr + query_id * min_k_query_words(params.scored_words);
  uint32_t* const rows_written = query_memory + kMinKRowsWritten;
  uint32_t* const walks_ended  = query_memory + kMinKWalksEnded;

  // The shared memory of the walk (see min_k_smem_size): the rows that it keeps, the nearest first;
  // the rows of a step, from *position to the end of `rows`; and what leads to them.
  extern __shared__ uint8_t smem[];
  const uint32_t ws_size   = dataset_desc->smem_ws_size_in_bytes();
  const DataT* const query = queries_ptr + static_cast<size_t>(query_id) * params.query_stride;
  auto smem_desc = setup_workspace<DataT, IndexT, DistanceT>(dataset_desc, smem, query, 0);
  auto* __restrict__ kept_rows      = reinterpret_cast<IndexT*>(smem + ws_size);
  auto* __restrict__ rows           = kept_rows + kMinKListSize;
  auto* __restrict__ kept_distances = reinterpret_cast<DistanceT*>(rows + kMinKStepRows);
  auto* __restrict__ distances      = kept_distances + kMinKListSize;
  auto* __restrict__ state   = reinterpret_cast<min_k_walk_state*>(distances + kMinKStepRows);
  auto* __restrict__ parents = reinterpret_cast<IndexT*>(state + 1);
  auto* __restrict__ found   = parents + kMinKMaxParents;
  [[maybe_unused]] auto* __restrict__ bridges = found + kMinKFoundRows;

  const scored_rows<IndexT> scored{query_memory + kMinKCounters, params.scored_shift};

  auto write_row = [&](const uint32_t column, const IndexT row, const DistanceT distance) {
    if (column < params.num_columns) {
      out_indices[column]   = static_cast<IndexT>(to_source_index(row));
      out_distances[column] = distance;
    }
  };
  // For all lanes of a warp: writes the rows of the lanes with `valid` to the next columns.
  auto write_rows = [&](const bool valid, const IndexT row, const DistanceT distance) {
    const uint32_t mask = __ballot_sync(all_lanes, valid);
    if (mask == 0) { return; }
    const uint32_t count = __popc(mask);
    uint32_t first       = 0;
    if (lane == 0) {
      first = atomicAdd(rows_written, count);
      if (first + count >= params.min_k) { state->enough = 1; }
    }
    first = __shfl_sync(all_lanes, first, 0);
    if (valid) { write_row(first + __popc(mask & ((1u << lane) - 1u)), row, distance); }
  };

  if (first_warp) {
    kept_rows[lane]      = invalid_index;
    kept_distances[lane] = utils::get_max_value<DistanceT>();
  }
  if (threadIdx.x == 0) {
    state->position[0]  = static_cast<int32_t>(kMinKStepRows);
    state->num_found[0] = 0;
    state->num_parents  = kMinKRandomRows;
    state->arrived      = 0;
    // A walk that starts when the query has enough rows has nothing to do.
    state->enough = atomicAdd(rows_written, 0u) >= params.min_k ? 1 : 0;
  }
  __syncthreads();

  uint32_t step = 0;
  if (state->enough == 0) {
    uint32_t idle = 0;  // 1st warp: the last starts at random rows that found no new one
    bool arrived  = false;
    while (true) {
      const uint32_t num_parents     = state->num_parents;
      const bool random_rows         = num_parents == kMinKRandomRows;
      int32_t* __restrict__ position = &state->position[step & 1u];
      // In every step a walk looks whether others have completed the query, also in one that finds
      // no new row and so takes no column. It reads the counter now and looks at the value at the
      // end of the step, so that it does not wait for the memory.
      uint32_t written     = 0;
      uint32_t num_new     = 0;  // 1st thread: rows of this step that no walk had scored
      uint32_t num_written = 0;  // 1st thread: those that go to the columns from `column` on
      uint32_t column      = 0;
      if (threadIdx.x == 0) { written = *const_cast<const volatile uint32_t*>(rows_written); }

      // Score the rows of this step: random ones, or those that the parents lead to and that no
      // walk of the query has scored.
      if (random_rows) {
        // Other rows in every start of the walk. The first one keeps the nearest of
        // `num_distilation` rows in each entry; another one looks for rows that are new, wherever
        // they are.
        score_random_rows<kPassingTwoHop>(
          rows,
          distances,
          position,
          found,
          smem_desc,
          step == 0 ? params.num_distilation : 1u,
          params.rand_xor_mask ^ (static_cast<uint64_t>(step) * 0x9e3779b97f4a7c15ull),
          walk_id + num_walks * query_id,
          num_walks * gridDim.y,
          graph_size,
          scored,
          node_filter_words,
          passes);
      } else {
        if constexpr (kPassingTwoHop) {
          claim_passing_children(rows,
                                 position,
                                 &state->num_found[step & 1u],
                                 parents,
                                 num_parents,
                                 bridges,
                                 found,
                                 knn_graph,
                                 graph_degree,
                                 scored,
                                 node_filter_words,
                                 passes);
        } else {
          claim_children(rows, position, parents, num_parents, knn_graph, graph_degree, scored);
        }
        if (threadIdx.x == 0) {
          num_new = static_cast<uint32_t>(static_cast<int32_t>(kMinKStepRows) - *position);
          if (arrived && num_new > 0) {
            // The columns for the rows of this step. The answer comes while the rows are scored.
            num_written = num_new < kMinKStepRows ? num_new : kMinKStepRows;
            column      = atomicAdd(rows_written, num_written);
          }
        }
        device::finalize_passing_child_distances_jit<false>(
          rows, distances, smem_desc, position, 0, static_cast<int>(kMinKStepRows));
        if (num_written > 0) {
          state->column = column;
          if (column + num_written >= params.min_k) { state->enough = 1; }
        }
      }
      __syncthreads();

      if (first_warp) {
        // Sort the rows that are kept with those of this step, and keep the nearest. An entry
        // without a row counts as the farthest. So does a distance that is not a number, for which
        // the sort would repeat one row and lose another.
        DistanceT key[rows_a_lane];
        IndexT val[rows_a_lane];
        key[0] = kept_distances[lane];
        val[0] = kept_rows[lane];
        for (uint32_t i = 1; i < rows_a_lane; i++) {
          const uint32_t entry = lane + 32 * (i - 1);
          const bool row       = static_cast<int32_t>(entry) >= *position;
          key[i]               = utils::get_max_value<DistanceT>();
          if (row && distances[entry] < key[i]) { key[i] = distances[entry]; }
          val[i] = row ? rows[entry] : invalid_index;
        }
        bitonic::warp_sort<DistanceT, IndexT, rows_a_lane>(key, val);
        for (uint32_t i = 0; i < rows_a_lane; i++) {
          const uint32_t rank = rows_a_lane * lane + i;
          if (rank < kMinKListSize) {
            kept_distances[rank] = key[i];
            kept_rows[rank]      = val[i];
          } else if (!arrived && val[i] != invalid_index) {
            // On its way to the query, a walk does not write the rows that fall off its list.
            scored.release(val[i] & ~expanded_bit);
          }
        }
        __syncwarp();
        IndexT row               = kept_rows[lane];
        DistanceT distance       = kept_distances[lane];
        const bool open          = (row & expanded_bit) == 0;  // false for an empty entry
        const uint32_t open_mask = __ballot_sync(all_lanes, open);
        const bool last          = step + 1 >= params.max_iterations;
        const bool enough        = __shfl_sync(all_lanes, written, 0) >= params.min_k;
        // A walk without a row has not arrived. Its start found none that passes: it starts again.
        const bool any_row = __any_sync(all_lanes, row != invalid_index);
        if (!arrived && !enough && (last || (any_row && (open_mask & 1u) == 0))) {
          arrived = true;
          write_rows(row != invalid_index, row & ~expanded_bit, distance);
        }
        // From the arrival on, a row leaves the list when it is expanded.
        const bool drop = arrived && !open;
        row             = drop ? invalid_index : row;
        distance        = drop ? utils::get_max_value<DistanceT>() : distance;

        // The parents of the next step. On its way to the query, a walk expands one row per step.
        // Then, it expands as many as lead to the new rows that a step has entries for, going by
        // this step.
        const uint32_t num_open = __popc(open_mask);
        uint32_t next_parents   = 0;
        idle                    = num_open > 0 ? 0 : random_rows ? idle + 1 : idle;
        if (last || enough) {
          // The walk ends.
        } else if (num_open == 0) {
          if (idle < 2) { next_parents = kMinKRandomRows; }
        } else {
          next_parents = 1;
          if (arrived && !random_rows) {
            const uint32_t n = __shfl_sync(all_lanes, num_new, 0);
            next_parents = n > 0 ? (num_parents * kMinKStepRows + n / 2) / n : params.max_parents;
            if constexpr (kPassingTwoHop) {
              const uint32_t num_found = state->num_found[step & 1u];
              const uint32_t fit   = num_found > 0 ? num_parents * kMinKFoundRows / num_found : ~0u;
              const uint32_t limit = fit > kMinKFewParents ? fit : kMinKFewParents;
              next_parents         = next_parents < limit ? next_parents : limit;
            }
            next_parents = next_parents < params.max_parents ? next_parents : params.max_parents;
            next_parents = next_parents < num_open ? next_parents : num_open;
            next_parents = next_parents > 1 ? next_parents : 1;
          }
          const uint32_t rank = __popc(open_mask & ((1u << lane) - 1u));
          if (open && rank < next_parents) {
            parents[rank] = row;
            row           = arrived ? invalid_index : row | expanded_bit;
            distance      = arrived ? utils::get_max_value<DistanceT>() : distance;
          }
        }
        kept_rows[lane]      = row;
        kept_distances[lane] = distance;
        if (lane == 0) {
          state->position[(step + 1) & 1u]  = static_cast<int32_t>(kMinKStepRows);
          state->num_found[(step + 1) & 1u] = 0;
          state->num_parents                = next_parents;
          state->arrived                    = arrived ? 1 : 0;
        }
      } else if (arrived) {
        // The other warps write the rows of this step meanwhile.
        const uint32_t first = static_cast<uint32_t>(*position);
        for (uint32_t i = threadIdx.x - 32; i < kMinKStepRows; i += blockDim.x - 32) {
          if (random_rows) {
            write_rows(i >= first && rows[i] != invalid_index, rows[i], distances[i]);
          } else if (i >= first) {
            write_row(state->column + (i - first), rows[i], distances[i]);
          }
        }
      }
      __syncthreads();
      if (state->num_parents == 0 || state->enough != 0) { break; }
      arrived = state->arrived != 0;
      step++;
    }
  }

  // The last walk of the query marks the columns without a row as empty.
  if (threadIdx.x == 0) {
    uint32_t used = params.num_columns;
    __threadfence();
    if (atomicAdd(walks_ended, 1u) + 1 == num_walks) {
      __threadfence();
      const uint32_t written = atomicAdd(rows_written, 0u);
      used                   = written < used ? written : used;
    }
    // Not in a word that the threads of this walk still read to leave the loop.
    state->num_found[0] = used;
    if (walk_id == 0 && num_executed_iterations != nullptr) {
      num_executed_iterations[query_id] = step + 1;
    }
  }
  __syncthreads();
  const uint32_t end_column = params.num_columns;
  for (uint32_t column = state->num_found[0] + threadIdx.x; column < end_column;
       column += blockDim.x) {
    out_indices[column]   = invalid_index;
    out_distances[column] = utils::get_max_value<DistanceT>();
  }
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
