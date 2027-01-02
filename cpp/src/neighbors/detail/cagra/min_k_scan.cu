/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#include "min_k_scan.cuh"

#include "../ann_utils.cuh"  // mapping

#include <cuvs/neighbors/common.hpp>  // cagra_required_row_width

#include <raft/core/cublas_macros.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail::min_k_scan {

namespace {

constexpr uint32_t kWarpSize = 32;
constexpr uint32_t kAllLanes = 0xffffffffu;
/** Threads of a block that reads a part of the index or of a tile. */
constexpr uint32_t kBlockSize = 256;
/** Threads of a block that reads the distances of one query to all rows of the first tile. */
constexpr uint32_t kQueryBlockSize = 512;
/** Rows of the index whose bits in the filter a block reads. */
constexpr uint32_t kPartRows = 32768;
/** Rows of a tile whose distances to one query a thread of take_kernel() compares with the limit.
 */
template <bool kMany>
constexpr uint32_t kTakeRows = kMany ? 8 : 16;
/** With at least one in this many rows within the limits, take_kernel() writes them in the way that
 * is made for many. */
constexpr uint64_t kManyFrom = 10;
/** The matrix product is much faster with a multiple of this many rows. The values of the rows that
 * are added are never read. */
constexpr uint32_t kProductRows = 64;

/** What the kernels for the tiles share. */
struct scan_arrays {
  plan tiles;
  cuvs::distance::DistanceType metric;
  uint32_t num_queries;
  uint32_t min_k;
  const uint32_t* list;    // the rows that pass the filter, or nullptr if all do
  const uint32_t* ids;     // the source indices, or nullptr
  uint32_t* first_ids;     // what a query returns for the rows of the first tile
  uint32_t* tile_ids;      // and for those of the tile
  float* row_norms;        // of the rows of the tile
  float* query_norms;      // [num_queries]
  float* first_distances;  // to the rows of the first tile, [num_queries, first_stride]
  uint32_t first_stride;   // a multiple of 4
  float* products;         // of the other tiles, [num_queries, stride]
  uint32_t stride;         // a multiple of 4
  query_state* states;     // [num_queries]
  uint32_t* rows_up_to;    // see set_limit(), [num_queries, kNumBins]

  __device__ uint32_t row(uint32_t tile, uint32_t i) const
  {
    const uint64_t place = place_of_row(tiles, tile, i);
    return list == nullptr ? static_cast<uint32_t>(place) : list[place];
  }
  /** The kernels of the walks add up the squares of the differences for L2Expanded. This is the
   * same up to rounding. */
  __device__ float distance(float product, float row_norm, float query_norm) const
  {
    if (metric == cuvs::distance::DistanceType::L2Expanded) {
      const float d = row_norm + query_norm - 2 * product;
      return d < 0 ? 0.0f : d;
    }
    const bool cosine = metric == cuvs::distance::DistanceType::CosineExpanded;
    return cosine && row_norm > 0 ? -product / row_norm : -product;
  }
};

/** A sum over the threads of a warp or a block. */
struct thread_sum {
  uint32_t before;  // of the threads before this one
  uint32_t all;     // of all threads
};

/** Adds up a number of each lane of the warp. */
__device__ thread_sum sum_over_warp(uint32_t number)
{
  const uint32_t lane = threadIdx.x % kWarpSize;
  uint32_t sum        = number;
  for (uint32_t distance = 1; distance < kWarpSize; distance *= 2) {
    const uint32_t other = __shfl_up_sync(kAllLanes, sum, distance);
    if (lane >= distance) { sum += other; }
  }
  return {sum - number, __shfl_sync(kAllLanes, sum, kWarpSize - 1)};
}

/** Adds up a number of each thread of the block. `warp_sums`: shared memory, one for each warp. */
__device__ thread_sum sum_over_block(uint32_t number, uint32_t* warp_sums)
{
  const uint32_t warp = threadIdx.x / kWarpSize;
  const auto of_warp  = sum_over_warp(number);
  if (threadIdx.x % kWarpSize == 0) { warp_sums[warp] = of_warp.all; }
  __syncthreads();
  thread_sum result{of_warp.before, 0};
  for (uint32_t w = 0; w < blockDim.x / kWarpSize; w++) {
    if (w < warp) { result.before += warp_sums[w]; }
    result.all += warp_sums[w];
  }
  return result;
}

/** A bit for each of the rows `first` to `first + 31`: whether the row passes the filter. */
__device__ uint32_t passing_bits(const row_filter& filter,
                                 const uint32_t* ids,
                                 uint64_t num_rows,
                                 uint64_t first)
{
  uint32_t bits = 0;
  if (ids == nullptr) {
    const uint64_t end = min(num_rows, filter.num_bits);
    if (first < end) {
      bits = filter.words[first / 32];
      if (end - first < 32) { bits &= (1u << (end - first)) - 1; }
    }
  } else {
    for (uint32_t i = 0; i < 32 && first + i < num_rows; i++) {
      const uint32_t id = ids[first + i];
      if (id < filter.num_bits) { bits |= ((filter.words[id / 32] >> (id % 32)) & 1u) << i; }
    }
  }
  return bits;
}

/** Counts the rows that pass the filter in each part of the index. */
RAFT_KERNEL count_kernel(row_filter filter,
                         const uint32_t* ids,
                         uint64_t num_rows,
                         uint32_t* counts)
{
  __shared__ uint32_t warp_sums[kBlockSize / kWarpSize];
  const uint64_t part = uint64_t{blockIdx.x} * kPartRows;
  uint32_t count      = 0;
  for (uint32_t i = threadIdx.x * 32; i < kPartRows; i += blockDim.x * 32) {
    count += __popc(passing_bits(filter, ids, num_rows, part + i));
  }
  const auto sum = sum_over_block(count, warp_sums);
  if (threadIdx.x == 0) { counts[blockIdx.x] = sum.all; }
}

/** Lists the rows that pass the filter, in their order. */
RAFT_KERNEL list_kernel(row_filter filter,
                        const uint32_t* ids,
                        uint64_t num_rows,
                        const uint32_t* first_places,
                        uint32_t* list)
{
  __shared__ uint32_t warp_sums[kBlockSize / kWarpSize];
  constexpr uint32_t kWords = kPartRows / 32 / kBlockSize;
  const uint64_t first      = uint64_t{blockIdx.x} * kPartRows + threadIdx.x * kWords * 32;
  uint32_t bits[kWords];
  uint32_t count = 0;
  for (uint32_t w = 0; w < kWords; w++) {
    bits[w] = passing_bits(filter, ids, num_rows, first + w * 32);
    count += __popc(bits[w]);
  }
  uint32_t* to = list + first_places[blockIdx.x] + sum_over_block(count, warp_sums).before;
  for (uint32_t w = 0; w < kWords; w++) {
    for (uint32_t rest = bits[w]; rest != 0; rest &= rest - 1) {
      *to++ = static_cast<uint32_t>(first) + w * 32 + __ffs(rest) - 1;
    }
  }
}

/** Copies a row with the value type of the product, and returns the square of its norm. Each lane
 * of a warp takes one of 32 chunks. Values from `dim` on become 0. */
template <typename T, typename ValueT>
__device__ float copy_row(const T* from, ValueT* to, uint32_t dim, bool aligned)
{
  constexpr uint32_t kChunk = 16 / sizeof(T);  // values
  const cuvs::spatial::knn::detail::utils::mapping<ValueT> convert{};
  float norm = 0;
  for (uint32_t i = (threadIdx.x % kWarpSize) * kChunk; i < dim; i += kWarpSize * kChunk) {
    alignas(16) T in[kChunk];
    alignas(16) ValueT out[kChunk];
    if (aligned) {
      *reinterpret_cast<uint4*>(in) = *reinterpret_cast<const uint4*>(from + i);
    } else {
#pragma unroll
      for (uint32_t j = 0; j < kChunk; j++) {
        in[j] = i + j < dim ? from[i + j] : T(0);
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < kChunk; j++) {
      out[j]            = i + j < dim ? convert(in[j]) : ValueT(0);
      const float value = static_cast<float>(out[j]);
      norm += value * value;
    }
#pragma unroll
    for (uint32_t j = 0; j < kChunk * sizeof(ValueT) / 16; j++) {
      reinterpret_cast<uint4*>(to + i)[j] = reinterpret_cast<const uint4*>(out)[j];
    }
  }
  for (uint32_t offset = kWarpSize / 2; offset > 0; offset /= 2) {
    norm += __shfl_xor_sync(kAllLanes, norm, offset);
  }
  return norm;
}

/** Copies the queries. */
template <typename T, typename ValueT>
RAFT_KERNEL copy_queries_kernel(const T* from,
                                uint32_t from_stride,
                                bool aligned,
                                ValueT* to,
                                uint32_t to_stride,
                                uint32_t dim,
                                uint32_t num_queries,
                                float* norms)
{
  const uint32_t query = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
  if (query >= num_queries) { return; }
  const float norm =
    copy_row(from + uint64_t{query} * from_stride, to + uint64_t{query} * to_stride, dim, aligned);
  if (threadIdx.x % kWarpSize == 0) { norms[query] = norm; }
}

/** Copies the rows of a tile. For a tile with limits, the first blocks set those. */
template <typename T, typename ValueT>
RAFT_KERNEL copy_rows_kernel(const scan_arrays scan,
                             const dataset_rows<T> dataset,
                             uint32_t tile,
                             uint32_t num_rows,
                             ValueT* to,
                             uint32_t to_stride)
{
  uint32_t block = blockIdx.x;
  if (tile > 0) {
    const uint32_t limit_blocks = raft::div_rounding_up_unsafe(scan.num_queries, blockDim.x);
    if (block < limit_blocks) {
      const uint32_t query = block * blockDim.x + threadIdx.x;
      if (query < scan.num_queries) {
        set_limit(scan.states[query],
                  scan.rows_up_to + uint64_t{query} * kNumBins,
                  scan.tiles,
                  tile,
                  scan.min_k);
      }
      return;
    }
    block -= limit_blocks;
  }
  const uint32_t i = (block * blockDim.x + threadIdx.x) / kWarpSize;
  if (i >= num_rows) { return; }
  const uint64_t row = scan.row(tile, i);
  const float norm =
    copy_row(dataset.data + row * dataset.stride, to + uint64_t{i} * to_stride, dataset.dim, true);
  if (threadIdx.x % kWarpSize == 0) {
    scan.row_norms[i] = dataset.norms != nullptr ? dataset.norms[row] : norm;
    // Once for all queries, which may all return the row.
    uint32_t* const ids = tile == 0 ? scan.first_ids : scan.tile_ids;
    ids[i]              = scan.ids == nullptr ? static_cast<uint32_t>(row) : scan.ids[row];
  }
}

/** Memory of a block that reads the distances of one query to the rows of the first tile. */
struct query_block {
  uint32_t bins[kNumBins];
  uint32_t warp_sums[kQueryBlockSize / kWarpSize];
  uint32_t lowest_key;
  uint32_t highest_key;
  uint32_t num_nearer;
  uint32_t num_tied;
};

/** Turns the products of a query and the rows of the first tile into distances. Returns bins for
 * the keys of all of them. */
__device__ key_window compute_first_distances(const scan_arrays& scan,
                                              uint32_t query,
                                              uint32_t num_rows,
                                              query_block* shared)
{
  if (threadIdx.x == 0) {
    shared->lowest_key  = ~0u;
    shared->highest_key = 0;
  }
  __syncthreads();
  float* const distances = scan.first_distances + uint64_t{query} * scan.first_stride;
  const float query_norm = scan.query_norms[query];
  uint32_t lowest        = ~0u;
  uint32_t highest       = 0;
  for (uint32_t i = 4 * threadIdx.x; i < num_rows; i += 4 * blockDim.x) {
    const float4 p   = *reinterpret_cast<const float4*>(distances + i);
    const float4 n   = *reinterpret_cast<const float4*>(scan.row_norms + i);
    const float d[4] = {scan.distance(p.x, n.x, query_norm),
                        scan.distance(p.y, n.y, query_norm),
                        scan.distance(p.z, n.z, query_norm),
                        scan.distance(p.w, n.w, query_norm)};
    *reinterpret_cast<float4*>(distances + i) = make_float4(d[0], d[1], d[2], d[3]);
#pragma unroll
    for (uint32_t j = 0; j < 4; j++) {
      if (i + j < num_rows) {
        lowest  = min(lowest, key_of(d[j]));
        highest = max(highest, key_of(d[j]));
      }
    }
  }
  atomicMin(&shared->lowest_key, lowest);
  atomicMax(&shared->highest_key, highest);
  __syncthreads();
  return {shared->lowest_key, shift_of_bins(shared->highest_key - shared->lowest_key), 0};
}

/** Calls `body(i, keys)` with the keys of the rows 4 * i to 4 * i + 3, in all lanes of a warp at a
 * time. Lanes and rows that are beyond the last row have `present` bits of 0. */
template <typename Body>
__device__ void for_each_key(const float* distances, uint32_t num_rows, Body body)
{
  const auto* fours   = reinterpret_cast<const float4*>(distances);
  const uint32_t lane = threadIdx.x % kWarpSize;
  for (uint32_t i = threadIdx.x; i - lane < raft::div_rounding_up_unsafe(num_rows, 4u);
       i += blockDim.x) {
    uint32_t present = 0;
    float4 d         = make_float4(0, 0, 0, 0);
    if (4 * i < num_rows) {
      d       = fours[i];
      present = num_rows - 4 * i < 4 ? (1u << (num_rows - 4 * i)) - 1 : 0xfu;
    }
    const uint32_t keys[4] = {key_of(d.x), key_of(d.y), key_of(d.z), key_of(d.w)};
    body(4 * i, present, keys);
  }
}

/**
 * Counts the rows of the first tile by key. The bins of `window` are for all keys. They get
 * narrower, round by round, as long as the keys with the ranks `low_rank` to `high_rank` fit. At
 * the end, `shared->bins` has the number of rows up to the end of each bin.
 */
__device__ key_window count_by_key(const float* distances,
                                   uint32_t num_rows,
                                   uint32_t low_rank,
                                   uint32_t high_rank,
                                   key_window window,
                                   query_block* shared)
{
  uint32_t* const bins = shared->bins;
  while (true) {
    for (uint32_t bin = threadIdx.x; bin < kNumBins; bin += blockDim.x) {
      bins[bin] = 0;
    }
    __syncthreads();
    for_each_key(distances, num_rows, [&](uint32_t, uint32_t present, const uint32_t (&keys)[4]) {
#pragma unroll
      for (uint32_t j = 0; j < 4; j++) {
        const uint32_t bin = (keys[j] - window.low) >> window.shift;
        if (((present >> j) & 1) && keys[j] >= window.low && bin < kNumBins) {
          atomicAdd(bins + bin, 1u);
        }
      }
    });
    __syncthreads();
    // The number of rows up to the end of each bin. Each thread has a few neighboring ones.
    constexpr uint32_t kOwnBins = kNumBins / kQueryBlockSize;
    const uint32_t first        = threadIdx.x * kOwnBins;
    uint32_t count              = 0;
    for (uint32_t bin = first; bin < first + kOwnBins; bin++) {
      count += bins[bin];
    }
    uint32_t up_to = window.rows_below + sum_over_block(count, shared->warp_sums).before;
    for (uint32_t bin = first; bin < first + kOwnBins; bin++) {
      up_to += bins[bin];
      bins[bin] = up_to;
    }
    __syncthreads();
    const uint32_t low_bin  = bin_of_rank(bins, low_rank);
    const uint32_t high_bin = bin_of_rank(bins, high_rank);
    const uint32_t shift =
      shift_of_bins(((high_bin - low_bin) << window.shift) + ((1u << window.shift) - 1));
    if (shift >= window.shift) { break; }
    if (low_bin > 0) { window.rows_below = bins[low_bin - 1]; }
    window.low += low_bin << window.shift;
    window.shift = shift;
    __syncthreads();
  }
  return window;
}

/** Prepares the limits for the other tiles from the distances to the rows of the first one. */
RAFT_KERNEL first_limits_kernel(const scan_arrays scan)
{
  __shared__ query_block shared;
  const uint32_t query    = blockIdx.x;
  const uint32_t num_rows = scan.tiles.rows_of_tile(0);
  const auto all_keys     = compute_first_distances(scan, query, num_rows, &shared);
  const auto ranks        = ranks_of_limits(scan.tiles, scan.min_k);
  const auto window       = count_by_key(scan.first_distances + uint64_t{query} * scan.first_stride,
                                   num_rows,
                                   ranks.low,
                                   ranks.high,
                                   all_keys,
                                   &shared);
  uint32_t* const rows_up_to = scan.rows_up_to + uint64_t{query} * kNumBins;
  for (uint32_t bin = threadIdx.x; bin < kNumBins; bin += blockDim.x) {
    rows_up_to[bin] = shared.bins[bin];
  }
  if (threadIdx.x == 0) { scan.states[query] = query_state{0, 0.0f, 0.0f, 0, 0, window}; }
}

/**
 * Writes the rows of a tile that are within the limits. A block has one query and a part of the
 * tile. Each warp finds out which of its rows are within, and reserves columns for all of them at
 * once.
 *
 * kMany: how it writes them if it has many. The lanes keep their distances, and write row by row at
 * the same time, to columns next to each other. So a memory access has the results of many lanes.
 * With few rows within, this would be many steps for hardly any row, and registers for distances
 * that nobody needs. Then each lane writes its own rows one after another, and computes their
 * distances once more.
 */
template <bool kMany, typename OutputIdxT>
RAFT_KERNEL take_kernel(const scan_arrays scan,
                        uint32_t tile,
                        uint32_t num_columns,
                        OutputIdxT* neighbors,
                        float* distances)
{
  constexpr uint32_t kRows    = kTakeRows<kMany>;
  const uint32_t query        = blockIdx.y;
  const uint32_t lane         = threadIdx.x % kWarpSize;
  const uint32_t warp         = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
  const uint32_t num_rows     = scan.tiles.rows_of_tile(tile);
  const float* const products = scan.products + uint64_t{query} * scan.stride;
  const float query_norm      = scan.query_norms[query];
  const query_state state     = scan.states[query];
  // A lane reads four rows next to each other at a time, and the next lane the four after them.
  const uint32_t first = warp * kRows * kWarpSize + 4 * lane;
  const auto row_of    = [first](uint32_t i) { return first + i / 4 * 4 * kWarpSize + i % 4; };
  uint32_t taken       = 0;  // a bit for each row of the lane
  float kept[kMany ? kRows : 1];
#pragma unroll
  for (uint32_t i = 0; i < kRows; i += 4) {
    const uint32_t row = row_of(i);
    if (row < num_rows) {
      const float4 p   = *reinterpret_cast<const float4*>(products + row);
      const float4 n   = *reinterpret_cast<const float4*>(scan.row_norms + row);
      const float d[4] = {scan.distance(p.x, n.x, query_norm),
                          scan.distance(p.y, n.y, query_norm),
                          scan.distance(p.z, n.z, query_norm),
                          scan.distance(p.w, n.w, query_norm)};
#pragma unroll
      for (uint32_t j = 0; j < 4; j++) {
        const bool within = row + j < num_rows && within_limit(state, key_of(d[j]), row + j);
        taken |= static_cast<uint32_t>(within) << (i + j);
        if constexpr (kMany) { kept[i + j] = d[j]; }
      }
    }
  }
  const auto sum = sum_over_warp(__popc(taken));
  if (sum.all == 0) { return; }
  uint32_t column = lane == 0 ? atomicAdd(&scan.states[query].num_found, sum.all) : 0;
  column          = __shfl_sync(kAllLanes, column, 0);
  neighbors += uint64_t{query} * num_columns;
  distances += uint64_t{query} * num_columns;
  if constexpr (kMany) {
#pragma unroll
    for (uint32_t i = 0; i < kRows; i++) {
      const bool is_taken      = ((taken >> i) & 1) != 0;
      const uint32_t lanes     = __ballot_sync(kAllLanes, is_taken);
      const uint32_t my_column = column + __popc(lanes & ((1u << lane) - 1));
      if (is_taken && my_column < scan.min_k) {
        neighbors[my_column] = static_cast<OutputIdxT>(scan.tile_ids[row_of(i)]);
        distances[my_column] = kept[i];
      }
      column += __popc(lanes);
    }
  } else {
    column += sum.before;
    for (; taken != 0 && column < scan.min_k; taken &= taken - 1) {
      const uint32_t row = row_of(__ffs(taken) - 1);
      neighbors[column]  = static_cast<OutputIdxT>(scan.tile_ids[row]);
      distances[column]  = scan.distance(products[row], scan.row_norms[row], query_norm);
      column++;
    }
  }
}

/** Reserves the next columns from `*next` on for the rows with a bit in `rows`, up to 4 in each
 * lane of a warp. Returns the first column of the lane. */
__device__ uint32_t reserve_columns(uint32_t rows, uint32_t* next)
{
  const uint32_t lane         = threadIdx.x % kWarpSize;
  const uint32_t lanes_before = (1u << lane) - 1;
  uint32_t before             = 0;
  uint32_t all                = 0;
#pragma unroll
  for (uint32_t j = 0; j < 4; j++) {
    const uint32_t lanes = __ballot_sync(kAllLanes, ((rows >> j) & 1) != 0);
    before += __popc(lanes & lanes_before);
    all += __popc(lanes);
  }
  if (all == 0) { return 0; }
  const uint32_t first = lane == 0 ? atomicAdd(next, all) : 0;
  return __shfl_sync(kAllLanes, first, 0) + before;
}

/** Writes the nearest rows of the first tile to the columns that are still empty up to min_k, and
 * marks those that stay empty. With one tile, its distances are still products. With several, the
 * bins for the limits nearly always tell the distance of the last row that has a column, too. */
template <typename OutputIdxT>
RAFT_KERNEL fill_kernel(const scan_arrays scan,
                        uint32_t num_columns,
                        OutputIdxT* neighbors,
                        float* distances)
{
  __shared__ query_block shared;
  const uint32_t query               = blockIdx.x;
  const uint32_t num_rows            = scan.tiles.rows_of_tile(0);
  const float* const first_distances = scan.first_distances + uint64_t{query} * scan.first_stride;
  neighbors += uint64_t{query} * num_columns;
  distances += uint64_t{query} * num_columns;
  uint32_t found = 0;
  key_window all_keys{0, shift_of_bins(~0u), 0};
  if (scan.tiles.num_tiles == 1) {
    all_keys = compute_first_distances(scan, query, num_rows, &shared);
  } else {
    found = min(scan.states[query].num_found, scan.min_k);
  }
  const uint32_t missing = min(scan.min_k - found, num_rows);
  if (missing == num_rows) {
    for (uint32_t i = threadIdx.x; i < num_rows; i += blockDim.x) {
      neighbors[found + i] = static_cast<OutputIdxT>(scan.first_ids[i]);
      distances[found + i] = first_distances[i];
    }
  } else if (missing > 0) {
    const uint32_t* rows_up_to = scan.rows_up_to + uint64_t{query} * kNumBins;
    key_window window{};
    if (scan.tiles.num_tiles > 1) { window = scan.states[query].window; }
    if (scan.tiles.num_tiles == 1 || missing <= window.rows_below ||
        missing > rows_up_to[kNumBins - 1]) {
      window     = count_by_key(first_distances, num_rows, missing, missing, all_keys, &shared);
      rows_up_to = shared.bins;
    }
    // The first key of the bin with the last row that has a column, and the number of rows before
    const uint32_t bin    = bin_of_rank(rows_up_to, missing);
    const uint32_t limit  = window.low + (bin << window.shift);
    const uint32_t nearer = bin > 0 ? rows_up_to[bin - 1] : window.rows_below;
    if (threadIdx.x == 0) {
      shared.num_nearer = 0;
      shared.num_tied   = nearer;
    }
    __syncthreads();
    for_each_key(
      first_distances, num_rows, [&](uint32_t first, uint32_t present, const uint32_t (&keys)[4]) {
        uint32_t rows[2] = {0, 0};  // in the bins before, or in that of the last one
#pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
          const bool is_nearer = keys[j] < limit;
          const bool is_tied   = !is_nearer && ((keys[j] - limit) >> window.shift) == 0;
          rows[0] |= static_cast<uint32_t>(is_nearer) << j;
          rows[1] |= static_cast<uint32_t>(is_tied) << j;
        }
        uint32_t columns[2] = {reserve_columns(rows[0] & present, &shared.num_nearer),
                               reserve_columns(rows[1] & present, &shared.num_tied)};
#pragma unroll
        for (uint32_t j = 0; j < 4; j++) {
#pragma unroll
          for (uint32_t tied = 0; tied < 2; tied++) {
            if (((rows[tied] & present) >> j) & 1) {
              const uint32_t column = columns[tied]++;
              if (column < missing) {
                neighbors[found + column] = static_cast<OutputIdxT>(scan.first_ids[first + j]);
                distances[found + column] = first_distances[first + j];
              }
            }
          }
        }
      });
  }
  for (uint32_t column = found + missing + threadIdx.x; column < num_columns;
       column += blockDim.x) {
    neighbors[column] = static_cast<OutputIdxT>(~uint32_t{0});
    distances[column] = std::numeric_limits<float>::max();
  }
}

/** Parts of one allocation. */
struct memory_parts {
  size_t bytes = 0;

  template <typename T>
  size_t add(uint64_t count)
  {
    const size_t first = bytes;
    bytes += raft::round_up_safe<size_t>(count * sizeof(T), 256);
    return first;
  }
};

/** Whether each row of a matrix starts at a multiple of 16 bytes. */
template <typename T>
bool is_aligned(const T* data, uint32_t stride)
{
  return reinterpret_cast<uintptr_t>(data) % 16 == 0 && stride * sizeof(T) % 16 == 0;
}

}  // namespace

passing_rows count_passing_rows(raft::resources const& res,
                                const row_filter& filter,
                                uint64_t num_rows,
                                const uint32_t* ids)
{
  passing_rows result;
  if (filter.words == nullptr) {
    result.num_rows = num_rows;
    return result;
  }
  const auto stream = raft::resource::get_cuda_stream(res);
  const auto num_parts =
    static_cast<uint32_t>(raft::div_rounding_up_safe<uint64_t>(num_rows, kPartRows));
  if (num_parts == 0) { return result; }
  rmm::device_uvector<uint32_t> counts(
    num_parts, stream, raft::resource::get_workspace_resource_ref(res));
  count_kernel<<<num_parts, kBlockSize, 0, stream.get()>>>(filter, ids, num_rows, counts.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  result.first_places.resize(num_parts);
  RAFT_CUDA_TRY(cudaMemcpyAsync(result.first_places.data(),
                                counts.data(),
                                num_parts * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  raft::resource::sync_stream(res);
  for (auto& place : result.first_places) {
    const uint32_t count = place;
    place                = static_cast<uint32_t>(result.num_rows);
    result.num_rows += count;
  }
  return result;
}

template <typename T, typename OutputIdxT>
void search(raft::resources const& res,
            const dataset_rows<T>& dataset,
            const row_filter& filter,
            const passing_rows& passing,
            const T* queries,
            uint32_t query_stride,
            uint32_t min_k,
            raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  // The matrix product takes 16-bit or 32-bit floats. A half has all bits of an 8-bit value.
  using value_type             = std::conditional_t<std::is_same_v<T, float>, float, half>;
  constexpr auto kValueType    = std::is_same_v<T, float> ? CUDA_R_32F : CUDA_R_16F;
  const auto stream            = raft::resource::get_cuda_stream(res);
  const auto memory            = raft::resource::get_workspace_resource_ref(res);
  const auto num_queries       = static_cast<uint64_t>(neighbors.extent(0));
  const auto num_columns       = static_cast<uint32_t>(neighbors.extent(1));
  const bool filtered          = filter.words != nullptr;
  const uint32_t padded_dim    = cuvs::neighbors::cagra_required_row_width<T>(dataset.dim);
  const cudaDeviceProp& device = raft::resource::get_device_properties(res);
  const uint64_t cache_bytes   = device.l2CacheSize > 0 ? device.l2CacheSize : 0;
  if (num_queries == 0) { return; }

  const uint64_t num_batches = raft::div_rounding_up_safe<uint64_t>(num_queries, kMaxBatchQueries);
  const auto batch_size =
    static_cast<uint32_t>(raft::div_rounding_up_safe<uint64_t>(num_queries, num_batches));
  // The product with a single query can take cuBLAS three times as long as that with two. So a
  // single one is there twice, and nothing reads the second column.
  const auto product_queries = std::max<uint32_t>(2, batch_size);
  scan_arrays scan{};
  scan.metric             = dataset.metric;
  scan.min_k              = static_cast<uint32_t>(std::min<uint64_t>(min_k, passing.num_rows));
  scan.ids                = dataset.ids;
  scan.tiles              = make_plan(passing.num_rows,
                         scan.min_k,
                         batch_size,
                         padded_dim * sizeof(value_type),
                         cache_bytes,
                         static_cast<uint32_t>(device.multiProcessorCount));
  const bool sampled      = scan.tiles.num_tiles > 1;
  const auto product_rows = [](uint32_t rows) {
    return raft::round_up_safe<uint32_t>(rows, kProductRows);
  };
  const bool takes_many = uint64_t{scan.min_k} * kManyFrom >= passing.num_rows;
  scan.first_stride     = product_rows(scan.tiles.rows_of_tile(0));
  scan.stride           = sampled ? product_rows(scan.tiles.most_rows_of_tile()) : 0;

  // One allocation for everything, as a device may take long for each
  memory_parts parts;
  const uint64_t most_rows  = std::max(scan.first_stride, scan.stride);
  const auto rows_at        = parts.add<value_type>(most_rows * padded_dim);
  const auto queries_at     = parts.add<value_type>(uint64_t{product_queries} * padded_dim);
  const auto row_norms_at   = parts.add<float>(most_rows);
  const auto first_ids_at   = parts.add<uint32_t>(scan.first_stride);
  const auto tile_ids_at    = parts.add<uint32_t>(scan.stride);
  const auto query_norms_at = parts.add<float>(product_queries);
  const auto first_at       = parts.add<float>(uint64_t{product_queries} * scan.first_stride);
  const auto products_at    = parts.add<float>(uint64_t{product_queries} * scan.stride);
  const auto states_at      = parts.add<query_state>(sampled ? batch_size : 0);
  const auto up_to_at       = parts.add<uint32_t>(sampled ? uint64_t{batch_size} * kNumBins : 0);
  const auto places_at      = parts.add<uint32_t>(passing.first_places.size());
  const auto list_at        = parts.add<uint32_t>(filtered ? passing.num_rows : 0);
  rmm::device_uvector<std::byte> buffer(parts.bytes, stream, memory);
  auto* const rows       = reinterpret_cast<value_type*>(buffer.data() + rows_at);
  auto* const query_rows = reinterpret_cast<value_type*>(buffer.data() + queries_at);
  scan.row_norms         = reinterpret_cast<float*>(buffer.data() + row_norms_at);
  scan.first_ids         = reinterpret_cast<uint32_t*>(buffer.data() + first_ids_at);
  scan.tile_ids          = reinterpret_cast<uint32_t*>(buffer.data() + tile_ids_at);
  scan.query_norms       = reinterpret_cast<float*>(buffer.data() + query_norms_at);
  scan.first_distances   = reinterpret_cast<float*>(buffer.data() + first_at);
  scan.products          = reinterpret_cast<float*>(buffer.data() + products_at);
  scan.states            = reinterpret_cast<query_state*>(buffer.data() + states_at);
  scan.rows_up_to        = reinterpret_cast<uint32_t*>(buffer.data() + up_to_at);

  if (filtered && passing.num_rows > 0) {
    auto* const places = reinterpret_cast<uint32_t*>(buffer.data() + places_at);
    auto* const list   = reinterpret_cast<uint32_t*>(buffer.data() + list_at);
    RAFT_CUDA_TRY(cudaMemcpyAsync(places,
                                  passing.first_places.data(),
                                  passing.first_places.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    list_kernel<<<passing.first_places.size(), kBlockSize, 0, stream.get()>>>(
      filter, dataset.ids, dataset.num_rows, places, list);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    scan.list = list;
  }

  const cublasHandle_t cublas = raft::resource::get_cublas_handle(res);
  RAFT_CUBLAS_TRY(cublasSetStream(cublas, stream.get()));
  constexpr uint32_t kBlockRows = kBlockSize / kWarpSize;
  for (uint64_t first_query = 0; first_query < num_queries; first_query += batch_size) {
    scan.num_queries =
      static_cast<uint32_t>(std::min<uint64_t>(batch_size, num_queries - first_query));
    OutputIdxT* const batch_neighbors = neighbors.data_handle() + first_query * num_columns;
    float* const batch_distances      = distances.data_handle() + first_query * num_columns;
    const T* const batch_queries      = queries + first_query * query_stride;
    const auto num_products           = std::max<uint32_t>(2, scan.num_queries);
    const uint32_t from_stride        = scan.num_queries > 1 ? query_stride : 0;
    copy_queries_kernel<T, value_type>
      <<<raft::div_rounding_up_safe(num_products, kBlockRows), kBlockSize, 0, stream.get()>>>(
        batch_queries,
        from_stride,
        is_aligned(batch_queries, query_stride),
        query_rows,
        padded_dim,
        dataset.dim,
        num_products,
        scan.query_norms);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    for (uint32_t tile = 0; tile < scan.tiles.num_tiles && passing.num_rows > 0; tile++) {
      const uint32_t tile_rows = scan.tiles.rows_of_tile(tile);
      const uint32_t grid =
        raft::div_rounding_up_safe(tile_rows, kBlockRows) +
        (tile > 0 ? raft::div_rounding_up_safe(scan.num_queries, kBlockSize) : 0);
      copy_rows_kernel<T, value_type>
        <<<grid, kBlockSize, 0, stream.get()>>>(scan, dataset, tile, tile_rows, rows, padded_dim);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      const float one  = 1;
      const float zero = 0;
      RAFT_CUBLAS_TRY(cublasGemmEx(cublas,
                                   CUBLAS_OP_T,
                                   CUBLAS_OP_N,
                                   static_cast<int>(product_rows(tile_rows)),
                                   static_cast<int>(num_products),
                                   static_cast<int>(padded_dim),
                                   &one,
                                   rows,
                                   kValueType,
                                   static_cast<int>(padded_dim),
                                   query_rows,
                                   kValueType,
                                   static_cast<int>(padded_dim),
                                   &zero,
                                   tile == 0 ? scan.first_distances : scan.products,
                                   CUDA_R_32F,
                                   static_cast<int>(tile == 0 ? scan.first_stride : scan.stride),
                                   CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT));
      if (tile > 0) {
        const auto blocks_of = [&](uint32_t rows_per_thread) {
          return dim3(raft::div_rounding_up_safe(tile_rows, rows_per_thread * kBlockSize),
                      scan.num_queries);
        };
        if (takes_many) {
          take_kernel<true, OutputIdxT>
            <<<blocks_of(kTakeRows<true>), kBlockSize, 0, stream.get()>>>(
              scan, tile, num_columns, batch_neighbors, batch_distances);
        } else {
          take_kernel<false, OutputIdxT>
            <<<blocks_of(kTakeRows<false>), kBlockSize, 0, stream.get()>>>(
              scan, tile, num_columns, batch_neighbors, batch_distances);
        }
      } else if (sampled) {
        first_limits_kernel<<<scan.num_queries, kQueryBlockSize, 0, stream.get()>>>(scan);
      }
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    fill_kernel<OutputIdxT><<<scan.num_queries, kQueryBlockSize, 0, stream.get()>>>(
      scan, num_columns, batch_neighbors, batch_distances);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

#define CUVS_INST_MIN_K_SCAN(T, OutputIdxT)                         \
  template void search<T, OutputIdxT>(                              \
    raft::resources const&,                                         \
    const dataset_rows<T>&,                                         \
    const row_filter&,                                              \
    const passing_rows&,                                            \
    const T*,                                                       \
    uint32_t,                                                       \
    uint32_t,                                                       \
    raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major>, \
    raft::device_matrix_view<float, int64_t, raft::row_major>);

#define CUVS_INST_MIN_K_SCAN_OUTPUTS(T) \
  CUVS_INST_MIN_K_SCAN(T, uint32_t)     \
  CUVS_INST_MIN_K_SCAN(T, int64_t)

CUVS_INST_MIN_K_SCAN_OUTPUTS(float)
CUVS_INST_MIN_K_SCAN_OUTPUTS(half)
CUVS_INST_MIN_K_SCAN_OUTPUTS(int8_t)
CUVS_INST_MIN_K_SCAN_OUTPUTS(uint8_t)

#undef CUVS_INST_MIN_K_SCAN_OUTPUTS
#undef CUVS_INST_MIN_K_SCAN

}  // namespace cuvs::neighbors::cagra::detail::min_k_scan
