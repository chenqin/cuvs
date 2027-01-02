/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include <raft/core/detail/macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// The plan of an exact scan for a search with search_params::min_k, and the arithmetic that its
// kernels (min_k_scan.cu) use.
//
// The time of the walks (search_multi_cta_min_k.hpp) grows with min_k. The scan reads every row
// that passes the filter, once for a whole batch of queries, and its time hardly depends on min_k.
// So it is the faster way when many queries ask for more than a few percent of those rows.
//
// The rows are read in tiles which are small enough to stay in the L2 cache from one kernel to the
// next. For each tile, the kernels copy its rows side by side, compute all products of its rows and
// the queries as one matrix product, and write the rows whose distance is within the limit of the
// query to the result columns.
//
// The limit takes the place of a selection, for which all candidates of a query would have to wait.
// The first tile is a sample of all rows: the ranks of its distances tell the distance within which
// a query finds min_k rows. After each tile, the number of rows found so far corrects the limit for
// the next one. The rows of the first tile are written last, exactly as many as are missing then.

namespace cuvs::neighbors::cagra::detail::min_k_scan {

/** The most queries of one matrix product. Larger batches are scanned in parts. */
inline constexpr uint32_t kMaxBatchQueries = 1024;
/** The fewest rows of a tile, if there are so many: the launch of a kernel costs time, too. */
inline constexpr uint64_t kMinTileRows = 8192;

/** The tiles of a scan. */
struct plan {
  uint64_t num_rows     = 0;  // that pass the filter
  uint32_t num_tiles    = 1;
  uint32_t larger_tiles = 0;  // the first ones, which have one row more than the others
  uint64_t tile_rows    = 0;  // of each of the others

  [[nodiscard]] constexpr uint64_t rows_of_tile(uint32_t tile) const
  {
    return tile_rows + (tile < larger_tiles ? 1 : 0);
  }
  /** Rows of the first tile and of all tiles from `tile` on. */
  [[nodiscard]] constexpr uint64_t rows_left(uint32_t tile) const
  {
    const uint32_t larger = tile < larger_tiles ? larger_tiles - tile : 0;
    return rows_of_tile(0) + (num_tiles - tile) * tile_rows + larger;
  }
};

/**
 * Plans the scan of `num_rows` rows for `num_queries` queries at a time. A tile has `row_bytes`
 * bytes for each row and a product of 4 bytes for each row and query. Half of the L2 cache is for
 * them, the rest for what else the kernels and other programs read.
 */
constexpr plan make_plan(uint64_t num_rows,
                         uint32_t num_queries,
                         uint32_t row_bytes,
                         uint64_t cache_bytes)
{
  const uint64_t bytes = uint64_t{row_bytes} + uint64_t{sizeof(float)} * num_queries;
  const uint64_t rows  = std::max(kMinTileRows, cache_bytes / 2 / bytes);
  plan result;
  result.num_rows     = num_rows;
  result.num_tiles    = static_cast<uint32_t>(std::max<uint64_t>(1, (num_rows + rows - 1) / rows));
  result.larger_tiles = static_cast<uint32_t>(num_rows % result.num_tiles);
  result.tile_rows    = num_rows / result.num_tiles;
  return result;
}

/**
 * The place, among all rows that pass the filter, of row `i` of a tile. Each tile has one of every
 * `num_tiles` rows in a row, at a random place among them, and at most one of the rows that are
 * left at the end. So every tile is a sample of all rows, whatever order they are in.
 */
constexpr uint64_t place_of_row(const plan& tiles, uint32_t tile, uint64_t i)
{
  const uint64_t n = tiles.num_tiles;
  if (i >= tiles.tile_rows) { return n * tiles.tile_rows + tile; }
  uint32_t random = static_cast<uint32_t>(i) * 0x9e3779b1u;
  random          = (random ^ (random >> 15)) * 0x85ebca77u;
  random ^= random >> 13;
  const uint64_t j = tile + ((random * n) >> 32);
  return i * n + (j < n ? j : j - n);
}

/** A number for each distance, in the same order. A distance that is not a number is the largest.
 */
_RAFT_HOST_DEVICE inline uint32_t key_of(float distance)
{
  if (distance != distance) { return ~uint32_t{0}; }
  uint32_t bits = 0;
  memcpy(&bits, &distance, sizeof(bits));
  return (bits >> 31) != 0 ? ~bits : bits | 0x80000000u;
}

/** The rows of the first tile are counted by key in this many bins. */
inline constexpr uint32_t kNumBins = 4096;

/** The keys that the bins count: 2^shift in each one, from `low` on. */
struct key_window {
  uint32_t low;
  uint32_t shift;
  uint32_t rows_below;  // rows of the first tile with a key below `low`
};

/** The narrowest bins that cover the keys from `low` to `low + last`. */
constexpr uint32_t shift_of_bins(uint32_t last)
{
  uint32_t shift = 0;
  while ((last >> shift) >= kNumBins) {
    shift++;
  }
  return shift;
}

/** The first bin up to the end of which there are `rank` rows, or the last one. */
template <typename RankT>
_RAFT_HOST_DEVICE inline uint32_t bin_of_rank(const uint32_t* rows_up_to, RankT rank)
{
  uint32_t bin = 0;
  for (uint32_t step = kNumBins / 2; step > 0; step /= 2) {
    if (static_cast<RankT>(rows_up_to[bin + step - 1]) < rank) { bin += step; }
  }
  return bin;
}

/** What the kernels keep for each query from tile to tile. */
struct query_state {
  uint32_t num_found;    // rows within the limits so far; only the first min_k have a column
  float num_expected;    // the same if each tile were like the first one
  float limit_rank;      // number of rows of the first tile within the limit
  uint32_t limit_key;    // the first key of a bin: rows with a smaller one are within the limit ...
  uint32_t limit_share;  // ... and this share, of 2^32, of the rows in the bin
  key_window window;     // of the bins
};

/** A limit that leaves out fewer rows of a tile than this is not set: it leaves out none. */
inline constexpr float kFewestLeftOut = 100;

/**
 * The rank, among `first_rows` rows of the first tile, up to which their distances are within the
 * limit. It is that of the last of `wanted` rows, if the first tile is like the other rows:
 * `rows_left` counts both.
 *
 * It is not quite like them, so a tile may return fewer rows than it should. The later tiles and,
 * at the end, the first one make up for them, as long as they have rows that were to be left out.
 * So there have to be enough of these. If not, this tile leaves out none and the later ones more.
 */
_RAFT_HOST_DEVICE inline float rank_of_limit(float wanted, float rows_left, float first_rows)
{
  const float rank = wanted / rows_left * first_rows;
  return rank + kFewestLeftOut < first_rows ? rank : first_rows;
}

/** The lowest and the highest rank for which set_limit() may need the bins. */
struct rank_range {
  uint32_t low;
  uint32_t high;
};
_RAFT_HOST_DEVICE inline rank_range ranks_of_limits(const plan& tiles, uint32_t min_k)
{
  const auto first_rows = static_cast<float>(tiles.rows_of_tile(0));
  const float rank =
    rank_of_limit(static_cast<float>(min_k), static_cast<float>(tiles.num_rows), first_rows);
  const float spread = 6 * sqrtf(rank) + 3;
  const float high   = rank + spread;
  // Not the very first rows: these can be much nearer than the others, as a query that is itself a
  // row, and the bins that cover them would be wide.
  const float low = rank - spread > rank / 4 ? rank - spread : rank / 4;
  return {low > 1 ? static_cast<uint32_t>(low) : 1,
          static_cast<uint32_t>(high < first_rows ? high : first_rows)};
}

/**
 * Sets the limit of a query for the rows of `tile`. `rows_up_to`: the number of rows of the first
 * tile up to the end of each bin.
 */
_RAFT_HOST_DEVICE inline void set_limit(
  query_state& state, const uint32_t* rows_up_to, const plan& tiles, uint32_t tile, uint32_t min_k)
{
  const auto first_rows = static_cast<float>(tiles.rows_of_tile(0));
  const auto rows_left  = static_cast<float>(tiles.rows_left(tile));
  const auto missing    = static_cast<float>(state.num_found < min_k ? min_k - state.num_found : 0);
  // Rows of the tiles so far, including the first one, for each row that the first one predicts.
  const float ratio = state.num_expected > 0
                        ? (state.limit_rank + static_cast<float>(state.num_found)) /
                            (state.limit_rank + state.num_expected)
                        : 1.0f;
  float rank        = rank_of_limit(missing / ratio, rows_left, first_rows);
  if (rank >= first_rows) {
    state.limit_key   = ~uint32_t{0};
    state.limit_share = ~uint32_t{0};
  } else {
    const uint32_t bin = bin_of_rank(rows_up_to, rank);
    const auto before = static_cast<float>(bin > 0 ? rows_up_to[bin - 1] : state.window.rows_below);
    const auto up_to  = static_cast<float>(rows_up_to[bin]);
    rank              = rank < before ? before : (rank > up_to ? up_to : rank);
    // Which rows of the bin are within the limit does not depend on their keys. So their number is
    // right also if many of them have the same key, like rows at the same distance.
    const float part   = up_to > before ? (rank - before) / (up_to - before) : 0.0f;
    const uint64_t key = uint64_t{state.window.low} + (uint64_t{bin} << state.window.shift);
    state.limit_key    = key < ~uint32_t{0} ? static_cast<uint32_t>(key) : ~uint32_t{0};
    state.limit_share  = static_cast<uint32_t>(part * 4294967040.0f);
  }
  state.limit_rank = rank;
  state.num_expected += rank * (static_cast<float>(tiles.rows_of_tile(tile)) / first_rows);
}

/** Whether row `i` of a tile, at a distance with the given key, is within the limit of a query. */
_RAFT_HOST_DEVICE inline bool within_limit(const query_state& state, uint32_t key, uint32_t i)
{
  if (key < state.limit_key) { return true; }
  return ((key - state.limit_key) >> state.window.shift) == 0 &&
         i * 0x9e3779b1u <= state.limit_share;
}

}  // namespace cuvs::neighbors::cagra::detail::min_k_scan
