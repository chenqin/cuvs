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
#include <numeric>

// The plan of an exact scan for a search with search_params::min_k, and the arithmetic that its
// kernels (min_k_scan.cu) use.
//
// The time of the walks (search_multi_cta_min_k.hpp) grows with min_k. The scan reads every row
// that passes the filter, once for a whole batch of queries, and its time grows much less. So it is
// the faster way when many queries ask for more than a few percent of those rows.
//
// The rows are read in tiles which are small enough to stay in the L2 cache from one kernel to the
// next. For each tile, the kernels copy its rows side by side, compute all products of its rows and
// the queries as one matrix product, and write the rows whose distance is within the limit of the
// query to the result columns.
//
// The limit takes the place of a selection, for which all candidates of a query would have to wait.
// The first tile is a small sample of all rows: the ranks of its distances tell the distance within
// which a query finds min_k rows. After each tile, the number of rows found so far corrects the
// limit for the next one. The rows of the first tile are written last, exactly as many as are
// missing then.

namespace cuvs::neighbors::cagra::detail::min_k_scan {

/** The most queries of one matrix product. Larger batches are scanned in parts. */
inline constexpr uint32_t kMaxBatchQueries = 1024;
/** No tile of a scan is planned for fewer rows than this. */
inline constexpr uint64_t kMinTileRows = 4096;
/** The first tile has more rows if so few of them would be within the limit. */
inline constexpr uint64_t kFirstRank = 64;
/** A tile consists of samples with at most this many rows, so that it can have about any size. */
inline constexpr uint64_t kSampleRows = 256;
/** cuBLAS divides a product into blocks of this many rows and queries (found by measurements). */
inline constexpr uint32_t kProductBlock = 256;

/**
 * The tiles of a scan. All rows are divided into 2^log_samples samples. Of as many rows in a row,
 * each sample has one, at a random place. So every sample, and every tile, is like all rows,
 * whatever order they are in. The last rows, too few for all samples, go to samples that are evenly
 * spread over the tiles, each tile having some from everywhere among them.
 */
struct plan {
  uint64_t num_rows      = 0;  // that pass the filter
  uint32_t log_samples   = 0;
  uint32_t sample_rows   = 0;
  uint32_t last_rows     = 0;  // that are left: one more for each of as many samples
  uint32_t last_factor   = 1;  // spreads them: has no divisor in common with last_rows
  uint32_t first_samples = 1;  // of the first tile
  uint32_t tile_samples  = 1;  // of each of the other tiles; the last one has what is left
  uint32_t num_tiles     = 1;

  [[nodiscard]] constexpr uint32_t first_sample(uint32_t tile) const
  {
    return tile == 0 ? 0 : first_samples + (tile - 1) * tile_samples;
  }
  [[nodiscard]] constexpr uint32_t samples_of_tile(uint32_t tile) const
  {
    const uint32_t samples_left = (1u << log_samples) - first_sample(tile);
    const uint32_t samples      = tile == 0 ? first_samples : tile_samples;
    return samples < samples_left ? samples : samples_left;
  }
  [[nodiscard]] constexpr uint32_t rows_of_tile(uint32_t tile) const
  {
    const uint32_t first   = first_sample(tile);
    const uint32_t samples = samples_of_tile(tile);
    return static_cast<uint32_t>(rows_from(first) - rows_from(first + samples));
  }
  /** As many rows as the largest tile after the first one, or one more. */
  [[nodiscard]] constexpr uint32_t most_rows_of_tile() const
  {
    return tile_samples * sample_rows + last_rows_before(tile_samples) + 1;
  }
  /** Rows of the first tile and of all tiles from `tile` on. */
  [[nodiscard]] constexpr uint64_t rows_left(uint32_t tile) const
  {
    return (tile > 0 ? rows_of_tile(0) : 0) + rows_from(first_sample(tile));
  }
  /** Rows of all samples from `sample` on. */
  [[nodiscard]] constexpr uint64_t rows_from(uint32_t sample) const
  {
    return uint64_t{(1u << log_samples) - sample} * sample_rows + last_rows -
           last_rows_before(sample);
  }
  /** How many of the last rows the samples before `sample` have. */
  [[nodiscard]] constexpr uint32_t last_rows_before(uint32_t sample) const
  {
    return static_cast<uint32_t>((uint64_t{last_rows} * sample) >> log_samples);
  }
};

/**
 * Divides `num_rows` rows into a tile of about `first_rows` and others of up to `tile_rows`, or a
 * single other one of up to 1.5 times as many. Rows that would fit in one of them are one tile.
 */
constexpr plan divide_rows(uint64_t num_rows, uint64_t first_rows, uint64_t tile_rows)
{
  plan result;
  result.num_rows     = num_rows;
  const bool one_tile = num_rows <= std::max(first_rows, tile_rows);
  while (!one_tile && (num_rows >> result.log_samples) > kSampleRows) {
    result.log_samples++;
  }
  const uint32_t num_samples = 1u << result.log_samples;
  result.sample_rows         = static_cast<uint32_t>(num_rows >> result.log_samples);
  result.last_rows           = static_cast<uint32_t>(num_rows & (num_samples - 1));
  if (result.last_rows > 0) {
    // Multiples of about 0.618 times their number are evenly spread over them.
    result.last_factor = static_cast<uint32_t>((uint64_t{result.last_rows} * 0x9e3779b9u) >> 32);
    while (std::gcd(result.last_factor, result.last_rows) != 1) {
      result.last_factor++;
    }
  }
  if (!one_tile) {
    result.first_samples       = static_cast<uint32_t>(std::min<uint64_t>(
      num_samples - 1, (first_rows + result.sample_rows - 1) / result.sample_rows));
    const uint32_t others      = num_samples - result.first_samples;
    const uint64_t sample_rows = uint64_t{result.sample_rows} + (result.last_rows > 0 ? 1 : 0);
    result.tile_samples        = others * sample_rows <= tile_rows + tile_rows / 2
                                   ? others
                                   : static_cast<uint32_t>(tile_rows / sample_rows);
    result.num_tiles           = 1 + (others + result.tile_samples - 1) / result.tile_samples;
  }
  return result;
}

/**
 * The fewest rows of the first tile that a limit has to leave out. Another tile, with `ratio` times
 * as many rows, may return fewer rows than it should, as the first one is not quite like it. The
 * later tiles and, at the end, the first one make up for them, as long as they have rows that were
 * to be left out. If these are L rows of the first tile, the standard deviation of the number of
 * rows that the other one returns is sqrt(L * ratio * (ratio + 1)), which is less than L / 7. Out
 * of a much smaller tile, a few rows more or less are left out whatever L is: hence the 20 rows.
 */
_RAFT_HOST_DEVICE constexpr float fewest_left_out(float ratio)
{
  return 50 * ratio * (ratio + 1) + 20;
}

/**
 * The fewest rows of the first tile that should be within a limit. The last tile may also return
 * more rows than it should. The rows of the first tile make room for them, as they are written
 * after it. But if they are too few, some are lost, however near they are. The last tile has
 * `ratio` times as many rows as the first one, and `share` of all rows. With R rows of the first
 * tile within the limit, the standard deviation of the number of rows that the last one returns is
 * sqrt(R * ratio / (1 - share)), which is R / 4 or less.
 */
constexpr float fewest_within(float ratio, float share) { return 16 * ratio / (1 - share); }

/**
 * Plans the scan of `num_rows` rows for `num_queries` queries at a time, on a GPU with an L2 cache
 * of `cache_bytes` and `num_sms` multiprocessors. A tile has `row_bytes` bytes for each row and a
 * product of 4 bytes for each row and query. The next kernel should find them in the L2 cache,
 * through which the kernels also read the rows of the index. So tiles are planned to take three
 * eighths of it with both, and a quarter at most with the rows. They take more if this would be
 * fewer than kMinTileRows rows, and up to 1.5 times as much if that saves a tile, see
 * divide_rows().
 */
constexpr plan make_plan(uint64_t num_rows,
                         uint64_t min_k,
                         uint32_t num_queries,
                         uint32_t row_bytes,
                         uint64_t cache_bytes,
                         uint32_t num_sms)
{
  const uint64_t bytes = uint64_t{row_bytes} + uint64_t{sizeof(float)} * num_queries;
  uint64_t tile_rows   = std::min(cache_bytes / 4 / row_bytes, cache_bytes / 8 * 3 / bytes);
  // If about as many rows give each multiprocessor one block of the product, take these: none is
  // idle then. Up to a fifth of the time of a tile depends on this. With the most queries, such a
  // tile has few rows, and one with half as many blocks more takes less time for each.
  const uint64_t query_blocks =
    std::max<uint64_t>(1, (uint64_t{num_queries} + kProductBlock - 1) / kProductBlock);
  const uint64_t blocks    = query_blocks > 3 ? uint64_t{num_sms} + num_sms / 2 : num_sms;
  const uint64_t even_rows = blocks / query_blocks * kProductBlock;
  if (num_queries >= kProductBlock / 2 && even_rows >= tile_rows / 5 * 4 &&
      even_rows <= tile_rows / 2 * 3) {
    tile_rows = even_rows;
  }
  tile_rows = std::max(kMinTileRows, tile_rows);
  // The kernels that read the distances of the first tile have one block for each query, so it
  // should be small. But it has to tell the limits for the others, and to make up for their errors.
  // For that it can have more rows than they have, as many as fit in the cache.
  const uint64_t most_rows =
    std::max(tile_rows, std::min(cache_bytes / 8 / row_bytes, cache_bytes / bytes));
  const float within = static_cast<float>(min_k) / static_cast<float>(num_rows);
  uint64_t first_rows =
    std::max({kMinTileRows, tile_rows / 4, kFirstRank * num_rows / std::max<uint64_t>(1, min_k)});
  while (true) {
    const plan result = divide_rows(num_rows, std::min(first_rows, most_rows), tile_rows);
    // There is no limit if all rows are wanted.
    if (result.num_tiles == 1 || first_rows >= most_rows || min_k >= num_rows) { return result; }
    const auto first  = static_cast<float>(result.rows_of_tile(0));
    const auto other  = static_cast<float>(result.rows_of_tile(1));
    const float ratio = other / first;
    if ((1 - within) * first >= fewest_left_out(ratio) &&
        within * first >= fewest_within(ratio, other / static_cast<float>(num_rows))) {
      return result;
    }
    first_rows *= 2;
  }
}

/** The lowest `num_bits` bits of `x` in the opposite order. */
constexpr uint32_t reverse_bits(uint32_t x, uint32_t num_bits)
{
  x = (x >> 16) | (x << 16);
  x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
  x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
  x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
  x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
  return num_bits > 0 ? x >> (32 - num_bits) : 0;
}

/**
 * Another order of all 32-bit numbers for each `seed`. A bit of the result depends only on the bits
 * of `x` up to the same one, so this is also another order of all numbers with fewer bits. The even
 * factors were found by a search: a tile's share of each group of rows is about as near to the even
 * share as with random places, in every order of the rows that was tried.
 */
constexpr uint32_t shuffle(uint32_t x, uint32_t seed)
{
  x += seed;
  x ^= x * 0x3edcf63au;
  x *= (seed >> 16) | 1;
  x ^= x * 0x34d5d7f6u;
  return x;
}

/** The place of row `i` of a tile among all rows that pass the filter. */
constexpr uint64_t place_of_row(const plan& tiles, uint32_t tile, uint32_t i)
{
  const uint32_t first      = tiles.first_sample(tile);
  const uint32_t samples    = tiles.samples_of_tile(tile);
  const uint32_t whole_rows = samples * tiles.sample_rows;
  if (i >= whole_rows) {
    const uint64_t last_row = tiles.last_rows_before(first) + (i - whole_rows);
    return (uint64_t{tiles.sample_rows} << tiles.log_samples) +
           last_row * tiles.last_factor % tiles.last_rows;
  }
  const uint32_t group = i / samples;
  uint32_t random      = group * 0x9e3779b1u;
  random               = (random ^ (random >> 15)) * 0x85ebca77u;
  random ^= random >> 13;
  // Rows next to each other may be alike, and so may every eighth row. So the samples of a tile,
  // which are next to each other, have places that are evenly spread and otherwise random: of 2^n
  // samples in a row, each has its place in another one of 2^n equal parts, anywhere in there. This
  // is a van der Corput sequence with Owen scrambling.
  const uint32_t place = reverse_bits(shuffle(first + i % samples, random), tiles.log_samples);
  return (uint64_t{group} << tiles.log_samples) + place;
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

/**
 * The rank, among the rows of the first tile, up to which their distances are within the limit for
 * `tile`. It is that of the last of `wanted` rows, if the first tile is like all rows. If that
 * would leave out too few rows, `tile` leaves out none and the later ones more.
 */
_RAFT_HOST_DEVICE inline float rank_of_limit(const plan& tiles, uint32_t tile, float wanted)
{
  const auto first_rows = static_cast<float>(tiles.rows_of_tile(0));
  const float ratio     = static_cast<float>(tiles.rows_of_tile(tile)) / first_rows;
  const float rank      = wanted / static_cast<float>(tiles.rows_left(tile)) * first_rows;
  return rank + fewest_left_out(ratio) < first_rows ? rank : first_rows;
}

/** The lowest and the highest rank for which set_limit() may need the bins. */
struct rank_range {
  uint32_t low;
  uint32_t high;
};
_RAFT_HOST_DEVICE inline rank_range ranks_of_limits(const plan& tiles, uint32_t min_k)
{
  const auto first_rows = static_cast<float>(tiles.rows_of_tile(0));
  const float rank      = rank_of_limit(tiles, 1, static_cast<float>(min_k));
  const float spread    = 6 * sqrtf(rank) + 3;
  const float high      = rank + spread;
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
  const auto first_rows  = static_cast<float>(tiles.rows_of_tile(0));
  const uint32_t missing = state.num_found < min_k ? min_k - state.num_found : 0;
  // Rows of the tiles so far, including the first one, for each row that the first one predicts.
  const float ratio = state.num_expected > 0
                        ? (state.limit_rank + static_cast<float>(state.num_found)) /
                            (state.limit_rank + state.num_expected)
                        : 1.0f;
  // If all rows that are left are missing, no rounding of a float may leave one out.
  float rank = missing < tiles.rows_left(tile)
                 ? rank_of_limit(tiles, tile, static_cast<float>(missing) / ratio)
                 : first_rows;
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
