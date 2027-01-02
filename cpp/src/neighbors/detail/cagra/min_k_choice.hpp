/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include "min_k_scan.hpp"
#include "search_multi_cta_min_k.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// The choice between walks (search_multi_cta_min_k.hpp) and an exact scan (min_k_scan.hpp) for a
// search with search_params::min_k: the one that is estimated to take less time.

namespace cuvs::neighbors::cagra::detail::min_k_scan {

/** A search whose filtering rate is not given counts the rows that pass the filter if its walks are
 * estimated to take at least this time in microseconds, or if it expects to scan. */
inline constexpr double kCountFromUs = 250;

/** A scan of several tiles takes the limit of a query from a sample. With fewer rows than this for
 * each tile to find, the limit would be too far off, so the query is left to the walks. */
inline constexpr uint64_t kMinRowsPerTile = 32;

/** What the time of a scan depends on. */
struct scan_request {
  uint64_t num_queries  = 1;
  uint64_t min_k        = 1;
  uint64_t num_rows     = 1;  // that pass the filter
  uint64_t dataset_size = 1;
  uint32_t dim          = 1;
  uint32_t row_bytes    = 512;  // in the index
  uint32_t value_bytes  = 2;    // of the matrix product
  bool filtered         = false;
  multi_cta_search::min_k_device device;
  uint64_t cache_bytes = 0;
};

/**
 * The estimated time of a scan in microseconds: the launches of the kernels, and for each tile the
 * time to read its rows from memory and to compute and compare the distances.
 */
inline double scan_time_us(const scan_request& request)
{
  const uint64_t queries = std::max<uint64_t>(1, request.num_queries);
  const uint64_t batches = (queries + kMaxBatchQueries - 1) / kMaxBatchQueries;
  const auto batch       = static_cast<uint32_t>((queries + batches - 1) / batches);
  const plan tiles =
    make_plan(request.num_rows, batch, request.dim * request.value_bytes, request.cache_bytes);
  const bool too_few_rows = request.min_k < request.num_rows && tiles.num_tiles > 1 &&
                            request.min_k < kMinRowsPerTile * tiles.num_tiles;
  // Without its memory bandwidth, nothing is known about the time in which a device reads the rows.
  if (too_few_rows || request.device.bytes_per_us <= 0) {
    return std::numeric_limits<double>::infinity();
  }
  const auto rows       = static_cast<double>(request.num_rows);
  const double products = rows * batch * request.dim;
  const double read_us  = rows * request.row_bytes / request.device.bytes_per_us;
  const double batch_us =
    40 + 15.0 * tiles.num_tiles + 1.2 * read_us + products / (request.device.num_sms * 1.2e5);
  return batches * batch_us + (request.filtered ? 30 : 0);
}

/**
 * The estimated time of the walks in microseconds. `num_rows`: the number of rows that pass the
 * filter.
 *
 * The plan of the walks has an estimate for filters that one row in 25 passes, and with many more
 * rows than the walks return. With fewer rows left to find, it takes longer to find one. The fewer
 * rows pass the filter, the more neighbors a walk reads for each row that it writes, and the more
 * neighbors a row has, the more of them it reads in vain. All of that is like writing more rows.
 */
inline double walks_time_us(multi_cta_search::min_k_request request, uint64_t num_rows)
{
  if (request.min_k >= num_rows) { return std::numeric_limits<double>::infinity(); }
  const auto launch      = multi_cta_search::plan_min_k(request);
  const double wanted    = static_cast<double>(request.min_k) / static_cast<double>(num_rows);
  const double pass_rate = static_cast<double>(num_rows) /
                           static_cast<double>(std::max<uint64_t>(num_rows, request.dataset_size));
  double rows = static_cast<double>(request.min_k);
  if (wanted > 1e-6) { rows *= -std::log(1 - wanted) / wanted; }
  if (request.two_hop) {
    rows *= std::max(0.7, 0.4 + 0.02 / pass_rate) * (0.55 + 0.45 * request.graph_degree / 32);
  }
  request.min_k = static_cast<uint64_t>(rows);
  return 26 + multi_cta_search::min_k_time_us(
                request, launch.block_size, launch.registers, launch.num_walks);
}

}  // namespace cuvs::neighbors::cagra::detail::min_k_scan
