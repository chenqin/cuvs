/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include "min_k_scan.hpp"

#include <cuvs/distance/distance.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <vector>

namespace cuvs::neighbors::cagra::detail::min_k_scan {

/** The rows of an index as the scan reads them: uncompressed, each from a 16-byte boundary on. */
template <typename T>
struct dataset_rows {
  const T* data       = nullptr;
  uint64_t num_rows   = 0;
  uint32_t dim        = 0;
  uint32_t stride     = 0;        // elements from one row to the next
  const float* norms  = nullptr;  // with CosineExpanded
  const uint32_t* ids = nullptr;  // the source indices, or nullptr if they are the row numbers
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
};

/** A bit for each id, packed in 32-bit words; rows without one do not pass. */
struct row_filter {
  const uint32_t* words = nullptr;  // nullptr: every row passes
  uint64_t num_bits     = 0;
};

/** Whether the scan has the distances of `metric`. */
constexpr bool supports(cuvs::distance::DistanceType metric)
{
  return metric == cuvs::distance::DistanceType::L2Expanded ||
         metric == cuvs::distance::DistanceType::InnerProduct ||
         metric == cuvs::distance::DistanceType::CosineExpanded;
}

/** The rows that pass a filter, counted for each part of the index. */
struct passing_rows {
  std::vector<uint32_t> first_places;  // of each part among all rows that pass
  uint64_t num_rows = 0;
};

/** Counts the rows that pass `filter`, and waits for the result. */
passing_rows count_passing_rows(raft::resources const& res,
                                const row_filter& filter,
                                uint64_t num_rows,
                                const uint32_t* ids);

/**
 * Writes at least `min_k` of the rows nearest to each query that pass the filter, or all if fewer
 * do, to the columns of `neighbors` and `distances`, in any order. They are the nearest ones, up to
 * the accuracy of the limit (see min_k_scan.hpp). The other columns get the largest index and
 * distance. The distances are those of the walks (L2Expanded: up to rounding), before the
 * post-processing of search_main().
 */
template <typename T, typename OutputIdxT>
void search(raft::resources const& res,
            const dataset_rows<T>& dataset,
            const row_filter& filter,
            const passing_rows& passing,
            const T* queries,  // [num_queries, query_stride]
            uint32_t query_stride,
            uint32_t min_k,
            raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances);

}  // namespace cuvs::neighbors::cagra::detail::min_k_scan
