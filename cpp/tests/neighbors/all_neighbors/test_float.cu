/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#include <gtest/gtest.h>

#include "../all_neighbors.cuh"

#include <algorithm>
#include <limits>
#include <random>

namespace cuvs::neighbors::all_neighbors {

typedef AllNeighborsTest<float, float> AllNeighborsTestF;
TEST_P(AllNeighborsTestF, AllNeighbors) { this->run(); }

INSTANTIATE_TEST_CASE_P(AllNeighborsSingleTest,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsSingle));
INSTANTIATE_TEST_CASE_P(AllNeighborsSingleTestDataTransfer,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsSingleDataTransfer));

INSTANTIATE_TEST_CASE_P(AllNeighborsBatchTestLow,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsBatchLow));
INSTANTIATE_TEST_CASE_P(AllNeighborsBatchTestMed,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsBatchMed));
INSTANTIATE_TEST_CASE_P(AllNeighborsBatchTestHigh,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(inputsBatchHigh));

INSTANTIATE_TEST_CASE_P(AllNeighborsSingleMutualTest,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachSingle));
INSTANTIATE_TEST_CASE_P(AllNeighborsSingleMutualTestDataTransfer,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachSingleDataTransfer));

INSTANTIATE_TEST_CASE_P(AllNeighborsBatchMutualTestLow,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachBatchLow));
INSTANTIATE_TEST_CASE_P(AllNeighborsBatchMutualTestMed,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachBatchMed));
INSTANTIATE_TEST_CASE_P(AllNeighborsBatchMutualTestHigh,
                        AllNeighborsTestF,
                        ::testing::ValuesIn(mutualReachBatchHigh));

// The IVF-PQ search of a cluster probes one short list, so it finds fewer than k neighbors. The
// other slots must not end up with the id of some row.
TEST(AllNeighborsIvfPq, TooFewNeighborsInTheProbedLists)
{
  constexpr int64_t n_rows = 4000;
  constexpr int64_t dim    = 8;
  constexpr int64_t k      = 16;
  constexpr int64_t kEmpty = std::numeric_limits<int64_t>::max();
  constexpr float kMaxDist = std::numeric_limits<float>::max();
  raft::resources handle;
  std::mt19937 rng(11);
  std::normal_distribution<float> normal;
  auto data = raft::make_host_matrix<float, int64_t>(n_rows, dim);
  std::generate_n(data.data_handle(), data.size(), [&] { return normal(rng); });

  graph_build_params::ivf_pq_params ivf_pq_params;
  ivf_pq_params.build_params.metric    = cuvs::distance::DistanceType::L2Expanded;
  ivf_pq_params.build_params.n_lists   = 200;
  ivf_pq_params.build_params.pq_dim    = dim;
  ivf_pq_params.search_params.n_probes = 1;
  ivf_pq_params.refinement_rate        = 2.0;
  all_neighbors_params params;
  params.metric             = cuvs::distance::DistanceType::L2Expanded;
  params.graph_build_params = ivf_pq_params;
  params.n_clusters         = 4;
  params.overlap_factor     = 2;

  auto check = [&](const int64_t* ids, const float* distances) {
    int64_t n_empty = 0;
    for (int64_t row = 0; row < n_rows; row++) {
      for (int64_t i = row * k; i < (row + 1) * k; i++) {
        if (ids[i] == kEmpty) {
          ASSERT_EQ(distances[i], kMaxDist);
          n_empty++;
          continue;
        }
        ASSERT_GE(ids[i], 0);
        ASSERT_LT(ids[i], n_rows);
        float expected = 0;
        for (int64_t d = 0; d < dim; d++) {
          const float diff = data(row, d) - data(ids[i], d);
          expected += diff * diff;
        }
        ASSERT_NEAR(distances[i], expected, 1e-3 * (1 + expected)) << "row " << row;
      }
    }
    ASSERT_GT(n_empty, 0);
  };

  auto ids       = raft::make_host_matrix<int64_t, int64_t>(n_rows, k);
  auto distances = raft::make_host_matrix<float, int64_t>(n_rows, k);
  build(handle, params, raft::make_const_mdspan(data.view()), ids.view(), distances.view());
  ASSERT_NO_FATAL_FAILURE(check(ids.data_handle(), distances.data_handle()));

  auto ids_dev       = raft::make_device_matrix<int64_t, int64_t>(handle, n_rows, k);
  auto distances_dev = raft::make_device_matrix<float, int64_t>(handle, n_rows, k);
  build(handle, params, raft::make_const_mdspan(data.view()), ids_dev.view(), distances_dev.view());
  raft::copy(handle, ids.view(), raft::make_const_mdspan(ids_dev.view()));
  raft::copy(handle, distances.view(), raft::make_const_mdspan(distances_dev.view()));
  raft::resource::sync_stream(handle);
  ASSERT_NO_FATAL_FAILURE(check(ids.data_handle(), distances.data_handle()));
}
}  // namespace cuvs::neighbors::all_neighbors
