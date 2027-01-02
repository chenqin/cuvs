/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */
#pragma once

#include "pass_rate_degree.hpp"

#include <cuvs/neighbors/cagra.hpp>

#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>

#include <cstddef>
#include <variant>

namespace cuvs::neighbors::cagra::detail {

/** Rejects an index_params::expected_pass_rate that is not a fraction of the rows. */
inline void expect_valid_pass_rate(const index_params& params)
{
  RAFT_EXPECTS(params.expected_pass_rate >= 0.0f && params.expected_pass_rate <= 1.0f,
               "index_params::expected_pass_rate must be above 0 and at most 1, or 0 if it is not "
               "given, but it is %f",
               params.expected_pass_rate);
}

/**
 * The parameters with the degrees that index_params::expected_pass_rate stands for: those that
 * still have their default values are chosen, the others stay. Without a rate nothing changes.
 */
inline index_params with_degrees_for_pass_rate(index_params params)
{
  expect_valid_pass_rate(params);
  const float pass_rate = params.expected_pass_rate;
  const index_params defaults{};
  if (pass_rate == 0.0f || params.graph_degree != defaults.graph_degree) { return params; }

  const size_t given_intermediate_degree = params.intermediate_graph_degree;
  params.graph_degree                    = graph_degree_for_pass_rate(pass_rate);
  if (params.intermediate_graph_degree == defaults.intermediate_graph_degree) {
    params.intermediate_graph_degree = 2 * params.graph_degree;
  }
  // The caller's settings for NN-Descent have the intermediate degree too. With another one in
  // them, the build would replace all of them with the default values.
  if (auto* nn_descent =
        std::get_if<graph_build_params::nn_descent_params>(&params.graph_build_params);
      nn_descent != nullptr && nn_descent->graph_degree == given_intermediate_degree) {
    const graph_build_params::nn_descent_params chosen(params.intermediate_graph_degree,
                                                       params.metric);
    nn_descent->graph_degree              = chosen.graph_degree;
    nn_descent->intermediate_graph_degree = chosen.intermediate_graph_degree;
  }
  RAFT_LOG_DEBUG("CAGRA: graph degree %zu, intermediate graph degree %zu for a pass rate of %f",
                 params.graph_degree,
                 params.intermediate_graph_degree,
                 pass_rate);
  return params;
}

}  // namespace cuvs::neighbors::cagra::detail

namespace cuvs::neighbors::cagra::helpers {

/** The batch size for the CAGRA optimize stage. */
constexpr static size_t kOptimizeBatchSize = 256 * 1024;

/** The query chunk size (search batch size) of the iterative CAGRA graph build. */
constexpr static size_t kIterativeBuildChunkSize = 8192;

}  // namespace cuvs::neighbors::cagra::helpers
