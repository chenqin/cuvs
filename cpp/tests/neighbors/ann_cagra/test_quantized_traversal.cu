/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#include <gtest/gtest.h>

#include "../cagra_padded_build_helpers.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/composite/index.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cuvs::neighbors::cagra {
namespace {

constexpr int64_t n_rows      = 5000;
constexpr int64_t n_queries   = 32;
constexpr int64_t k           = 10;
constexpr double min_recall   = 0.9;
constexpr double max_rel_diff = 2e-3;

/** The value of an E4M3 code: 1 sign, 4 exponent (bias 7) and 3 mantissa bits. */
float e4m3_value(uint32_t code)
{
  const uint32_t exponent = (code >> 3) & 0xfu;
  const uint32_t mantissa = code & 7u;
  const float magnitude   = exponent == 0
                              ? std::ldexp(static_cast<float>(mantissa), -9)
                              : std::ldexp(1.0f + mantissa / 8.0f, static_cast<int>(exponent) - 7);
  return (code & 0x80u) ? -magnitude : magnitude;
}

/** The finite E4M3 code nearest to `x`. */
uint8_t e4m3_code(float x)
{
  uint32_t best = 0;
  for (uint32_t c = 1; c < 0x7fu; c++) {  // 0x7f is NaN
    if (std::abs(e4m3_value(c) - std::abs(x)) < std::abs(e4m3_value(best) - std::abs(x))) {
      best = c;
    }
  }
  return static_cast<uint8_t>(best | (x < 0.0f ? 0x80u : 0u));
}

constexpr float e2m1_magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

uint32_t e2m1_code(float x)
{
  uint32_t best = 0;
  for (uint32_t c = 1; c < 8; c++) {
    if (std::abs(e2m1_magnitude[c] - std::abs(x)) < std::abs(e2m1_magnitude[best] - std::abs(x))) {
      best = c;
    }
  }
  return best | (x < 0.0f ? 8u : 0u);
}

/** Codes of the rows, and the rows they decode to. */
struct host_codes {
  traversal_codes kind = traversal_codes::DATASET;
  uint32_t row_bytes   = 0;
  float scale          = 1.0f;
  uint32_t flags       = 0;
  std::vector<uint8_t> bytes;
  std::vector<float> row_scales;
  std::vector<float> dim_scales;
  std::vector<float> decoded;
};

/** `host_codes` in device memory, and the search parameters that select them. */
struct device_codes {
  raft::device_vector<uint8_t, int64_t> bytes;
  raft::device_vector<float, int64_t> row_scales;
  raft::device_vector<float, int64_t> dim_scales;

  device_codes(raft::resources const& res, host_codes const& c)
    : bytes(raft::make_device_vector<uint8_t, int64_t>(res, c.bytes.size())),
      row_scales(raft::make_device_vector<float, int64_t>(res, c.row_scales.size())),
      dim_scales(raft::make_device_vector<float, int64_t>(res, c.dim_scales.size()))
  {
    auto stream = raft::resource::get_cuda_stream(res);
    raft::copy(bytes.data_handle(), c.bytes.data(), c.bytes.size(), stream);
    raft::copy(row_scales.data_handle(), c.row_scales.data(), c.row_scales.size(), stream);
    raft::copy(dim_scales.data_handle(), c.dim_scales.data(), c.dim_scales.size(), stream);
    raft::resource::sync_stream(res);
  }

  void select(search_params& params, host_codes const& c) const
  {
    params.traversal            = c.kind;
    params.traversal_data       = bytes.data_handle();
    params.traversal_row_bytes  = c.row_bytes;
    params.traversal_scale      = c.scale;
    params.traversal_flags      = c.flags;
    params.traversal_row_scales = c.row_scales.empty() ? nullptr : row_scales.data_handle();
    params.traversal_dim_scales = c.dim_scales.empty() ? nullptr : dim_scales.data_handle();
  }
};

struct found_t {
  std::vector<uint32_t> neighbors;
  std::vector<float> distances;
};

/**
 * An FP16 index of rows near a 12-dimensional subspace, so that the graph search reaches a high
 * recall at any width, with dimensions of different magnitudes.
 */
class quantized_traversal {
 public:
  /** `constant_norm` scales every row to norm 1. */
  quantized_traversal(int64_t dim,
                      bool constant_norm,
                      distance::DistanceType metric = distance::DistanceType::L2Expanded)
    : dim(dim)
  {
    constexpr int64_t latent = 12;
    std::mt19937 gen(99);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> log_magnitude(-1.5f, 1.5f);
    std::vector<float> basis(dim * latent);
    for (int64_t d = 0; d < dim; d++) {
      const float magnitude = std::exp2(log_magnitude(gen));
      for (int64_t l = 0; l < latent; l++) {
        basis[d * latent + l] = normal(gen) * magnitude / std::sqrt(static_cast<float>(dim));
      }
    }
    auto fill = [&](std::vector<half>& halves, std::vector<float>& floats, int64_t n, bool unit) {
      halves.resize(n * dim);
      floats.resize(n * dim);
      for (int64_t i = 0; i < n; i++) {
        float z[latent];
        for (float& x : z) {
          x = normal(gen);
        }
        double norm2 = 0;
        for (int64_t d = 0; d < dim; d++) {
          float x = 0;
          for (int64_t l = 0; l < latent; l++) {
            x += basis[d * latent + l] * z[l];
          }
          floats[i * dim + d] = x;
          norm2 += x * x;
        }
        for (int64_t d = 0; d < dim; d++) {
          float& x            = floats[i * dim + d];
          halves[i * dim + d] = __float2half(unit ? x / static_cast<float>(std::sqrt(norm2)) : x);
          x                   = __half2float(halves[i * dim + d]);
        }
      }
    };
    fill(half_rows, rows, n_rows, constant_norm);
    fill(half_queries, queries, n_queries, false);
    build(metric);
  }

  /** An index of the given rows and queries. */
  quantized_traversal(int64_t dim, std::vector<float> const& r, std::vector<float> const& q)
    : dim(dim), rows(r), queries(q)
  {
    for (float& x : rows) {
      half_rows.push_back(__float2half(x));
      x = __half2float(half_rows.back());
    }
    for (float& x : queries) {
      half_queries.push_back(__float2half(x));
      x = __half2float(half_queries.back());
    }
    build(distance::DistanceType::L2Expanded);
  }

  host_codes int8_codes(bool per_row, bool constant_norm, bool per_dim, int64_t code_dims = 0) const
  {
    if (code_dims == 0) { code_dims = dim; }
    host_codes c;
    c.kind      = traversal_codes::INT8;
    c.row_bytes = static_cast<uint32_t>((code_dims + 7) / 8 * 8);
    c.flags     = constant_norm ? kTraversalInt8ConstantNorm : 0u;
    if (per_dim) {
      c.dim_scales.assign(dim, 0.0f);
      for (int64_t i = 0; i < n_rows * dim; i++) {
        c.dim_scales[i % dim] = std::max(c.dim_scales[i % dim], std::abs(rows[i]));
      }
    }
    auto dim_scale = [&](int64_t d) { return per_dim ? c.dim_scales[d] : 1.0f; };
    float max_abs  = 0;
    std::vector<float> row_max(n_rows, 0.0f);
    for (int64_t i = 0; i < n_rows; i++) {
      for (int64_t d = 0; d < code_dims; d++) {
        row_max[i] = std::max(row_max[i], std::abs(rows[i * dim + d]) / dim_scale(d));
      }
      max_abs = std::max(max_abs, row_max[i]);
    }
    // With row scales, the scale of the index is an arbitrary factor.
    c.scale = per_row ? 0.25f : max_abs / 127.0f;
    if (per_row) {
      for (float m : row_max) {
        c.row_scales.push_back(m / 127.0f / c.scale);
      }
    }
    c.bytes.assign(n_rows * c.row_bytes, 0);
    c.decoded.assign(n_rows * dim, 0.0f);
    for (int64_t i = 0; i < n_rows; i++) {
      const float s = c.scale * (per_row ? c.row_scales[i] : 1.0f);
      for (int64_t d = 0; d < code_dims; d++) {
        const float code             = std::nearbyint(rows[i * dim + d] / dim_scale(d) / s);
        const auto byte              = static_cast<int8_t>(std::clamp(code, -127.0f, 127.0f));
        c.bytes[i * c.row_bytes + d] = static_cast<uint8_t>(byte);
        c.decoded[i * dim + d]       = byte * s * dim_scale(d);
      }
    }
    return c;
  }

  host_codes fp8_codes(bool per_row) const
  {
    host_codes c;
    c.kind      = traversal_codes::FP8_E4M3;
    c.row_bytes = static_cast<uint32_t>((dim + 15) / 16 * 16);
    c.scale     = 0.01f;
    c.bytes.assign(n_rows * c.row_bytes, 0);
    c.decoded.assign(n_rows * dim, 0.0f);
    for (int64_t i = 0; i < n_rows; i++) {
      if (per_row) { c.row_scales.push_back(i % 2 == 0 ? 0.75f : 1.5f); }
      const float s = c.scale * (per_row ? c.row_scales[i] : 1.0f);
      for (int64_t d = 0; d < dim; d++) {
        const uint8_t code           = e4m3_code(rows[i * dim + d] / s);
        c.bytes[i * c.row_bytes + d] = code;
        c.decoded[i * dim + d]       = e4m3_value(code) * s;
      }
    }
    return c;
  }

  host_codes nvfp4_codes() const
  {
    host_codes c;
    const int64_t blocks = (dim + 15) / 16;
    c.kind               = traversal_codes::NVFP4;
    c.row_bytes          = static_cast<uint32_t>((9 * blocks + 7) / 8 * 8);
    c.scale              = 0.01f;
    c.bytes.assign(n_rows * c.row_bytes, 0);
    c.decoded.assign(n_rows * dim, 0.0f);
    for (int64_t i = 0; i < n_rows; i++) {
      uint8_t* row = c.bytes.data() + i * c.row_bytes;
      for (int64_t b = 0; b < blocks; b++) {
        const int64_t end = std::min(dim, 16 * (b + 1));
        float max_abs     = 0;
        for (int64_t d = 16 * b; d < end; d++) {
          max_abs = std::max(max_abs, std::abs(rows[i * dim + d]));
        }
        const uint8_t block_code = std::max<uint8_t>(e4m3_code(max_abs / 6.0f / c.scale), 1);
        const float s            = e4m3_value(block_code) * c.scale;
        row[8 * blocks + b]      = block_code;
        for (int64_t d = 16 * b; d < end; d++) {
          const uint32_t code = e2m1_code(rows[i * dim + d] / s);
          row[d / 2] |= static_cast<uint8_t>(code << (4 * (d % 2)));
          c.decoded[i * dim + d] = ((code & 8u) ? -1.0f : 1.0f) * e2m1_magnitude[code & 7u] * s;
        }
      }
    }
    return c;
  }

  search_params params(search_algo algo, uint32_t team_size = 0) const
  {
    search_params p;
    p.algo       = algo;
    p.itopk_size = 128;
    p.team_size  = team_size;
    return p;
  }

  found_t search(search_params const& p,
                 filtering::base_filter const& filter = filtering::none_sample_filter{}) const
  {
    auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
    cagra::search(res,
                  p,
                  *index,
                  raft::make_const_mdspan(device_queries->view()),
                  neighbors.view(),
                  distances.view(),
                  filter);
    return to_host(neighbors, distances);
  }

  found_t to_host(raft::device_matrix<uint32_t, int64_t> const& neighbors,
                  raft::device_matrix<float, int64_t> const& distances) const
  {
    found_t found{std::vector<uint32_t>(n_queries * k), std::vector<float>(n_queries * k)};
    auto stream = raft::resource::get_cuda_stream(res);
    raft::copy(found.neighbors.data(), neighbors.data_handle(), found.neighbors.size(), stream);
    raft::copy(found.distances.data(), distances.data_handle(), found.distances.size(), stream);
    raft::resource::sync_stream(res);
    return found;
  }

  /**
   * The distance of query `q` to every row as the codes define it. `search_params::traversal`: INT8
   * quantizes the query as well, and drops |x|^2 when the rows have one norm.
   */
  std::vector<double> code_distances(host_codes const& c, int64_t q) const
  {
    const float* query = queries.data() + q * dim;
    std::vector<double> out(n_rows);
    if (c.kind != traversal_codes::INT8) {
      for (int64_t i = 0; i < n_rows; i++) {
        for (int64_t d = 0; d < dim; d++) {
          const double diff = double(query[d]) - c.decoded[i * dim + d];
          out[i] += diff * diff;
        }
      }
      return out;
    }
    // Decoded rows hold the dimension scales, so the quantized query is divided by them.
    auto dim_scale = [&](int64_t d) { return c.dim_scales.empty() ? 1.0f : c.dim_scales[d]; };
    float max_abs  = 0;
    double q_norm2 = 0;
    for (int64_t d = 0; d < dim; d++) {
      max_abs = std::max(max_abs, std::abs(query[d] * dim_scale(d)));
      q_norm2 += double(query[d]) * query[d];
    }
    const float q_scale = max_abs / 127.0f;
    std::vector<double> quantized(dim);
    for (int64_t d = 0; d < dim; d++) {
      quantized[d] = double(std::nearbyint(query[d] * dim_scale(d) * (127.0f / max_abs))) *
                     q_scale / dim_scale(d);
    }
    const bool constant_norm = (c.flags & kTraversalInt8ConstantNorm) != 0;
    for (int64_t i = 0; i < n_rows; i++) {
      double dot = 0, norm2 = 0;
      for (int64_t d = 0; d < dim; d++) {
        const double x = c.decoded[i * dim + d];
        dot += x * quantized[d];
        norm2 += x * x;
      }
      out[i] = (constant_norm ? 0.0 : norm2) - 2.0 * dot + q_norm2;
    }
    return out;
  }

  /**
   * Expects every returned distance to be the one the codes define, and the returned rows to be
   * the nearest by that distance among the rows that pass.
   */
  template <typename Passes>
  void expect_matches_codes(found_t const& found, host_codes const& c, Passes passes) const
  {
    int64_t hits = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      const auto expected = code_distances(c, q);
      double scale        = 0;  // of the distances of this query, for the tolerance
      for (double d : expected) {
        scale = std::max(scale, std::abs(d));
      }
      std::vector<std::pair<double, uint32_t>> ranked;
      for (int64_t i = 0; i < n_rows; i++) {
        if (passes(i)) { ranked.emplace_back(expected[i], static_cast<uint32_t>(i)); }
      }
      std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end());
      std::set<uint32_t> truth;
      for (int64_t i = 0; i < k; i++) {
        truth.insert(ranked[i].second);
      }
      for (int64_t i = 0; i < k; i++) {
        const uint32_t row = found.neighbors[q * k + i];
        ASSERT_LT(row, n_rows) << "query " << q << " position " << i;
        ASSERT_TRUE(passes(row)) << "query " << q << " returned row " << row;
        ASSERT_NEAR(found.distances[q * k + i], expected[row], max_rel_diff * scale)
          << "query " << q << " row " << row;
        hits += truth.count(row);
      }
    }
    EXPECT_GE(static_cast<double>(hits) / static_cast<double>(n_queries * k), min_recall);
  }

  void expect_matches_codes(found_t const& found, host_codes const& c) const
  {
    expect_matches_codes(found, c, [](int64_t) { return true; });
  }

  void build(distance::DistanceType metric)
  {
    auto stream = raft::resource::get_cuda_stream(res);
    device_rows.emplace(raft::make_device_matrix<half, int64_t>(res, n_rows, dim));
    device_queries.emplace(raft::make_device_matrix<half, int64_t>(res, n_queries, dim));
    raft::copy(device_rows->data_handle(), half_rows.data(), half_rows.size(), stream);
    raft::copy(device_queries->data_handle(), half_queries.data(), half_queries.size(), stream);
    cagra::index_params index_params;
    index_params.metric                    = metric;
    index_params.graph_degree              = 32;
    index_params.intermediate_graph_degree = 64;
    index_params.graph_build_params =
      cagra::graph_build_params::nn_descent_params(index_params.intermediate_graph_degree);
    padded.emplace(res, raft::make_const_mdspan(device_rows->view()));
    index.emplace(cagra::build(res, index_params, padded->view));
    raft::resource::sync_stream(res);
  }

  const int64_t dim;
  raft::resources res;
  std::vector<half> half_rows, half_queries;
  std::vector<float> rows, queries;
  std::optional<raft::device_matrix<half, int64_t>> device_rows, device_queries;
  std::optional<cuvs::neighbors::test::padded_device_matrix_for_cagra<half>> padded;
  std::optional<cagra::index<half, uint32_t>> index;
};

struct shape_t {
  int64_t dim;
  uint32_t team_size;
};

// Widths that are and are not a multiple of 16 and of 8, for each block dimension (128, 256, 512)
// and team size (8, 16, 32).
class CagraQuantizedTraversalTest : public ::testing::TestWithParam<shape_t> {};

TEST_P(CagraQuantizedTraversalTest, DistancesAndNeighborsComeFromTheCodes)
{
  const auto [dim, team_size] = GetParam();
  quantized_traversal plain(dim, false);
  quantized_traversal unit(dim, true);
  const std::vector<std::pair<std::string, std::pair<quantized_traversal*, host_codes>>> cases = {
    {"FP8", {&plain, plain.fp8_codes(false)}},
    {"FP8 with row scales", {&plain, plain.fp8_codes(true)}},
    {"NVFP4", {&plain, plain.nvfp4_codes()}},
    {"INT8", {&plain, plain.int8_codes(false, false, false)}},
    {"INT8 with row scales", {&plain, plain.int8_codes(true, false, false)}},
    {"INT8 with constant norm", {&unit, unit.int8_codes(false, true, false)}},
    {"INT8 with constant norm and dimension scales", {&unit, unit.int8_codes(false, true, true)}},
  };
  for (auto const& [name, fixture_and_codes] : cases) {
    auto const& [fixture, codes] = fixture_and_codes;
    const device_codes on_device(fixture->res, codes);
    for (auto algo : {search_algo::SINGLE_CTA, search_algo::MULTI_CTA, search_algo::MULTI_KERNEL}) {
      SCOPED_TRACE(name + ", algo " + std::to_string(static_cast<int>(algo)));
      auto params = fixture->params(algo, team_size);
      on_device.select(params, codes);
      fixture->expect_matches_codes(fixture->search(params), codes);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Shapes,
                         CagraQuantizedTraversalTest,
                         ::testing::Values(shape_t{20, 0},
                                           shape_t{100, 0},
                                           shape_t{104, 32},
                                           shape_t{256, 0},
                                           shape_t{500, 0}));

// PASSING_TWO_HOP and SCORE_ALL of a filter that passes half of the rows.
TEST(CagraQuantizedTraversal, FilteredSearch)
{
  quantized_traversal f(104, false);
  const auto codes = f.int8_codes(false, false, false);
  const device_codes on_device(f.res, codes);
  std::vector<uint32_t> words((n_rows + 31) / 32, 0x55555555u);
  auto bits = raft::make_device_vector<uint32_t, int64_t>(f.res, words.size());
  raft::copy(
    bits.data_handle(), words.data(), words.size(), raft::resource::get_cuda_stream(f.res));
  filtering::bitset_filter<uint32_t, int64_t> filter(
    cuvs::core::bitset_view<uint32_t, int64_t>(bits.data_handle(), n_rows));
  for (auto mode : {filter_expansion_mode::SCORE_ALL, filter_expansion_mode::PASSING_TWO_HOP}) {
    SCOPED_TRACE("mode " + std::to_string(static_cast<int>(mode)));
    auto params             = f.params(search_algo::MULTI_CTA);
    params.itopk_size       = 256;
    params.filter_expansion = mode;
    on_device.select(params, codes);
    f.expect_matches_codes(
      f.search(params, filter), codes, [](int64_t row) { return row % 2 == 0; });
  }
}

// With select_topk = false, the result slots have the distances to the codes too, and so have the
// rows of a search with min_k.
TEST(CagraQuantizedTraversal, AllSlotsHaveTheDistancesToTheCodes)
{
  constexpr int64_t width = 1024;
  quantized_traversal f(104, false);
  // Every sixteenth row passes, fewer rows than slots.
  std::vector<uint32_t> words((n_rows + 31) / 32, 0x00010001u);
  auto passes = [](int64_t row) { return row % 16 == 0; };
  auto bits   = raft::make_device_vector<uint32_t, int64_t>(f.res, words.size());
  auto stream = raft::resource::get_cuda_stream(f.res);
  raft::copy(bits.data_handle(), words.data(), words.size(), stream);
  filtering::bitset_filter<uint32_t, int64_t> filter(
    cuvs::core::bitset_view<uint32_t, int64_t>(bits.data_handle(), n_rows));
  auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(f.res, n_queries, width);
  auto distances = raft::make_device_matrix<float, int64_t>(f.res, n_queries, width);
  auto run       = [&](host_codes const& codes, bool min_k) {
    SCOPED_TRACE("codes " + std::to_string(static_cast<int>(codes.kind)) +
                 (min_k ? ", min_k" : ""));
    const device_codes on_device(f.res, codes);
    auto params             = f.params(search_algo::MULTI_CTA);
    params.itopk_size       = width;
    params.filter_expansion = filter_expansion_mode::PASSING_TWO_HOP;
    params.select_topk      = min_k;
    params.min_k            = min_k ? width : 0;
    on_device.select(params, codes);
    cagra::search(f.res,
                  params,
                  *f.index,
                  raft::make_const_mdspan(f.device_queries->view()),
                  neighbors.view(),
                  distances.view(),
                  filter);
    std::vector<uint32_t> ids(n_queries * width);
    std::vector<float> found(n_queries * width);
    raft::copy(ids.data(), neighbors.data_handle(), ids.size(), stream);
    raft::copy(found.data(), distances.data_handle(), found.size(), stream);
    raft::resource::sync_stream(f.res);

    // The nearest k rows of the slots, by the returned distances.
    found_t nearest;
    for (int64_t q = 0; q < n_queries; q++) {
      std::vector<std::pair<float, uint32_t>> slots;
      std::set<uint32_t> rows;
      for (int64_t i = q * width; i < (q + 1) * width; i++) {
        if (ids[i] == 0xffffffffu) { continue; }
        slots.emplace_back(found[i], ids[i]);
        ASSERT_TRUE(rows.insert(ids[i]).second) << "query " << q << " returned a row twice";
      }
      ASSERT_GE(slots.size(), k) << "query " << q;
      ASSERT_LT(slots.size(), width) << "query " << q;
      std::sort(slots.begin(), slots.end());
      for (int64_t i = 0; i < k; i++) {
        nearest.distances.push_back(slots[i].first);
        nearest.neighbors.push_back(slots[i].second);
      }
    }
    f.expect_matches_codes(nearest, codes, passes);
  };
  for (auto const& codes :
       {f.fp8_codes(false), f.nvfp4_codes(), f.int8_codes(false, false, false)}) {
    run(codes, false);
    run(codes, true);
  }
}

// Inner product as L2: each row gets one more dimension that makes the norms equal, and each query
// a zero. The INT8 codes cover only the original dimensions, and the order is that of the inner
// product.
TEST(CagraQuantizedTraversal, Int8CodesOfTheLeadingDimensions)
{
  constexpr int64_t dim = 96, augmented = dim + 1;
  quantized_traversal source(dim, false);
  std::vector<float> rows(n_rows * augmented), queries(n_queries * augmented, 0.0f);
  std::vector<double> norm2(n_rows, 0.0);
  for (int64_t i = 0; i < n_rows * dim; i++) {
    norm2[i / dim] += double(source.rows[i]) * source.rows[i];
  }
  const double max_norm2 = *std::max_element(norm2.begin(), norm2.end());
  for (int64_t i = 0; i < n_rows; i++) {
    std::copy_n(source.rows.data() + i * dim, dim, rows.data() + i * augmented);
    rows[i * augmented + dim] = static_cast<float>(std::sqrt(max_norm2 - norm2[i]));
  }
  for (int64_t q = 0; q < n_queries; q++) {
    std::copy_n(source.queries.data() + q * dim, dim, queries.data() + q * augmented);
  }
  quantized_traversal f(augmented, rows, queries);
  const auto codes = f.int8_codes(false, true, false, dim);
  ASSERT_EQ(codes.row_bytes, dim);
  const device_codes on_device(f.res, codes);
  auto params = f.params(search_algo::MULTI_CTA);
  on_device.select(params, codes);
  f.expect_matches_codes(f.search(params), codes);
}

// The persistent runner is reused only for the same codes. The searches differ in the codes and
// their options alone, so the rest of the runner's key is equal.
TEST(CagraQuantizedTraversal, PersistentRunnerFollowsTheCodes)
{
  quantized_traversal f(104, true);
  const auto plain         = f.int8_codes(false, false, false);
  const auto constant_norm = f.int8_codes(false, true, false);
  auto rescaled            = plain;
  rescaled.scale *= 2.0f;
  const device_codes on_device(f.res, plain);

  std::vector<search_params> params(4, f.params(search_algo::SINGLE_CTA));
  on_device.select(params[1], plain);
  on_device.select(params[2], constant_norm);
  on_device.select(params[3], rescaled);

  // Results of the standard kernel. These searches also place the descriptors on the device, so
  // that the persistent searches below follow each other without a wait that would let a runner
  // expire.
  std::vector<found_t> expected;
  std::vector<raft::device_matrix<uint32_t, int64_t>> neighbors;
  std::vector<raft::device_matrix<float, int64_t>> distances;
  for (auto& p : params) {
    expected.push_back(f.search(p));
    neighbors.push_back(raft::make_device_matrix<uint32_t, int64_t>(f.res, n_queries, k));
    distances.push_back(raft::make_device_matrix<float, int64_t>(f.res, n_queries, k));
    p.persistent              = true;
    p.persistent_lifetime     = 2.0f;
    p.persistent_device_usage = 0.5f;
  }
  for (size_t i = 0; i < params.size(); i++) {
    cagra::search(f.res,
                  params[i],
                  *f.index,
                  raft::make_const_mdspan(f.device_queries->view()),
                  neighbors[i].view(),
                  distances[i].view());
  }
  for (size_t i = 0; i < params.size(); i++) {
    SCOPED_TRACE("search " + std::to_string(i));
    const auto found = f.to_host(neighbors[i], distances[i]);
    for (int64_t q = 0; q < n_queries; q++) {
      const float want = expected[i].distances[q * k];
      EXPECT_NEAR(found.distances[q * k], want, 1e-3 * std::abs(want)) << "query " << q;
    }
  }
}

TEST(CagraQuantizedTraversal, RejectsInvalidCodes)
{
  quantized_traversal f(104, true);
  const auto codes = f.int8_codes(false, true, true);
  const device_codes on_device(f.res, codes);
  auto valid = f.params(search_algo::SINGLE_CTA);
  on_device.select(valid, codes);
  EXPECT_NO_THROW(f.search(valid));

  // The |x|^2 term of INT8 does not include the dimension scales.
  auto params            = valid;
  params.traversal_flags = 0;
  EXPECT_THROW(f.search(params), raft::logic_error);
  params           = valid;
  params.traversal = traversal_codes::FP8_E4M3;  // has no dimension scales
  EXPECT_THROW(f.search(params), raft::logic_error);
  params                = valid;
  params.traversal_data = nullptr;
  EXPECT_THROW(f.search(params), raft::logic_error);
  params                = valid;
  params.traversal_data = static_cast<const uint8_t*>(params.traversal_data) + 8;
  EXPECT_THROW(f.search(params), raft::logic_error);
  params                     = valid;
  params.traversal_row_bytes = 100;
  EXPECT_THROW(f.search(params), raft::logic_error);
  params                      = valid;
  params.traversal_flags      = 0;
  params.traversal_dim_scales = nullptr;
  params.traversal_row_bytes  = 96;  // all dimensions are needed for |x|^2
  EXPECT_THROW(f.search(params), raft::logic_error);
  params                 = valid;
  params.traversal_scale = 0.0f;
  EXPECT_THROW(f.search(params), raft::logic_error);
  params           = valid;
  params.team_size = 4;
  EXPECT_THROW(f.search(params), raft::logic_error);
  params           = valid;
  params.traversal = static_cast<traversal_codes>(4);
  EXPECT_THROW(f.search(params), raft::logic_error);
}

TEST(CagraQuantizedTraversal, RejectsOtherMetrics)
{
  quantized_traversal f(104, true, distance::DistanceType::InnerProduct);
  const auto codes = f.int8_codes(false, true, false);
  const device_codes on_device(f.res, codes);
  auto params = f.params(search_algo::SINGLE_CTA);
  on_device.select(params, codes);
  EXPECT_THROW(f.search(params), raft::logic_error);
}

// Searches that would ignore the codes, or read the codes of one dataset for several, must fail.
TEST(CagraQuantizedTraversal, RejectsUnsupportedIndexes)
{
  quantized_traversal f(104, true);
  const auto codes = f.int8_codes(false, true, false);
  const device_codes on_device(f.res, codes);
  auto with_codes         = f.params(search_algo::SINGLE_CTA);
  const auto without      = with_codes;
  const auto device_query = raft::make_const_mdspan(f.device_queries->view());
  on_device.select(with_codes, codes);
  auto neighbors  = raft::make_device_matrix<uint32_t, int64_t>(f.res, n_queries, k);
  auto distances  = raft::make_device_matrix<float, int64_t>(f.res, n_queries, k);
  auto partitions = raft::make_device_matrix<uint32_t, int64_t>(f.res, n_queries, k);

  auto multi_partition = [&](search_params const& p) {
    const std::vector<const cagra::index<half, uint32_t>*> indexes{&*f.index, &*f.index};
    cagra::search(
      f.res, p, indexes, device_query, partitions.view(), neighbors.view(), distances.view());
  };
  EXPECT_NO_THROW(multi_partition(without));
  EXPECT_THROW(multi_partition(with_codes), raft::logic_error);

  auto composite = [&](search_params const& p, int children) {
    std::vector<cagra::device_padded_index<half, uint32_t>*> indexes(children, &*f.index);
    composite::composite_index<half, uint32_t, uint32_t>(indexes).search(
      f.res, p, device_query, neighbors.view(), distances.view());
  };
  EXPECT_NO_THROW(composite(with_codes, 1));
  EXPECT_NO_THROW(composite(without, 2));
  EXPECT_THROW(composite(with_codes, 2), raft::logic_error);

  // An FP32 index, uncompressed and with VPQ compression.
  auto rows   = raft::make_device_matrix<float, int64_t>(f.res, n_rows, f.dim);
  auto q32    = raft::make_device_matrix<float, int64_t>(f.res, n_queries, f.dim);
  auto stream = raft::resource::get_cuda_stream(f.res);
  raft::copy(rows.data_handle(), f.rows.data(), f.rows.size(), stream);
  raft::copy(q32.data_handle(), f.queries.data(), f.queries.size(), stream);
  cuvs::neighbors::test::padded_device_matrix_for_cagra<float> padded(
    f.res, raft::make_const_mdspan(rows.view()));
  cagra::index_params index_params;
  index_params.graph_degree              = 32;
  index_params.intermediate_graph_degree = 64;
  index_params.graph_build_params =
    cagra::graph_build_params::nn_descent_params(index_params.intermediate_graph_degree);
  auto index       = cagra::build(f.res, index_params, padded.view);
  auto search_fp32 = [&](auto const& idx, search_params const& p) {
    cagra::search(
      f.res, p, idx, raft::make_const_mdspan(q32.view()), neighbors.view(), distances.view());
  };
  EXPECT_NO_THROW(search_fp32(index, without));
  EXPECT_THROW(search_fp32(index, with_codes), raft::logic_error);

  auto vpq = cuvs::preprocessing::quantize::pq::make_vpq_dataset(
    f.res, cuvs::neighbors::vpq_params{}, padded.view);
  auto vpq_index = cagra::update_dataset(f.res, std::move(index), std::as_const(vpq).view());
  EXPECT_NO_THROW(search_fp32(vpq_index, without));
  EXPECT_THROW(search_fp32(vpq_index, with_codes), raft::logic_error);
}

}  // namespace
}  // namespace cuvs::neighbors::cagra
