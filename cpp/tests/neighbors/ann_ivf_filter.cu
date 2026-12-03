/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/neighbors/refine.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <ostream>
#include <random>
#include <set>
#include <string>
#include <variant>
#include <vector>

/*
 * Searches that cannot fill all k slots: the filter passes too few rows, or the probed lists are
 * too short. An empty slot must have the out-of-bounds index and the worst distance of the metric.
 */
namespace cuvs::neighbors {
namespace {

using distance::DistanceType;

constexpr int64_t kRows       = 2000;
constexpr int64_t kDim        = 16;
constexpr int64_t kMaxQueries = 50;
constexpr uint32_t kLists     = 64;
constexpr int64_t kEmpty      = std::numeric_limits<int64_t>::max();
constexpr float kInfinity     = std::numeric_limits<float>::infinity();

struct result {
  std::vector<int64_t> ids;
  std::vector<float> distances;
};

/** The ids of the rows that pass the filter, in ascending order. */
auto random_rows(int64_t n, uint32_t seed) -> std::vector<int64_t>
{
  std::vector<int64_t> rows(kRows);
  std::iota(rows.begin(), rows.end(), int64_t{0});
  std::shuffle(rows.begin(), rows.end(), std::mt19937(seed));
  rows.resize(n);
  std::sort(rows.begin(), rows.end());
  return rows;
}

class ivf_empty_slots {
 public:
  ivf_empty_slots(bool use_pq, DistanceType metric, float scale = 1.0f)
    : metric_(metric),
      data_(raft::make_host_matrix<float, int64_t>(kRows, kDim)),
      queries_(raft::make_host_matrix<float, int64_t>(kMaxQueries, kDim)),
      data_dev_(raft::make_device_matrix<float, int64_t>(handle_, kRows, kDim)),
      queries_dev_(raft::make_device_matrix<float, int64_t>(handle_, kMaxQueries, kDim))
  {
    std::mt19937 rng(42);
    std::normal_distribution<float> normal(0.0f, scale);
    std::generate_n(data_.data_handle(), data_.size(), [&] { return normal(rng); });
    std::generate_n(queries_.data_handle(), queries_.size(), [&] { return normal(rng); });
    raft::copy(handle_, data_dev_.view(), raft::make_const_mdspan(data_.view()));
    raft::copy(handle_, queries_dev_.view(), raft::make_const_mdspan(queries_.view()));
    if (use_pq) {
      ivf_pq::index_params params;
      params.metric  = metric;
      params.n_lists = kLists;
      params.pq_dim  = kDim;
      index_.emplace<ivf_pq::index<int64_t>>(
        ivf_pq::build(handle_, params, raft::make_const_mdspan(data_dev_.view())));
    } else {
      ivf_flat::index_params params;
      params.metric  = metric;
      params.n_lists = kLists;
      index_.emplace<ivf_flat::index<float, int64_t>>(
        ivf_flat::build(handle_, params, raft::make_const_mdspan(data_dev_.view())));
    }
  }

  auto search(int64_t n_queries,
              int64_t k,
              uint32_t n_probes,
              const std::optional<std::vector<int64_t>>& passing = std::nullopt,
              cudaDataType_t pq_dtype                            = CUDA_R_32F,
              cudaDataType_t pq_lut_dtype                        = CUDA_R_32F) -> result
  {
    if (!passing.has_value()) {
      return search_impl(
        n_queries, k, n_probes, filtering::none_sample_filter{}, pq_dtype, pq_lut_dtype);
    }
    std::vector<int64_t> removed;
    for (int64_t row = 0; row < kRows; row++) {
      if (!std::binary_search(passing->begin(), passing->end(), row)) { removed.push_back(row); }
    }
    auto removed_dev = raft::make_device_vector<int64_t, int64_t>(handle_, removed.size());
    raft::copy(handle_,
               removed_dev.view(),
               raft::make_host_vector_view<const int64_t>(removed.data(), int64_t(removed.size())));
    cuvs::core::bitset<uint32_t, int64_t> bitset(
      handle_, raft::make_const_mdspan(removed_dev.view()), kRows);
    return search_impl(n_queries,
                       k,
                       n_probes,
                       filtering::bitset_filter<uint32_t, int64_t>(bitset.view()),
                       pq_dtype,
                       pq_lut_dtype);
  }

  auto refine(int64_t n_queries, const result& candidates, int64_t k, bool on_device) -> result
  {
    const int64_t n_candidates = candidates.ids.size() / n_queries;
    auto candidates_view       = raft::make_host_matrix_view<const int64_t, int64_t>(
      candidates.ids.data(), n_queries, n_candidates);
    result out{std::vector<int64_t>(n_queries * k, -7), std::vector<float>(n_queries * k)};
    if (!on_device) {
      neighbors::refine(
        handle_,
        raft::make_const_mdspan(data_.view()),
        raft::make_host_matrix_view<const float, int64_t>(queries_.data_handle(), n_queries, kDim),
        candidates_view,
        raft::make_host_matrix_view<int64_t, int64_t>(out.ids.data(), n_queries, k),
        raft::make_host_matrix_view<float, int64_t>(out.distances.data(), n_queries, k),
        metric_);
      return out;
    }
    auto candidates_dev =
      raft::make_device_matrix<int64_t, int64_t>(handle_, n_queries, n_candidates);
    raft::copy(handle_, candidates_dev.view(), candidates_view);
    auto ids       = raft::make_device_matrix<int64_t, int64_t>(handle_, n_queries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(handle_, n_queries, k);
    neighbors::refine(handle_,
                      raft::make_const_mdspan(data_dev_.view()),
                      queries_view(n_queries),
                      raft::make_const_mdspan(candidates_dev.view()),
                      ids.view(),
                      distances.view(),
                      metric_);
    return to_host(ids, distances);
  }

  /** The exact distances between a query and the given rows, best first. */
  auto exact_distances(int64_t query, const std::set<int64_t>& rows) const -> std::vector<float>
  {
    std::vector<float> out;
    for (auto row : rows) {
      out.push_back(exact_distance(query, row));
    }
    std::sort(out.begin(), out.end());
    if (metric_ == DistanceType::InnerProduct) { std::reverse(out.begin(), out.end()); }
    return out;
  }

  auto exact_distance(int64_t query, int64_t row) const -> float
  {
    double l2 = 0, dot = 0, norm_q = 0, norm_r = 0;
    for (int64_t d = 0; d < kDim; d++) {
      const double q = queries_(query, d), r = data_(row, d);
      l2 += (q - r) * (q - r);
      dot += q * r;
      norm_q += q * q;
      norm_r += r * r;
    }
    switch (metric_) {
      case DistanceType::InnerProduct: return dot;
      case DistanceType::CosineExpanded: return 1.0 - dot / std::sqrt(norm_q * norm_r);
      case DistanceType::L2SqrtExpanded: return std::sqrt(l2);
      default: return l2;
    }
  }

  auto empty_distance() const -> float
  {
    return metric_ == DistanceType::InnerProduct ? -kInfinity : kInfinity;
  }

  /** Check the empty slots and that the others have distinct rows that may be returned. */
  void check_slots(const result& r,
                   int64_t n_queries,
                   const std::vector<std::set<int64_t>>& allowed,
                   std::vector<std::set<int64_t>>& found) const
  {
    const int64_t k = r.ids.size() / n_queries;
    found.assign(n_queries, {});
    for (int64_t i = 0; i < n_queries * k; i++) {
      const int64_t q = i / k;
      if (r.ids[i] == kEmpty) {
        ASSERT_EQ(r.distances[i], empty_distance()) << "query " << q << ", slot " << i % k;
      } else {
        ASSERT_TRUE(std::isfinite(r.distances[i]))
          << "query " << q << ", slot " << i % k << ", id " << r.ids[i];
        ASSERT_EQ(allowed[q].count(r.ids[i]), 1)
          << "query " << q << ", slot " << i % k << ", id " << r.ids[i];
        ASSERT_TRUE(found[q].insert(r.ids[i]).second)
          << "query " << q << ", slot " << i % k << ": repeated id " << r.ids[i];
      }
    }
  }

  /** Check that the returned distances are the best of the given exact ones. */
  static void check_distances(std::vector<float> actual, const std::vector<float>& expected)
  {
    ASSERT_LE(actual.size(), expected.size());
    std::sort(actual.begin(), actual.end());
    std::vector<float> best(expected.begin(), expected.begin() + actual.size());
    std::sort(best.begin(), best.end());
    for (size_t i = 0; i < best.size(); i++) {
      ASSERT_NEAR(actual[i], best[i], 1e-4 * (1.0 + std::abs(best[i])));
    }
  }

  /** The rows of the lists that a search visits. */
  auto probed_rows(int64_t n_queries, uint32_t n_probes) -> std::vector<std::set<int64_t>>
  {
    std::vector<std::set<int64_t>> out(n_queries);
    if (n_probes >= kLists) {
      for (auto& rows : out) {
        for (int64_t row = 0; row < kRows; row++) {
          rows.insert(row);
        }
      }
      return out;
    }
    constexpr int64_t kMaxProbedRows = 256;
    auto r                           = search(n_queries, kMaxProbedRows, n_probes);
    for (int64_t i = 0; i < n_queries * kMaxProbedRows; i++) {
      if (std::isfinite(r.distances[i])) { out[i / kMaxProbedRows].insert(r.ids[i]); }
    }
    for (auto& rows : out) {
      EXPECT_LT(rows.size(), kMaxProbedRows) << "the test needs shorter lists";
    }
    return out;
  }

 private:
  template <typename FilterT>
  auto search_impl(int64_t n_queries,
                   int64_t k,
                   uint32_t n_probes,
                   const FilterT& filter,
                   cudaDataType_t pq_dtype,
                   cudaDataType_t pq_lut_dtype) -> result
  {
    auto ids       = raft::make_device_matrix<int64_t, int64_t>(handle_, n_queries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(handle_, n_queries, k);
    if (auto* index = std::get_if<ivf_pq::index<int64_t>>(&index_)) {
      ivf_pq::search_params params;
      params.n_probes                = n_probes;
      params.lut_dtype               = pq_lut_dtype;
      params.internal_distance_dtype = pq_dtype;
      ivf_pq::search(
        handle_, params, *index, queries_view(n_queries), ids.view(), distances.view(), filter);
    } else {
      ivf_flat::search_params params;
      params.n_probes = n_probes;
      ivf_flat::search(handle_,
                       params,
                       std::get<ivf_flat::index<float, int64_t>>(index_),
                       queries_view(n_queries),
                       ids.view(),
                       distances.view(),
                       filter);
    }
    return to_host(ids, distances);
  }

  auto queries_view(int64_t n_queries) const -> raft::device_matrix_view<const float, int64_t>
  {
    return raft::make_device_matrix_view<const float, int64_t>(
      queries_dev_.data_handle(), n_queries, kDim);
  }

  auto to_host(const raft::device_matrix<int64_t, int64_t>& ids,
               const raft::device_matrix<float, int64_t>& distances) -> result
  {
    result out{std::vector<int64_t>(ids.size()), std::vector<float>(distances.size())};
    auto stream = raft::resource::get_cuda_stream(handle_);
    raft::update_host(out.ids.data(), ids.data_handle(), ids.size(), stream);
    raft::update_host(out.distances.data(), distances.data_handle(), distances.size(), stream);
    raft::resource::sync_stream(handle_);
    return out;
  }

  raft::resources handle_;
  DistanceType metric_;
  raft::host_matrix<float, int64_t> data_;
  raft::host_matrix<float, int64_t> queries_;
  raft::device_matrix<float, int64_t> data_dev_;
  raft::device_matrix<float, int64_t> queries_dev_;
  std::variant<std::monostate, ivf_flat::index<float, int64_t>, ivf_pq::index<int64_t>> index_;
};

struct filter_params {
  bool use_pq;
  DistanceType metric;
  // Up to 256 (IVF-Flat) or 128 (IVF-PQ) the scan kernel selects the top k, above that `select_k`.
  int64_t k;
};

auto operator<<(std::ostream& os, const filter_params& p) -> std::ostream&
{
  return os << (p.use_pq ? "ivf_pq" : "ivf_flat") << ", metric " << int(p.metric) << ", k " << p.k;
}

class IvfFilterEmptySlots : public ::testing::TestWithParam<filter_params> {
 protected:
  /** Run `check` for few and many queries, probes and passing rows. */
  template <typename FunctionT>
  void for_all_searches(FunctionT check)
  {
    const auto p = GetParam();
    ivf_empty_slots test(p.use_pq, p.metric);
    for (int64_t n_queries : {int64_t{1}, kMaxQueries}) {
      for (uint32_t n_probes : {3u, kLists}) {
        const auto probed = test.probed_rows(n_queries, n_probes);
        for (int64_t n_passing : {int64_t{0}, p.k / 2, p.k, p.k + 7, 3 * p.k}) {
          SCOPED_TRACE(::testing::Message() << "queries " << n_queries << ", probes " << n_probes
                                            << ", passing rows " << n_passing);
          const auto passing = random_rows(n_passing, 7);
          std::vector<std::set<int64_t>> allowed(n_queries);
          for (int64_t q = 0; q < n_queries; q++) {
            std::set_intersection(probed[q].begin(),
                                  probed[q].end(),
                                  passing.begin(),
                                  passing.end(),
                                  std::inserter(allowed[q], allowed[q].end()));
          }
          const auto r = test.search(n_queries, p.k, n_probes, passing);
          check(test, n_queries, r, allowed);
          if (HasFatalFailure()) { return; }
        }
      }
    }
  }
};

TEST_P(IvfFilterEmptySlots, Search)
{
  const auto p = GetParam();
  for_all_searches([&](ivf_empty_slots& test,
                       int64_t n_queries,
                       const result& r,
                       const std::vector<std::set<int64_t>>& allowed) {
    std::vector<std::set<int64_t>> found;
    ASSERT_NO_FATAL_FAILURE(test.check_slots(r, n_queries, allowed, found));
    for (int64_t q = 0; q < n_queries; q++) {
      // All rows that may be returned are there, as far as they fit.
      ASSERT_EQ(found[q].size(), std::min<size_t>(p.k, allowed[q].size())) << "query " << q;
      if (p.use_pq) { continue; }
      std::vector<float> distances;
      for (int64_t i = q * p.k; i < (q + 1) * p.k; i++) {
        if (r.ids[i] != kEmpty) { distances.push_back(r.distances[i]); }
      }
      ASSERT_NO_FATAL_FAILURE(test.check_distances(distances, test.exact_distances(q, allowed[q])))
        << "query " << q;
    }
  });
}

TEST_P(IvfFilterEmptySlots, Refine)
{
  const auto p            = GetParam();
  const int64_t k_refined = p.k / 2;
  for_all_searches([&](ivf_empty_slots& test,
                       int64_t n_queries,
                       const result& candidates,
                       const std::vector<std::set<int64_t>>& allowed) {
    for (bool on_device : {false, true}) {
      // Host refine does not compute the cosine distances of a small batch of queries.
      if (!on_device && p.metric == DistanceType::CosineExpanded) { continue; }
      SCOPED_TRACE(on_device ? "device refine" : "host refine");
      const auto r = test.refine(n_queries, candidates, k_refined, on_device);
      for (int64_t q = 0; q < n_queries; q++) {
        std::set<int64_t> candidate_rows;
        for (int64_t i = q * p.k; i < (q + 1) * p.k; i++) {
          if (allowed[q].count(candidates.ids[i]) > 0) { candidate_rows.insert(candidates.ids[i]); }
        }
        std::set<int64_t> found;
        std::vector<float> distances;
        for (int64_t i = q * k_refined; i < (q + 1) * k_refined; i++) {
          if (r.ids[i] == kEmpty) {
            if (on_device) { ASSERT_EQ(r.distances[i], test.empty_distance()); }
            continue;
          }
          ASSERT_EQ(allowed[q].count(r.ids[i]), 1) << "query " << q << ", id " << r.ids[i];
          ASSERT_TRUE(found.insert(r.ids[i]).second) << "query " << q << ", id " << r.ids[i];
          distances.push_back(r.distances[i]);
        }
        ASSERT_EQ(found.size(), std::min<size_t>(k_refined, allowed[q].size())) << "query " << q;
        ASSERT_NO_FATAL_FAILURE(
          test.check_distances(distances, test.exact_distances(q, candidate_rows)))
          << "query " << q;
      }
    }
  });
}

INSTANTIATE_TEST_SUITE_P(IvfFilter,
                         IvfFilterEmptySlots,
                         ::testing::Values(filter_params{false, DistanceType::L2Expanded, 10},
                                           filter_params{false, DistanceType::L2Expanded, 100},
                                           filter_params{false, DistanceType::L2Expanded, 300},
                                           filter_params{false, DistanceType::InnerProduct, 10},
                                           filter_params{false, DistanceType::InnerProduct, 300},
                                           filter_params{false, DistanceType::CosineExpanded, 10},
                                           filter_params{false, DistanceType::CosineExpanded, 100},
                                           filter_params{true, DistanceType::L2Expanded, 10},
                                           filter_params{true, DistanceType::L2Expanded, 100},
                                           filter_params{true, DistanceType::L2Expanded, 300},
                                           filter_params{true, DistanceType::InnerProduct, 10},
                                           filter_params{true, DistanceType::InnerProduct, 300},
                                           filter_params{true, DistanceType::CosineExpanded, 10},
                                           filter_params{true, DistanceType::CosineExpanded, 300}));

/** Without a filter, when the probed lists have fewer than k rows. */
class IvfShortLists : public ::testing::TestWithParam<filter_params> {};

TEST_P(IvfShortLists, Search)
{
  const auto p = GetParam();
  ivf_empty_slots test(p.use_pq, p.metric);
  const auto all_rows = test.probed_rows(kMaxQueries, kLists);
  // The distances of all rows as this index computes them, from a search with long enough lists.
  std::vector<float> reference(kMaxQueries * kRows);
  {
    const auto r = test.search(kMaxQueries, kRows, kLists);
    for (int64_t i = 0; i < kMaxQueries * kRows; i++) {
      ASSERT_GE(r.ids[i], 0);
      ASSERT_LT(r.ids[i], kRows);
      reference[(i / kRows) * kRows + r.ids[i]] = r.distances[i];
    }
  }
  for (int64_t n_queries : {int64_t{1}, kMaxQueries}) {
    for (uint32_t n_probes : {1u, 2u, 5u}) {
      SCOPED_TRACE(::testing::Message() << "queries " << n_queries << ", probes " << n_probes);
      const auto r = test.search(n_queries, p.k, n_probes);
      std::vector<std::set<int64_t>> found;
      ASSERT_NO_FATAL_FAILURE(test.check_slots(r, n_queries, all_rows, found));
      // The result is the same as the one of a search for all rows, cut to k.
      const auto all = test.search(n_queries, kRows, n_probes);
      std::vector<std::set<int64_t>> found_all;
      ASSERT_NO_FATAL_FAILURE(test.check_slots(all, n_queries, all_rows, found_all));
      for (int64_t q = 0; q < n_queries; q++) {
        ASSERT_EQ(found[q].size(), std::min<size_t>(p.k, found_all[q].size())) << "query " << q;
        ASSERT_GT(found[q].size(), 0) << "query " << q;
        for (int64_t i = q * p.k; i < (q + 1) * p.k; i++) {
          if (r.ids[i] == kEmpty) { continue; }
          const auto expected = reference[q * kRows + r.ids[i]];
          ASSERT_NEAR(r.distances[i], expected, 1e-3 * (1.0 + std::abs(expected)))
            << "query " << q << ", id " << r.ids[i];
        }
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(IvfFilter,
                         IvfShortLists,
                         ::testing::Values(filter_params{false, DistanceType::L2Expanded, 100},
                                           filter_params{false, DistanceType::L2SqrtExpanded, 100},
                                           filter_params{true, DistanceType::L2Expanded, 100},
                                           filter_params{true, DistanceType::L2Expanded, 500},
                                           filter_params{true, DistanceType::InnerProduct, 500}));

/**
 * The distances of these rows do not fit the internal type of the search, so they come out as
 * infinity. With a top-k outside of the scan kernel the rows still have their ids, and a row that
 * passes the filter must not be mistaken for an empty slot.
 */
TEST(IvfFilterOverflow, PassingRowsKeepTheirIds)
{
  ivf_empty_slots test(true, DistanceType::L2Expanded, 1000.0f);
  constexpr int64_t k = 300;
  const auto passing  = random_rows(kRows - 1, 7);
  for (bool filtered : {false, true}) {
    SCOPED_TRACE(filtered ? "filtered" : "not filtered");
    const auto r   = test.search(kMaxQueries,
                               k,
                               kLists,
                               filtered ? std::make_optional(passing) : std::nullopt,
                               CUDA_R_16F,
                               CUDA_R_16F);
    int64_t n_rows = 0;
    for (int64_t q = 0; q < kMaxQueries; q++) {
      std::set<int64_t> found;
      for (int64_t i = q * k; i < (q + 1) * k; i++) {
        ASSERT_EQ(r.distances[i], kInfinity);
        if (r.ids[i] == kEmpty) { continue; }
        ASSERT_GE(r.ids[i], 0);
        ASSERT_LT(r.ids[i], kRows);
        if (filtered) { ASSERT_TRUE(std::binary_search(passing.begin(), passing.end(), r.ids[i])); }
        ASSERT_TRUE(found.insert(r.ids[i]).second) << "query " << q << ", id " << r.ids[i];
        n_rows++;
      }
    }
    // Only the one removed row may be selected instead of a passing one.
    ASSERT_GE(n_rows, kMaxQueries * (k - (filtered ? 1 : 0)));
  }
}

/** With an 8-bit look-up table, distances that do not fit can also come out as NaN. */
TEST(IvfFilterOverflow, RejectedRowsHaveNoIds)
{
  const auto passing = random_rows(kRows / 2, 7);
  for (float scale : {20.0f, 60.0f, 100.0f, 300.0f}) {
    ivf_empty_slots test(true, DistanceType::L2Expanded, scale);
    for (int64_t k : {100, 200, 300}) {
      for (int64_t n_queries : {int64_t{1}, kMaxQueries}) {
        for (uint32_t n_probes : {1u, 2u, 8u}) {
          SCOPED_TRACE(::testing::Message() << "scale " << scale << ", k " << k << ", queries "
                                            << n_queries << ", probes " << n_probes);
          const auto r = test.search(n_queries, k, n_probes, passing, CUDA_R_16F, CUDA_R_8U);
          for (auto id : r.ids) {
            ASSERT_TRUE(id == kEmpty || std::binary_search(passing.begin(), passing.end(), id))
              << "id " << id;
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace cuvs::neighbors
