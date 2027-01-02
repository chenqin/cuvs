/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#include <gtest/gtest.h>

#include "../cagra_padded_build_helpers.cuh"

#include "../../../src/neighbors/detail/cagra/cagra_helpers.hpp"
#include "../../../src/neighbors/detail/cagra/filter_expansion_choice.cuh"
#include "../../../src/neighbors/detail/cagra/jit_lto_kernels/cagra_filter_payload.cuh"
#include "../../../src/neighbors/detail/cagra/jit_lto_kernels/search_multi_cta_planner.hpp"
#include "../../../src/neighbors/detail/cagra/min_k_choice.hpp"
#include "../../../src/neighbors/detail/cagra/min_k_scan.hpp"
#include "../../../src/neighbors/detail/cagra/pass_rate_degree.hpp"
#include "../../../src/neighbors/detail/cagra/search_multi_cta_min_k.hpp"
#include "../../../src/neighbors/detail/cagra/search_multi_cta_min_k_device.hpp"
#include "../../../src/neighbors/detail/cagra/search_multi_cta_small_launch.hpp"
#include "../../../src/neighbors/detail/cagra/search_multi_cta_traversed_nodes.hpp"
#include "../../../src/neighbors/detail/cagra/search_multi_cta_waves.hpp"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/core/bitset.hpp>
#include <cuvs/core/bloom_filter.hpp>
#include <cuvs/core/roaring_allowlist.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/composite/index.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <nvJitLink.h>
#include <rtcx/nvrtc_lto_fragment_compiler.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cuvs::neighbors::cagra {
namespace {

// The dataset is clustered and each filter passes whole clusters, so the rows that pass a filter
// are close to each other. This is the case PASSING_TWO_HOP targets.
constexpr int64_t n_rows      = 20000;
constexpr int64_t per_cluster = 100;
constexpr int64_t n_queries   = 32;
constexpr int64_t k           = 10;
// MULTI_CTA writes this index to a result slot that it could not fill.
constexpr uint32_t invalid_row = 0xffffffffu;
// Minimum recall against the exact filtered top-k rows. PASSING_TWO_HOP is held to the higher
// floor because the filters pass whole clusters, the case it targets. SCORE_ALL is held to a
// lower floor on this dataset: the tests that search with it check that the filter is applied to
// each query.
constexpr double min_recall_two_hop   = 0.9;
constexpr double min_recall_score_all = 0.5;
// Filters 0 and 1 each pass one cluster in ten, so each filters out 90% of the rows.
constexpr float known_filtering_rate = 0.9f;

class CagraFilterTwoHopTest : public ::testing::Test {
 protected:
  explicit CagraFilterTwoHopTest(int64_t n_dim = 16, float cluster_sigma = 0.05f)
    : n_dim(n_dim), cluster_sigma(cluster_sigma)
  {
  }

  void SetUp() override
  {
    std::mt19937 gen(1234);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, cluster_sigma);
    const int64_t n_clusters = n_rows / per_cluster;
    std::vector<float> centers(n_clusters * n_dim);
    for (auto& x : centers) {
      x = uniform(gen);
    }
    host_rows.resize(n_rows * n_dim);
    for (int64_t i = 0; i < n_rows; i++) {
      for (int64_t d = 0; d < n_dim; d++) {
        host_rows[i * n_dim + d] = centers[(i / per_cluster) * n_dim + d] + noise(gen);
      }
    }
    host_queries.resize(n_queries * n_dim);
    for (int64_t q = 0; q < n_queries; q++) {
      const int64_t c = gen() % n_clusters;
      for (int64_t d = 0; d < n_dim; d++) {
        host_queries[q * n_dim + d] = centers[c * n_dim + d] + 4 * noise(gen);
      }
    }

    auto stream = raft::resource::get_cuda_stream(res);
    dataset.emplace(raft::make_device_matrix<float, int64_t>(res, n_rows, n_dim));
    queries.emplace(raft::make_device_matrix<float, int64_t>(res, n_queries, n_dim));
    raft::copy(dataset->data_handle(), host_rows.data(), host_rows.size(), stream);
    raft::copy(queries->data_handle(), host_queries.data(), host_queries.size(), stream);
    // Filter 0 passes the clusters whose number is 3 modulo 10 and filter 1 those whose number is
    // 7 modulo 10: a tenth of the rows each.
    for (int f = 0; f < 2; f++) {
      std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
      for (int64_t i = 0; i < n_rows; i++) {
        if ((i / per_cluster) % 10 == 3 + 4 * f) { words[i / 32] |= 1u << (i % 32); }
      }
      add_filter(std::move(words));
    }
    build_index();
  }

  // Builds the index over the rows in `dataset`.
  void build_index()
  {
    index.reset();
    padded.reset();
    cagra::index_params index_params;
    index_params.metric                    = cuvs::distance::DistanceType::L2Expanded;
    index_params.graph_degree              = 32;
    index_params.intermediate_graph_degree = 64;
    index_params.graph_build_params =
      cagra::graph_build_params::nn_descent_params(index_params.intermediate_graph_degree);
    padded.emplace(res, raft::make_const_mdspan(dataset->view()));
    index.emplace(cagra::build(res, index_params, padded->view));
    raft::resource::sync_stream(res);
  }

  void TearDown() override
  {
    index.reset();
    padded.reset();
    bits.clear();
    queries.reset();
    dataset.reset();
    raft::resource::sync_stream(res);
  }

  // Adds a filter that passes the rows whose bits are set in `words`. Keeps the words on the host
  // and on the device and returns the index of the new filter.
  int add_filter(std::vector<uint32_t> words)
  {
    bits.push_back(raft::make_device_vector<uint32_t, int64_t>(res, words.size()));
    raft::copy(
      bits.back().data_handle(), words.data(), words.size(), raft::resource::get_cuda_stream(res));
    host_bits.push_back(std::move(words));
    return static_cast<int>(host_bits.size()) - 1;
  }

  // Filter -1 passes every row.
  bool passes(int f, uint32_t row) const
  {
    return row < n_rows && (f < 0 || ((host_bits[f][row / 32] >> (row % 32)) & 1u));
  }

  std::set<uint32_t> exact(int f, int64_t q) const
  {
    std::vector<std::pair<float, uint32_t>> ranked;
    for (int64_t i = 0; i < n_rows; i++) {
      if (!passes(f, static_cast<uint32_t>(i))) { continue; }
      float dist = 0;
      for (int64_t d = 0; d < n_dim; d++) {
        const float x = host_rows[i * n_dim + d] - host_queries[q * n_dim + d];
        dist += x * x;
      }
      ranked.emplace_back(dist, static_cast<uint32_t>(i));
    }
    const auto n = std::min<int64_t>(k, ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + n, ranked.end());
    std::set<uint32_t> top;
    for (int64_t i = 0; i < n; i++) {
      top.insert(ranked[i].second);
    }
    return top;
  }

  // A bitset filter over the words of filter f, for `rows` rows.
  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(int f, int64_t rows = n_rows)
  {
    return cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>(
      cuvs::core::bitset_view<uint32_t, int64_t>(bits[f].data_handle(), rows));
  }

  // Returns a device array with one pointer per query to the words of its filter, or a null
  // pointer for filter -1.
  template <typename FilterOf>
  raft::device_vector<uintptr_t, int64_t> query_pointers(FilterOf filter_of)
  {
    std::vector<uintptr_t> host_pointers(n_queries);
    for (int64_t q = 0; q < n_queries; q++) {
      const int f      = filter_of(q);
      host_pointers[q] = f < 0 ? 0 : reinterpret_cast<uintptr_t>(bits[f].data_handle());
    }
    auto pointers = raft::make_device_vector<uintptr_t, int64_t>(res, n_queries);
    raft::copy(pointers.data_handle(),
               host_pointers.data(),
               host_pointers.size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    return pointers;
  }

  std::vector<uint32_t> search(cagra::search_params const& params,
                               cuvs::neighbors::filtering::base_filter const& sample_filter)
  {
    return search(*index, params, sample_filter);
  }

  std::vector<uint32_t> search(cagra::index<float, uint32_t> const& idx,
                               cagra::search_params const& params,
                               cuvs::neighbors::filtering::base_filter const& sample_filter)
  {
    auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
    cagra::search(res,
                  params,
                  idx,
                  raft::make_const_mdspan(queries->view()),
                  neighbors.view(),
                  distances.view(),
                  sample_filter);
    std::vector<uint32_t> out(n_queries * k);
    raft::copy(
      out.data(), neighbors.data_handle(), out.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    return out;
  }

  std::vector<uint32_t> search(cagra::search_params const& params, int f)
  {
    return search(params, filter(f));
  }

  // One search call per query, each under the filter filter_of(q): the bitset of the call's
  // filter object, or with `pointers` (see query_pointers) search_params::query_bitsets.
  template <typename FilterOf>
  std::vector<uint32_t> search_one_query_per_call(
    cagra::search_params params,
    FilterOf filter_of,
    const raft::device_vector<uintptr_t, int64_t>* pointers = nullptr)
  {
    auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
    for (int64_t q = 0; q < n_queries; q++) {
      if (pointers != nullptr) { params.query_bitsets = as_query_bitsets(*pointers) + q; }
      cagra::search(
        res,
        params,
        *index,
        raft::make_device_matrix_view<const float, int64_t>(
          queries->data_handle() + q * n_dim, 1, n_dim),
        raft::make_device_matrix_view<uint32_t, int64_t>(neighbors.data_handle() + q * k, 1, k),
        raft::make_device_matrix_view<float, int64_t>(distances.data_handle() + q * k, 1, k),
        filter(pointers != nullptr ? 0 : filter_of(q)));
    }
    std::vector<uint32_t> out(n_queries * k);
    raft::copy(
      out.data(), neighbors.data_handle(), out.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    return out;
  }

  // Expects every row returned for query q to pass filter f and to be returned once. Returns how
  // many of the exact top-k rows were found.
  int64_t hits(std::vector<uint32_t> const& found, int64_t q, int f)
  {
    const auto truth = exact(f, q);
    std::set<uint32_t> seen;
    int64_t n = 0;
    for (int64_t i = 0; i < k; i++) {
      const uint32_t row = found[q * k + i];
      if (row == invalid_row) { continue; }
      EXPECT_TRUE(passes(f, row)) << "query " << q << " returned row " << row;
      EXPECT_TRUE(seen.insert(row).second) << "query " << q << " returned row " << row << " twice";
      n += truth.count(row);
    }
    return n;
  }

  // Expects every returned row to pass its query's filter (see hits()). Returns the recall against
  // the exact filtered top-k rows.
  template <typename FilterOf>
  double filtered_recall(std::vector<uint32_t> const& found, FilterOf filter_of)
  {
    int64_t n = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      n += hits(found, q, filter_of(q));
    }
    return static_cast<double>(n) / static_cast<double>(n_queries * k);
  }

  // The PASSING_TWO_HOP search of these tests, with the stepping-stone gate `stone_gate` (0, the
  // default, unless a test sets it).
  cagra::search_params two_hop_params() const
  {
    cagra::search_params params;
    params.algo                 = cagra::search_algo::MULTI_CTA;
    params.itopk_size           = 256;
    params.max_iterations       = 20;
    params.num_random_samplings = 4;
    params.filter_expansion     = cagra::filter_expansion_mode::PASSING_TWO_HOP;
    params.two_hop_stone_gate   = stone_gate;
    return params;
  }

  static const uint32_t* const* as_query_bitsets(raft::device_vector<uintptr_t, int64_t> const& p)
  {
    return reinterpret_cast<const uint32_t* const*>(p.data_handle());
  }

  // max_queries = 5 splits the search into batches of five queries, so each batch after the first
  // must read its pointers at the batch offset. The filters alternate between consecutive queries
  // and the batch size is odd, so in every second batch a query has a different filter than the
  // query at the same position in the first batch: reading the pointers without the offset would
  // apply the wrong filter. One query after the first batch has a null pointer and must be
  // searched unfiltered.
  void one_bitset_per_query_in_batches()
  {
    constexpr int64_t batch = 5;
    // The unfiltered query is one whose exact nearest rows pass neither filter: if the search
    // applied the bitset of another query to it, none of those rows could be returned.
    int64_t unfiltered = -1;
    for (int64_t q = batch; q < n_queries && unfiltered < 0; q++) {
      const auto nearest = exact(-1, q);
      if (std::none_of(nearest.begin(), nearest.end(), [this](uint32_t row) {
            return passes(0, row) || passes(1, row);
          })) {
        unfiltered = q;
      }
    }
    ASSERT_GE(unfiltered, batch);
    auto filter_of = [unfiltered](int64_t q) {
      return q == unfiltered ? -1 : static_cast<int>(q % 2);
    };

    auto pointers        = query_pointers(filter_of);
    auto params          = two_hop_params();
    params.max_queries   = batch;
    params.query_bitsets = as_query_bitsets(pointers);
    for (auto mode :
         {cagra::filter_expansion_mode::PASSING_TWO_HOP, cagra::filter_expansion_mode::SCORE_ALL}) {
      params.filter_expansion = mode;
      params.filtering_rate   = known_filtering_rate;
      params.max_iterations   = mode == cagra::filter_expansion_mode::SCORE_ALL ? 0 : 20;
      const auto found        = search(params, 0);
      const double recall     = filtered_recall(found, filter_of);
      EXPECT_GE(recall,
                mode == cagra::filter_expansion_mode::SCORE_ALL ? min_recall_score_all
                                                                : min_recall_two_hop);
      // The unfiltered query may miss at most one of its k exact nearest rows.
      EXPECT_GE(hits(found, unfiltered, -1), k - 1) << "the query with a null pointer";
    }
  }

  // A roaring_bitmap_filter with one allowlist per query, searched in batches of five as above.
  // The linked filter looks up the allowlist by the query id plus the batch offset.
  void one_allowlist_per_query_in_batches()
  {
    std::vector<cuvs::core::roaring_allowlist> allowlists;
    for (int f = 0; f < 2; f++) {
      std::vector<uint32_t> ids;
      for (uint32_t row = 0; row < n_rows; row++) {
        if (passes(f, row)) { ids.push_back(row); }
      }
      allowlists.push_back(cuvs::core::roaring_allowlist::from_ids(
        res,
        n_rows,
        raft::make_host_vector_view<const uint32_t, int64_t>(ids.data(), ids.size()),
        true));
    }
    std::vector<cuvs::core::roaring_allowlist_view> views;
    for (int64_t q = 0; q < n_queries; q++) {
      views.push_back(allowlists[q % 2].view());
    }
    cuvs::neighbors::filtering::roaring_bitmap_filter roaring_filter(res, views);

    auto params        = two_hop_params();
    params.max_queries = 5;
    const auto found   = search(params, roaring_filter);
    EXPECT_GE(filtered_recall(found, [](int64_t q) { return static_cast<int>(q % 2); }),
              min_recall_two_hop);
  }

  raft::resources res;
  const int64_t n_dim;
  const float cluster_sigma;
  float stone_gate = 0.0f;
  std::vector<float> host_rows;
  std::vector<float> host_queries;
  std::vector<std::vector<uint32_t>> host_bits;
  std::optional<raft::device_matrix<float, int64_t>> dataset;
  std::optional<raft::device_matrix<float, int64_t>> queries;
  std::vector<raft::device_vector<uint32_t, int64_t>> bits;
  std::optional<cuvs::neighbors::test::padded_device_matrix_for_cagra<float>> padded;
  std::optional<cagra::index<float, uint32_t>> index;
};

// Rows of 17 floats are not a multiple of 16 bytes wide. The search copies such queries to padded
// rows and launches them one at a time, each launch with its query id as the batch offset.
class CagraFilterTwoHopOddWidthTest : public CagraFilterTwoHopTest {
 protected:
  CagraFilterTwoHopOddWidthTest() : CagraFilterTwoHopTest(17) {}
};

// Clusters so wide that they overlap: the graph is connected, and which rows a walk reaches depends
// on how many bridges it follows.
class CagraFilterTwoHopSpreadTest : public CagraFilterTwoHopTest {
 protected:
  CagraFilterTwoHopSpreadTest() : CagraFilterTwoHopTest(16, 1.0f) {}
};

// The core PASSING_TWO_HOP cases, run with stepping stones off (gate -1, never) and on (gate 4).
// The fixture's clustered filters give a parent node many passing neighbors, so gate 4 adds few
// stones there; the uniform filters of the bridge-count cases pass rows spread over the dataset,
// where it adds stones in nearly every step that ranks the bridges. A search that follows every
// bridge adds none.
class CagraFilterTwoHopStoneGateTest : public CagraFilterTwoHopTest,
                                       public ::testing::WithParamInterface<float> {
 protected:
  CagraFilterTwoHopStoneGateTest() { stone_gate = GetParam(); }
};

TEST_P(CagraFilterTwoHopStoneGateTest, FindsFilteredNeighbors)
{
  const auto found = search(two_hop_params(), 0);
  EXPECT_GE(filtered_recall(found, [](int64_t) { return 0; }), min_recall_two_hop);
}

// itopk_size 32 x (multiprocessors) gives as many thread blocks a query, and the 32 queries need 32
// blocks on every multiprocessor: two waves of the small multi-CTA entry point's default variant
// where a multiprocessor holds 24 (compute capability 8.0, 9.0 and 10.0), one of its resident
// variant, which the launcher then selects (see search_multi_cta_resident_variant.hpp). The search
// must still find the filtered neighbors; GPUs whose limits bind at the default cap run the default
// variant.
TEST_P(CagraFilterTwoHopStoneGateTest, LargeGridFindsFilteredNeighbors)
{
  auto params = two_hop_params();
  params.itopk_size =
    32 * static_cast<size_t>(raft::resource::get_device_properties(res).multiProcessorCount);
  const auto found = search(params, 0);
  EXPECT_GE(filtered_recall(found, [](int64_t) { return 0; }), min_recall_two_hop);
}

TEST_F(CagraFilterTwoHopTest, ScoreAllFindsFilteredNeighbors)
{
  auto params             = two_hop_params();
  params.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
  params.max_iterations   = 0;
  const auto found        = search(params, 0);
  EXPECT_GE(filtered_recall(found, [](int64_t) { return 0; }), min_recall_score_all);
}

// filter_expansion_mode::AUTO samples rows that pass the filter and counts their graph neighbors
// that pass it too. Filter 0 passes whole clusters, so a passing row's neighbors mostly pass, and
// AUTO selects PASSING_TWO_HOP.
TEST_F(CagraFilterTwoHopTest, AutoChoosesTwoHopForClusteredFilter)
{
  const auto view = filter(0).bitset_view_;
  const auto estimate =
    detail::estimate_passing_neighbors(res, index->graph(), index->source_indices(), view);
  EXPECT_GE(estimate.samples, detail::kFilterExpansionMinSamples);
  EXPECT_GE(estimate.mean_passing_neighbors, detail::kAutoTwoHopMinPassingNeighbors);
  EXPECT_EQ(
    detail::choose_filter_expansion(res, index->graph(), index->source_indices(), view).mode,
    cagra::filter_expansion_mode::PASSING_TWO_HOP);
}

// A filter that passes each row with probability 1/10, independently of its cluster: a passing
// row has about graph_degree / 10 passing neighbors, and AUTO selects SCORE_ALL.
TEST_F(CagraFilterTwoHopTest, AutoChoosesScoreAllForUniformFilter)
{
  std::mt19937 gen(42);
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i++) {
    if (gen() % 10 == 0) { words[i / 32] |= 1u << (i % 32); }
  }
  int64_t passing = 0;
  for (uint32_t w : words) {
    passing += __builtin_popcount(w);
  }
  const int f     = add_filter(std::move(words));
  const auto view = filter(f).bitset_view_;
  const auto estimate =
    detail::estimate_passing_neighbors(res, index->graph(), index->source_indices(), view, true);
  EXPECT_GE(estimate.samples, detail::kFilterExpansionMinSamples);
  EXPECT_LT(estimate.mean_passing_neighbors, detail::kAutoTwoHopMinPassingNeighbors);
  // The same launch counts the passing rows exactly, for the filtering rate of SCORE_ALL.
  EXPECT_EQ(estimate.passing_rows, passing);
  EXPECT_EQ(
    detail::choose_filter_expansion(res, index->graph(), index->source_indices(), view).mode,
    cagra::filter_expansion_mode::SCORE_ALL);
}

// With too few passing rows to sample, AUTO selects SCORE_ALL.
TEST_F(CagraFilterTwoHopTest, AutoChoosesScoreAllForNearlyEmptyFilter)
{
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  words[0]    = 1u;
  const int f = add_filter(std::move(words));
  EXPECT_EQ(detail::choose_filter_expansion(
              res, index->graph(), index->source_indices(), filter(f).bitset_view_)
              .mode,
            cagra::filter_expansion_mode::SCORE_ALL);
}

TEST_F(CagraFilterTwoHopTest, AutoFindsFilteredNeighbors)
{
  auto params             = two_hop_params();
  params.algo             = cagra::search_algo::AUTO;
  params.filter_expansion = cagra::filter_expansion_mode::AUTO;
  const auto found        = search(params, 0);
  EXPECT_GE(filtered_recall(found, [](int64_t) { return 0; }), min_recall_two_hop);
}

TEST_F(CagraFilterTwoHopTest, AutoRejectsQueryBitsets)
{
  auto pointers           = query_pointers([](int64_t q) { return static_cast<int>(q % 2); });
  auto params             = two_hop_params();
  params.filter_expansion = cagra::filter_expansion_mode::AUTO;
  params.query_bitsets    = as_query_bitsets(pointers);
  EXPECT_THROW(search(params, 0), raft::exception);
}

// In the second hop, the number of graph entries a thread reads per round depends on the thread
// block size, and the distances to the child nodes are computed by teams of team_size threads.
// The test sweeps both parameters.
TEST_P(CagraFilterTwoHopStoneGateTest, ThreadBlockAndTeamSizesFindFilteredNeighbors)
{
  for (size_t thread_block_size : {64, 128, 256, 512, 1024}) {
    for (size_t team_size : {0, 8, 16, 32}) {
      auto params              = two_hop_params();
      params.thread_block_size = thread_block_size;
      params.team_size         = team_size;
      const auto found         = search(params, 0);
      EXPECT_GE(filtered_recall(found, [](int64_t) { return 0; }), min_recall_two_hop)
        << "thread_block_size " << thread_block_size << ", team_size " << team_size;
    }
  }
}

TEST_F(CagraFilterTwoHopTest, QueryBitsetsFilterEachQuery)
{
  // Even queries use filter 0 and odd queries use filter 1. The bitset of the filter object
  // (filter 0) is not read.
  auto filter_of       = [](int64_t q) { return static_cast<int>(q % 2); };
  auto pointers        = query_pointers(filter_of);
  auto params          = two_hop_params();
  params.query_bitsets = as_query_bitsets(pointers);
  for (auto mode :
       {cagra::filter_expansion_mode::PASSING_TWO_HOP, cagra::filter_expansion_mode::SCORE_ALL}) {
    params.filter_expansion = mode;
    params.filtering_rate   = known_filtering_rate;
    params.max_iterations   = mode == cagra::filter_expansion_mode::SCORE_ALL ? 0 : 20;
    const auto found        = search(params, 0);
    const double recall     = filtered_recall(found, filter_of);
    EXPECT_GE(
      recall,
      mode == cagra::filter_expansion_mode::SCORE_ALL ? min_recall_score_all : min_recall_two_hop);
  }
}

TEST_P(CagraFilterTwoHopStoneGateTest, QueryBitsetsFollowBatchOffset)
{
  one_bitset_per_query_in_batches();
}

TEST_F(CagraFilterTwoHopOddWidthTest, QueryBitsetsFollowBatchOffset)
{
  one_bitset_per_query_in_batches();
}

// Only MULTI_CTA reads query_bitsets, so a search with another algorithm must be rejected.
TEST_F(CagraFilterTwoHopTest, QueryBitsetsNeedMultiCta)
{
  auto pointers        = query_pointers([](int64_t q) { return static_cast<int>(q % 2); });
  auto params          = two_hop_params();
  params.algo          = cagra::search_algo::SINGLE_CTA;
  params.query_bitsets = as_query_bitsets(pointers);
  EXPECT_THROW(search(params, 0), raft::exception);
}

// With SCORE_ALL, itopk_size is increased by the filtering rate. With query_bitsets the rate
// cannot be computed from the bitset of the filter object, so the search must be rejected unless
// filtering_rate is set.
TEST_F(CagraFilterTwoHopTest, QueryBitsetsNeedFilteringRateForScoreAll)
{
  auto pointers           = query_pointers([](int64_t q) { return static_cast<int>(q % 2); });
  auto params             = two_hop_params();
  params.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
  params.query_bitsets    = as_query_bitsets(pointers);
  EXPECT_THROW(search(params, 0), raft::logic_error);
}

// query_bitsets replaces the bitset of a bitset_filter with standard 32-bit packing, so the search
// must be given such a filter.
TEST_F(CagraFilterTwoHopTest, QueryBitsetsNeedBitsetFilter)
{
  auto pointers        = query_pointers([](int64_t q) { return static_cast<int>(q % 2); });
  auto params          = two_hop_params();
  params.query_bitsets = as_query_bitsets(pointers);

  // No filter. With algo = AUTO the search must be rejected too, whichever algorithm is selected.
  cuvs::neighbors::filtering::none_sample_filter no_filter;
  EXPECT_THROW(search(params, no_filter), raft::logic_error);
  params.algo = cagra::search_algo::AUTO;
  EXPECT_THROW(search(params, no_filter), raft::exception);
  params.algo = cagra::search_algo::MULTI_CTA;

  // A filter of another type.
  cuvs::neighbors::filtering::udf_filter udf_filter(
    "__device__ bool cuvs_filter_udf(uint32_t, source_index_t, void*) { return true; }");
  EXPECT_THROW(search(params, udf_filter), raft::logic_error);

  // A bitset_filter without standard 32-bit packing: its bitset is declared with 8-bit words.
  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> bytes_filter(
    cuvs::core::bitset_view<uint32_t, int64_t>(bits[0].data_handle(), n_rows, 8));
  EXPECT_THROW(search(params, bytes_filter), raft::logic_error);
}

// With search_params::select_topk = false the search returns all of its result slots, unsorted.
constexpr double min_recall_all_slots = 0.95;

class CagraFilterTwoHopAllSlotsTest : public CagraFilterTwoHopTest {
 protected:
  explicit CagraFilterTwoHopAllSlotsTest(int64_t n_dim = 16, float cluster_sigma = 0.05f)
    : CagraFilterTwoHopTest(n_dim, cluster_sigma)
  {
  }

  template <typename OutT = uint32_t>
  struct slots {
    int64_t width;
    std::vector<OutT> ids;
    std::vector<float> distances;
  };

  // The filter passes nine clusters in ten, 18,000 rows: more than the result slots of any search
  // below.
  int add_wide_filter(int64_t left_out = 0)
  {
    std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
    for (int64_t i = 0; i < n_rows; i++) {
      if ((i / per_cluster) % 10 != left_out) { words[i / 32] |= 1u << (i % 32); }
    }
    return add_filter(std::move(words));
  }

  cagra::search_params all_slots_params(int64_t width) const
  {
    auto params           = two_hop_params();
    params.itopk_size     = width;
    params.max_iterations = 0;
    params.select_topk    = false;
    return params;
  }

  template <typename OutT = uint32_t>
  slots<OutT> search_slots(cagra::search_params const& params,
                           cuvs::neighbors::filtering::base_filter const& sample_filter,
                           int64_t width,
                           cagra::index<float, uint32_t> const& idx)
  {
    auto stream    = raft::resource::get_cuda_stream(res);
    auto neighbors = raft::make_device_matrix<OutT, int64_t>(res, n_queries, width);
    auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, width);
    cagra::search(res,
                  params,
                  idx,
                  raft::make_const_mdspan(queries->view()),
                  neighbors.view(),
                  distances.view(),
                  sample_filter);
    slots<OutT> out{
      width, std::vector<OutT>(n_queries * width), std::vector<float>(n_queries * width)};
    raft::copy(out.ids.data(), neighbors.data_handle(), out.ids.size(), stream);
    raft::copy(out.distances.data(), distances.data_handle(), out.distances.size(), stream);
    raft::resource::sync_stream(res);
    return out;
  }

  template <typename OutT = uint32_t>
  slots<OutT> search_slots(cagra::search_params const& params,
                           cuvs::neighbors::filtering::base_filter const& sample_filter,
                           int64_t width)
  {
    return search_slots<OutT>(params, sample_filter, width, *index);
  }

  // Squared L2 distance, or the negated inner product: smaller is closer for both.
  double score(int64_t q, int64_t row, bool inner_product) const
  {
    double l2 = 0, ip = 0;
    for (int64_t d = 0; d < n_dim; d++) {
      const double x = host_rows[row * n_dim + d], y = host_queries[q * n_dim + d];
      l2 += (x - y) * (x - y);
      ip += x * y;
    }
    return inner_product ? -ip : l2;
  }

  struct summary {
    int64_t min_filled = std::numeric_limits<int64_t>::max();  // fewest filled slots of a query
    double mean_filled = 0;                                    // filled slots per query
    double recall      = 0;  // share of the exact n_truth nearest rows that are in the slots
    double recall_cut  = 0;  // the same after sorting the slots and keeping n_truth of them
  };

  // Checks every slot: a filled one holds a row that passes the filter of its query, once, with its
  // exact distance; an empty one holds invalid_row and the worst distance. `to_row` maps a returned
  // index to the row of the dataset.
  template <typename OutT, typename FilterOf, typename ToRow>
  summary check(
    slots<OutT> const& found, FilterOf filter_of, int64_t n_truth, bool inner_product, ToRow to_row)
  {
    const float worst =
      inner_product ? -std::numeric_limits<float>::max() : std::numeric_limits<float>::max();
    summary out;
    int64_t hits = 0, hits_cut = 0, total = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      const int f = filter_of(q);
      std::vector<std::pair<double, int64_t>> ranked;
      for (int64_t row = 0; row < n_rows; row++) {
        if (passes(f, row)) { ranked.emplace_back(score(q, row, inner_product), row); }
      }
      const auto n = std::min<int64_t>(n_truth, ranked.size());
      std::partial_sort(ranked.begin(), ranked.begin() + n, ranked.end());
      std::vector<bool> is_truth(n_rows, false);
      for (int64_t i = 0; i < n; i++) {
        is_truth[ranked[i].second] = true;
      }

      std::vector<bool> seen(n_rows, false);
      std::vector<std::pair<float, int64_t>> filled;
      int64_t wrong_rows = 0, repeated = 0, wrong_distances = 0, wrong_empty = 0;
      for (int64_t i = 0; i < found.width; i++) {
        const OutT id        = found.ids[q * found.width + i];
        const float distance = found.distances[q * found.width + i];
        if (id == static_cast<OutT>(invalid_row)) {
          wrong_empty += distance != worst;
          continue;
        }
        const int64_t row = static_cast<uint64_t>(id) < n_rows ? to_row(id) : -1;
        if (row < 0 || !passes(f, static_cast<uint32_t>(row))) {
          wrong_rows++;
          continue;
        }
        repeated += seen[row];
        seen[row]             = true;
        const double expected = score(q, row, inner_product) * (inner_product ? -1 : 1);
        wrong_distances += std::abs(distance - expected) > 1e-4 * (1 + std::abs(expected));
        filled.emplace_back(inner_product ? -distance : distance, row);
        hits += is_truth[row];
      }
      EXPECT_EQ(wrong_rows, 0) << "query " << q << " returned rows that do not pass its filter";
      EXPECT_EQ(repeated, 0) << "query " << q << " returned rows more than once";
      EXPECT_EQ(wrong_distances, 0) << "query " << q;
      EXPECT_EQ(wrong_empty, 0) << "query " << q << " has empty slots without the worst distance";
      std::sort(filled.begin(), filled.end());
      for (int64_t i = 0; i < std::min<int64_t>(n, filled.size()); i++) {
        hits_cut += is_truth[filled[i].second];
      }
      out.min_filled = std::min<int64_t>(out.min_filled, filled.size());
      out.mean_filled += static_cast<double>(filled.size()) / static_cast<double>(n_queries);
      total += n;
    }
    out.recall     = static_cast<double>(hits) / static_cast<double>(total);
    out.recall_cut = static_cast<double>(hits_cut) / static_cast<double>(total);
    return out;
  }

  template <typename OutT, typename FilterOf>
  summary check(slots<OutT> const& found,
                FilterOf filter_of,
                int64_t n_truth,
                bool inner_product = false)
  {
    return check(found, filter_of, n_truth, inner_product, [](int64_t id) { return id; });
  }

  // Expects the search to fail with a message that names `parameter`.
  template <typename Search>
  static void expect_rejected(Search search,
                              std::string const& what,
                              std::string const& parameter = "select_topk")
  {
    try {
      search();
      ADD_FAILURE() << what << " was not rejected";
    } catch (raft::exception const& e) {
      EXPECT_NE(std::string(e.what()).find(parameter), std::string::npos)
        << what << " failed with another error: " << e.what();
    }
  }

  void one_bitset_per_query_in_batches_all_slots()
  {
    constexpr int64_t width = 1056;
    const int wide          = add_wide_filter();
    auto filter_of          = [wide](int64_t q) { return q % 3 == 2 ? wide : int(q % 3); };
    auto pointers           = query_pointers(filter_of);
    auto params             = all_slots_params(width);
    params.max_queries      = 5;
    params.query_bitsets    = as_query_bitsets(pointers);
    const auto result       = check(search_slots(params, filter(0), width), filter_of, 100);
    EXPECT_GE(result.recall, min_recall_all_slots);
    EXPECT_GE(result.min_filled, width * 2 / 5);
  }
};

class CagraFilterTwoHopAllSlotsOddWidthTest : public CagraFilterTwoHopAllSlotsTest {
 protected:
  CagraFilterTwoHopAllSlotsOddWidthTest() : CagraFilterTwoHopAllSlotsTest(17) {}
};

// Clusters so wide that they overlap: the walks of a query spread over the graph, and the thread
// blocks of a search fill nearly all of their slots.
class CagraFilterTwoHopAllSlotsSpreadTest : public CagraFilterTwoHopAllSlotsTest {
 protected:
  CagraFilterTwoHopAllSlotsSpreadTest() : CagraFilterTwoHopAllSlotsTest(16, 1.0f) {}
};

// More result slots than the 1,024 that a top-k selection supports. `max_iterations` is automatic.
TEST_F(CagraFilterTwoHopAllSlotsTest, ReturnsMoreThan1024Candidates)
{
  const int wide = add_wide_filter();
  for (int64_t width : {1024, 2048, 10016}) {
    const auto found  = search_slots(all_slots_params(width), filter(wide), width);
    const auto result = check(found, [wide](int64_t) { return wide; }, width / 2);
    EXPECT_GE(result.recall, min_recall_all_slots) << "width " << width;
    // The walks converge to the clusters near the query, so some thread blocks find no more rows.
    EXPECT_GE(result.min_filled, width * 2 / 5) << "width " << width;
  }
}

// The automatic `max_iterations` does not grow with the number of slots. If it did, as it does with
// k in a search with the selection, this search would run thousands of iterations, for which the
// traversed hash table would need more entries than it supports, and it would fail.
TEST_F(CagraFilterTwoHopAllSlotsTest, AutomaticDepthAllowsVeryWideSearch)
{
  constexpr int64_t width = 160000, n_passing = n_rows * 9 / 10;
  const int wide    = add_wide_filter();
  const auto found  = search_slots(all_slots_params(width), filter(wide), width);
  const auto result = check(found, [wide](int64_t) { return wide; }, 2000);
  EXPECT_GE(result.recall, min_recall_all_slots);
  // Only 18,000 rows pass, so most slots are empty.
  EXPECT_GE(result.min_filled, n_passing * 4 / 5);
}

TEST_F(CagraFilterTwoHopAllSlotsSpreadTest, FillsNearlyAllSlots)
{
  const int wide = add_wide_filter();
  for (int64_t width : {2048, 10016}) {
    const auto found  = search_slots(all_slots_params(width), filter(wide), width);
    const auto result = check(found, [wide](int64_t) { return wide; }, width / 2);
    EXPECT_GE(result.recall, min_recall_two_hop) << "width " << width;
    EXPECT_GE(result.min_filled, width * 9 / 10) << "width " << width;
  }
}

// The same search with and without the selection. Two searches do not return identical results, so
// both are held to a recall floor: the default one, and the slots sorted here and cut to k.
TEST_F(CagraFilterTwoHopAllSlotsTest, SortedSlotsReachTheRecallOfTopK)
{
  constexpr int64_t top_k = 1000, width = 2048;
  const int wide        = add_wide_filter();
  auto filter_of        = [wide](int64_t) { return wide; };
  auto params           = all_slots_params(width);
  params.max_iterations = 32;
  const auto all        = check(search_slots(params, filter(wide), width), filter_of, top_k);
  params.select_topk    = true;
  const auto selected   = check(search_slots(params, filter(wide), top_k), filter_of, top_k);
  EXPECT_GE(selected.recall, min_recall_two_hop);
  EXPECT_GE(all.recall_cut, min_recall_two_hop);
  EXPECT_GE(all.recall_cut, selected.recall - 0.02);
}

TEST_F(CagraFilterTwoHopAllSlotsTest, SearchWidthSetsTheNumberOfSlots)
{
  // itopk_size is rounded up to a multiple of 32, and search_width counts thread blocks of 32
  // slots.
  auto params = all_slots_params(100);
  EXPECT_GE(check(
              search_slots(params, filter(0), 128), [](int64_t) { return 0; }, 10)
              .recall,
            min_recall_two_hop);
  params.search_width = 64;
  EXPECT_GE(check(
              search_slots(params, filter(0), 2048), [](int64_t) { return 0; }, 100)
              .recall,
            min_recall_all_slots);
}

TEST_F(CagraFilterTwoHopAllSlotsTest, QueryBitsetsFollowBatchOffset)
{
  one_bitset_per_query_in_batches_all_slots();
}

// Queries of 17 floats are searched one per launch.
TEST_F(CagraFilterTwoHopAllSlotsOddWidthTest, QueryBitsetsFollowBatchOffset)
{
  one_bitset_per_query_in_batches_all_slots();
}

TEST_F(CagraFilterTwoHopAllSlotsTest, WideOutputIndices)
{
  constexpr int64_t width = 2048;
  const int wide          = add_wide_filter();
  auto filter_of          = [wide](int64_t q) { return q % 2 == 0 ? wide : 0; };
  auto pointers           = query_pointers(filter_of);
  auto params             = all_slots_params(width);
  params.max_queries      = 5;
  params.query_bitsets    = as_query_bitsets(pointers);
  const auto found        = search_slots<int64_t>(params, filter(0), width);
  EXPECT_GE(check(found, filter_of, 1000).recall, min_recall_all_slots);
  // Filter 0 passes 2,000 rows, fewer than the slots: check() accepts only 0xffffffff, not -1, as
  // the index of an empty slot, which is also what a search with select_topk = true returns.
  EXPECT_GT(std::count(found.ids.begin(), found.ids.end(), int64_t{invalid_row}), 0);
}

// The distances of an inner product index are negated by the search and restored afterwards.
TEST_F(CagraFilterTwoHopAllSlotsTest, InnerProduct)
{
  cagra::index_params index_params;
  index_params.metric                    = cuvs::distance::DistanceType::InnerProduct;
  index_params.graph_degree              = 32;
  index_params.intermediate_graph_degree = 64;
  auto ip_index                          = cagra::build(res, index_params, padded->view);
  constexpr int64_t width                = 2048;
  const int wide                         = add_wide_filter();
  auto result                            = check(
    search_slots(all_slots_params(width), filter(wide), width, ip_index),
    [wide](int64_t) { return wide; },
    500,
    true);
  EXPECT_GE(result.recall, min_recall_two_hop);
  EXPECT_GE(result.min_filled, width / 2);
  // Empty slots have the worst inner product.
  const int none   = add_filter(std::vector<uint32_t>((n_rows + 31) / 32, 0u));
  const auto found = search_slots(all_slots_params(width), filter(none), width, ip_index);
  EXPECT_EQ(std::count(found.ids.begin(), found.ids.end(), invalid_row), n_queries * width);
  EXPECT_EQ(
    std::count(found.distances.begin(), found.distances.end(), -std::numeric_limits<float>::max()),
    n_queries * width);
}

// The distances of a cosine index are scaled by the norm of the query and can be infinite in empty
// slots. Only six rows pass, so that both searches return all of them and have empty slots.
TEST_F(CagraFilterTwoHopAllSlotsTest, CosineMatchesTopK)
{
  cagra::index_params index_params;
  index_params.metric                    = cuvs::distance::DistanceType::CosineExpanded;
  index_params.graph_degree              = 32;
  index_params.intermediate_graph_degree = 64;
  auto cosine_index                      = cagra::build(res, index_params, padded->view);
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (auto row : {4203, 4217, 4230, 4244, 4268, 4291}) {
    words[row / 32] |= 1u << (row % 32);
  }
  const int few           = add_filter(std::move(words));
  constexpr int64_t width = 2048;
  auto params             = all_slots_params(width);
  const auto all          = search_slots(params, filter(few), width, cosine_index);
  params.select_topk      = true;
  const auto selected     = search_slots(params, filter(few), k, cosine_index);
  for (int64_t q = 0; q < n_queries; q++) {
    std::vector<std::pair<float, uint32_t>> slots;
    for (int64_t i = 0; i < width; i++) {
      slots.emplace_back(all.distances[q * width + i], all.ids[q * width + i]);
    }
    // Empty slots have the worst distance, so the first k are the six rows and four empty slots.
    std::sort(slots.begin(), slots.end());
    for (int64_t i = 0; i < k; i++) {
      EXPECT_EQ(slots[i].second, selected.ids[q * k + i]) << "query " << q << ", neighbor " << i;
      EXPECT_FLOAT_EQ(slots[i].first, selected.distances[q * k + i]) << "query " << q;
      EXPECT_EQ(slots[i].second == invalid_row, i >= 6) << "query " << q << ", neighbor " << i;
    }
  }
}

// Only six rows pass: most slots are empty, also after the map to source indices, and the filled
// ones can be in the slots of any thread block.
TEST_F(CagraFilterTwoHopAllSlotsTest, SourceIndicesKeepEmptySlots)
{
  // Node i of the graph is row n_rows - 1 - i of the source dataset. Filters are over source rows.
  std::vector<uint32_t> source(n_rows);
  for (int64_t i = 0; i < n_rows; i++) {
    source[i] = static_cast<uint32_t>(n_rows - 1 - i);
  }
  index->update_source_indices(
    res, raft::make_host_vector_view<const uint32_t, int64_t>(source.data(), n_rows));
  auto to_node = [](int64_t id) { return n_rows - 1 - id; };

  std::vector<uint32_t> few((n_rows + 31) / 32, 0u), half((n_rows + 31) / 32, 0u);
  std::vector<uint32_t> few_nodes((n_rows + 31) / 32, 0u), half_nodes((n_rows + 31) / 32, 0u);
  auto set = [](std::vector<uint32_t>& words, int64_t i) { words[i / 32] |= 1u << (i % 32); };
  for (int64_t node : {4203, 4217, 4230, 4244, 4268, 4291}) {
    set(few, source[node]);
    set(few_nodes, node);
  }
  for (int64_t node = 0; node < n_rows; node++) {
    if ((node / per_cluster) % 2 == 0) {
      set(half, source[node]);
      set(half_nodes, node);
    }
  }
  const int few_f = add_filter(std::move(few)), half_f = add_filter(std::move(half));
  // check() works on rows of the dataset, which are the graph nodes here.
  const int few_n = add_filter(std::move(few_nodes)), half_n = add_filter(std::move(half_nodes));

  constexpr int64_t width = 2048;
  const auto params       = all_slots_params(width);
  auto result             = check(
    search_slots(params, filter(half_f), width),
    [half_n](int64_t) { return half_n; },
    1000,
    false,
    to_node);
  EXPECT_GE(result.recall, min_recall_all_slots);
  EXPECT_GE(result.min_filled, width * 2 / 5);
  // A seed node is searched for in random words of the bitset, or among random nodes when there are
  // source indices. Six rows of 20,000 are found by most queries, not by every one.
  auto few_of = [few_n](int64_t) { return few_n; };
  EXPECT_GE(check(search_slots(params, filter(few_f), width), few_of, 6, false, to_node).recall,
            min_recall_two_hop);
  EXPECT_GE(
    check(search_slots<int64_t>(params, filter(few_f), width), few_of, 6, false, to_node).recall,
    min_recall_two_hop);

  // The default search maps its empty slots in the same way.
  auto topk_params        = params;
  topk_params.select_topk = true;
  EXPECT_GE(check(search_slots(topk_params, filter(few_f), k), few_of, 6, false, to_node).recall,
            min_recall_two_hop);
}

TEST_F(CagraFilterTwoHopAllSlotsTest, FewOrNoPassingRows)
{
  constexpr int64_t width = 2048;
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (auto row : {4203, 4217, 4230, 4244, 4268, 4291}) {
    words[row / 32] |= 1u << (row % 32);
  }
  const int few     = add_filter(std::move(words));
  const auto result = check(
    search_slots(all_slots_params(width), filter(few), width), [few](int64_t) { return few; }, 6);
  EXPECT_EQ(result.recall, 1.0);
  EXPECT_EQ(result.min_filled, 6);

  const int none   = add_filter(std::vector<uint32_t>((n_rows + 31) / 32, 0u));
  const auto empty = search_slots(all_slots_params(width), filter(none), width);
  EXPECT_EQ(std::count(empty.ids.begin(), empty.ids.end(), invalid_row), n_queries * width);
}

// When the traversed hash table that the thread blocks of a query share is full, the search must
// drop nodes, not return them twice. 113 thread blocks need 113 * 32 = 3,616 entries, for which a
// fill rate of 0.89 selects a table of 4,096. A parent node that is pushed out of the list of a
// thread block keeps its entry, so the table can run out of entries. With the larger table of the
// second search it does not, and more slots are filled: in the runs this test was written with, all
// 3,616 slots of a query against 3,561 to 3,568 on average with the small table.
TEST_F(CagraFilterTwoHopAllSlotsSpreadTest, FullHashTableKeepsRowsUnique)
{
  constexpr int64_t width      = 113 * 32;
  const int wide               = add_wide_filter();
  auto filter_of               = [wide](int64_t) { return wide; };
  auto params                  = all_slots_params(width);
  params.hashmap_max_fill_rate = 0.89;
  params.max_iterations        = 32;
  const auto small             = check(search_slots(params, filter(wide), width), filter_of, 1000);
  params.hashmap_min_bitlen    = 14;
  const auto large             = check(search_slots(params, filter(wide), width), filter_of, 1000);
  EXPECT_LT(small.mean_filled, large.mean_filled);
  EXPECT_GE(small.min_filled, width / 2);
  EXPECT_GE(small.recall, min_recall_two_hop);
}

// With search_params::two_hop_low_latency and one query per launch, the table of that search has
// room for the parent nodes that were pushed out of the lists of the thread blocks. 113 thread
// blocks return 3,616 rows and have up to 32 parents each in 32 iterations. At a fill rate of 0.89
// the plan gives a query 4,096 entries for the rows alone, and with the parameter 8,192 for rows
// and parents, which a small launch then enlarges to 32,768: every slot is filled, and no row is
// returned twice (check).
TEST_F(CagraFilterTwoHopAllSlotsSpreadTest, LowLatencyTableHasRoomForEvictedParents)
{
  constexpr int64_t thread_blocks = 113, width = thread_blocks * 32;
  if (thread_blocks > 2 * raft::resource::get_device_properties(res).multiProcessorCount) {
    GTEST_SKIP() << "113 thread blocks are not a small launch on this GPU";
  }
  const int wide               = add_wide_filter();
  auto filter_of               = [wide](int64_t) { return wide; };
  auto params                  = all_slots_params(width);
  params.hashmap_max_fill_rate = 0.89;
  params.max_iterations        = 32;
  params.max_queries           = 1;
  const auto without           = check(search_slots(params, filter(wide), width), filter_of, 1000);
  params.two_hop_low_latency   = true;
  const auto with              = check(search_slots(params, filter(wide), width), filter_of, 1000);
  EXPECT_LT(without.mean_filled, with.mean_filled);
  EXPECT_EQ(with.mean_filled, static_cast<double>(width));
  EXPECT_GE(with.recall, min_recall_two_hop);
}

// Filters that the kernel calls instead of reading bitset words, and AUTO when it selects
// PASSING_TWO_HOP.
TEST_F(CagraFilterTwoHopAllSlotsTest, OtherFiltersAndAuto)
{
  constexpr int64_t width = 2048;
  auto params             = all_slots_params(width);
  auto filter_0           = [](int64_t) { return 0; };

  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> bytes_filter(
    cuvs::core::bitset_view<uint32_t, int64_t>(bits[0].data_handle(), n_rows, 8));
  EXPECT_GE(check(search_slots(params, bytes_filter, width), filter_0, 500).recall,
            min_recall_all_slots);

  // Filter 0: the clusters of 100 rows whose number is 3 modulo 10.
  cuvs::neighbors::filtering::udf_filter udf_filter(
    "__device__ bool cuvs_filter_udf(uint32_t, source_index_t row, void*) {"
    " return (row / 100) % 10 == 3; }");
  EXPECT_GE(check(search_slots(params, udf_filter, width), filter_0, 500).recall,
            min_recall_all_slots);

  std::vector<uint32_t> ids;
  for (uint32_t row = 0; row < n_rows; row++) {
    if (passes(0, row)) { ids.push_back(row); }
  }
  auto allowlist = cuvs::core::roaring_allowlist::from_ids(
    res,
    n_rows,
    raft::make_host_vector_view<const uint32_t, int64_t>(ids.data(), ids.size()),
    true);
  std::vector<cuvs::core::roaring_allowlist_view> views(n_queries, allowlist.view());
  cuvs::neighbors::filtering::roaring_bitmap_filter roaring_filter(res, views);
  EXPECT_GE(check(search_slots(params, roaring_filter, width), filter_0, 500).recall,
            min_recall_all_slots);

  // At this false-positive rate the bloom filter is expected to pass exactly the rows added to it.
  auto rows = raft::make_device_vector<uint32_t, int64_t>(res, ids.size());
  raft::copy(rows.data_handle(), ids.data(), ids.size(), raft::resource::get_cuda_stream(res));
  cuvs::core::bloom_filter bloom(
    res, n_rows, static_cast<float>(ids.size()) / static_cast<float>(n_rows), 1e-6f);
  bloom.add(res, raft::make_const_mdspan(rows.view()));
  EXPECT_GE(
    check(
      search_slots(params, cuvs::neighbors::filtering::bloom_filter(bloom), width), filter_0, 500)
      .recall,
    min_recall_all_slots);

  params.algo             = cagra::search_algo::AUTO;
  params.filter_expansion = cagra::filter_expansion_mode::AUTO;
  EXPECT_GE(check(search_slots(params, filter(0), width), filter_0, 500).recall,
            min_recall_all_slots);
}

TEST_F(CagraFilterTwoHopAllSlotsTest, RejectsWrongWidth)
{
  for (int64_t width : {10, 2016, 2047, 2080}) {
    try {
      search_slots(all_slots_params(2048), filter(0), width);
      ADD_FAILURE() << "width " << width << " was not rejected";
    } catch (raft::logic_error const& e) {
      EXPECT_NE(std::string(e.what()).find("2048"), std::string::npos) << e.what();
    }
  }
}

// select_topk = false must fail, not be ignored, wherever the search is not a PASSING_TWO_HOP
// search of a single index by MULTI_CTA.
TEST_F(CagraFilterTwoHopAllSlotsTest, RejectsOtherSearches)
{
  constexpr int64_t width = 256;
  auto rejects            = [&](cagra::search_params const& params,
                     cuvs::neighbors::filtering::base_filter const& sample_filter,
                     std::string const& what) {
    expect_rejected([&] { search_slots(params, sample_filter, width); }, what);
    // Also with a number of columns that the search would accept.
    expect_rejected([&] { search_slots(params, sample_filter, k); }, what);
  };

  cuvs::neighbors::filtering::none_sample_filter no_filter;
  for (auto algo : {cagra::search_algo::MULTI_CTA, cagra::search_algo::AUTO}) {
    auto params = all_slots_params(width);
    params.algo = algo;
    rejects(params, no_filter, "a search without a filter");
    params.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
    rejects(params, filter(0), "SCORE_ALL");
  }

  for (auto algo : {cagra::search_algo::SINGLE_CTA, cagra::search_algo::MULTI_KERNEL}) {
    auto params = all_slots_params(width);
    params.algo = algo;
    rejects(params, filter(0), "another algorithm");
  }

  for (auto algo : {cagra::search_algo::MULTI_CTA, cagra::search_algo::AUTO}) {
    auto params       = all_slots_params(width);
    params.algo       = algo;
    params.persistent = true;
    rejects(params, filter(0), "persistent");
  }

  // AUTO selects SCORE_ALL for a filter whose rows are spread uniformly.
  std::mt19937 gen(42);
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i++) {
    if (gen() % 10 == 0) { words[i / 32] |= 1u << (i % 32); }
  }
  auto params             = all_slots_params(width);
  params.filter_expansion = cagra::filter_expansion_mode::AUTO;
  rejects(params, filter(add_filter(std::move(words))), "AUTO with a uniform filter");

  params         = all_slots_params(width);
  auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, width);
  auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, width);
  const auto q   = raft::make_const_mdspan(queries->view());

  auto partition_ids = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, width);
  std::vector<const cagra::index<float, uint32_t>*> partitions{&*index, &*index};
  std::vector<cuvs::core::bitset_view<uint32_t, int64_t>> partition_bitsets(
    2, cuvs::core::bitset_view<uint32_t, int64_t>(bits[0].data_handle(), n_rows));
  expect_rejected(
    [&] {
      cagra::search(res,
                    params,
                    partitions,
                    q,
                    partition_ids.view(),
                    neighbors.view(),
                    distances.view(),
                    partition_bitsets);
    },
    "multi-partition search");

  for (size_t n_children : {1, 2}) {
    cuvs::neighbors::composite::composite_index<float, uint32_t> composite(
      std::vector<cagra::device_padded_index<float, uint32_t>*>(n_children, &*index));
    expect_rejected(
      [&] { composite.search(res, params, q, neighbors.view(), distances.view(), filter(0)); },
      "composite index search");
  }

  // The searches of an iterative build have no filter.
  cagra::graph_build_params::iterative_search_params build_search;
  build_search.select_topk = false;
  cagra::index_params index_params;
  index_params.graph_degree              = 32;
  index_params.intermediate_graph_degree = 64;
  index_params.graph_build_params        = build_search;
  expect_rejected([&] { cagra::build(res, index_params, padded->view); }, "an iterative build");
}

// Only six rows, all in one cluster, pass the filter: fewer than k.
TEST_F(CagraFilterTwoHopTest, FewerPassingRowsThanKReturnsAllOfThem)
{
  const std::vector<uint32_t> rows = {4203, 4217, 4230, 4244, 4268, 4291};
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (auto row : rows) {
    words[row / 32] |= 1u << (row % 32);
  }
  const auto found = search(two_hop_params(), add_filter(std::move(words)));
  for (int64_t q = 0; q < n_queries; q++) {
    // The first rows.size() slots must hold exactly the passing rows and the other slots must be
    // empty. The rows are sorted before the comparison, so their order is not checked.
    std::vector<uint32_t> returned(found.begin() + q * k, found.begin() + q * k + rows.size());
    std::sort(returned.begin(), returned.end());
    EXPECT_EQ(returned, rows) << "query " << q;
    for (int64_t i = rows.size(); i < k; i++) {
      EXPECT_EQ(found[q * k + i], invalid_row) << "query " << q << ", neighbor " << i;
    }
  }
}

TEST_P(CagraFilterTwoHopStoneGateTest, NoPassingRowReturnsNoNeighbors)
{
  const int f      = add_filter(std::vector<uint32_t>((n_rows + 31) / 32, 0u));
  const auto found = search(two_hop_params(), f);
  EXPECT_EQ(std::count(found.begin(), found.end(), invalid_row), n_queries * k);
}

// For a filter that is not a bitset with standard 32-bit packing, PASSING_TWO_HOP calls the
// linked filter for every node it examines and selects its seed nodes by testing random nodes with
// it.
TEST_F(CagraFilterTwoHopTest, BloomFilterFindsFilteredNeighbors)
{
  auto stream = raft::resource::get_cuda_stream(res);
  std::vector<uint32_t> host_all_rows(n_rows);
  std::iota(host_all_rows.begin(), host_all_rows.end(), 0u);
  std::vector<uint32_t> host_added;
  for (auto row : host_all_rows) {
    if (passes(0, row)) { host_added.push_back(row); }
  }
  auto all_rows = raft::make_device_vector<uint32_t, int64_t>(res, n_rows);
  auto added    = raft::make_device_vector<uint32_t, int64_t>(res, host_added.size());
  raft::copy(all_rows.data_handle(), host_all_rows.data(), host_all_rows.size(), stream);
  raft::copy(added.data_handle(), host_added.data(), host_added.size(), stream);

  // A bloom filter over the rows of filter 0. Its target false-positive rate (1e-6) is low enough
  // that no false positive is expected: one would be a passing row surrounded by filtered-out
  // rows, which PASSING_TWO_HOP may not reach.
  cuvs::core::bloom_filter bloom(
    res, n_rows, static_cast<float>(host_added.size()) / static_cast<float>(n_rows), 1e-6f);
  bloom.add(res, raft::make_const_mdspan(added.view()));

  // Build the reference filter from what the bloom filter reports as contained, so that a false
  // positive counts as a passing row.
  auto contained = raft::make_device_vector<uint8_t, int64_t>(res, n_rows);
  bloom.contains(res, raft::make_const_mdspan(all_rows.view()), contained.view());
  std::vector<uint8_t> host_contained(n_rows);
  raft::copy(host_contained.data(), contained.data_handle(), host_contained.size(), stream);
  raft::resource::sync_stream(res);
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i++) {
    if (host_contained[i]) { words[i / 32] |= 1u << (i % 32); }
  }
  const int f = add_filter(std::move(words));

  const auto found = search(two_hop_params(), cuvs::neighbors::filtering::bloom_filter(bloom));
  EXPECT_GE(filtered_recall(found, [f](int64_t) { return f; }), min_recall_two_hop);
}

TEST_P(CagraFilterTwoHopStoneGateTest, RoaringBitmapFilterFollowsBatchOffset)
{
  one_allowlist_per_query_in_batches();
}

TEST_F(CagraFilterTwoHopOddWidthTest, RoaringBitmapFilterFollowsBatchOffset)
{
  one_allowlist_per_query_in_batches();
}

// The words of filter 0 declared as a bitset of 8-bit words pass the same rows. The kernel does
// not read the words of such a bitset directly: it calls the linked filter.
TEST_F(CagraFilterTwoHopTest, BitsetOfBytesFindsFilteredNeighbors)
{
  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> bytes_filter(
    cuvs::core::bitset_view<uint32_t, int64_t>(bits[0].data_handle(), n_rows, 8));
  const auto found = search(two_hop_params(), bytes_filter);
  EXPECT_GE(filtered_recall(found, [](int64_t) { return 0; }), min_recall_two_hop);
}

// The words of a filter that passes the rows of the clusters whose number modulo `every` is in
// `kept`.
std::vector<uint32_t> cluster_filter_words(int64_t every, std::vector<int64_t> const& kept)
{
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i++) {
    if (std::find(kept.begin(), kept.end(), (i / per_cluster) % every) != kept.end()) {
      words[i / 32] |= 1u << (i % 32);
    }
  }
  return words;
}

// The words of a filter over `rows` rows that passes each row independently with probability
// `per_mille` / 1000.
std::vector<uint32_t> uniform_filter_words(uint32_t per_mille, uint32_t seed, int64_t rows = n_rows)
{
  std::mt19937 gen(seed);
  std::vector<uint32_t> words((rows + 31) / 32, 0u);
  for (int64_t i = 0; i < rows; i++) {
    if (gen() % 1000 < per_mille) { words[i / 32] |= 1u << (i % 32); }
  }
  return words;
}

// The number of bridges that the automatic count (two_hop_bridges = 0) gives a query whose bitset
// is `words`, of `rows` rows, at graph degree `degree`: two_hop_bridge_count() of the share of set
// row bits in the words that the search reads.
uint32_t automatic_bridges(std::vector<uint32_t> const& words, int64_t rows, uint32_t degree)
{
  namespace two_hop     = cuvs::neighbors::cagra::detail;
  const auto num_words  = static_cast<uint32_t>((rows + 31) / 32);
  uint64_t set_row_bits = 0;
  for (uint32_t i = 0; i < two_hop::two_hop_sample_count(num_words); i++) {
    const uint32_t w = two_hop::two_hop_sample_position(i, num_words);
    set_row_bits += std::popcount(two_hop::two_hop_sample_masked(words[w], w, num_words, rows));
  }
  return two_hop::two_hop_bridge_count(
    static_cast<float>(set_row_bits) / static_cast<float>(two_hop::two_hop_sample_rows(rows)),
    degree);
}

// The automatic number of bridges of PASSING_TWO_HOP (search_params::two_hop_bridges = 0): the
// multiple of 8 nearest to the b for which d p + b d p (1 - p) reaches 10.5, at least 8 and at most
// the degree d.
TEST(CagraFilterTwoHopBridges, AutomaticCountRule)
{
  using cuvs::neighbors::cagra::detail::two_hop_bridge_count;
  EXPECT_EQ(two_hop_bridge_count(0.02f, 32), 16u);   // (10.5 - 0.64) / 0.6272 = 15.7
  EXPECT_EQ(two_hop_bridge_count(0.04f, 32), 8u);    // 7.5
  EXPECT_EQ(two_hop_bridge_count(0.035f, 32), 8u);   // 8.7
  EXPECT_EQ(two_hop_bridge_count(0.03f, 32), 8u);    // 10.2
  EXPECT_EQ(two_hop_bridge_count(0.025f, 32), 16u);  // 12.4
  EXPECT_EQ(two_hop_bridge_count(0.015f, 32), 24u);  // 21.2
  EXPECT_EQ(two_hop_bridge_count(0.08f, 32), 8u);    // 3.4, raised to 8
  EXPECT_EQ(two_hop_bridge_count(0.5f, 32), 8u);     // d p alone is above 10.5
  EXPECT_EQ(two_hop_bridge_count(1.0f, 32), 8u);     // every row passes: there is no bridge
  EXPECT_EQ(two_hop_bridge_count(0.01f, 32), 32u);   // 32.1: every bridge
  EXPECT_EQ(two_hop_bridge_count(0.0f, 32), 32u);    // no passing row was seen: every bridge
  EXPECT_EQ(two_hop_bridge_count(0.01f, 64), 16u);   // (10.5 - 0.64) / 0.6336 = 15.6
  EXPECT_EQ(two_hop_bridge_count(0.02f, 64), 8u);    // 7.4
  EXPECT_EQ(two_hop_bridge_count(0.02f, 6), 6u);     // at most the degree
}

// The words that the automatic number of bridges reads from a bitset of `rows` rows: every word of
// a bitset of at most 512 words, the last one without its bits past the last row, otherwise 512
// distinct words at evenly spaced positions, none of them past the last row. With every bit set,
// also past the last row, the words read hold as many set bits as rows they cover.
TEST(CagraFilterTwoHopBridges, SampledWordsOfBitset)
{
  namespace two_hop = cuvs::neighbors::cagra::detail;
  struct expected {
    int64_t rows;
    uint32_t words_read;
    uint32_t last_word_read;
    uint32_t last_word_mask;
    uint64_t rows_covered;
  };
  for (auto e : {expected{4, 1, 0, 0xfu, 4},
                 expected{1000, 32, 31, 0xffu, 1000},
                 expected{16383, 512, 511, 0x7fffffffu, 16383},
                 expected{16384, 512, 511, 0xffffffffu, 16384},
                 expected{16385, 512, 511, 0xffffffffu, 16384},
                 expected{20001, 512, 624, 0xffffffffu, 16384}}) {
    const auto num_words = static_cast<uint32_t>((e.rows + 31) / 32);
    EXPECT_EQ(two_hop::two_hop_sample_count(num_words), e.words_read) << e.rows << " rows";
    EXPECT_EQ(two_hop::two_hop_sample_rows(e.rows), e.rows_covered) << e.rows << " rows";
    std::set<uint32_t> read;
    uint64_t set_bits = 0;
    for (uint32_t i = 0; i < two_hop::two_hop_sample_count(num_words); i++) {
      const uint32_t w = two_hop::two_hop_sample_position(i, num_words);
      EXPECT_LT(w, num_words) << e.rows << " rows";
      read.insert(w);
      set_bits += std::popcount(two_hop::two_hop_sample_masked(~0u, w, num_words, e.rows));
    }
    EXPECT_EQ(read.size(), e.words_read) << e.rows << " rows";
    EXPECT_EQ(*read.rbegin(), e.last_word_read) << e.rows << " rows";
    EXPECT_EQ(two_hop::two_hop_sample_masked(~0u, e.last_word_read, num_words, e.rows),
              e.last_word_mask)
      << e.rows << " rows";
    EXPECT_EQ(set_bits, e.rows_covered) << e.rows << " rows";
  }
}

// A search that follows only the nearest bridges ranks the bridges of a parent node with one thread
// per graph entry, so its thread block has at least graph_degree threads. Other searches, including
// those that follow every bridge, have no such minimum.
TEST(CagraFilterTwoHopBridges, ThreadBlockForRankingBridges)
{
  using cuvs::neighbors::cagra::detail::two_hop_min_block_size;
  EXPECT_EQ(two_hop_min_block_size(true, 0, 128), 128u);    // automatic number
  EXPECT_EQ(two_hop_min_block_size(true, 127, 128), 128u);  // the 127 nearest
  EXPECT_EQ(two_hop_min_block_size(true, 128, 128), 0u);    // every bridge
  EXPECT_EQ(two_hop_min_block_size(true, kTwoHopEveryBridge, 128), 0u);
  EXPECT_EQ(two_hop_min_block_size(false, 0, 128), 0u);  // SCORE_ALL
}

// cagra::search plans the automatic number of bridges (0) as kTwoHopEveryBridge when no number
// below the graph degree can apply: on an index with source indices, or with a filter without
// bitset words, when the filtering rate is not in (0, 1) or gives the graph degree. The plan of
// such a search, as that of kTwoHopEveryBridge, has no minimum thread block and reserves no shared
// memory for the distances of the bridges: the plan takes both from two_hop_min_block_size.
// Explicit numbers and SCORE_ALL are not changed.
TEST(CagraFilterTwoHopBridges, PlannedCountWhenNoCountCanApply)
{
  using cuvs::neighbors::cagra::detail::planned_two_hop_bridges;
  using cuvs::neighbors::cagra::detail::two_hop_min_block_size;
  constexpr uint32_t degree = 128;
  cagra::search_params params;
  params.filter_expansion = cagra::filter_expansion_mode::PASSING_TWO_HOP;
  // Bitset words on an index without source indices: each query takes its number from its bitset.
  // Without a rate, cagra::search passes a filtering rate of 0.
  params.filtering_rate = 0.0f;
  EXPECT_EQ(planned_two_hop_bridges(params, degree, true, false), 0u);
  EXPECT_EQ(two_hop_min_block_size(true, 0u, degree), degree);
  for (float rate : {0.0f, -1.0f, 1.0f, std::numeric_limits<float>::quiet_NaN()}) {
    params.filtering_rate = rate;
    for (bool source_indices : {true, false}) {
      for (bool bitset_words : {true, false}) {
        if (bitset_words && !source_indices) { continue; }
        const uint32_t planned =
          planned_two_hop_bridges(params, degree, bitset_words, source_indices);
        EXPECT_EQ(planned, kTwoHopEveryBridge)
          << "filtering_rate " << rate << ", source indices " << source_indices << ", bitset words "
          << bitset_words;
        EXPECT_EQ(two_hop_min_block_size(true, planned, degree), 0u);
      }
    }
  }
  // A rate that gives a number below the degree: the search takes it from the rate (16 at degree
  // 32 and a rate of 0.98, 8 at degree 128).
  params.filtering_rate = 0.98f;
  EXPECT_EQ(planned_two_hop_bridges(params, 32, false, true), 0u);
  EXPECT_EQ(planned_two_hop_bridges(params, degree, true, true), 0u);
  EXPECT_EQ(planned_two_hop_bridges(params, degree, false, false), 0u);
  // A rate that gives the degree (1% of the rows pass, degree 32): every bridge.
  params.filtering_rate = 0.99f;
  EXPECT_EQ(planned_two_hop_bridges(params, 32, false, true), kTwoHopEveryBridge);
  params.filtering_rate = 0.0f;
  for (uint32_t bridges : {1u, 127u, 128u, kTwoHopEveryBridge}) {
    params.two_hop_bridges = bridges;
    EXPECT_EQ(planned_two_hop_bridges(params, degree, false, true), bridges);
  }
  params.two_hop_bridges  = 0;
  params.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
  EXPECT_EQ(planned_two_hop_bridges(params, degree, false, true), 0u);
}

// A hand-made graph that shows which bridges the second hop follows. Its rows lie on the first
// axis (their other coordinates are 0):
//   - the target, at 0.25, which passes the filter;
//   - 32 bridges, at 1, 2, ..., 32, which fail it;
//   - 100,000 other rows that pass it, at 100 and beyond, where a search starts. The graph row of
//     each holds the 32 bridges, the bridge at 1 last;
//   - 32 dead ends, at -1000 and below, which fail it.
// The graph row of the bridge at 1 holds the target. The rows of the other bridges, of the target
// and of the dead ends hold dead ends only, so the target is reached only through the bridge at 1.
// Queries 0-7 lie at 0, where the bridge at 1 is the nearest. Queries 8-15 lie at 6, where the
// bridges at 6, 5, 7, 4, 8, 3, 9, 2 and 10 are nearer and the one at 11 is as near and earlier in
// the graph rows, so the bridge at 1 is the 11th nearest.
TEST(CagraFilterTwoHopBridges, NearestBridgesAreFollowedFirst)
{
  raft::resources res;
  auto stream                      = raft::resource::get_cuda_stream(res);
  constexpr int64_t dim            = 16;
  constexpr int64_t degree         = 32;
  constexpr int64_t passing        = 100001;
  constexpr int64_t target         = 3205;  // 31 other rows that pass share its bitset word
  constexpr int64_t first_bridge   = passing;
  constexpr int64_t first_dead_end = first_bridge + degree;
  constexpr int64_t rows           = first_dead_end + degree;
  constexpr int64_t n_q            = 16;
  constexpr int64_t top            = 10;

  std::vector<float> host_rows(rows * dim, 0.0f);
  std::vector<uint32_t> graph(rows * degree);
  std::vector<uint32_t> words((rows + 31) / 32, 0u);
  auto to_dead_ends = [&](int64_t row) {
    for (int64_t j = 0; j < degree; j++) {
      graph[row * degree + j] = static_cast<uint32_t>(first_dead_end + j);
    }
  };
  for (int64_t row = 0; row < passing; row++) {
    words[row / 32] |= 1u << (row % 32);
    if (row == target) {
      host_rows[row * dim] = 0.25f;
      to_dead_ends(row);
      continue;
    }
    host_rows[row * dim] = 100.0f + 0.001f * static_cast<float>(row);
    for (int64_t j = 0; j < degree; j++) {  // the bridges at 2, 3, ..., 32, then the one at 1
      graph[row * degree + j] = static_cast<uint32_t>(first_bridge + (j + 1) % degree);
    }
  }
  for (int64_t j = 0; j < degree; j++) {
    host_rows[(first_bridge + j) * dim]   = static_cast<float>(j + 1);
    host_rows[(first_dead_end + j) * dim] = -1000.0f - static_cast<float>(j);
    to_dead_ends(first_bridge + j);
    to_dead_ends(first_dead_end + j);
  }
  graph[first_bridge * degree] = static_cast<uint32_t>(target);
  std::vector<float> host_queries(n_q * dim, 0.0f);
  for (int64_t q = n_q / 2; q < n_q; q++) {
    host_queries[q * dim] = 6.0f;
  }

  auto dataset = raft::make_device_matrix<float, int64_t>(res, rows, dim);
  auto queries = raft::make_device_matrix<float, int64_t>(res, n_q, dim);
  auto bitset  = raft::make_device_vector<uint32_t, int64_t>(res, words.size());
  raft::copy(dataset.data_handle(), host_rows.data(), host_rows.size(), stream);
  raft::copy(queries.data_handle(), host_queries.data(), host_queries.size(), stream);
  raft::copy(bitset.data_handle(), words.data(), words.size(), stream);
  cuvs::neighbors::test::padded_device_matrix_for_cagra<float> padded(
    res, raft::make_const_mdspan(dataset.view()));
  cagra::index<float, uint32_t> graph_index(
    res,
    cuvs::distance::DistanceType::L2Expanded,
    padded.view,
    raft::make_host_matrix_view<const uint32_t, int64_t>(graph.data(), rows, degree));
  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(
    cuvs::core::bitset_view<uint32_t, int64_t>(bitset.data_handle(), rows));

  // Whether each query finds the target.
  auto finds_target = [&](uint32_t bridges, uint32_t max_iterations) {
    cagra::search_params params;
    params.algo                 = cagra::search_algo::MULTI_CTA;
    params.itopk_size           = 32;
    params.max_iterations       = max_iterations;
    params.num_random_samplings = 1;
    params.filter_expansion     = cagra::filter_expansion_mode::PASSING_TWO_HOP;
    params.two_hop_bridges      = bridges;
    auto neighbors              = raft::make_device_matrix<uint32_t, int64_t>(res, n_q, top);
    auto distances              = raft::make_device_matrix<float, int64_t>(res, n_q, top);
    cagra::search(res,
                  params,
                  graph_index,
                  raft::make_const_mdspan(queries.view()),
                  neighbors.view(),
                  distances.view(),
                  filter);
    std::vector<uint32_t> found(n_q * top);
    raft::copy(found.data(), neighbors.data_handle(), found.size(), stream);
    raft::resource::sync_stream(res);
    std::vector<bool> out(n_q);
    for (int64_t q = 0; q < n_q; q++) {
      const auto first = found.begin() + q * top;
      out[q] = std::find(first, first + top, static_cast<uint32_t>(target)) != first + top;
    }
    return out;
  };

  // A search of one iteration returns its random seed nodes: no query starts from the target.
  const auto seeds = finds_target(0, 1);
  for (int64_t q = 0; q < n_q; q++) {
    ASSERT_FALSE(seeds[q]) << "query " << q << " drew the target as a seed node";
  }
  // Nearly every row passes, so the automatic number of bridges is the smallest, 8.
  ASSERT_EQ(automatic_bridges(words, rows, degree), 8u);
  for (uint32_t bridges : {1u, 4u, 8u, 10u, 11u, 16u, 31u, 32u, 33u, kTwoHopEveryBridge, 0u}) {
    const auto found     = finds_target(bridges, 3);
    const uint32_t count = bridges == 0 ? 8u : bridges;
    for (int64_t q = 0; q < n_q; q++) {
      const bool target_found = found[q];
      EXPECT_EQ(target_found, q < n_q / 2 || count >= 11)
        << "two_hop_bridges " << bridges << ", query " << q;
    }
  }
}

// The units of search_params::two_hop_stone_gate in the filter flags: steps of 1/16, at least one
// step for a gate above 0, none for 0 (automatic, which adds no stepping stones yet), for a
// negative gate (never) and for one that is not a number (which the search rejects), and at most
// the graph degree plus one (such a gate is always open).
TEST(CagraFilterTwoHopStones, GateUnits)
{
  namespace two_hop = cuvs::neighbors::cagra::detail;
  auto units        = [](float gate, uint32_t degree) {
    return two_hop::two_hop_stone_gate_bits(gate, degree) >> two_hop::kCagraFilterStoneGateShift;
  };
  EXPECT_EQ(cagra::search_params{}.two_hop_stone_gate, 0.0f);  // automatic
  EXPECT_EQ(units(0.0f, 32), 0u);
  EXPECT_EQ(units(-1.0f, 32), 0u);
  EXPECT_EQ(units(-std::numeric_limits<float>::infinity(), 32), 0u);
  EXPECT_EQ(units(std::numeric_limits<float>::quiet_NaN(), 32), 0u);
  EXPECT_EQ(units(0.001f, 32), 1u);
  EXPECT_EQ(units(2.5f, 32), 40u);
  EXPECT_EQ(units(4.0f, 32), 64u);
  EXPECT_EQ(units(1000.0f, 32), 33u * 16u);
  EXPECT_EQ(units(std::numeric_limits<float>::infinity(), 64), 65u * 16u);
}

// The traversed hash table of a MULTI_CTA search is sized from the nodes that the thread blocks of
// a query register in it: the parents, one per iteration, and the results that are not parents.
// By default the larger of the two is taken, as the parents usually stay in the result list. With
// stepping stones, and in a small PASSING_TWO_HOP launch with search_params::two_hop_low_latency,
// they add up: a stone leaves the result list after its expansion, and the nodes that a step brings
// all pass the filter and replace the parents in it. At itopk 2048 (64 thread blocks of 32 entries)
// and 25 iterations, that is 3648 nodes instead of 2048; at 128 thread blocks and 6 iterations,
// 4864 instead of 4096, which is more than half of the 8192 entries that the smaller number
// selects.
TEST(CagraFilterTwoHopStones, TraversedTableHoldsParentsAndResults)
{
  using cuvs::neighbors::cagra::detail::multi_cta_search::max_traversed_nodes;
  static_assert(max_traversed_nodes(64, 32, 25, false) == 64 * 32);
  static_assert(max_traversed_nodes(64, 32, 25, true) == 64 * (32 + 25));
  static_assert(max_traversed_nodes(4, 32, 40, false) == 4 * 40);
  static_assert(max_traversed_nodes(4, 32, 40, true) == 4 * (32 + 40));
  static_assert(max_traversed_nodes(128, 32, 6, false) == 4096);
  static_assert(max_traversed_nodes(128, 32, 6, true) == 4864);
  EXPECT_EQ(max_traversed_nodes(64, 32, 25, true), std::uint64_t{3648});
}

// Stepping stones carry the search across rows that are filtered out. No passing row of this graph
// has a passing neighbor: every passing row links to the same bridges, which link only to rows
// that are filtered out too (second bridges), whose rows lead to the target. Without stones the
// search never leaves its seed nodes. With them, the nearest bridge enters the itopk list, is
// expanded in the next step, and the second hop of that expansion reaches the target. No
// filtered-out row is returned, with the k nearest rows and with every result slot, also after two
// iterations, when the stone is the nearest node in the result buffer but was not expanded.
TEST(CagraFilterTwoHopStones, StonesCrossRowsThatAreFilteredOut)
{
  raft::resources res;
  auto stream                    = raft::resource::get_cuda_stream(res);
  constexpr int64_t dim          = 16;
  constexpr int64_t degree       = 32;
  constexpr int64_t passing      = 100001;
  constexpr int64_t target       = 3205;
  constexpr int64_t first_bridge = passing;
  constexpr int64_t first_second = first_bridge + degree;
  constexpr int64_t rows         = first_second + degree;
  constexpr int64_t n_q          = 16;
  constexpr int64_t top          = 10;
  constexpr int64_t slots        = 32;  // every result slot of itopk_size 32

  std::vector<float> host_rows(rows * dim, 0.0f);
  std::vector<uint32_t> graph(rows * degree);
  std::vector<uint32_t> words((rows + 31) / 32, 0u);
  auto link_to = [&](int64_t row, int64_t first) {
    for (int64_t j = 0; j < degree; j++) {
      graph[row * degree + j] = static_cast<uint32_t>(first + j);
    }
  };
  for (int64_t row = 0; row < passing; row++) {
    words[row / 32] |= 1u << (row % 32);
    host_rows[row * dim] = row == target ? 0.25f : 100.0f + 0.001f * static_cast<float>(row);
    link_to(row, first_bridge);
  }
  for (int64_t j = 0; j < degree; j++) {
    host_rows[(first_bridge + j) * dim] = static_cast<float>(j + 1);
    host_rows[(first_second + j) * dim] = -1000.0f - static_cast<float>(j);
    link_to(first_bridge + j, first_second);
    link_to(first_second + j, first_second);
    graph[(first_second + j) * degree] = static_cast<uint32_t>(target);
  }
  std::vector<float> host_queries(n_q * dim, 0.0f);
  for (int64_t q = 0; q < n_q; q++) {
    host_queries[q * dim + 1] = 0.01f * static_cast<float>(q);
  }

  auto dataset = raft::make_device_matrix<float, int64_t>(res, rows, dim);
  auto queries = raft::make_device_matrix<float, int64_t>(res, n_q, dim);
  auto bitset  = raft::make_device_vector<uint32_t, int64_t>(res, words.size());
  raft::copy(dataset.data_handle(), host_rows.data(), host_rows.size(), stream);
  raft::copy(queries.data_handle(), host_queries.data(), host_queries.size(), stream);
  raft::copy(bitset.data_handle(), words.data(), words.size(), stream);
  cuvs::neighbors::test::padded_device_matrix_for_cagra<float> padded(
    res, raft::make_const_mdspan(dataset.view()));
  cagra::index<float, uint32_t> graph_index(
    res,
    cuvs::distance::DistanceType::L2Expanded,
    padded.view,
    raft::make_host_matrix_view<const uint32_t, int64_t>(graph.data(), rows, degree));
  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(
    cuvs::core::bitset_view<uint32_t, int64_t>(bitset.data_handle(), rows));

  // The rows returned for each query: the k nearest, or every result slot that holds a row.
  auto search = [&](float gate, uint32_t max_iterations, bool select_topk) {
    cagra::search_params params;
    params.algo                 = cagra::search_algo::MULTI_CTA;
    params.itopk_size           = slots;
    params.max_iterations       = max_iterations;
    params.num_random_samplings = 1;
    params.filter_expansion     = cagra::filter_expansion_mode::PASSING_TWO_HOP;
    params.two_hop_stone_gate   = gate;
    params.select_topk          = select_topk;
    const int64_t width         = select_topk ? top : slots;
    auto neighbors              = raft::make_device_matrix<uint32_t, int64_t>(res, n_q, width);
    auto distances              = raft::make_device_matrix<float, int64_t>(res, n_q, width);
    cagra::search(res,
                  params,
                  graph_index,
                  raft::make_const_mdspan(queries.view()),
                  neighbors.view(),
                  distances.view(),
                  filter);
    std::vector<uint32_t> found(n_q * width);
    raft::copy(found.data(), neighbors.data_handle(), found.size(), stream);
    raft::resource::sync_stream(res);
    std::vector<std::vector<uint32_t>> out(n_q);
    for (int64_t q = 0; q < n_q; q++) {
      for (int64_t i = 0; i < width; i++) {
        if (found[q * width + i] != invalid_row) { out[q].push_back(found[q * width + i]); }
      }
    }
    return out;
  };

  // A search of one iteration returns its random seed nodes: no query starts from the target.
  for (const auto& found : search(4.0f, 1, true)) {
    ASSERT_EQ(std::count(found.begin(), found.end(), static_cast<uint32_t>(target)), 0);
  }
  for (bool select_topk : {true, false}) {
    for (float gate : {-1.0f, 4.0f}) {
      for (uint32_t max_iterations : {2u, 3u}) {
        const auto found = search(gate, max_iterations, select_topk);
        for (int64_t q = 0; q < n_q; q++) {
          for (uint32_t row : found[q]) {
            EXPECT_LT(row, static_cast<uint32_t>(passing))
              << "query " << q << " returned a filtered-out row, gate " << gate << ", iterations "
              << max_iterations << ", select_topk " << select_topk;
          }
          const bool target_found =
            std::count(found[q].begin(), found[q].end(), static_cast<uint32_t>(target)) > 0;
          EXPECT_EQ(target_found, gate > 0.0f && max_iterations == 3)
            << "query " << q << ", gate " << gate << ", iterations " << max_iterations
            << ", select_topk " << select_topk;
        }
      }
    }
  }
}

// A stepping-stone gate that is not a number is rejected by every search: a PASSING_TWO_HOP search
// that follows the nearest bridges, one that follows every bridge (which adds no stones), and a
// SCORE_ALL search (which ignores the gate).
TEST_F(CagraFilterTwoHopTest, NaNStoneGateIsRejected)
{
  // The search throws, and its message names the stepping-stone gate.
  auto expect_rejected = [&](cagra::search_params const& params, const char* what) {
    try {
      search(params, 0);
      ADD_FAILURE() << what << ": the search did not throw";
    } catch (raft::exception const& e) {
      EXPECT_NE(std::string(e.what()).find("two_hop_stone_gate"), std::string::npos)
        << what << ": " << e.what();
    }
  };
  auto params               = two_hop_params();
  params.two_hop_stone_gate = std::numeric_limits<float>::quiet_NaN();
  expect_rejected(params, "nearest bridges");
  params.two_hop_bridges = kTwoHopEveryBridge;
  expect_rejected(params, "every bridge");
  params.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
  expect_rejected(params, "SCORE_ALL");
}

// A negative stepping-stone gate means no stepping stones: on a filter that passes 2% of the rows
// uniformly, with the setting of StonesWithUniformFilterInEachEntryPoint, where a gate of 4 changes
// the rows of a search that follows the nearest bridges, every negative gate returns the rows of
// -1, and so it does in a search that follows every bridge. Gate 0 (automatic) currently adds no
// stones either: this is the one check of that, and it changes when the automatic choice adds
// stones. A SCORE_ALL search accepts a negative gate (its rows are not compared: with several
// thread blocks per query they can differ from one call to the next).
TEST_F(CagraFilterTwoHopTest, NegativeStoneGateAddsNoStones)
{
  const int f              = add_filter(uniform_filter_words(20, 7));
  auto params              = two_hop_params();
  params.itopk_size        = 32;
  params.max_iterations    = 8;
  params.thread_block_size = 64;
  for (uint32_t bridges : {8u, kTwoHopEveryBridge}) {
    params.two_hop_bridges    = bridges;
    params.two_hop_stone_gate = -1.0f;
    const auto without        = search(params, f);
    params.two_hop_stone_gate = -std::numeric_limits<float>::infinity();
    EXPECT_EQ(search(params, f), without) << "gate -inf, bridges " << bridges;
    if (bridges == 8u) {
      params.two_hop_stone_gate = 0.0f;
      EXPECT_EQ(search(params, f), without) << "gate 0 (automatic, no stones yet)";
      params.two_hop_stone_gate = 4.0f;
      EXPECT_NE(search(params, f), without);
    }
  }
  params.filter_expansion   = cagra::filter_expansion_mode::SCORE_ALL;
  params.two_hop_stone_gate = -1.0f;
  EXPECT_NO_THROW(search(params, f));
}

// Stepping stones on a filter whose passing rows are scattered: one row in fifty passes, so a
// parent node has about 0.6 passing neighbors and a gate of 4 is open in nearly every step. One
// thread block per query (itopk_size 32) and few iterations, searched with a small entry point (64
// threads), with those for up to 1024 threads (512 and 1024), and with the grid of
// EachTraversalRunsItsOwnKernel, for which the launcher can select the resident variant of the
// small entry point. With a gate of 4 each search returns other rows than without stones, so
// stones were inserted, and every returned row passes the filter. (Recall is not compared: the
// fixture's graph is made of disconnected clusters, where stones at this small number of
// iterations take result slots that passing rows would fill.)
TEST_F(CagraFilterTwoHopTest, StonesWithUniformFilterInEachEntryPoint)
{
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i += 50) {
    words[i / 32] |= 1u << (i % 32);
  }
  const int f = add_filter(std::move(words));
  auto stream = raft::resource::get_cuda_stream(res);
  // The rows found for `rows` queries (the fixture's queries, repeated); every row returned must
  // pass the filter.
  auto search_rows = [&](float gate, uint32_t block, int64_t rows) {
    auto params               = two_hop_params();
    params.itopk_size         = 32;
    params.max_iterations     = 8;
    params.thread_block_size  = block;
    params.max_queries        = rows;
    params.two_hop_stone_gate = gate;
    auto many_queries         = raft::make_device_matrix<float, int64_t>(res, rows, n_dim);
    for (int64_t r = 0; r < rows; r += n_queries) {
      raft::copy(many_queries.data_handle() + r * n_dim,
                 queries->data_handle(),
                 std::min(n_queries, rows - r) * n_dim,
                 stream);
    }
    auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, rows, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res, rows, k);
    cagra::search(res,
                  params,
                  *index,
                  raft::make_const_mdspan(many_queries.view()),
                  neighbors.view(),
                  distances.view(),
                  filter(f));
    std::vector<uint32_t> found(rows * k);
    raft::copy(found.data(), neighbors.data_handle(), found.size(), stream);
    raft::resource::sync_stream(res);
    for (auto row : found) {
      if (row != invalid_row) { EXPECT_TRUE(passes(f, row)) << "returned row " << row; }
    }
    return found;
  };
  const int64_t grid_rows =
    28 * static_cast<int64_t>(raft::resource::get_device_properties(res).multiProcessorCount);
  const std::pair<uint32_t, int64_t> searches[] = {
    {64, n_queries}, {512, n_queries}, {1024, n_queries}, {64, grid_rows}};
  for (auto [block, rows] : searches) {
    SCOPED_TRACE("thread_block_size " + std::to_string(block) + ", " + std::to_string(rows) +
                 " queries");
    const auto without_stones = search_rows(-1.0f, block, rows);
    const auto with_stones    = search_rows(4.0f, block, rows);
    EXPECT_NE(with_stones, without_stones);
  }
}

// two_hop_bridges = b below graph_degree (32) follows the b bridges nearest to the query, and b of
// graph_degree or more every bridge, on a clustered filter and on a uniform one.
TEST_P(CagraFilterTwoHopStoneGateTest, BridgeCountsFindFilteredNeighbors)
{
  const int uniform = add_filter(uniform_filter_words(20, 11));
  for (int f : {0, uniform}) {
    for (uint32_t bridges : {1u, 4u, 8u, 16u, 31u, 32u, 1000u}) {
      auto params            = two_hop_params();
      params.two_hop_bridges = bridges;
      EXPECT_GE(filtered_recall(search(params, f), [f](int64_t) { return f; }), min_recall_two_hop)
        << "filter " << f << ", two_hop_bridges " << bridges;
    }
  }
}

// A number of bridges of graph_degree or more follows every bridge, in graph order, and computes
// no distance for them, which is the search before two_hop_bridges existed. With one thread block
// per query and a filter under which no step finds more child nodes than the result buffer holds,
// the search is repeatable, so every such number returns the same rows.
TEST_F(CagraFilterTwoHopTest, BridgeCountOfDegreeOrMoreFollowsEveryBridge)
{
  const int f             = add_filter(uniform_filter_words(10, 12));
  auto params             = two_hop_params();
  params.itopk_size       = 32;
  params.two_hop_bridges  = 32;
  const auto every_bridge = search(params, f);
  for (int64_t q = 0; q < n_queries; q++) {
    hits(every_bridge, q, f);  // every row passes the filter, once
  }
  for (uint32_t bridges : {32u, 33u, 64u, std::numeric_limits<uint32_t>::max()}) {
    params.two_hop_bridges = bridges;
    EXPECT_EQ(search(params, f), every_bridge) << "two_hop_bridges " << bridges;
  }
}

// The automatic number of bridges (the default) at several pass rates: clustered filters that pass
// one cluster in 50, one in 10 and three in 10, and uniform filters that pass 5% and 30% of the
// rows.
TEST_P(CagraFilterTwoHopStoneGateTest, AutomaticBridgeCountFindsFilteredNeighbors)
{
  const std::vector<int> filters = {add_filter(cluster_filter_words(50, {1})),
                                    0,
                                    add_filter(cluster_filter_words(10, {1, 4, 7})),
                                    add_filter(uniform_filter_words(50, 13)),
                                    add_filter(uniform_filter_words(300, 14))};
  for (int f : filters) {
    EXPECT_GE(filtered_recall(search(two_hop_params(), f), [f](int64_t) { return f; }),
              min_recall_two_hop)
      << "filter " << f;
  }
}

INSTANTIATE_TEST_SUITE_P(StoneGate,
                         CagraFilterTwoHopStoneGateTest,
                         ::testing::Values(-1.0f, 4.0f),
                         [](::testing::TestParamInfo<float> const& info) {
                           return info.param < 0.0f ? std::string("Off") : std::string("Four");
                         });

// The automatic number of bridges with one bitset per query: the filters of the queries pass
// different shares of the rows, so the queries follow different numbers of bridges, and the query
// with a null pointer is not filtered. Batches of five queries read their pointers at an offset.
TEST_F(CagraFilterTwoHopTest, AutomaticBridgeCountWithQueryBitsets)
{
  const int sparse             = add_filter(cluster_filter_words(50, {1}));
  const int dense              = add_filter(uniform_filter_words(300, 15));
  constexpr int64_t unfiltered = 7;
  auto filter_of               = [=](int64_t q) {
    return q == unfiltered ? -1 : q % 3 == 0 ? sparse : q % 3 == 1 ? 0 : dense;
  };
  auto pointers        = query_pointers(filter_of);
  auto params          = two_hop_params();
  params.max_queries   = 5;
  params.query_bitsets = as_query_bitsets(pointers);
  const auto found     = search(params, 0);
  EXPECT_GE(filtered_recall(found, filter_of), min_recall_two_hop);
  // The unfiltered query may miss at most one of its k exact nearest rows.
  EXPECT_GE(hits(found, unfiltered, -1), k - 1) << "the query with a null pointer";
}

// A filter without bitset words: the automatic number of bridges comes from filtering_rate when it
// is above 0 (8 for 0.9, 16 for 0.98), and every bridge is followed otherwise.
TEST_F(CagraFilterTwoHopTest, AutomaticBridgeCountFromFilteringRate)
{
  // Filter 0: the clusters of 100 rows whose number is 3 modulo 10.
  cuvs::neighbors::filtering::udf_filter udf_filter(
    "__device__ bool cuvs_filter_udf(uint32_t, source_index_t row, void*) {"
    " return (row / 100) % 10 == 3; }");
  for (float rate : {-1.0f, known_filtering_rate, 0.98f}) {
    auto params           = two_hop_params();
    params.filtering_rate = rate;
    EXPECT_GE(filtered_recall(search(params, udf_filter), [](int64_t) { return 0; }),
              min_recall_two_hop)
      << "filtering_rate " << rate;
  }
}

// The automatic number of bridges is the count that automatic_bridges() computes from the words
// that the search reads from the bitset. With one thread block per query and a uniform filter the
// search is repeatable, so the default returns the rows of that explicit count, and another count
// other rows. The filters pass 2% and 4% of the rows (16 and 8 bridges), and 0.5%, for which the
// count is the graph degree: the default then returns the rows of every bridge.
TEST_F(CagraFilterTwoHopSpreadTest, AutomaticCountIsTheSampledCount)
{
  struct expected {
    uint32_t per_mille;
    uint32_t count;
    uint32_t other;
  };
  auto params       = two_hop_params();
  params.itopk_size = 32;
  for (auto e : {expected{20, 16, 8}, expected{40, 8, 16}, expected{5, 32, 16}}) {
    const int f = add_filter(uniform_filter_words(e.per_mille, 20 + e.per_mille));
    ASSERT_EQ(automatic_bridges(host_bits[f], n_rows, 32), e.count) << e.per_mille << " per mille";
    params.two_hop_bridges = 0;
    const auto automatic   = search(params, f);
    filtered_recall(automatic, [f](int64_t) { return f; });  // every row passes, once
    params.two_hop_bridges = e.count;
    EXPECT_EQ(automatic, search(params, f)) << e.per_mille << " per mille";
    params.two_hop_bridges = e.other;
    EXPECT_NE(automatic, search(params, f)) << e.per_mille << " per mille";
  }
}

// The automatic number of bridges with one bitset per query: each query follows the count of its
// own bitset (uniform filters that pass 0.5%, 2% and 4% of the rows: 32, 16 and 8 bridges), and the
// query with a null pointer is not filtered. Batches of five queries read their pointers at an
// offset.
TEST_F(CagraFilterTwoHopSpreadTest, AutomaticCountPerQueryBitset)
{
  const std::vector<int> filters     = {add_filter(uniform_filter_words(5, 61)),
                                        add_filter(uniform_filter_words(20, 62)),
                                        add_filter(uniform_filter_words(40, 63))};
  const std::vector<uint32_t> counts = {32, 16, 8};
  for (size_t i = 0; i < filters.size(); i++) {
    ASSERT_EQ(automatic_bridges(host_bits[filters[i]], n_rows, 32), counts[i]) << "filter " << i;
  }
  constexpr int64_t unfiltered = 7;
  auto filter_of       = [&filters](int64_t q) { return q == unfiltered ? -1 : filters[q % 3]; };
  auto pointers        = query_pointers(filter_of);
  auto params          = two_hop_params();
  params.itopk_size    = 32;
  params.max_queries   = 5;
  params.query_bitsets = as_query_bitsets(pointers);
  const auto automatic = search(params, 0);
  filtered_recall(automatic, filter_of);  // every row passes the filter of its query, once
  for (uint32_t count : counts) {
    params.two_hop_bridges = count;
    const auto found       = search(params, 0);
    int64_t differ         = 0;  // queries of the other counts whose rows differ
    for (int64_t q = 0; q < n_queries; q++) {
      const bool same =
        std::equal(found.begin() + q * k, found.begin() + (q + 1) * k, automatic.begin() + q * k);
      if (q == unfiltered || counts[q % 3] == count) {
        EXPECT_TRUE(same) << "query " << q << ", two_hop_bridges " << count;
      } else {
        differ += same ? 0 : 1;
      }
    }
    EXPECT_GT(differ, 0) << "two_hop_bridges " << count;
  }
}

// The bits of the last word of a bitset past its last row are not counted. The index holds the
// first 16,010 rows (501 words, the last with 10 rows), 243 of which pass: 1.52%, 24 bridges. The
// 22 bits past the last row are set; counted, they would give 1.66% and 16 bridges.
TEST_F(CagraFilterTwoHopSpreadTest, AutomaticCountIgnoresBitsPastTheLastRow)
{
  constexpr int64_t rows = 16010;
  cuvs::neighbors::test::padded_device_matrix_for_cagra<float> small_padded(
    res, raft::make_device_matrix_view<const float, int64_t>(dataset->data_handle(), rows, n_dim));
  cagra::index_params index_params;
  index_params.metric                    = cuvs::distance::DistanceType::L2Expanded;
  index_params.graph_degree              = 32;
  index_params.intermediate_graph_degree = 64;
  index_params.graph_build_params =
    cagra::graph_build_params::nn_descent_params(index_params.intermediate_graph_degree);
  const auto small_index = cagra::build(res, index_params, small_padded.view);

  std::vector<uint32_t> words((rows + 31) / 32, 0u);
  std::mt19937 gen(71);
  for (int64_t passing = 0; passing < 243;) {
    const auto row = static_cast<int64_t>(gen() % rows);
    if (((words[row / 32] >> (row % 32)) & 1u) == 0) {
      words[row / 32] |= 1u << (row % 32);
      passing++;
    }
  }
  words.back() |= ~((1u << (rows % 32)) - 1u);
  ASSERT_EQ(automatic_bridges(words, rows, 32), 24u);
  ASSERT_EQ(cuvs::neighbors::cagra::detail::two_hop_bridge_count(265.0f / rows, 32), 16u);
  const int f = add_filter(words);

  auto params          = two_hop_params();
  params.itopk_size    = 32;
  const auto automatic = search(small_index, params, filter(f, rows));
  for (uint32_t row : automatic) {
    EXPECT_TRUE(row == invalid_row || (row < rows && ((words[row / 32] >> (row % 32)) & 1u)))
      << "returned row " << row;
  }
  params.two_hop_bridges = 24;
  EXPECT_EQ(automatic, search(small_index, params, filter(f, rows)));
  params.two_hop_bridges = 16;
  EXPECT_NE(automatic, search(small_index, params, filter(f, rows)));
}

// With source indices the bitset is indexed by source index, so its words do not give the share of
// the graph's nodes that pass: the automatic number of bridges comes from filtering_rate, and is
// every bridge without one. Node i is row 2 i of a table of 2 n_rows rows. The nodes pass at 1% and
// the odd rows, which no node maps to, at 50%; read as node bits, the bitset would give 8 bridges.
TEST_F(CagraFilterTwoHopSpreadTest, AutomaticCountWithSourceIndices)
{
  constexpr int64_t table_rows = 2 * n_rows;
  std::vector<uint32_t> source(n_rows);
  for (int64_t i = 0; i < n_rows; i++) {
    source[i] = static_cast<uint32_t>(2 * i);
  }
  index->update_source_indices(
    res, raft::make_host_vector_view<const uint32_t, int64_t>(source.data(), n_rows));
  std::mt19937 gen(81);
  std::vector<uint32_t> words((table_rows + 31) / 32, 0u);
  for (int64_t row = 0; row < table_rows; row++) {
    if (gen() % 1000 < (row % 2 == 0 ? 10u : 500u)) { words[row / 32] |= 1u << (row % 32); }
  }
  ASSERT_EQ(automatic_bridges(words, n_rows, 32), 8u);
  const int f = add_filter(words);

  auto params          = two_hop_params();
  params.itopk_size    = 32;
  const auto automatic = search(params, filter(f, table_rows));
  for (uint32_t row : automatic) {
    EXPECT_TRUE(row == invalid_row ||
                (row % 2 == 0 && row < table_rows && ((words[row / 32] >> (row % 32)) & 1u)))
      << "returned row " << row;
  }
  params.two_hop_bridges = 32;
  EXPECT_EQ(automatic, search(params, filter(f, table_rows)));
  params.two_hop_bridges = 8;
  EXPECT_NE(automatic, search(params, filter(f, table_rows)));
  // A filtering rate of 0.98 gives 16 bridges.
  params.filtering_rate  = 0.98f;
  params.two_hop_bridges = 0;
  const auto from_rate   = search(params, filter(f, table_rows));
  params.two_hop_bridges = 16;
  EXPECT_EQ(from_rate, search(params, filter(f, table_rows)));
  EXPECT_NE(from_rate, automatic);
}

// Two nodes share each source row (node i is row i / 2), so the bitset has fewer bits than the
// graph has nodes. The automatic number of bridges does not read it: without a filtering rate the
// search follows every bridge. The first bitset has a buffer of its own size; the buffer of the
// second continues past its rows with set words, so that reading the first n_rows bits of it as
// node bits would give 8 bridges.
TEST_F(CagraFilterTwoHopSpreadTest, AutomaticCountWithSharedSourceRows)
{
  constexpr int64_t table_rows = n_rows / 2;
  std::vector<uint32_t> source(n_rows);
  for (int64_t i = 0; i < n_rows; i++) {
    source[i] = static_cast<uint32_t>(i / 2);
  }
  index->update_source_indices(
    res, raft::make_host_vector_view<const uint32_t, int64_t>(source.data(), n_rows));
  auto words           = uniform_filter_words(10, 91, table_rows);
  const int exact_size = add_filter(words);
  words.resize(2 * words.size(), ~0u);
  ASSERT_EQ(automatic_bridges(words, n_rows, 32), 8u);
  const int longer_buffer = add_filter(words);
  for (int f : {exact_size, longer_buffer}) {
    auto params          = two_hop_params();
    params.itopk_size    = 32;
    const auto automatic = search(params, filter(f, table_rows));
    for (uint32_t row : automatic) {
      EXPECT_TRUE(row == invalid_row ||
                  (row < table_rows && ((host_bits[f][row / 32] >> (row % 32)) & 1u)))
        << "returned row " << row;
    }
    params.two_hop_bridges = 32;
    EXPECT_EQ(automatic, search(params, filter(f, table_rows))) << "filter " << f;
    params.two_hop_bridges = 8;
    EXPECT_NE(automatic, search(params, filter(f, table_rows))) << "filter " << f;
  }
}

// At graph degree 128 the automatic thread block of a large batch would have 64 threads, fewer than
// the graph entries of a parent node; the search uses 128 so that it can rank the bridges. With one
// bridge it returns the same rows with an automatic block size as with 256 threads, and other rows
// than with every bridge. With a thread_block_size of 64 it cannot rank them and returns the rows
// of every bridge. On an index with source indices and without a filtering rate no automatic number
// below the degree can apply: the default is planned as kTwoHopEveryBridge (see
// PlannedCountWhenNoCountCanApply) and returns its rows, also with 64 threads. A batch of
// 8 * (number of SMs) + 32 queries, one thread block each, keeps the automatic block size at 64;
// the filter passes 0.3% of the rows.
TEST_F(CagraFilterTwoHopTest, BridgeCountAtDegreeAboveAutomaticBlockSize)
{
  cagra::index_params index_params;
  index_params.metric                    = cuvs::distance::DistanceType::L2Expanded;
  index_params.graph_degree              = 128;
  index_params.intermediate_graph_degree = 256;
  index_params.graph_build_params =
    cagra::graph_build_params::nn_descent_params(index_params.intermediate_graph_degree);
  auto wide_index = cagra::build(res, index_params, padded->view);

  const int64_t batch =
    8 * static_cast<int64_t>(raft::resource::get_device_properties(res).multiProcessorCount) +
    n_queries;
  std::vector<float> batch_queries(batch * n_dim);
  for (int64_t q = 0; q < batch; q++) {
    std::copy_n(
      host_queries.begin() + (q % n_queries) * n_dim, n_dim, batch_queries.begin() + q * n_dim);
  }
  auto stream       = raft::resource::get_cuda_stream(res);
  auto wide_queries = raft::make_device_matrix<float, int64_t>(res, batch, n_dim);
  raft::copy(wide_queries.data_handle(), batch_queries.data(), batch_queries.size(), stream);
  const int f = add_filter(uniform_filter_words(3, 101));

  // Every row returned must pass the filter.
  // Gate -1 (never): no stepping stones, unless a gate is given.
  auto search_batch = [&](uint32_t bridges, uint32_t block, float gate = -1.0f) {
    auto params               = two_hop_params();
    params.itopk_size         = 32;
    params.two_hop_bridges    = bridges;
    params.thread_block_size  = block;
    params.two_hop_stone_gate = gate;
    auto neighbors            = raft::make_device_matrix<uint32_t, int64_t>(res, batch, k);
    auto distances            = raft::make_device_matrix<float, int64_t>(res, batch, k);
    cagra::search(res,
                  params,
                  wide_index,
                  raft::make_const_mdspan(wide_queries.view()),
                  neighbors.view(),
                  distances.view(),
                  filter(f));
    std::vector<uint32_t> out(batch * k);
    raft::copy(out.data(), neighbors.data_handle(), out.size(), stream);
    raft::resource::sync_stream(res);
    for (auto row : out) {
      if (row != invalid_row) { EXPECT_TRUE(passes(f, row)) << "returned row " << row; }
    }
    return out;
  };
  const auto one_bridge   = search_batch(1, 0);
  const auto every_bridge = search_batch(128, 0);
  EXPECT_EQ(one_bridge, search_batch(1, 256));
  EXPECT_NE(one_bridge, every_bridge);
  EXPECT_EQ(search_batch(1, 64), every_bridge);
  // Stepping stones (a gate of 4; this filter passes 0.3% of the rows) change the rows at the
  // automatic thread block, which ranks the bridges; with 64 threads the search follows every
  // bridge and adds none.
  EXPECT_NE(search_batch(1, 0, 4.0f), one_bridge);
  EXPECT_EQ(search_batch(1, 64, 4.0f), every_bridge);

  // Node i is row i, so the filter and the rows stay the same.
  std::vector<uint32_t> source(n_rows);
  std::iota(source.begin(), source.end(), 0u);
  wide_index.update_source_indices(
    res, raft::make_host_vector_view<const uint32_t, int64_t>(source.data(), n_rows));
  const auto every_bridge_with_source = search_batch(kTwoHopEveryBridge, 0);
  EXPECT_EQ(search_batch(0, 0), every_bridge_with_source);
  EXPECT_EQ(search_batch(0, 64), every_bridge_with_source);
  // With source indices, one bridge and the automatic thread block: stepping stones change the
  // rows, and every row returned passes the filter (search_batch checks it).
  EXPECT_NE(search_batch(1, 0, 4.0f), search_batch(1, 0));
}

// Each traversal runs its own kernel. With a filter that passes one row in fifty, one thread block
// per query (itopk_size 32) and one iteration, PASSING_TWO_HOP, which starts from rows that pass
// the filter, fills every result slot; SCORE_ALL, which starts from random rows and removes those
// that fail the filter at the end, leaves most slots empty. Searched with the small entry points
// (thread blocks of 64, 128 and 256 threads), with those for up to 1024 threads (512 and 1024), and
// with a grid of 28 thread blocks of 64 threads per multiprocessor, more than one wave of the small
// entry point's default variant where a multiprocessor holds 24 of them, for which the launcher
// selects the resident variant (see LargeGridFindsFilteredNeighbors).
TEST_F(CagraFilterTwoHopTest, EachTraversalRunsItsOwnKernel)
{
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i += 50) {
    words[i / 32] |= 1u << (i % 32);
  }
  const int f = add_filter(std::move(words));
  auto stream = raft::resource::get_cuda_stream(res);
  // The share of the result slots of `rows` queries (the fixture's queries, repeated) that hold a
  // row. Every row returned must pass the filter.
  auto filled_share = [&](cagra::filter_expansion_mode mode, uint32_t block, int64_t rows) {
    cagra::search_params params;
    params.algo                 = cagra::search_algo::MULTI_CTA;
    params.itopk_size           = 32;
    params.search_width         = 1;
    params.max_iterations       = 1;
    params.num_random_samplings = 1;
    params.thread_block_size    = block;
    params.max_queries          = rows;
    params.filter_expansion     = mode;
    // SCORE_ALL would otherwise widen itopk_size by the filtering rate of the bitset.
    params.filtering_rate = 0.0f;
    auto many_queries     = raft::make_device_matrix<float, int64_t>(res, rows, n_dim);
    for (int64_t r = 0; r < rows; r += n_queries) {
      raft::copy(many_queries.data_handle() + r * n_dim,
                 queries->data_handle(),
                 std::min(n_queries, rows - r) * n_dim,
                 stream);
    }
    auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, rows, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res, rows, k);
    cagra::search(res,
                  params,
                  *index,
                  raft::make_const_mdspan(many_queries.view()),
                  neighbors.view(),
                  distances.view(),
                  filter(f));
    std::vector<uint32_t> found(rows * k);
    raft::copy(found.data(), neighbors.data_handle(), found.size(), stream);
    raft::resource::sync_stream(res);
    int64_t filled = 0;
    for (auto row : found) {
      if (row == invalid_row) { continue; }
      EXPECT_TRUE(passes(f, row)) << "returned row " << row;
      filled++;
    }
    return static_cast<double>(filled) / static_cast<double>(found.size());
  };
  const int64_t grid_rows =
    28 * static_cast<int64_t>(raft::resource::get_device_properties(res).multiProcessorCount);
  const std::pair<uint32_t, int64_t> searches[] = {{64, n_queries},
                                                   {128, n_queries},
                                                   {256, n_queries},
                                                   {512, n_queries},
                                                   {1024, n_queries},
                                                   {64, grid_rows}};
  for (auto [block, rows] : searches) {
    EXPECT_EQ(filled_share(cagra::filter_expansion_mode::PASSING_TWO_HOP, block, rows), 1.0)
      << "PASSING_TWO_HOP, thread_block_size " << block << ", " << rows << " queries";
    EXPECT_LT(filled_share(cagra::filter_expansion_mode::SCORE_ALL, block, rows), 0.5)
      << "SCORE_ALL, thread_block_size " << block << ", " << rows << " queries";
  }
}

// With algo = AUTO (and persistent = false), PASSING_TWO_HOP and query_bitsets each select
// MULTI_CTA. max_queries is set so that AUTO would otherwise select SINGLE_CTA (itopk_size <= 512
// and max_queries >= twice the number of SMs). SINGLE_CTA rejects query_bitsets, so the second
// search succeeding shows that MULTI_CTA was selected.
TEST_F(CagraFilterTwoHopTest, AutoSelectsMultiCta)
{
  auto params        = two_hop_params();
  params.algo        = cagra::search_algo::AUTO;
  params.max_queries = 2 * raft::resource::get_device_properties(res).multiProcessorCount;
  EXPECT_GE(filtered_recall(search(params, 0), [](int64_t) { return 0; }), min_recall_two_hop);

  auto filter_of          = [](int64_t q) { return static_cast<int>(q % 2); };
  auto pointers           = query_pointers(filter_of);
  params.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
  params.max_iterations   = 0;
  params.filtering_rate   = known_filtering_rate;
  params.query_bitsets    = as_query_bitsets(pointers);
  EXPECT_GE(filtered_recall(search(params, 0), filter_of), min_recall_score_all);
}

// MULTI_KERNEL does not implement PASSING_TWO_HOP: the search logs a warning and uses SCORE_ALL.
// Only the filter is checked here: every valid row returned must pass it.
TEST_F(CagraFilterTwoHopTest, OtherAlgorithmsReturnOnlyPassingRows)
{
  auto params           = two_hop_params();
  params.algo           = cagra::search_algo::MULTI_KERNEL;
  params.max_iterations = 0;
  for (auto row : search(params, 0)) {
    // MULTI_KERNEL does not write invalid_row to a result slot that it could not fill.
    if (row < n_rows) { EXPECT_TRUE(passes(0, row)) << "returned row " << row; }
  }
}

// SINGLE_CTA implements PASSING_TWO_HOP across stepping-stone settings, bridge counts, search
// widths, and thread block sizes, reaching the PASSING_TWO_HOP recall floor.
TEST_F(CagraFilterTwoHopTest, SingleCtaTwoHopFindsFilteredNeighbors)
{
  auto score_all_params             = two_hop_params();
  score_all_params.algo             = cagra::search_algo::SINGLE_CTA;
  score_all_params.max_iterations   = 0;
  score_all_params.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
  score_all_params.filtering_rate   = known_filtering_rate;
  for (auto row : search(score_all_params, 0)) {
    if (row < n_rows) { EXPECT_TRUE(passes(0, row)) << "returned row " << row; }
  }

  struct Case {
    float stone_gate;
    size_t search_width;
    uint32_t bridges;
    uint32_t block_size;
  };
  const Case cases[] = {
    {-1.0f, 1, 0u, 0u},
    {4.0f, 1, 0u, 0u},
    {4.0f, 2, 8u, 0u},
    {4.0f, 1, 64u, 0u},
    {4.0f, 1, 0u, 64u},
  };
  for (const auto& c : cases) {
    auto params                = two_hop_params();
    params.algo                = cagra::search_algo::SINGLE_CTA;
    params.max_iterations      = 0;
    params.two_hop_stone_gate  = c.stone_gate;
    params.search_width        = c.search_width;
    params.two_hop_bridges     = c.bridges;
    params.thread_block_size   = c.block_size;
    EXPECT_GE(filtered_recall(search(params, 0), [](int64_t) { return 0; }), min_recall_two_hop)
      << "stone_gate=" << c.stone_gate << " width=" << c.search_width
      << " bridges=" << c.bridges << " block=" << c.block_size;
  }
}

// Persistent SINGLE_CTA supports PASSING_TWO_HOP (both with explicit SINGLE_CTA and with AUTO +
// persistent = true) and switches cleanly between SCORE_ALL, PASSING_TWO_HOP, and stepping stones.
TEST_F(CagraFilterTwoHopTest, SingleCtaPersistentTwoHopFindsFilteredNeighbors)
{
  auto params_score_all              = two_hop_params();
  params_score_all.algo              = cagra::search_algo::SINGLE_CTA;
  params_score_all.persistent        = true;
  params_score_all.max_iterations    = 0;
  params_score_all.filter_expansion  = cagra::filter_expansion_mode::SCORE_ALL;
  params_score_all.filtering_rate    = known_filtering_rate;
  for (auto row : search(params_score_all, 0)) {
    if (row < n_rows) { EXPECT_TRUE(passes(0, row)) << "returned row " << row; }
  }

  auto params_two_hop               = two_hop_params();
  params_two_hop.algo               = cagra::search_algo::SINGLE_CTA;
  params_two_hop.persistent         = true;
  params_two_hop.max_iterations     = 0;
  params_two_hop.two_hop_stone_gate = -1.0f;
  EXPECT_GE(filtered_recall(search(params_two_hop, 0), [](int64_t) { return 0; }),
            min_recall_two_hop);

  auto params_auto_stones               = two_hop_params();
  params_auto_stones.algo               = cagra::search_algo::AUTO;
  params_auto_stones.persistent         = true;
  params_auto_stones.max_iterations     = 0;
  params_auto_stones.two_hop_stone_gate = 4.0f;
  EXPECT_GE(filtered_recall(search(params_auto_stones, 0), [](int64_t) { return 0; }),
            min_recall_two_hop);

  auto params_width2               = params_auto_stones;
  params_width2.algo               = cagra::search_algo::SINGLE_CTA;
  params_width2.search_width       = 2;
  EXPECT_GE(filtered_recall(search(params_width2, 0), [](int64_t) { return 0; }),
            min_recall_two_hop);
}

// Random high-filtering rate (~0.1% pass rate): AUTO chooses SCORE_ALL, and explicit
// PASSING_TWO_HOP (both 32-bit word bitset and non-word 8-bit bitset via passes()) finds passing
// entry seeds across MULTI_CTA and SINGLE_CTA without returning any filtered-out row.
TEST_F(CagraFilterTwoHopTest, RandomHighFilterChecksEntryAndAutoRoutesScoreAll)
{
  const int f = add_filter(uniform_filter_words(1, 0x999001u));

  auto auto_params             = two_hop_params();
  auto_params.algo             = cagra::search_algo::MULTI_CTA;
  auto_params.filter_expansion = cagra::filter_expansion_mode::AUTO;
  auto_params.max_iterations   = 0;
  EXPECT_GE(filtered_recall(search(auto_params, f), [f](int64_t) { return f; }),
            min_recall_score_all);

  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> bytes_filter(
    cuvs::core::bitset_view<uint32_t, int64_t>(bits[f].data_handle(), n_rows, 8));
  for (auto algo : {cagra::search_algo::MULTI_CTA, cagra::search_algo::SINGLE_CTA}) {
    auto params               = two_hop_params();
    params.algo               = algo;
    params.max_iterations     = 0;
    params.two_hop_stone_gate = 4.0f;

    auto verify = [&](cuvs::neighbors::filtering::base_filter const& flt) {
      int64_t valid_count = 0;
      for (auto row : search(params, flt)) {
        if (row < n_rows) {
          EXPECT_TRUE(passes(f, row)) << "returned failing row " << row;
          valid_count++;
        }
      }
      EXPECT_GT(valid_count, 0);
    };
    verify(filter(f));
    verify(bytes_filter);
  }
}

// search_params::two_hop_low_latency is off unless it is set.
TEST(CagraFilterTwoHopSmallLaunch, LowLatencyIsOffByDefault)
{
  EXPECT_FALSE(cagra::search_params{}.two_hop_low_latency);
}

// The plan of a small launch with search_params::two_hop_low_latency
// (search_multi_cta_small_launch.hpp), on a GPU with 148 multiprocessors: at most two thread blocks
// per multiprocessor make a launch small.
TEST(CagraFilterTwoHopSmallLaunch, LaunchesThatAreSmall)
{
  using namespace cuvs::neighbors::cagra::detail::multi_cta_search;
  static_assert(small_launch_max_blocks(148) == 296);
  // One query with itopk_size 256 (8 thread blocks), 8192 (256) and 9472 (296); 9504 is one more.
  static_assert(is_small_launch(1, 8, 148));
  static_assert(is_small_launch(1, 256, 148));
  static_assert(is_small_launch(1, 296, 148));
  static_assert(!is_small_launch(1, 297, 148));
  // 64 queries: itopk_size 128 (256 thread blocks) is small, 256 (512) is not.
  static_assert(is_small_launch(64, 4, 148));
  static_assert(!is_small_launch(64, 8, 148));
  static_assert(!is_small_launch(297, 1, 148));
  static_assert(!is_small_launch(0, 8, 148));
  static_assert(!is_small_launch(1, 0, 148));
  // Fewer multiprocessors.
  static_assert(is_small_launch(1, 8, 4));
  static_assert(!is_small_launch(1, 9, 4));
  static_assert(!is_small_launch(1, 1, 0));

  // The team size: 16 for a small launch of rows of up to 256 dimensions, when it is automatic.
  static_assert(kSmallLaunchTeamSize == 16 && kSmallLaunchTeamMaxDim == 256);
  static_assert(small_launch_team_size(0, 0, 1, 8, 148, 72) == 16);
  static_assert(small_launch_team_size(0, 0, 1, 8, 148, 256) == 16);
  static_assert(small_launch_team_size(0, 0, 1, 8, 148, 257) == 0);
  static_assert(small_launch_team_size(4, 0, 1, 8, 148, 72) == 4);
  static_assert(small_launch_team_size(32, 0, 1, 8, 148, 72) == 32);
  static_assert(small_launch_team_size(0, 0, 64, 8, 148, 72) == 0);
  static_assert(small_launch_team_size(0, 0, 64, 4, 148, 72) == 16);
  // Not for a given thread_block_size with fewer than 32 teams of that size.
  static_assert(kSmallLaunchBlockSize == 512);
  static_assert(small_launch_team_size(0, 1024, 1, 8, 148, 72) == 16);
  static_assert(small_launch_team_size(0, 512, 1, 8, 148, 72) == 16);
  static_assert(small_launch_team_size(0, 256, 1, 8, 148, 72) == 0);
  static_assert(small_launch_team_size(0, 64, 1, 8, 148, 72) == 0);

  // The traversed hash table of a query in a small launch has two more bits, as far as the tables
  // of the launch stay within 2^18 entries. One query with 296 thread blocks and
  // 7 iterations registers up to 296 * (32 + 7) = 11,544 nodes, for which the plan chooses 2^15
  // entries at a fill rate of 0.5: the small launch gets 2^17.
  static_assert(kSmallLaunchTableExtraBits == 2 && kSmallLaunchTableMaxBitlen == 18);
  static_assert(small_launch_table_bitlen(15, 1) == 17);
  static_assert(small_launch_table_bitlen(11, 1) == 13);
  static_assert(small_launch_table_bitlen(17, 1) == 18);
  static_assert(small_launch_table_bitlen(18, 1) == 18);
  static_assert(small_launch_table_bitlen(20, 1) == 20);
  // 37 queries of 8 thread blocks: 2^12 entries each are 151,552, 2^13 would be 303,104.
  static_assert(small_launch_table_bitlen(11, 37) == 12);
  static_assert(small_launch_table_bitlen(11, 64) == 12);
  static_assert(small_launch_table_bitlen(11, 128) == 11);
  static_assert(small_launch_table_bitlen(11, 296) == 11);
  SUCCEED();
}

// More thread blocks for fewer iterations in a small launch with the automatic max_iterations. The
// cases are one query of an index of 100 million rows on a GPU with 148 multiprocessors, where the
// automatic max_iterations is 26 at itopk_size 256 and 25 from 512.
TEST(CagraFilterTwoHopSmallLaunch, MoreThreadBlocksForFewerIterations)
{
  using namespace cuvs::neighbors::cagra::detail::multi_cta_search;
  constexpr std::uint64_t rows = 100'000'000;
  constexpr auto same          = [](launch_depth a, std::uint64_t ctas, std::uint64_t iterations) {
    return a.num_cta_per_query == ctas && a.max_iterations == iterations;
  };
  static_assert(kSmallLaunchFixedExpansions == 1);
  // itopk_size 256: 8 thread blocks become 37 times as many, and the 25 expansions of 26
  // iterations become 1 + ceil(25 / sqrt(37)) = 6, which are 7 iterations.
  static_assert(same(widen_small_launch(1, 8, 26, 148, rows, 32), 296, 7));
  // itopk_size 64, 512, 1024, 1536, 2048 and 4096.
  static_assert(same(widen_small_launch(1, 2, 32, 148, rows, 32), 296, 5));
  static_assert(same(widen_small_launch(1, 16, 25, 148, rows, 32), 288, 8));
  static_assert(same(widen_small_launch(1, 32, 25, 148, rows, 32), 288, 10));
  static_assert(same(widen_small_launch(1, 48, 25, 148, rows, 32), 288, 12));
  static_assert(same(widen_small_launch(1, 64, 25, 148, rows, 32), 256, 14));
  static_assert(same(widen_small_launch(1, 128, 25, 148, rows, 32), 256, 19));
  // Not twice as many thread blocks: unchanged.
  static_assert(same(widen_small_launch(1, 149, 25, 148, rows, 32), 149, 25));
  static_assert(same(widen_small_launch(1, 256, 25, 148, rows, 32), 256, 25));
  static_assert(same(widen_small_launch(1, 1024, 25, 148, rows, 32), 1024, 25));
  // Batches: 8 queries of itopk_size 256 get 4 times the thread blocks, 64 queries none; 64
  // queries of itopk_size 64 get twice.
  static_assert(same(widen_small_launch(8, 8, 26, 148, rows, 32), 32, 15));
  static_assert(same(widen_small_launch(64, 8, 26, 148, rows, 32), 8, 26));
  static_assert(same(widen_small_launch(64, 2, 32, 148, rows, 32), 4, 24));
  static_assert(same(widen_small_launch(0, 8, 26, 148, rows, 32), 8, 26));
  // A thread block per 1024 rows at most: 19 for 20,000 rows, none to add for 2,000.
  static_assert(same(widen_small_launch(1, 2, 29, 148, 20'000, 32), 18, 12));
  static_assert(same(widen_small_launch(1, 8, 26, 148, 20'000, 32), 16, 20));
  static_assert(same(widen_small_launch(1, 2, 29, 148, 2'000, 32), 2, 29));
  // Fewer multiprocessors, and iterations that are already few.
  static_assert(same(widen_small_launch(1, 8, 26, 16, rows, 32), 32, 15));
  static_assert(same(widen_small_launch(1, 8, 2, 148, rows, 32), 8, 2));
  static_assert(same(widen_small_launch(1, 8, 3, 148, rows, 32), 8, 3));
  static_assert(same(widen_small_launch(1, 8, 4, 148, rows, 32), 296, 3));
  static_assert(same(widen_small_launch(1, 8, 1, 148, rows, 32), 8, 1));
  static_assert(same(widen_small_launch(1, 8, 0, 148, rows, 32), 8, 0));
  // Graph degrees above 32 follow the same rule. Below 32, the steps that a walk needs more than at
  // 32 to reach any row are added: 2 at degree 16, whose automatic max_iterations is 28.
  static_assert(kSmallLaunchFittedDegree == 32);
  static_assert(steps_to_reach_rows(rows, 32) == 7 && steps_to_reach_rows(rows, 16) == 9);
  static_assert(steps_to_reach_rows(1, 32) == 0 && steps_to_reach_rows(16, 32) == 1);
  static_assert(steps_to_reach_rows(1024, 2) == 10 && steps_to_reach_rows(1024, 4) == 10);
  static_assert(same(widen_small_launch(1, 8, 26, 148, rows, 64), 296, 7));
  static_assert(same(widen_small_launch(1, 8, 28, 148, rows, 32), 296, 7));
  static_assert(same(widen_small_launch(1, 8, 28, 148, rows, 16), 296, 9));
  // The iterations never grow and the launch stays small.
  for (std::uint64_t queries : {1, 2, 3, 8, 37, 64, 148, 296}) {
    for (std::uint64_t ctas = 1; ctas <= 300; ctas++) {
      for (std::uint64_t iterations : {0, 1, 2, 3, 17, 25, 26, 40, 200}) {
        const auto wide = widen_small_launch(queries, ctas, iterations, 148, rows, 32);
        ASSERT_LE(wide.max_iterations, iterations);
        ASSERT_GE(wide.num_cta_per_query, ctas);
        if (wide.num_cta_per_query != ctas) {
          ASSERT_EQ(wide.num_cta_per_query % ctas, 0u);
          ASSERT_GE(wide.num_cta_per_query, 2 * ctas);
          ASSERT_TRUE(is_small_launch(queries, wide.num_cta_per_query, 148));
          ASSERT_LT(wide.max_iterations, iterations);
        } else {
          ASSERT_EQ(wide.max_iterations, iterations);
        }
      }
    }
  }
}

// With search_params::two_hop_low_latency, one query per call is a small launch: 512-thread blocks,
// teams of 16 threads and, with the automatic max_iterations, more thread blocks for fewer
// iterations. Each query is searched under its own filter, given as the bitset of the call or
// through query_bitsets, with the automatic and with a given max_iterations, team size and thread
// block size.
TEST_P(CagraFilterTwoHopStoneGateTest, OneQueryPerCallFindsFilteredNeighbors)
{
  auto filter_of = [](int64_t q) { return static_cast<int>(q % 2); };
  auto pointers  = query_pointers(filter_of);
  struct plan {
    size_t itopk_size, max_iterations, team_size, thread_block_size;
  };
  for (auto const& p : {plan{64, 0, 0, 0},
                        plan{32, 0, 0, 0},
                        plan{256, 0, 0, 0},
                        plan{256, 20, 0, 0},
                        plan{256, 0, 4, 0},
                        plan{256, 0, 0, 128},
                        plan{256, 20, 8, 256}}) {
    for (bool own_bitsets : {false, true}) {
      SCOPED_TRACE("itopk_size " + std::to_string(p.itopk_size) + ", max_iterations " +
                   std::to_string(p.max_iterations) + ", team_size " + std::to_string(p.team_size) +
                   ", thread_block_size " + std::to_string(p.thread_block_size) +
                   (own_bitsets ? ", query_bitsets" : ", bitset of the call"));
      auto params                = two_hop_params();
      params.two_hop_low_latency = true;
      params.itopk_size          = p.itopk_size;
      params.max_iterations      = p.max_iterations;
      params.team_size           = p.team_size;
      params.thread_block_size   = p.thread_block_size;
      const auto found =
        search_one_query_per_call(params, filter_of, own_bitsets ? &pointers : nullptr);
      EXPECT_GE(filtered_recall(found, filter_of), min_recall_two_hop);
    }
  }
}

// With search_params::two_hop_low_latency and the automatic max_iterations, one query per call is
// searched with more thread blocks than its itopk_size gives. One row in sixteen passes, spread
// over the dataset, and the search has one thread block (itopk_size 32) and one random sampling: a
// single list of 32 rows, which starts in few of the clusters of the fixture's graph and cannot
// leave them, however long it walks (recall 0.11 in the runs this test was written with). With the
// automatic max_iterations the call runs 19 thread blocks, one per 1,024 rows, and finds most of
// the nearest rows (0.85), unlike the same call with the automatic number of iterations given,
// which keeps the one thread block, as a given min_iterations and a given thread_block_size above
// 512 do. A launch that is not small is planned as without two_hop_low_latency and returns the same
// rows: a batch, and a call whose max_queries is that of a batch.
TEST_F(CagraFilterTwoHopTest, OneQueryPerCallSearchesMoreThreadBlocks)
{
  const int f                 = add_filter(uniform_filter_words(62, 17));
  auto filter_of              = [f](int64_t) { return f; };
  auto params                 = two_hop_params();
  params.itopk_size           = 32;
  params.num_random_samplings = 1;
  // The automatic max_iterations of one thread block: 16 + 16, 1 for k = 10 and 4 hops to reach
  // any of the 20,000 rows.
  constexpr size_t automatic_iterations = 37;

  // Without two_hop_low_latency: one thread block and that number of iterations.
  params.max_iterations = 0;
  const auto by_default = search_one_query_per_call(params, filter_of);
  params.max_iterations = automatic_iterations;
  EXPECT_EQ(by_default, search_one_query_per_call(params, filter_of));
  EXPECT_LT(filtered_recall(by_default, filter_of), 0.4);

  auto recall_with = [&](size_t max_iterations) {
    params.max_iterations = max_iterations;
    return filtered_recall(search_one_query_per_call(params, filter_of), filter_of);
  };
  params.two_hop_low_latency = true;
  const double wide          = recall_with(0);
  const double narrow        = recall_with(automatic_iterations);
  RecordProperty("recall_automatic", std::to_string(wide));
  RecordProperty("recall_one_thread_block", std::to_string(narrow));
  EXPECT_GE(wide, 0.7);
  EXPECT_LT(narrow, 0.4);
  params.min_iterations = automatic_iterations;
  EXPECT_LT(recall_with(0), 0.4);
  params.min_iterations    = 0;
  params.thread_block_size = 1024;
  EXPECT_LT(recall_with(0), 0.4);
  params.thread_block_size = 0;

  // Launches that are not small: the queries of the fixture repeated until there are more than two
  // for each multiprocessor, with one thread block each, and one query per call with max_queries at
  // that number, whose plan and buffers are those of the batch.
  const int64_t batch =
    2 * static_cast<int64_t>(raft::resource::get_device_properties(res).multiProcessorCount) +
    n_queries;
  params.max_queries          = batch;
  params.max_iterations       = 0;
  const auto planned_as_batch = search_one_query_per_call(params, filter_of);
  params.two_hop_low_latency  = false;
  EXPECT_EQ(planned_as_batch, search_one_query_per_call(params, filter_of));
  params.max_queries = 0;
  auto stream        = raft::resource::get_cuda_stream(res);
  auto many_queries  = raft::make_device_matrix<float, int64_t>(res, batch, n_dim);
  for (int64_t r = 0; r < batch; r += n_queries) {
    raft::copy(many_queries.data_handle() + r * n_dim,
               queries->data_handle(),
               std::min(n_queries, batch - r) * n_dim,
               stream);
  }
  auto search_batch = [&](bool low_latency) {
    params.two_hop_low_latency = low_latency;
    auto neighbors             = raft::make_device_matrix<uint32_t, int64_t>(res, batch, k);
    auto distances             = raft::make_device_matrix<float, int64_t>(res, batch, k);
    cagra::search(res,
                  params,
                  *index,
                  raft::make_const_mdspan(many_queries.view()),
                  neighbors.view(),
                  distances.view(),
                  filter(f));
    std::vector<uint32_t> out(batch * k);
    raft::copy(out.data(), neighbors.data_handle(), out.size(), stream);
    raft::resource::sync_stream(res);
    return out;
  };
  EXPECT_EQ(search_batch(true), search_batch(false));
}

// An itopk_size below k is an error with search_params::two_hop_low_latency as well, although the
// plan multiplies the thread blocks of one query per call.
TEST_F(CagraFilterTwoHopTest, LowLatencyNeedsItopkSizeForK)
{
  constexpr int64_t top_k = 64;
  auto neighbors          = raft::make_device_matrix<uint32_t, int64_t>(res, 1, top_k);
  auto distances          = raft::make_device_matrix<float, int64_t>(res, 1, top_k);
  auto params             = two_hop_params();
  params.max_iterations   = 0;
  for (bool low_latency : {false, true}) {
    params.two_hop_low_latency = low_latency;
    auto search_one            = [&](size_t itopk_size) {
      params.itopk_size = itopk_size;
      cagra::search(
        res,
        params,
        *index,
        raft::make_device_matrix_view<const float, int64_t>(queries->data_handle(), 1, n_dim),
        neighbors.view(),
        distances.view(),
        filter(0));
    };
    EXPECT_THROW(search_one(32), raft::logic_error) << low_latency;
    EXPECT_NO_THROW(search_one(64)) << low_latency;
  }
}

// The searches that search_params::two_hop_low_latency does not apply to return the same rows with
// it: PASSING_TWO_HOP with SINGLE_CTA, SCORE_ALL, and a search without a filter. Each has one
// thread block per query, whose rows do not change from one call to the next, and would be a small
// launch.
TEST_F(CagraFilterTwoHopTest, OtherSearchesIgnoreLowLatency)
{
  auto params        = two_hop_params();
  params.itopk_size  = 32;
  params.max_queries = 1;
  auto expect_same   = [&](const char* what, auto const& sample_filter) {
    params.two_hop_low_latency = false;
    const auto without         = search(params, sample_filter);
    params.two_hop_low_latency = true;
    EXPECT_EQ(search(params, sample_filter), without) << what;
  };
  params.max_iterations = 0;
  params.algo           = cagra::search_algo::SINGLE_CTA;
  expect_same("SINGLE_CTA", filter(0));
  params.algo             = cagra::search_algo::MULTI_CTA;
  params.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
  params.filtering_rate   = 0.0f;  // keeps itopk_size 32, one thread block
  expect_same("SCORE_ALL", filter(0));
  params.filter_expansion = cagra::filter_expansion_mode::PASSING_TWO_HOP;
  expect_same("no filter", cuvs::neighbors::filtering::none_sample_filter{});
}

// search_params::min_k is off unless it is set.
TEST(CagraMinKPlan, OffByDefault) { EXPECT_EQ(cagra::search_params{}.min_k, 0u); }

// The plan of the same search on GPUs with other limits. More multiprocessors run more threads at
// the same time, and so do more registers or threads in each of them. Where the memory is the
// limit, more walks would only read more rows on their ways.
TEST(CagraMinKPlan, FitsTheGpu)
{
  using namespace cuvs::neighbors::cagra::detail::multi_cta_search;
  // The threads of a launch.
  const auto threads = [](min_k_device device, std::uint64_t num_queries, std::uint64_t min_k) {
    min_k_request request;
    request.num_queries  = num_queries;
    request.min_k        = min_k;
    request.dataset_size = 5000000;
    request.device       = device;
    const auto plan      = plan_min_k(request);
    const auto launch    = num_queries * plan.num_walks;
    // Few thread blocks have the faster kind, with more threads and registers for each.
    if (launch <= device.num_sms && num_queries <= device.num_sms / 2) {
      EXPECT_EQ(plan.block_size, 512u);
      EXPECT_EQ(plan.registers, kMinKRegisters[0]);
    }
    return launch * plan.block_size;
  };
  const min_k_device small{70, 1536, 65536, 9e5}, large{188, 1536, 65536, 9e5};
  const min_k_device fast{188, 1536, 65536, 9e6}, registers{188, 2048, 131072, 9e6};
  EXPECT_LT(threads(small, 1, 100000), threads(large, 1, 100000));
  EXPECT_LT(threads(small, 64, 10000), threads(large, 64, 10000));
  EXPECT_LT(threads(large, 64, 10000), threads(fast, 64, 10000));
  EXPECT_LT(threads(fast, 64, 10000), threads(registers, 64, 10000));
  // One walk for each of many queries.
  EXPECT_EQ(threads(small, 1000, 100), 1000u * 256);
}

// A search is planned for the GPU that it runs on.
TEST(CagraMinKPlan, ReadsTheGpu)
{
  raft::device_resources res;
  const int id       = raft::resource::get_device_id(res);
  const auto& device = cuvs::neighbors::cagra::detail::multi_cta_search::get_min_k_device(res);
  cudaDeviceProp properties;
  RAFT_CUDA_TRY(cudaGetDeviceProperties(&properties, id));
  int registers = 0, memory_clock = 0;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&registers, cudaDevAttrMaxRegistersPerMultiprocessor, id));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&memory_clock, cudaDevAttrMemoryClockRate, id));
  EXPECT_EQ(device.num_sms, static_cast<uint32_t>(properties.multiProcessorCount));
  EXPECT_EQ(device.threads_per_sm, static_cast<uint32_t>(properties.maxThreadsPerMultiProcessor));
  EXPECT_EQ(device.registers_per_sm, static_cast<uint32_t>(registers));
  // In bytes per microsecond: 10 GB/s to 50 TB/s, unless the device does not report its memory.
  if (memory_clock > 0 && properties.memoryBusWidth > 0) {
    EXPECT_GT(device.bytes_per_us, 1e4);
    EXPECT_LT(device.bytes_per_us, 5e7);
  }
}

// A search is planned with the parameters of its caller.
TEST(CagraMinKPlan, TakesTheSearchParams)
{
  using namespace cuvs::neighbors::cagra::detail::multi_cta_search;
  const min_k_device device{148, 2048, 65536, 8e6};
  cagra::search_params params;
  params.min_k       = 3000;
  params.max_queries = 1000;
  const auto request = make_min_k_request(params, 5000000, 64, 514, true, device);
  EXPECT_EQ(request.num_queries, 1000u);
  EXPECT_EQ(request.min_k, 3000u);
  EXPECT_EQ(request.dataset_size, 5000000u);
  EXPECT_EQ(request.graph_degree, 64u);
  EXPECT_EQ(request.row_bytes, 514u);
  EXPECT_TRUE(request.two_hop);
  EXPECT_EQ(request.device.num_sms, 148u);
  EXPECT_EQ(request.device.threads_per_sm, 2048u);
  EXPECT_EQ(request.device.registers_per_sm, 65536u);
  EXPECT_EQ(request.device.bytes_per_us, 8e6);
  // The defaults leave the launch to the plan.
  EXPECT_EQ(request.num_walks, 0u);
  EXPECT_EQ(request.block_size, 0u);
  EXPECT_EQ(request.max_iterations, 0u);
  // Given values stay as they are.
  params.search_width      = 7;
  params.thread_block_size = 128;
  params.max_iterations    = 9;
  const auto plan          = plan_min_k(make_min_k_request(params, 5000000, 64, 514, true, device));
  EXPECT_EQ(plan.num_walks, 7u);
  EXPECT_EQ(plan.block_size, 128u);
  EXPECT_EQ(plan.max_iterations, 9u);
}

// What every plan of a launch with min_k must hold (search_multi_cta_min_k.hpp).
TEST(CagraMinKPlan, RandomPlans)
{
  using namespace cuvs::neighbors::cagra::detail::multi_cta_search;
  std::mt19937_64 gen(7);
  const auto any = [&gen](std::uint64_t first, std::uint64_t last) {
    return first + gen() % (last - first + 1);
  };
  for (int i = 0; i < 200000; i++) {
    min_k_request request;
    request.min_k           = std::uint64_t{1} << any(0, 20);
    request.min_k           = any(request.min_k, 2 * request.min_k - 1);
    request.num_queries     = any(1, any(0, 1) ? 4 : 10000);
    request.dataset_size    = any(1, std::uint64_t{1} << any(4, 32)) - 1 + any(1, 32);
    request.row_bytes       = static_cast<std::uint32_t>(any(0, std::uint64_t{1} << any(3, 14)));
    request.graph_degree    = 8u << any(0, 7);
    request.two_hop         = any(0, 1) == 1;
    request.num_walks       = any(0, 3) == 0 ? static_cast<std::uint32_t>(any(1, 300)) : 0;
    request.block_size      = any(0, 1) ? 0 : 64u << any(0, 4);
    request.max_iterations  = any(0, 1) ? 0 : any(1, 100);
    auto& device            = request.device;
    device.num_sms          = static_cast<std::uint32_t>(any(1, 200));
    device.threads_per_sm   = static_cast<std::uint32_t>(any(2, 4) * 512);
    device.registers_per_sm = any(0, 1) ? 65536 : 131072;
    device.bytes_per_us     = static_cast<double>(any(0, 3) * any(1, 10000000));
    const auto plan         = plan_min_k(request);
    SCOPED_TRACE("min_k " + std::to_string(request.min_k) + ", " +
                 std::to_string(request.num_queries) + " queries, " +
                 std::to_string(device.num_sms) + " multiprocessors, " +
                 std::to_string(request.dataset_size) + " rows, degree " +
                 std::to_string(request.graph_degree) + ", " + std::to_string(plan.num_walks) +
                 " walks, " + std::to_string(plan.scored_words) + " words of scored rows");
    ASSERT_GE(plan.num_walks, 1u);
    ASSERT_GE(plan.block_size, 64u);
    ASSERT_GE(plan.max_iterations, 1u);
    if (request.num_walks > 0) {
      ASSERT_EQ(plan.num_walks, request.num_walks);
    } else {
      // The walks of a query run at the same time, and each has rows to write when it arrives.
      ASSERT_LE(plan.num_walks, device.resident_blocks(plan.block_size, plan.registers));
      ASSERT_LE((plan.num_walks - 1) * std::uint64_t{kMinKListSize}, request.min_k);
    }
    if (request.block_size > 0) { ASSERT_EQ(plan.block_size, request.block_size); }
    if (request.block_size == 0) { ASSERT_TRUE(plan.block_size == 256 || plan.block_size == 512); }
    ASSERT_TRUE(plan.registers == kMinKRegisters[0] || plan.registers == kMinKRegisters[1]);
    // A multiprocessor has the registers of a thread block, or the launch fails.
    ASSERT_LE(plan.block_size * plan.registers, device.registers_per_sm);
    // Neither a few walks for each query nor as many as run at the same time have a lower estimated
    // time, with any thread block that the plan could choose.
    const double least =
      min_k_time_us(request, plan.block_size, plan.registers, std::uint64_t{plan.num_walks});
    for (const std::uint32_t block_size : {256u, 512u}) {
      if (request.block_size > 0 && block_size != 256) { continue; }
      const auto block = request.block_size > 0 ? request.block_size : block_size;
      for (const auto registers : kMinKRegisters) {
        if (block * registers > device.registers_per_sm) { continue; }
        const std::uint64_t at_once = device.resident_blocks(block, registers);
        const std::uint64_t most    = std::min(at_once, request.min_k / kMinKListSize + 1);
        const std::uint64_t round   = at_once / request.num_queries;
        for (const auto walks : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{5}, round}) {
          const auto num_walks = std::clamp<std::uint64_t>(walks, 1, most);
          ASSERT_LE(
            least,
            min_k_time_us(
              request, block, registers, request.num_walks > 0 ? request.num_walks : num_walks));
        }
      }
    }
    if (request.max_iterations > 0) { ASSERT_EQ(plan.max_iterations, request.max_iterations); }
    // The neighbors of the parents of a step have their entries in shared memory.
    ASSERT_GE(plan.max_parents, 1u);
    ASSERT_LE(plan.max_parents, kMinKMaxParents);
    if (request.two_hop) {
      ASSERT_LE(plan.max_parents * request.graph_degree, min_k_bridge_slots(request.graph_degree));
    }
    // Every row has a bit in the table. It is its own, or there are many bits for each row that the
    // query returns.
    const std::uint64_t last_row = request.dataset_size - 1;
    for (std::uint64_t row : {std::uint64_t{0}, any(0, last_row), last_row}) {
      const auto bit = min_k_scored_bit(static_cast<std::uint32_t>(row), plan.scored_shift);
      ASSERT_LT(bit / 32, plan.scored_words);
      if (plan.scored_shift == 0) { ASSERT_EQ(bit, row); }
    }
    ASSERT_LE(plan.scored_words, (request.dataset_size + 31) / 32);
    if (plan.scored_shift > 0) { ASSERT_GE(plan.scored_words, request.min_k / 2); }
  }
}

// A query returns at most one row per bit of its table of scored rows. In the smaller table rows
// share bits, but those that a filter can pass together share few: none of consecutive rows, up to
// half of the bits, and in each of these samples at most one in eight of the rows at a fixed
// distance from each other, in two ranges, or with the same label.
TEST(CagraMinKPlan, RowsThatShareBits)
{
  using namespace cuvs::neighbors::cagra::detail::multi_cta_search;
  for (std::uint32_t min_k : {100, 1000, 10000}) {
    min_k_request request;
    request.num_queries  = 64;
    request.min_k        = min_k;
    request.dataset_size = 1000000000;
    request.two_hop      = true;
    request.device       = min_k_device{148, 2048, 65536, 8e6};
    const auto plan      = plan_min_k(request);
    ASSERT_GT(plan.scored_shift, 0u);
    const std::uint32_t table_size = plan.scored_words * 32;
    std::vector<std::uint32_t> last_use(table_size, 0);
    std::uint32_t use = 0;
    // Of num_rows rows from each of the first ones on.
    const auto num_bits = [&](std::initializer_list<std::uint32_t> first_rows,
                              std::uint32_t distance,
                              std::uint32_t num_rows) {
      use++;
      std::uint32_t count = 0;
      for (const auto first : first_rows) {
        for (std::uint32_t i = 0; i < num_rows; i++) {
          auto& last = last_use[min_k_scored_bit(first + i * distance, plan.scored_shift)];
          count += last != use;
          last = use;
        }
      }
      return count;
    };
    for (std::uint32_t block : {1, 2, 3, 77, 1000}) {
      ASSERT_EQ(num_bits({block * table_size}, 1, table_size), table_size);
      for (std::uint32_t before : {1, 7, 50, 128, 200, 255}) {
        // Consecutive rows from the end of the previous block on.
        const auto first = block * table_size - table_size / 1024 * before;
        ASSERT_EQ(num_bits({first}, 1, table_size / 2), table_size / 2);
      }
    }
    for (std::uint32_t distance = 1; distance <= 3000; distance++) {
      ASSERT_GE(num_bits({0}, distance, 2 * min_k), 2 * min_k / 8 * 7) << "distance " << distance;
    }
    // Two ranges of consecutive rows, anywhere: a tenant whose rows came in two batches.
    std::mt19937 random(min_k);
    for (int i = 0; i < 1000; i++) {
      const std::uint32_t first  = random() % 400000000;
      const std::uint32_t second = first + min_k + random() % 400000000;
      ASSERT_GE(num_bits({first, second}, 1, min_k), 2 * min_k / 8 * 7)
        << "rows from " << first << " and " << second << " on";
    }
    // Rows of one label in two of many files with 2^20 to 2^30 rows each.
    for (int i = 0; i < 2000; i++) {
      const std::uint32_t file_bits = 20 + i % 11;
      const std::uint32_t num_files = std::uint32_t{1} << (32 - file_bits);
      const std::uint32_t distance  = std::uint32_t{1} << random() % 7;
      const std::uint32_t place     = random() % ((std::uint32_t{1} << 20) - min_k * distance);
      const std::uint32_t file      = random() % num_files;
      const std::uint32_t other     = (file + 1 + random() % (num_files - 1)) % num_files;
      ASSERT_GE(
        num_bits({(file << file_bits) + place, (other << file_bits) + place}, distance, min_k),
        2 * min_k / 8 * 7)
        << "every " << distance << "th row from row " << place << " on, in files " << file
        << " and " << other << " of 2^" << file_bits << " rows";
    }
    // Labels that were given to the rows in turn: each of them, in an index of a few blocks.
    for (std::uint32_t num_labels : {32, 48, 64, 100, 128, 256, 512, 1024}) {
      for (std::uint32_t num_blocks : {2, 3, 5}) {
        const std::uint32_t num_rows = num_blocks * table_size / num_labels;
        for (std::uint32_t label = 0; label < num_labels; label++) {
          ASSERT_GE(num_bits({label}, num_labels, num_rows), num_rows / 8 * 7)
            << "label " << label << " of " << num_labels;
        }
      }
    }
  }
}

// The graph degree that index_params::expected_pass_rate stands for: the more rows pass the
// filters, the fewer neighbors a row needs.
TEST(CagraPassRateDegree, NeverLargerForAHigherRate)
{
  using cuvs::neighbors::cagra::detail::graph_degree_for_pass_rate;
  // The degrees in the documentation of index_params::expected_pass_rate
  static_assert(graph_degree_for_pass_rate(1.0f) == 32);
  static_assert(graph_degree_for_pass_rate(0.03f) == 32);
  static_assert(graph_degree_for_pass_rate(0.0299f) == 48);
  static_assert(graph_degree_for_pass_rate(0.01f) == 48);
  static_assert(graph_degree_for_pass_rate(0.0099f) == 64);
  std::uint32_t last = 64;
  for (int i = 1; i <= 10000; i++) {
    const float rate  = static_cast<float>(i) / 10000;
    const auto degree = graph_degree_for_pass_rate(rate);
    ASSERT_EQ(degree % 8, 0u) << "rate " << rate;
    ASSERT_GE(degree, 16u) << "rate " << rate;
    ASSERT_LE(degree, last) << "rate " << rate;
    last = degree;
  }
}

// A build with NN-Descent gets the chosen degrees and keeps the other settings of the caller.
TEST(CagraPassRateDegree, KeepsSettingsOfNNDescent)
{
  using nn_descent_params = cagra::graph_build_params::nn_descent_params;
  const auto settings_for = [](float pass_rate, size_t degree, size_t factor) {
    cagra::index_params params;
    params.expected_pass_rate = pass_rate;
    nn_descent_params settings(degree);
    settings.intermediate_graph_degree = factor * degree;
    settings.max_iterations            = 7;
    params.graph_build_params          = settings;
    const auto chosen                  = detail::with_degrees_for_pass_rate(params);
    const auto kept                    = std::get<nn_descent_params>(chosen.graph_build_params);
    EXPECT_EQ(kept.max_iterations, 7u);
    EXPECT_EQ(kept.intermediate_graph_degree, factor * kept.graph_degree) << "rate " << pass_rate;
    return std::pair(kept.graph_degree, chosen.intermediate_graph_degree);
  };
  const size_t default_degree = cagra::index_params{}.intermediate_graph_degree;
  for (size_t factor : {2, 3}) {
    for (float pass_rate : {0.001f, 0.02f, 0.05f, 1.0f}) {
      const auto [degree, intermediate_degree] = settings_for(pass_rate, default_degree, factor);
      EXPECT_EQ(intermediate_degree, 2 * detail::graph_degree_for_pass_rate(pass_rate));
      EXPECT_EQ(degree, intermediate_degree) << "rate " << pass_rate;
    }
    // Settings for another degree than that of the index, which the build reports, stay as they
    // are.
    EXPECT_EQ(settings_for(0.05f, 100, factor).first, 100u);
    EXPECT_EQ(settings_for(0.0f, default_degree, factor).first, default_degree);
  }
}

// If all parts of a merged index have a pass rate, it gets the lowest one, and the degree that the
// parts have in common. What the caller gives comes first.
TEST(CagraPassRateDegree, MergeTakesTheRateAndTheDegreeOfItsParts)
{
  struct merge_case {
    float given_rate;
    size_t given_degree;
    std::vector<std::pair<float, size_t>> parts;
    float rate;
    size_t degree, intermediate_degree;
  };
  for (const auto& c :
       std::vector<merge_case>{{0, 64, {{0, 32}, {0, 32}}, 0, 64, 128},
                               {0, 64, {{0.05f, 32}, {0, 32}}, 0, 64, 128},
                               {0, 64, {}, 0, 64, 128},
                               {0.02f, 64, {{0.05f, 32}, {0.05f, 32}}, 0.02f, 48, 96},
                               {0, 64, {{0.05f, 64}, {0.05f, 64}}, 0.05f, 64, 128},
                               {0, 64, {{0.1f, 32}, {0.05f, 32}}, 0.05f, 32, 64},
                               {0, 64, {{0.05f, 16}, {0.1f, 16}}, 0.05f, 16, 32},
                               {0, 64, {{0.1f, 32}, {0.02f, 48}}, 0.02f, 48, 96},
                               {0, 64, {{0.1f, 20}, {0.1f, 40}}, 0.1f, 32, 64},
                               {0, 20, {{0.05f, 32}, {0.05f, 32}}, 0.05f, 20, 128}}) {
    cagra::index_params params;
    params.expected_pass_rate = c.given_rate;
    params.graph_degree       = c.given_degree;
    const auto merged         = detail::params_for_merge(params, c.parts);
    SCOPED_TRACE("given " + std::to_string(c.given_rate) + " and degree " +
                 std::to_string(c.given_degree) + ", expected " + std::to_string(c.rate) +
                 " and degree " + std::to_string(c.degree));
    EXPECT_EQ(merged.expected_pass_rate, c.rate);
    EXPECT_EQ(merged.graph_degree, c.degree);
    EXPECT_EQ(merged.intermediate_graph_degree, c.intermediate_degree);
  }
}

// index_params::expected_pass_rate: the degrees that the library chooses for it, and the index that
// remembers it. The rows are random.
class CagraPassRateTest : public ::testing::Test {
 protected:
  using index_type   = cagra::device_padded_index<float, uint32_t>;
  using dataset_type = cuvs::neighbors::device_padded_dataset<float, int64_t>;

  static constexpr int64_t num_rows = 3000;
  static constexpr int64_t n_dim    = 16;
  static constexpr float rate       = 0.1f;

  void SetUp() override
  {
    std::mt19937 gen(4321);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    host_rows.resize(num_rows * n_dim);
    for (auto& x : host_rows) {
      x = uniform(gen);
    }
    dataset.emplace(raft::make_device_matrix<float, int64_t>(res, num_rows, n_dim));
    raft::copy(dataset->data_handle(),
               host_rows.data(),
               host_rows.size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    file = std::filesystem::temp_directory_path() /
           ("cuvs_pass_rate_" + std::to_string(std::random_device{}()));
  }

  void TearDown() override
  {
    dataset.reset();
    raft::resource::sync_stream(res);
    std::error_code ignored;
    std::filesystem::remove(file, ignored);
  }

  // `count` rows from row `first` on. Rows of 16 floats need no padding.
  auto rows(int64_t first = 0, int64_t count = num_rows) const
  {
    return cuvs::neighbors::make_device_padded_dataset_view(
      res,
      raft::make_device_matrix_view<const float, int64_t>(
        dataset->data_handle() + first * n_dim, count, n_dim));
  }

  static cagra::index_params params_for(float pass_rate)
  {
    cagra::index_params params;
    params.expected_pass_rate = pass_rate;
    return params;
  }

  // The memory that a build needs depends on both degrees, so it shows the intermediate one too.
  auto memory_usage(cagra::index_params const& params) const
  {
    return cagra::helpers::cagra_build_mem_usage(
      res, raft::matrix_extent<int64_t>(num_rows, n_dim), CUDA_R_32F, params);
  }

  std::string serialized(index_type const& idx, bool include_dataset) const
  {
    std::ostringstream os;
    cagra::serialize(res, os, idx, include_dataset);
    return os.str();
  }

  // Expects the call to fail with a message that names the parameter.
  template <typename Call>
  static void expect_rejected(Call call, std::string const& what)
  {
    try {
      call();
      ADD_FAILURE() << what << " was not rejected";
    } catch (raft::exception const& e) {
      EXPECT_NE(std::string(e.what()).find("expected_pass_rate"), std::string::npos)
        << what << " failed with another error: " << e.what();
    }
  }

  raft::resources res;
  std::vector<float> host_rows;
  std::optional<raft::device_matrix<float, int64_t>> dataset;
  std::filesystem::path file;
};

TEST_F(CagraPassRateTest, ChoosesDefaultDegrees)
{
  const auto without = cagra::build(res, cagra::index_params{}, rows());
  EXPECT_EQ(without.graph_degree(), cagra::index_params{}.graph_degree);
  EXPECT_EQ(without.expected_pass_rate(), 0.0f);
  for (float pass_rate : {0.001f, 0.02f, 0.05f, 0.1f, 1.0f}) {
    SCOPED_TRACE("rate " + std::to_string(pass_rate));
    cagra::index_params expected;
    expected.graph_degree              = detail::graph_degree_for_pass_rate(pass_rate);
    expected.intermediate_graph_degree = 2 * expected.graph_degree;
    const auto idx                     = cagra::build(res, params_for(pass_rate), rows());
    EXPECT_EQ(idx.graph_degree(), expected.graph_degree);
    EXPECT_EQ(idx.expected_pass_rate(), pass_rate);
    EXPECT_EQ(memory_usage(params_for(pass_rate)), memory_usage(expected));
  }
}

TEST_F(CagraPassRateTest, KeepsGivenDegrees)
{
  // With a given graph degree, also the default intermediate degree stays.
  for (size_t intermediate_degree : {128, 160}) {
    cagra::index_params expected;
    expected.graph_degree              = 96;
    expected.intermediate_graph_degree = intermediate_degree;
    auto params                        = expected;
    params.expected_pass_rate          = rate;
    const auto idx                     = cagra::build(res, params, rows());
    EXPECT_EQ(idx.graph_degree(), 96u);
    EXPECT_EQ(idx.expected_pass_rate(), rate);
    EXPECT_EQ(memory_usage(params), memory_usage(expected));
  }
  // With a given intermediate degree, the graph degree is chosen.
  cagra::index_params expected;
  expected.graph_degree              = detail::graph_degree_for_pass_rate(rate);
  expected.intermediate_graph_degree = 160;
  auto params                        = params_for(rate);
  params.intermediate_graph_degree   = 160;
  EXPECT_EQ(cagra::build(res, params, rows()).graph_degree(), expected.graph_degree);
  EXPECT_EQ(memory_usage(params), memory_usage(expected));
}

TEST_F(CagraPassRateTest, RejectsRatesOutsideZeroToOne)
{
  auto idx = cagra::build(res, cagra::index_params{}, rows());
  std::vector<index_type*> parts{&idx};
  for (float pass_rate : {-0.1f,
                          1.1f,
                          std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE("rate " + std::to_string(pass_rate));
    const auto params = params_for(pass_rate);
    expect_rejected([&] { cagra::build(res, params, rows()); }, "build");
    expect_rejected([&] { cagra::merge(res, params, parts, rows()); }, "merge");
    expect_rejected([&] { memory_usage(params); }, "the memory estimate");
    expect_rejected([&] { idx.update_expected_pass_rate(pass_rate); }, "an update of the index");
    EXPECT_EQ(idx.expected_pass_rate(), 0.0f);
  }
}

// From no dataset to one, from rows on the host to rows on the device, and from one layout of the
// rows to another.
TEST_F(CagraPassRateTest, KeptWithAnotherDataset)
{
  auto params                    = params_for(rate);
  params.attach_dataset_on_build = false;
  auto idx                       = cagra::build(res, params, rows());
  EXPECT_EQ(idx.expected_pass_rate(), rate);
  idx = cagra::update_dataset(res, std::move(idx), rows());
  EXPECT_EQ(idx.expected_pass_rate(), rate);

  auto host_index = cagra::build(
    res,
    params_for(rate),
    cuvs::neighbors::make_host_standard_dataset_view(
      raft::make_host_matrix_view<const float, int64_t>(host_rows.data(), num_rows, n_dim)));
  EXPECT_EQ(host_index.graph_degree(), detail::graph_degree_for_pass_rate(rate));
  EXPECT_EQ(host_index.expected_pass_rate(), rate);
  const auto from_host = cagra::update_dataset(res, std::move(host_index), rows());
  EXPECT_EQ(from_host.expected_pass_rate(), rate);

  const auto standard = cagra::build(
    res,
    params_for(rate),
    cuvs::neighbors::make_device_standard_dataset_view(raft::make_const_mdspan(dataset->view())));
  EXPECT_EQ(standard.expected_pass_rate(), rate);
  const auto from_standard = cagra::convert_standard_to_padded_index(res, standard, rows());
  EXPECT_EQ(from_standard.expected_pass_rate(), rate);
}

TEST_F(CagraPassRateTest, KeptByExtend)
{
  constexpr int64_t old_rows = num_rows - 100;
  auto idx                   = cagra::build(res, params_for(rate), rows(0, old_rows));
  cagra::extend(res, cagra::extend_params{}, rows(), old_rows, idx);
  EXPECT_EQ(idx.size(), num_rows);
  EXPECT_EQ(idx.graph_degree(), detail::graph_degree_for_pass_rate(rate));
  EXPECT_EQ(idx.expected_pass_rate(), rate);
}

// A merged index has the rate of its parameters, and the degree for it. If these give none, it has
// the lowest rate of its parts, if all have one, and the degree of its parts.
TEST_F(CagraPassRateTest, Merge)
{
  constexpr int64_t part_rows = num_rows / 2;
  auto first                  = cagra::build(res, cagra::index_params{}, rows(0, part_rows));
  auto second = cagra::build(res, cagra::index_params{}, rows(part_rows, part_rows));
  std::vector<index_type*> parts{&first, &second};
  auto merged_rows       = raft::make_device_matrix<float, int64_t>(res, num_rows, n_dim);
  const auto merged_view = cuvs::neighbors::make_device_padded_dataset_view(
    res, raft::make_const_mdspan(merged_rows.view()));

  const size_t of_parts = first.graph_degree();
  const auto for_rate   = [](float r) { return size_t{detail::graph_degree_for_pass_rate(r)}; };
  struct rates {
    float first, second, given, expected;
    size_t degree;
  };
  for (auto algo : {cagra::merge_algo::AUTO, cagra::merge_algo::REBUILD}) {
    for (auto const& r : {rates{0, 0, 0, 0, of_parts},
                          rates{0, 0, rate, rate, for_rate(rate)},
                          rates{rate, rate, 0, rate, of_parts},
                          rates{rate, rate, 0.05f, 0.05f, for_rate(0.05f)},
                          rates{rate, 0.05f, 0, 0.05f, of_parts},
                          rates{rate, 0, 0, 0, of_parts},
                          rates{0, rate, 0, 0, of_parts}}) {
      SCOPED_TRACE("algorithm " + std::to_string(static_cast<int>(algo)) + ", rates " +
                   std::to_string(r.first) + " and " + std::to_string(r.second) + ", given " +
                   std::to_string(r.given));
      first.update_expected_pass_rate(r.first);
      second.update_expected_pass_rate(r.second);
      cagra::merge_params merge_params;
      merge_params.algo = algo;
      const auto merged = cagra::merge(res, params_for(r.given), parts, merged_view, merge_params);
      EXPECT_EQ(merged.size(), num_rows);
      EXPECT_EQ(merged.expected_pass_rate(), r.expected);
      EXPECT_EQ(merged.graph_degree(), r.degree);
    }
  }
}

// A part that was built for a rate can have a lower degree than one that was not. Merged, its rows
// need more neighbors than they have.
TEST_F(CagraPassRateTest, MergeOfPartsWithDifferentDegrees)
{
  constexpr int64_t part_rows = num_rows / 2;
  for (float first_rate : {0.05f, 0.02f}) {
    auto first  = cagra::build(res, params_for(first_rate), rows(0, part_rows));
    auto second = cagra::build(res, cagra::index_params{}, rows(part_rows, part_rows));
    ASSERT_LT(first.graph_degree(), second.graph_degree());
    std::vector<index_type*> parts{&first, &second};
    auto merged_rows  = raft::make_device_matrix<float, int64_t>(res, num_rows, n_dim);
    const auto merged = cagra::merge(res,
                                     cagra::index_params{},
                                     parts,
                                     cuvs::neighbors::make_device_padded_dataset_view(
                                       res, raft::make_const_mdspan(merged_rows.view())));
    EXPECT_EQ(merged.size(), num_rows);
    EXPECT_EQ(merged.expected_pass_rate(), 0.0f);
    EXPECT_EQ(merged.graph_degree(), second.graph_degree());
  }
}

// The rate is the last value of a file. It sets a bit of the content map, which is one byte, and
// changes nothing else, so a file without a rate is as long as before there were rates.
TEST_F(CagraPassRateTest, Serialize)
{
  auto idx = cagra::build(res, params_for(rate), rows());
  std::vector<uint32_t> source_indices(num_rows);
  std::iota(source_indices.begin(), source_indices.end(), 0u);
  for (bool with_source_indices : {false, true}) {
    if (with_source_indices) {
      idx.update_source_indices(
        res, raft::make_host_vector_view<const uint32_t, int64_t>(source_indices.data(), num_rows));
      raft::resource::sync_stream(res);
    }
    for (bool include_dataset : {false, true}) {
      SCOPED_TRACE("source indices " + std::to_string(with_source_indices) + ", dataset " +
                   std::to_string(include_dataset));
      const auto with_rate = serialized(idx, include_dataset);
      idx.update_expected_pass_rate(0.0f);
      const auto without_rate = serialized(idx, include_dataset);
      idx.update_expected_pass_rate(rate);
      ASSERT_GT(with_rate.size(), without_rate.size());
      int64_t changed_bytes = 0;
      for (size_t i = 0; i < without_rate.size(); i++) {
        changed_bytes += with_rate[i] != without_rate[i];
      }
      EXPECT_EQ(changed_bytes, 1);

      // The file of a multi-GPU index holds several indexes one after another, so each of them has
      // to be read to its end, also when its dataset is skipped.
      for (bool load_dataset : {false, true}) {
        std::istringstream is(with_rate + without_rate + with_rate);
        for (float expected : {rate, 0.0f, rate}) {
          std::unique_ptr<dataset_type> loaded_rows;
          index_type loaded(res);
          cagra::deserialize(res, is, &loaded, load_dataset ? &loaded_rows : nullptr);
          EXPECT_EQ(loaded.expected_pass_rate(), expected);
          EXPECT_EQ(loaded.size(), idx.size());
          EXPECT_EQ(loaded.graph_degree(), idx.graph_degree());
          EXPECT_EQ(loaded.source_indices().has_value(), with_source_indices);
          EXPECT_EQ(loaded_rows != nullptr, load_dataset && include_dataset);
        }
        EXPECT_EQ(is.peek(), std::istringstream::traits_type::eof());
      }
    }
  }
}

// A file on disk is read by other code, straight into device memory.
TEST_F(CagraPassRateTest, SerializeToDisk)
{
  auto idx = cagra::build(res, cagra::index_params{}, rows());
  for (bool include_dataset : {false, true}) {
    for (float pass_rate : {rate, 0.0f}) {
      SCOPED_TRACE("dataset " + std::to_string(include_dataset) + ", rate " +
                   std::to_string(pass_rate));
      idx.update_expected_pass_rate(pass_rate);
      cagra::serialize(res, file.string(), idx, include_dataset);
      EXPECT_EQ(std::filesystem::file_size(file), serialized(idx, include_dataset).size());
      std::unique_ptr<dataset_type> loaded_rows;
      index_type loaded(res);
      cagra::deserialize(res, file.string(), &loaded, &loaded_rows);
      EXPECT_EQ(loaded.expected_pass_rate(), pass_rate);
      EXPECT_EQ(loaded.graph_degree(), idx.graph_degree());
      EXPECT_EQ(loaded_rows != nullptr, include_dataset);
    }
  }
}

// A search with the filters that the index was built for: one row in ten passes.
TEST_F(CagraPassRateTest, MinKSearchFillsEveryQuery)
{
  constexpr int64_t num_queries = 20;
  constexpr int64_t min_k       = 100;
  const auto idx                = cagra::build(res, params_for(rate), rows());
  std::vector<uint32_t> words((num_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < num_rows; i += 10) {
    words[i / 32] |= 1u << (i % 32);
  }
  auto stream = raft::resource::get_cuda_stream(res);
  auto bits   = raft::make_device_vector<uint32_t, int64_t>(res, words.size());
  raft::copy(bits.data_handle(), words.data(), words.size(), stream);

  cagra::search_params params;
  params.filter_expansion = cagra::filter_expansion_mode::PASSING_TWO_HOP;
  params.min_k            = min_k;
  auto neighbors          = raft::make_device_matrix<uint32_t, int64_t>(res, num_queries, min_k);
  auto distances          = raft::make_device_matrix<float, int64_t>(res, num_queries, min_k);
  cagra::search(
    res,
    params,
    idx,
    raft::make_device_matrix_view<const float, int64_t>(dataset->data_handle(), num_queries, n_dim),
    neighbors.view(),
    distances.view(),
    cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>(
      cuvs::core::bitset_view<uint32_t, int64_t>(bits.data_handle(), num_rows)));
  std::vector<uint32_t> found(num_queries * min_k);
  raft::copy(found.data(), neighbors.data_handle(), found.size(), stream);
  raft::resource::sync_stream(res);
  for (int64_t q = 0; q < num_queries; q++) {
    const std::set<uint32_t> unique(found.begin() + q * min_k, found.begin() + (q + 1) * min_k);
    EXPECT_EQ(unique.size(), static_cast<size_t>(min_k)) << "query " << q;
    for (auto row : unique) {
      EXPECT_TRUE(row < num_rows && row % 10 == 0) << "query " << q << " returned row " << row;
    }
  }
}

// search_params::min_k: every query has at least min_k rows, in any order, if so many rows pass its
// filter. The clusters overlap, so the rows that pass a filter are connected.
class CagraMinKTest : public CagraFilterTwoHopAllSlotsTest {
 protected:
  explicit CagraMinKTest(int64_t n_dim = 16, float cluster_sigma = 1.0f)
    : CagraFilterTwoHopAllSlotsTest(n_dim, cluster_sigma)
  {
  }

  cagra::search_params min_k_params(uint32_t min_k) const
  {
    auto params           = two_hop_params();
    params.itopk_size     = 32;  // has no part in a search with min_k
    params.max_iterations = 0;
    params.min_k          = min_k;
    return params;
  }

  // A filter that passes one row in `every`, whatever its cluster.
  int add_sparse_filter(int64_t every)
  {
    std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
    for (int64_t i = 0; i < n_rows; i += every) {
      words[i / 32] |= 1u << (i % 32);
    }
    return add_filter(std::move(words));
  }
};

class CagraMinKOddWidthTest : public CagraMinKTest {
 protected:
  CagraMinKOddWidthTest() : CagraMinKTest(17) {}
};

// The clusters of 100 rows are far apart, and the graph hardly connects them.
class CagraMinKSeparateClustersTest : public CagraMinKTest {
 protected:
  CagraMinKSeparateClustersTest() : CagraMinKTest(16, 0.05f) {}
};

// From one row to half of those that pass, with as many columns and with more, without a filter and
// with filters that pass nine rows in ten (wide), one in ten (0) and one in 50. max_queries gives
// the plans of one query per launch, of the 32 queries of the test, and of a launch that fills the
// GPU.
TEST_F(CagraMinKTest, ReturnsAtLeastMinKRows)
{
  const int wide = add_wide_filter(), sparse = add_sparse_filter(50);
  cuvs::neighbors::filtering::none_sample_filter no_filter;
  for (auto const& [min_k, columns] : std::vector<std::pair<uint32_t, int64_t>>{
         {1, 1}, {10, 10}, {10, 30}, {100, 100}, {200, 1000}, {1000, 1000}, {9000, 9000}}) {
    for (int f : {-1, wide, 0, sparse}) {
      if (min_k > (f == sparse ? 200u : f == 0 ? 1000u : 9000u)) { continue; }
      for (size_t max_queries : {0, 1, 10000}) {
        SCOPED_TRACE("min_k " + std::to_string(min_k) + ", " + std::to_string(columns) +
                     " columns, filter " + std::to_string(f) + ", max_queries " +
                     std::to_string(max_queries));
        auto params        = min_k_params(min_k);
        params.max_queries = max_queries;
        const auto found   = f < 0 ? search_slots(params, no_filter, columns)
                                   : search_slots(params, filter(f), columns);
        const auto result  = check(found, [f](int64_t) { return f; }, 10);
        EXPECT_GE(result.min_filled, static_cast<int64_t>(min_k));
      }
    }
  }
}

// The rows are those near the query, and nearer to it with fewer walks, of which each writes more.
// search_width gives their number, which depends on the GPU otherwise. Walks that start late find
// the query complete, so on a busy GPU 32 walks can do as well as two, but not better.
// MoreRowsThanPass checks that so many walks run.
TEST_F(CagraMinKTest, FewerWalksFindNearerRows)
{
  const int wide = add_wide_filter();
  cuvs::neighbors::filtering::none_sample_filter no_filter;
  for (int f : {-1, wide, 0}) {
    const auto recall = [&](size_t num_walks) {
      auto params         = min_k_params(1000);
      params.search_width = num_walks;
      const auto found =
        f < 0 ? search_slots(params, no_filter, 1000) : search_slots(params, filter(f), 1000);
      return check(found, [f](int64_t) { return f; }, 10).recall;
    };
    const double few = recall(2), many = recall(32);
    EXPECT_GE(few, 0.6) << "filter " << f;
    EXPECT_GT(few + 0.05, many) << "filter " << f;
  }
}

// A walk that has scored all rows that it can reach starts again at other random rows, so that the
// query has min_k rows although each walk reaches only a few clusters.
TEST_F(CagraMinKSeparateClustersTest, WalksStartAgain)
{
  cuvs::neighbors::filtering::none_sample_filter no_filter;
  for (size_t max_queries : {1, 10000}) {
    auto params        = min_k_params(1000);
    params.max_queries = max_queries;
    EXPECT_GE(check(
                search_slots(params, filter(0), 1000), [](int64_t) { return 0; }, 10)
                .min_filled,
              1000)
      << "max_queries " << max_queries;
    EXPECT_GE(check(
                search_slots(params, no_filter, 1000), [](int64_t) { return -1; }, 10)
                .min_filled,
              1000)
      << "max_queries " << max_queries << ", no filter";
  }
}

// The rows that pass are two groups of 500, far apart, that are next to each other in the words of
// the filter. A walk that has returned all rows of one group starts again in the other.
TEST_F(CagraMinKTest, GroupsSideBySide)
{
  constexpr int64_t n_groups = 40;  // row i belongs to group i % n_groups
  std::mt19937 gen(99);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 0.05f);
  std::vector<float> centers(n_groups * n_dim);
  for (auto& x : centers) {
    x = uniform(gen);
  }
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i++) {
    for (int64_t d = 0; d < n_dim; d++) {
      host_rows[i * n_dim + d] = centers[(i % n_groups) * n_dim + d] + noise(gen);
    }
    if (i % n_groups < 2) { words[i / 32] |= 1u << (i % 32); }
  }
  raft::copy(dataset->data_handle(),
             host_rows.data(),
             host_rows.size(),
             raft::resource::get_cuda_stream(res));
  build_index();
  const int f = add_filter(std::move(words));
  for (size_t max_queries : {1, 10000}) {
    auto params        = min_k_params(600);
    params.max_queries = max_queries;
    const auto result = check(search_slots(params, filter(f), 600), [f](int64_t) { return f; }, 10);
    EXPECT_GE(result.min_filled, 600) << "max_queries " << max_queries;
  }
}

// More rows than pass the filter, and rows that no walk may find: the search ends, with every row
// at most once, and the other columns are empty.
TEST_F(CagraMinKTest, MoreRowsThanPass)
{
  const int sparse = add_sparse_filter(50);  // 400 rows
  for (int64_t columns : {400, 3000}) {
    for (size_t max_iterations : {0, 1, 20}) {
      SCOPED_TRACE(std::to_string(columns) + " columns, max_iterations " +
                   std::to_string(max_iterations));
      auto params           = min_k_params(static_cast<uint32_t>(columns));
      params.max_iterations = max_iterations;
      if (max_iterations == 1) { params.search_width = 2; }
      const auto result = check(
        search_slots(params, filter(sparse), columns), [sparse](int64_t) { return sparse; }, 10);
      EXPECT_GE(result.min_filled, 32);
      if (max_iterations == 0) { EXPECT_GE(result.min_filled, 350); }
      // The first step of a walk keeps at most 32 random rows.
      if (max_iterations == 1) { EXPECT_LE(result.min_filled, 2 * 32); }
    }
  }
}

// Six rows pass, or none: each query returns all of them once.
TEST_F(CagraMinKTest, FewOrNoPassingRows)
{
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (auto row : {4203, 4217, 4230, 4244, 4268, 4291}) {
    words[row / 32] |= 1u << (row % 32);
  }
  const int few  = add_filter(std::move(words));
  const int none = add_filter(std::vector<uint32_t>((n_rows + 31) / 32, 0u));
  for (int64_t columns : {100, 2048}) {
    const auto params = min_k_params(100);
    const auto result =
      check(search_slots(params, filter(few), columns), [few](int64_t) { return few; }, 6);
    EXPECT_EQ(result.recall, 1.0) << columns << " columns";
    EXPECT_EQ(result.min_filled, 6) << columns << " columns";
    const auto empty = search_slots(params, filter(none), columns);
    EXPECT_EQ(std::count(empty.ids.begin(), empty.ids.end(), invalid_row), n_queries * columns);
  }
}

// One bitset per query, batches of five queries, and 64-bit indices: each batch writes its own rows
// of the output. Empty columns hold 0xffffffff in both index types (see check).
TEST_F(CagraMinKTest, QueryBitsetsFollowBatchOffset)
{
  const int wide = add_wide_filter();
  auto filter_of = [wide](int64_t q) { return q % 3 == 2 ? wide : int(q % 3); };
  auto pointers  = query_pointers(filter_of);
  for (int64_t columns : {300, 2048}) {
    auto params          = min_k_params(300);
    params.max_queries   = 5;
    params.query_bitsets = as_query_bitsets(pointers);
    const auto narrow    = check(search_slots(params, filter(0), columns), filter_of, 10);
    const auto wide_ids  = check(search_slots<int64_t>(params, filter(0), columns), filter_of, 10);
    EXPECT_GE(narrow.min_filled, 300) << columns << " columns";
    EXPECT_GE(wide_ids.min_filled, 300) << columns << " columns";
  }
}

// A scan has one filter for all queries. So a search with a bitset for each of them walks, also if
// it asks for so many rows that it would be scanned otherwise.
TEST_F(CagraMinKTest, QueryBitsetsAreNotScanned)
{
  const int first = add_wide_filter(1);
  add_wide_filter(2);
  add_wide_filter(3);
  auto filter_of       = [first](int64_t q) { return first + static_cast<int>(q % 3); };
  auto pointers        = query_pointers(filter_of);
  auto params          = min_k_params(9000);
  params.algo          = cagra::search_algo::AUTO;
  params.query_bitsets = as_query_bitsets(pointers);
  const auto result    = check(search_slots(params, filter(first), 9000), filter_of, 10);
  EXPECT_EQ(result.min_filled, 9000);
}

// Queries of 17 floats, where the rows of the dataset have a pitch of 20: launches of several
// queries read each query at its own row.
TEST_F(CagraMinKOddWidthTest, QueryBitsetsFollowBatchOffset)
{
  auto filter_of       = [](int64_t q) { return static_cast<int>(q % 2); };
  auto pointers        = query_pointers(filter_of);
  auto params          = min_k_params(300);
  params.query_bitsets = as_query_bitsets(pointers);
  for (size_t max_queries : {0, 5}) {
    params.max_queries = max_queries;
    EXPECT_GE(check(search_slots(params, filter(0), 300), filter_of, 10).min_filled, 300)
      << "max_queries " << max_queries;
  }
}

// Given numbers of walks, thread block and team sizes. The parameters for bridges, stepping stones
// and low latency have no part in a search with min_k.
TEST_F(CagraMinKTest, GivenSizes)
{
  struct sizes {
    size_t search_width, thread_block_size, team_size;
    uint32_t bridges;
    float stone_gate;
    bool low_latency;
  };
  for (auto const& s : {sizes{1, 64, 4, 0, 0, false},
                        sizes{7, 64, 16, 0, 0, false},
                        sizes{1, 256, 8, 0, 0, true},
                        sizes{40, 512, 0, 0, 0, false},
                        sizes{2, 1024, 32, 0, 0, false},
                        sizes{1, 0, 0, 8, 0, true},
                        sizes{3, 0, 0, 8, 1.0f, false},
                        sizes{1, 64, 0, 32, 0, false}}) {
    SCOPED_TRACE("search_width " + std::to_string(s.search_width) + ", thread_block_size " +
                 std::to_string(s.thread_block_size) + ", team_size " +
                 std::to_string(s.team_size) + ", " + std::to_string(s.bridges) +
                 " bridges, stone gate " + std::to_string(s.stone_gate));
    auto params                = min_k_params(300);
    params.search_width        = s.search_width;
    params.thread_block_size   = s.thread_block_size;
    params.team_size           = s.team_size;
    params.two_hop_bridges     = s.bridges;
    params.two_hop_stone_gate  = s.stone_gate;
    params.two_hop_low_latency = s.low_latency;
    const auto result = check(search_slots(params, filter(0), 500), [](int64_t) { return 0; }, 10);
    EXPECT_GE(result.min_filled, 300);
  }
}

/** Whether AUTO can choose a scan because it is faster: not on a device that does not report its
 * memory bandwidth. */
bool min_k_can_scan()
{
  raft::device_resources res;
  return detail::multi_cta_search::get_min_k_device(res).bytes_per_us > 0;
}

// A search with min_k scans the rows only if the algorithm and the number of walks are left to the
// library: with so many rows per query, it finds the nearest ones, and walks do not find them all.
TEST_F(CagraMinKTest, ScansOnlyWithAuto)
{
  if (!min_k_can_scan()) { GTEST_SKIP() << "This device does not report its memory bandwidth."; }
  cuvs::neighbors::filtering::none_sample_filter no_filter;
  const int wide = add_wide_filter();
  for (int f : {-1, wide}) {
    for (bool automatic : {true, false}) {
      for (size_t search_width : {1, 2}) {
        auto params         = min_k_params(12000);
        params.algo         = automatic ? cagra::search_algo::AUTO : cagra::search_algo::MULTI_CTA;
        params.search_width = search_width;
        if (f >= 0) { params.filtering_rate = 0.1f; }
        const auto found =
          f < 0 ? search_slots(params, no_filter, 12000) : search_slots(params, filter(f), 12000);
        const auto result = check(found, [f](int64_t) { return f; }, 12000);
        EXPECT_EQ(result.min_filled, 12000);
        // A scan of several tiles, as on a GPU with a small cache, can miss a few rows.
        EXPECT_EQ(result.recall > 0.98, automatic && search_width == 1)
          << "filter " << f << ", AUTO " << automatic << ", search_width " << search_width
          << ", recall " << result.recall;
      }
    }
  }
  // A scan does not use these parameters. A value that is not valid is an error all the same.
  auto params              = min_k_params(12000);
  params.algo              = cagra::search_algo::AUTO;
  params.thread_block_size = 100;
  expect_rejected([&] { search_slots(params, no_filter, 12000); }, "100 threads", "thread_block");
  params.thread_block_size     = 0;
  params.hashmap_max_fill_rate = 2;
  expect_rejected([&] { search_slots(params, no_filter, 12000); }, "a fill rate of 2", "fill_rate");
}

// AUTO selects MULTI_CTA or a scan for min_k, also for a large batch without a filter, for which it
// selects SINGLE_CTA otherwise, and PASSING_TWO_HOP for every filter.
TEST_F(CagraMinKTest, AutoReturnsAtLeastMinKRows)
{
  auto params             = min_k_params(100);
  params.algo             = cagra::search_algo::AUTO;
  params.filter_expansion = cagra::filter_expansion_mode::AUTO;
  params.max_queries      = 10000;
  EXPECT_GE(check(
              search_slots(params, cuvs::neighbors::filtering::none_sample_filter{}, 100),
              [](int64_t) { return -1; },
              10)
              .min_filled,
            100);
  for (int f : {0, add_filter(uniform_filter_words(10, 42))}) {
    EXPECT_GE(
      check(search_slots(params, filter(f), 100), [f](int64_t) { return f; }, 10).min_filled, 100);
  }
}

// One row in 50 has values that are not numbers, and so has its distance. The search still returns
// each row at most once.
TEST_F(CagraMinKTest, RowsThatAreNotNumbers)
{
  const int wide = add_wide_filter();
  const std::vector<float> not_numbers(n_dim, std::numeric_limits<float>::quiet_NaN());
  for (int64_t row = 7; row < n_rows; row += 50) {
    raft::copy(dataset->data_handle() + row * n_dim,
               not_numbers.data(),
               n_dim,
               raft::resource::get_cuda_stream(res));
  }
  raft::resource::sync_stream(res);
  cuvs::neighbors::filtering::none_sample_filter no_filter;
  for (int f : {-1, wide}) {
    for (size_t max_queries : {1, 10000}) {
      auto params        = min_k_params(1000);
      params.max_queries = max_queries;
      const auto found =
        f < 0 ? search_slots(params, no_filter, 1000) : search_slots(params, filter(f), 1000);
      for (int64_t q = 0; q < n_queries; q++) {
        std::set<uint32_t> rows(found.ids.begin() + q * 1000, found.ids.begin() + (q + 1) * 1000);
        EXPECT_EQ(rows.count(invalid_row), 0u) << "query " << q << ", filter " << f;
        EXPECT_EQ(rows.size(), 1000u) << "query " << q << ", filter " << f;
      }
    }
  }
}

// The distances of an inner product index are negated by the search and restored afterwards; those
// of empty columns are the worst inner product (see check).
TEST_F(CagraMinKTest, InnerProduct)
{
  cagra::index_params index_params;
  index_params.metric                    = cuvs::distance::DistanceType::InnerProduct;
  index_params.graph_degree              = 32;
  index_params.intermediate_graph_degree = 64;
  auto ip_index                          = cagra::build(res, index_params, padded->view);
  for (int64_t columns : {100, 2048}) {
    const auto result = check(
      search_slots(min_k_params(100), filter(0), columns, ip_index),
      [](int64_t) { return 0; },
      10,
      true);
    EXPECT_GE(result.min_filled, 100) << columns << " columns";
  }
}

// Filters and results are over source rows. Empty columns are not mapped to a source row.
TEST_F(CagraMinKTest, SourceIndices)
{
  // Node i of the graph is row n_rows - 1 - i of the source dataset.
  std::vector<uint32_t> source(n_rows);
  for (int64_t i = 0; i < n_rows; i++) {
    source[i] = static_cast<uint32_t>(n_rows - 1 - i);
  }
  index->update_source_indices(
    res, raft::make_host_vector_view<const uint32_t, int64_t>(source.data(), n_rows));
  std::vector<uint32_t> source_words((n_rows + 31) / 32, 0u);
  for (int64_t node = 0; node < n_rows; node++) {
    if (passes(0, node)) { source_words[source[node] / 32] |= 1u << (source[node] % 32); }
  }
  const int source_filter = add_filter(std::move(source_words));
  // check() works on rows of the dataset, which are the graph nodes here.
  for (int64_t columns : {300, 2048}) {
    const auto result = check(
      search_slots<int64_t>(min_k_params(300), filter(source_filter), columns),
      [](int64_t) { return 0; },
      10,
      false,
      [](int64_t id) { return n_rows - 1 - id; });
    EXPECT_GE(result.min_filled, 300) << columns << " columns";
  }
}

// With source indices, a walk cannot read from the filter which rows pass: it draws random ones.
// Here only one row passes. About one start in five does not draw it, and a walk starts a second
// time before it gives up. So about one query in 26 comes back empty, and not one in five. With so
// many queries each has a single walk; with two, hardly any query would be empty.
TEST_F(CagraMinKTest, SecondStartFindsTheOnlyRow)
{
  constexpr int64_t num_queries = 4096;
  constexpr uint32_t only_row   = 4321;
  std::vector<uint32_t> source(n_rows);
  std::iota(source.begin(), source.end(), 0u);
  index->update_source_indices(
    res, raft::make_host_vector_view<const uint32_t, int64_t>(source.data(), n_rows));
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  words[only_row / 32] |= 1u << (only_row % 32);
  const int f = add_filter(std::move(words));

  auto stream       = raft::resource::get_cuda_stream(res);
  auto many_queries = raft::make_device_matrix<float, int64_t>(res, num_queries, n_dim);
  for (int64_t q = 0; q < num_queries; q += n_queries) {
    raft::copy(many_queries.data_handle() + q * n_dim,
               queries->data_handle(),
               std::min(n_queries, num_queries - q) * n_dim,
               stream);
  }
  auto params                 = min_k_params(1);
  params.max_queries          = num_queries;
  params.num_random_samplings = 1;
  auto neighbors              = raft::make_device_matrix<uint32_t, int64_t>(res, num_queries, 1);
  auto distances              = raft::make_device_matrix<float, int64_t>(res, num_queries, 1);
  cagra::search(res,
                params,
                *index,
                raft::make_const_mdspan(many_queries.view()),
                neighbors.view(),
                distances.view(),
                filter(f));
  std::vector<uint32_t> found(num_queries);
  raft::copy(found.data(), neighbors.data_handle(), found.size(), stream);
  raft::resource::sync_stream(res);
  const auto empty = std::count(found.begin(), found.end(), invalid_row);
  EXPECT_EQ(std::count(found.begin(), found.end(), only_row) + empty, num_queries);
  EXPECT_GT(empty, num_queries / 100);
  EXPECT_LT(empty, num_queries / 10);
}

// min_k must fail, not be ignored, in every search that does not support it.
TEST_F(CagraMinKTest, RejectsOtherSearches)
{
  constexpr int64_t columns = 300;
  auto rejects              = [&](cagra::search_params const& params,
                     cuvs::neighbors::filtering::base_filter const& sample_filter,
                     std::string const& what) {
    expect_rejected([&] { search_slots(params, sample_filter, columns); }, what, "min_k");
  };
  cuvs::neighbors::filtering::none_sample_filter no_filter;
  const auto params = min_k_params(100);

  auto changed  = params;
  changed.min_k = columns + 1;
  rejects(changed, filter(0), "min_k above the number of columns");
  rejects(changed, no_filter, "min_k above the number of columns without a filter");
  changed             = params;
  changed.select_topk = false;
  rejects(changed, filter(0), "select_topk = false");
  changed                  = params;
  changed.filter_expansion = cagra::filter_expansion_mode::SCORE_ALL;
  rejects(changed, filter(0), "SCORE_ALL");
  for (auto algo : {cagra::search_algo::SINGLE_CTA, cagra::search_algo::MULTI_KERNEL}) {
    changed      = params;
    changed.algo = algo;
    rejects(changed, filter(0), "another algorithm");
    rejects(changed, no_filter, "another algorithm without a filter");
  }
  for (auto algo : {cagra::search_algo::MULTI_CTA, cagra::search_algo::AUTO}) {
    changed            = params;
    changed.algo       = algo;
    changed.persistent = true;
    rejects(changed, filter(0), "persistent");
  }

  auto neighbors     = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, columns);
  auto distances     = raft::make_device_matrix<float, int64_t>(res, n_queries, columns);
  auto partition_ids = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, columns);
  const auto q       = raft::make_const_mdspan(queries->view());
  std::vector<const cagra::index<float, uint32_t>*> partitions{&*index, &*index};
  std::vector<cuvs::core::bitset_view<uint32_t, int64_t>> partition_bitsets(
    2, cuvs::core::bitset_view<uint32_t, int64_t>(bits[0].data_handle(), n_rows));
  expect_rejected(
    [&] {
      cagra::search(res,
                    params,
                    partitions,
                    q,
                    partition_ids.view(),
                    neighbors.view(),
                    distances.view(),
                    partition_bitsets);
    },
    "multi-partition search",
    "min_k");
  for (size_t n_children : {1, 2}) {
    cuvs::neighbors::composite::composite_index<float, uint32_t> composite(
      std::vector<cagra::device_padded_index<float, uint32_t>*>(n_children, &*index));
    expect_rejected(
      [&] { composite.search(res, params, q, neighbors.view(), distances.view(), filter(0)); },
      "composite index search",
      "min_k");
  }

  // The searches of an iterative build need their neighbors in order.
  cagra::graph_build_params::iterative_search_params build_search;
  build_search.min_k = 10;
  cagra::index_params index_params;
  index_params.graph_degree              = 32;
  index_params.intermediate_graph_degree = 64;
  index_params.graph_build_params        = build_search;
  expect_rejected(
    [&] { cagra::build(res, index_params, padded->view); }, "an iterative build", "min_k");
}

// k-means can look for the nearest centroid of a row with a search for one neighbor.
TEST_F(CagraMinKTest, RejectsKMeans)
{
  cuvs::cluster::kmeans::params params;
  params.init                   = cuvs::cluster::kmeans::params::InitMethod::Random;
  params.n_clusters             = 100;
  params.use_ann_for_assignment = true;
  params.ann_params.emplace();
  params.ann_params->search_params.min_k = 1;
  auto centroids = raft::make_device_matrix<float, int64_t>(res, params.n_clusters, n_dim);
  float inertia  = 0;
  int64_t n_iter = 0;
  expect_rejected(
    [&] {
      cuvs::cluster::kmeans::fit(res,
                                 params,
                                 raft::make_const_mdspan(dataset->view()),
                                 std::nullopt,
                                 centroids.view(),
                                 raft::make_host_scalar_view(&inertia),
                                 raft::make_host_scalar_view(&n_iter));
    },
    "k-means",
    "min_k");
}

/** The plan of a scan on the GPU of the measurements, or on one with another L2 cache. */
detail::min_k_scan::plan min_k_scan_plan(uint64_t num_rows,
                                         uint64_t min_k,
                                         uint32_t num_queries,
                                         uint32_t row_bytes,
                                         uint64_t cache_bytes = 64 << 20)
{
  return detail::min_k_scan::make_plan(num_rows, min_k, num_queries, row_bytes, cache_bytes, 82);
}

// The tiles of an exact scan (min_k_scan.hpp) have every row once. Each of their samples has one of
// as many rows in a row as there are samples.
TEST(CagraMinKScanPlan, TilesHaveEveryRowOnce)
{
  namespace min_k_scan = detail::min_k_scan;
  for (uint64_t num_rows : {0, 1, 8191, 8192, 8193, 100000, 1234567}) {
    for (uint64_t min_k : {uint64_t{1000}, std::max<uint64_t>(1, num_rows)}) {
      for (uint32_t num_queries : {1u, 64u, min_k_scan::kMaxBatchQueries}) {
        for (uint64_t cache_bytes : {0ull, 1ull << 20, 64ull << 20}) {
          const auto tiles = min_k_scan_plan(num_rows, min_k, num_queries, 512, cache_bytes);
          const uint32_t num_samples = 1u << tiles.log_samples;
          ASSERT_GE(tiles.num_tiles, 1u);
          if (tiles.num_tiles > 1) { ASSERT_GE(tiles.rows_of_tile(0), min_k_scan::kMinTileRows); }
          std::vector<char> seen(num_rows, 0);
          uint64_t rows_left = num_rows;
          for (uint32_t tile = 0; tile < tiles.num_tiles; tile++) {
            const uint32_t rows    = tiles.rows_of_tile(tile);
            const uint32_t samples = tiles.samples_of_tile(tile);
            if (tile > 0) {
              ASSERT_GT(rows, 0u);
              ASSERT_LE(rows, tiles.most_rows_of_tile());
            }
            // The first tile, which gets its columns last, and those from this one on
            ASSERT_EQ(tiles.rows_left(tile), rows_left + (tile > 0 ? tiles.rows_of_tile(0) : 0));
            rows_left -= rows;
            // The rows at the end, too few for all samples, are spread over the tiles.
            ASSERT_NEAR(rows - samples * tiles.sample_rows,
                        static_cast<double>(tiles.last_rows) * samples / num_samples,
                        1);
            // No place among the rows in a row is chosen more often than the others.
            std::vector<uint32_t> chosen(num_samples, 0);
            for (uint32_t i = 0; i < rows; i++) {
              const uint64_t place = min_k_scan::place_of_row(tiles, tile, i);
              ASSERT_LT(place, num_rows);
              ASSERT_EQ(seen[place], 0) << "row " << i << " of tile " << tile;
              seen[place] = 1;
              if (i < samples * tiles.sample_rows) {
                ASSERT_EQ(place / num_samples, i / samples);
                chosen[place % num_samples]++;
              }
            }
            const double expected = static_cast<double>(samples) * tiles.sample_rows / num_samples;
            for (uint32_t count : chosen) {
              ASSERT_NEAR(count, expected, tiles.num_tiles > 1 ? 7 * std::sqrt(expected) + 4 : 0);
            }
          }
          ASSERT_EQ(rows_left, 0u);
          ASSERT_EQ(std::count(seen.begin(), seen.end(), 1), static_cast<int64_t>(num_rows));
        }
      }
    }
  }
}

// The first tile is small, but not too small to tell the limits of the others.
TEST(CagraMinKScanPlan, FirstTileHasEnoughRows)
{
  namespace min_k_scan = detail::min_k_scan;
  for (uint64_t num_rows : {100000, 5000000, 1000000000}) {
    for (uint32_t num_queries : {1u, 1000u}) {
      for (uint64_t cache_bytes : {0ull, 64ull << 20}) {
        const auto large  = min_k_scan_plan(num_rows, 1, num_queries, 512, cache_bytes);
        const double most = large.rows_of_tile(0);
        for (double wanted : {0.0001, 0.001, 0.01, 0.1, 0.5, 0.8, 0.9, 0.95}) {
          const auto min_k      = static_cast<uint32_t>(wanted * num_rows);
          const auto tiles      = min_k_scan_plan(num_rows, min_k, num_queries, 512, cache_bytes);
          const auto first_rows = static_cast<float>(tiles.rows_of_tile(0));
          const float rank      = min_k_scan::rank_of_limit(tiles, 1, static_cast<float>(min_k));
          EXPECT_LE(first_rows, most);
          EXPECT_LT(rank, first_rows) << wanted << " of " << num_rows;
          EXPECT_GE(rank, std::min<double>(min_k_scan::kFirstRank, 0.99 * wanted * most));
          // The limit leaves out enough rows to make up for 7 standard deviations.
          const float left_out = first_rows - rank;
          const float ratio    = tiles.rows_of_tile(1) / first_rows;
          EXPECT_GE(left_out, 7 * std::sqrt(left_out * ratio * (ratio + 1)));
          if (wanted == 0.1) { EXPECT_LE(first_rows, std::max(6000.0, most / 3)); }
        }
      }
    }
  }
}

/** The rows that a query still misses after the last tile of a scan, if the rows have these keys.
 */
int64_t rows_missing_after_tiles(const std::vector<uint32_t>& keys,
                                 const detail::min_k_scan::plan& tiles,
                                 uint32_t min_k)
{
  namespace min_k_scan = detail::min_k_scan;
  auto key_at          = [&](uint32_t tile, uint32_t i) {
    return keys[min_k_scan::place_of_row(tiles, tile, i)];
  };
  // As first_limits_kernel does it: bins for the keys with the ranks that limits may have
  std::vector<uint32_t> first(tiles.rows_of_tile(0));
  for (uint32_t i = 0; i < first.size(); i++) {
    first[i] = key_at(0, i);
  }
  std::sort(first.begin(), first.end());
  const auto ranks = min_k_scan::ranks_of_limits(tiles, min_k);
  min_k_scan::query_state state{};
  state.window.low   = first[ranks.low - 1];
  state.window.shift = min_k_scan::shift_of_bins(first[ranks.high - 1] - state.window.low);
  auto rows_below    = [&](uint64_t key) {
    return static_cast<uint32_t>(std::lower_bound(first.begin(), first.end(), key) - first.begin());
  };
  state.window.rows_below = rows_below(state.window.low);
  std::vector<uint32_t> rows_up_to(min_k_scan::kNumBins);
  for (uint32_t bin = 0; bin < min_k_scan::kNumBins; bin++) {
    rows_up_to[bin] = rows_below(state.window.low + (uint64_t{bin + 1} << state.window.shift));
  }
  for (uint32_t tile = 1; tile < tiles.num_tiles; tile++) {
    min_k_scan::set_limit(state, rows_up_to.data(), tiles, tile, min_k);
    for (uint32_t i = 0; i < tiles.rows_of_tile(tile); i++) {
      state.num_found += min_k_scan::within_limit(state, key_at(tile, i), i);
    }
  }
  return static_cast<int64_t>(min_k) - state.num_found;
}

// The tiles after the first one return about as many rows as they have to. The rest comes from the
// first tile, which has its share of the wanted rows. This holds for hundreds of tiles, for other
// tiles that are larger than the first one, if the rows that cannot be divided evenly, those at the
// end, are much nearer than the others, and if rows in a row are alike, as in a sorted index.
TEST(CagraMinKScanPlan, LimitsTakeAboutTheRowsThatAreMissing)
{
  namespace min_k_scan = detail::min_k_scan;
  const float inf      = std::numeric_limits<float>::infinity();
  const std::vector<float> in_order{-inf, -2.5f, -1e-30f, 0.0f, 1e-30f, 1.0f, 1.5f, 3e38f, inf};
  for (size_t i = 1; i < in_order.size(); i++) {
    EXPECT_LT(min_k_scan::key_of(in_order[i - 1]), min_k_scan::key_of(in_order[i]));
  }
  EXPECT_LT(min_k_scan::key_of(inf), min_k_scan::key_of(std::nanf("")));

  std::mt19937 gen(6);
  std::normal_distribution<float> normal;
  for (uint64_t num_rows : {100000, 1000000, 5000413}) {
    std::vector<uint32_t> keys(num_rows);
    for (const std::string order : {"random", "the last are nearest", "100 alike in a row"}) {
      const auto any_plan     = min_k_scan_plan(num_rows, 1000, 1, 512, 0);
      const uint64_t last_row = uint64_t{any_plan.sample_rows} << any_plan.log_samples;
      float middle            = 20;
      for (uint64_t i = 0; i < num_rows; i++) {
        if (order == "the last are nearest" && i == last_row) { middle = 10; }
        if (order == "100 alike in a row" && i % 100 == 0) { middle = 20 + 30 * normal(gen); }
        keys[i] = min_k_scan::key_of(middle + normal(gen));
      }
      for (uint32_t min_k : {1000, 10000, 50000, 250000}) {
        for (uint64_t cache_bytes : {0ull, 64ull << 20}) {
          const auto tiles        = min_k_scan_plan(num_rows, min_k, 1, 512, cache_bytes);
          const double first_rows = tiles.rows_of_tile(0);
          const double other_rows = tiles.rows_of_tile(1);
          const double rank       = first_rows * min_k / num_rows;
          // With few rows of the first tile within the limit, it tells little about the others.
          if (rank < 32 || min_k > num_rows) { continue; }
          // What the last tile returns is not known exactly.
          const double ratio  = other_rows / first_rows;
          const double spread = std::sqrt(rank * ratio * (ratio + 1));
          EXPECT_NEAR(rows_missing_after_tiles(keys, tiles, min_k), rank, 6 * spread + 8)
            << min_k << " of " << num_rows << " rows, " << order << ", tiles of " << first_rows
            << " and " << other_rows << " rows";
        }
      }
    }
  }
}

// A query gets all its rows, and has room for those of the first tile, also if the rows come in
// turn from groups at different distances, like some vectors of each item, or if nearly all rows
// are wanted and the last ones are far away or all are sorted by distance.
TEST(CagraMinKScanPlan, LimitsForRowsInAnyOrder)
{
  namespace min_k_scan = detail::min_k_scan;
  struct request {
    uint64_t num_rows;
    uint32_t row_bytes;
    uint32_t num_queries;
    uint32_t min_k;
    uint32_t num_groups;  // 0: the rows are sorted
    uint64_t far_rows;
  };
  std::mt19937 gen(13);
  std::normal_distribution<float> normal;
  for (const request& r : {request{1000000, 128, 100, 400000, 2, 0},
                           request{300000, 64, 10, 240000, 4, 0},
                           request{1000000, 128, 10, 750000, 4, 0},
                           request{500000, 128, 100, 200000, 6, 0},
                           request{500000, 256, 100, 75000, 8, 0},
                           request{1000000, 256, 10, 150000, 8, 0},
                           request{300000, 64, 1000, 240000, 16, 0},
                           request{300000, 512, 100, 100000, 23, 0},
                           request{180000, 256, 10, 179800, 1, 200},
                           request{350000, 64, 10, 349000, 1, 1000},
                           request{700000, 64, 10, 699000, 1, 1000},
                           request{700000, 64, 10, 699800, 0, 0}}) {
    const auto tiles     = min_k_scan_plan(r.num_rows, r.min_k, r.num_queries, r.row_bytes);
    const auto available = static_cast<int64_t>(tiles.rows_of_tile(0));
    ASSERT_GT(tiles.num_tiles, 1u);
    std::vector<uint32_t> keys(r.num_rows), groups(r.num_groups);
    std::iota(groups.begin(), groups.end(), 0u);
    for (int i = 0; i < 4; i++) {
      for (uint64_t row = 0; row < r.num_rows; row++) {
        float distance = 20;
        if (r.num_groups > 0) { distance += 3.0f * groups[row % r.num_groups]; }
        if (r.num_groups == 0) { distance += 60.0f * row / r.num_rows; }
        if (row >= r.num_rows - r.far_rows) { distance = 90; }
        keys[row] = min_k_scan::key_of(distance + 0.3f * normal(gen));
      }
      const auto missing = rows_missing_after_tiles(keys, tiles, r.min_k);
      EXPECT_LE(missing, available) << r.min_k << " of " << r.num_rows << " rows";
      EXPECT_GE(missing, 0) << r.min_k << " of " << r.num_rows << " rows";
      std::shuffle(groups.begin(), groups.end(), gen);
    }
  }
}

// The same if many rows are at the same distance, or at one that is not a number, and farther away
// than all others. The first tile must have as many rows as are missing, also if a query wants
// nearly all rows.
TEST(CagraMinKScanPlan, LimitsWithManyRowsAtTheSameDistance)
{
  namespace min_k_scan = detail::min_k_scan;
  std::mt19937 gen(9);
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> uniform;
  for (float last : {30.0f, std::nanf("")}) {
    for (float share : {0.02f, 0.3f}) {
      for (uint64_t num_rows : {16384, 40000, 300000}) {
        std::vector<uint32_t> keys(num_rows);
        for (auto& key : keys) {
          key = min_k_scan::key_of(uniform(gen) < share ? last : 20 + normal(gen));
        }
        for (double wanted : {1 - 1.1 * share, 1 - 0.9 * share, 1 - 0.5 * share, 1 - 0.1 * share}) {
          const auto min_k     = static_cast<uint32_t>(wanted * num_rows);
          const auto tiles     = min_k_scan_plan(num_rows, min_k, 1024, 512, 0);
          const auto missing   = rows_missing_after_tiles(keys, tiles, min_k);
          const auto available = static_cast<int64_t>(tiles.rows_of_tile(0));
          EXPECT_LE(missing, available) << min_k << " of " << num_rows << " rows, " << share;
          EXPECT_GE(missing, available / 2) << min_k << " of " << num_rows << " rows, " << share;
        }
      }
    }
  }
}

// The tiles after the first one leave room for its rows, which come last. Otherwise a query could
// lose the nearest ones of them. A single other tile, which no later one can correct, and a query
// that wants a small part of the rows are the hardest case.
TEST(CagraMinKScanPlan, LimitsLeaveRoomForTheFirstTile)
{
  namespace min_k_scan = detail::min_k_scan;
  struct request {
    uint64_t num_rows;
    uint32_t row_bytes;
    uint32_t num_queries;
    uint32_t min_k;
  };
  std::mt19937 gen(11);
  for (const request& r : {request{25564, 512, 1000, 342},
                           request{44320, 512, 100, 624},
                           request{70052, 192, 300, 635},
                           request{23812, 1280, 1, 417},
                           request{64279, 480, 17, 348},
                           request{30505, 224, 306, 706},
                           request{96696, 304, 5, 706},
                           request{28862, 272, 315, 1140}}) {
    std::vector<uint32_t> keys(r.num_rows);
    const auto tiles = min_k_scan_plan(r.num_rows, r.min_k, r.num_queries, r.row_bytes);
    for (int query = 0; query < 50 && tiles.num_tiles > 1; query++) {
      for (auto& key : keys) {
        key = static_cast<uint32_t>(gen());
      }
      EXPECT_GT(rows_missing_after_tiles(keys, tiles, r.min_k), 0) << r.num_rows << " rows";
    }
  }
}

// A query that wants nearly all rows gets them, although no tile is quite like the first one.
TEST(CagraMinKScanPlan, LimitsThatLeaveOutFewRows)
{
  namespace min_k_scan = detail::min_k_scan;
  std::mt19937 gen(10);
  std::vector<uint32_t> keys(50000);
  for (int query = 0; query < 200; query++) {
    for (auto& key : keys) {
      key = static_cast<uint32_t>(gen());
    }
    for (uint32_t left_out : {1, 10, 100, 600, 800, 5000}) {
      const auto min_k = static_cast<uint32_t>(keys.size()) - left_out;
      for (uint64_t cache_bytes : {0ull, 64ull << 20}) {
        const auto tiles     = min_k_scan_plan(keys.size(), min_k, 1, 512, cache_bytes);
        const auto available = static_cast<int64_t>(tiles.rows_of_tile(0));
        ASSERT_GT(tiles.num_tiles, 1u);
        EXPECT_LE(rows_missing_after_tiles(keys, tiles, min_k), available) << left_out;
      }
    }
  }
  // The farthest rows are all in the last tile, which is small: more of them than the query does
  // not want.
  for (uint32_t row_bytes : {192, 384, 512}) {
    const uint64_t tile_rows = (16 << 20) / row_bytes;
    for (uint64_t num_rows : {tile_rows + 1000, tile_rows + 3000, 2 * tile_rows + 1500}) {
      for (uint32_t left_out = 1; left_out < 20; left_out++) {
        const auto min_k = static_cast<uint32_t>(num_rows) - left_out;
        const auto tiles = min_k_scan_plan(num_rows, min_k, 1, row_bytes);
        keys.resize(num_rows);
        for (auto& key : keys) {
          key = static_cast<uint32_t>(gen()) / 2;
        }
        for (uint32_t i = 0; i <= left_out; i++) {
          keys[min_k_scan::place_of_row(tiles, tiles.num_tiles - 1, i)] = ~uint32_t{0} - i;
        }
        EXPECT_LE(rows_missing_after_tiles(keys, tiles, min_k), tiles.rows_of_tile(0))
          << num_rows << " rows without " << left_out;
      }
    }
  }
}

// If a query wants all rows, no tile gets a limit, also if a float cannot count them.
TEST(CagraMinKScanPlan, NoLimitIfAllRowsAreWanted)
{
  namespace min_k_scan = detail::min_k_scan;
  struct request {
    uint64_t num_rows;
    uint32_t num_queries;
    uint32_t row_bytes;
  };
  // In the first one, the limit of the last tile would leave out rows, all by rounding.
  std::vector<request> requests{{3516620568, 1024, 1536}};
  for (uint64_t num_rows = 100000; num_rows < 4100000000; num_rows += 1 + num_rows / 4) {
    for (uint32_t num_queries : {1, 64, 256, 1000}) {
      requests.push_back({num_rows, num_queries, 64});
    }
  }
  const std::vector<uint32_t> rows_up_to(min_k_scan::kNumBins);
  for (const auto& r : requests) {
    const auto min_k = static_cast<uint32_t>(r.num_rows);
    const auto tiles = min_k_scan_plan(r.num_rows, min_k, r.num_queries, r.row_bytes);
    min_k_scan::query_state state{};
    for (uint32_t tile = 1; tile < tiles.num_tiles; tile++) {
      min_k_scan::set_limit(state, rows_up_to.data(), tiles, tile, min_k);
      ASSERT_EQ(state.limit_key, ~uint32_t{0}) << "tile " << tile << " of " << r.num_rows;
      ASSERT_EQ(state.limit_share, ~uint32_t{0});
      state.num_found += tiles.rows_of_tile(tile);
    }
  }
}

// The rows of a tile and their products fit in the L2 cache, and take a good part of it.
TEST(CagraMinKScanPlan, TilesFitInTheCache)
{
  namespace min_k_scan = detail::min_k_scan;
  for (uint64_t cache_bytes : {64ull << 20, 128ull << 20}) {
    for (uint64_t row_bytes : {64, 512, 3072}) {
      for (uint32_t num_queries : {1u, 64u, 128u, 300u, 512u, min_k_scan::kMaxBatchQueries}) {
        for (uint64_t num_rows : {300000, 5000000}) {
          SCOPED_TRACE(std::to_string(num_queries) + " queries, rows of " +
                       std::to_string(row_bytes) + " bytes");
          const auto tiles =
            min_k_scan_plan(num_rows, num_rows / 20, num_queries, row_bytes, cache_bytes);
          const auto rows     = static_cast<double>(tiles.most_rows_of_tile());
          const double all    = rows * (row_bytes + 4.0 * num_queries) / cache_bytes;
          const double copied = rows * row_bytes / cache_bytes;
          if (tiles.num_tiles <= 2) { continue; }
          if (rows > min_k_scan::kMinTileRows) {
            EXPECT_LE(all, 0.57);
            EXPECT_LE(copied, 0.38);
          }
          EXPECT_TRUE(all > 0.29 || copied > 0.19) << all << " of the cache, rows " << copied;
        }
      }
    }
  }
}

// With many queries, a tile has as many blocks of the matrix product as the GPU has
// multiprocessors, or a few less, if it fits in the cache with them. With the most queries, it has
// half as many more.
TEST(CagraMinKScanPlan, TilesKeepEachMultiprocessorBusy)
{
  namespace min_k_scan = detail::min_k_scan;
  auto rows_of_tile    = [](uint64_t num_rows, uint32_t num_queries, uint32_t num_sms) {
    const auto tiles = min_k_scan::make_plan(
      num_rows, num_rows / 20, num_queries, 512, uint64_t{num_sms} * (800 << 10), num_sms);
    EXPECT_GT(tiles.num_tiles, 3u);
    return tiles.rows_of_tile(1);
  };
  for (uint64_t num_rows : {60000, 200000, 5000000, 100000000}) {
    for (uint32_t num_sms : {41, 82, 148}) {
      for (uint32_t num_queries : {1000, 1024, 512, 256}) {
        const uint32_t query_blocks = (num_queries + 255) / 256;
        const uint32_t blocks       = query_blocks == 4 ? num_sms + num_sms / 2 : num_sms;
        const uint32_t most_rows    = blocks / query_blocks * 256;
        if (most_rows < min_k_scan::kMinTileRows || num_rows < 5 * most_rows) { continue; }
        const uint32_t rows = rows_of_tile(num_rows, num_queries, num_sms);
        EXPECT_LE(rows, most_rows) << num_queries << " queries, " << num_sms << " multiprocessors";
        EXPECT_GT(rows, most_rows - 256)
          << num_queries << " queries, " << num_sms << ", " << num_rows;
      }
    }
  }
}

/** The estimates for a search of rows of 256 dimensions on the GPU of the measurements. */
detail::min_k_scan::time_estimate min_k_estimate(uint64_t num_queries,
                                                 uint64_t min_k,
                                                 bool filtered,
                                                 uint64_t dataset_size = 5000000,
                                                 uint32_t value_bytes  = 2)
{
  detail::min_k_scan::time_estimate estimate;
  auto& scan         = estimate.scan;
  scan.num_queries   = num_queries;
  scan.min_k         = min_k;
  scan.dataset_size  = dataset_size;
  scan.dim           = 256;
  scan.row_bytes     = 256 * value_bytes;
  scan.value_bytes   = value_bytes;
  scan.filtered      = filtered;
  scan.device        = {82, 1536, 65536, 800064};
  scan.cache_bytes   = 64 << 20;
  auto& walks        = estimate.walks;
  walks.num_queries  = num_queries;
  walks.min_k        = min_k;
  walks.dataset_size = scan.dataset_size;
  walks.row_bytes    = scan.row_bytes;
  walks.graph_degree = 32;
  walks.two_hop      = filtered;
  walks.device       = scan.device;
  return estimate;
}

// The estimated times of walks and scan are close to those that were measured, and the faster way
// is chosen.
TEST(CagraMinKScanPlan, EstimatesMatchMeasuredTimes)
{
  struct measured {
    uint64_t dataset_size;
    uint64_t num_rows;  // that pass the filter
    uint64_t num_queries;
    uint64_t min_k;
    double walks_us;
    double scan_us;
    uint32_t value_bytes = 2;
  };
  constexpr uint64_t all = 5000000;
  for (const measured& m : {measured{all, all, 1, 100000, 116, 6240},
                            measured{all, all, 64, 30000, 1410, 8690},
                            measured{all, all, 64, 1000000, 46040, 10360},
                            measured{all, all, 1000, 10000, 7520, 56320},
                            measured{all, all / 25, 1, 10000, 61, 334},
                            measured{all, all / 25, 1, 100000, 259, 326},
                            measured{all, all / 25, 8, 100000, 1540, 348},
                            measured{all, all / 25, 64, 3000, 246, 434},
                            measured{all, all / 25, 64, 10000, 735, 458},
                            measured{all, all / 25, 1000, 1000, 978, 2300},
                            measured{all, all / 25, 1000, 10000, 9860, 2400},
                            measured{all, all / 25, 1000, 100000, 198970, 3310},
                            measured{all, all / 200, 64, 1000, 362, 106},
                            measured{all, all / 200, 1000, 1000, 4730, 449},
                            measured{all, all / 200, 1000, 10000, 76220, 532},
                            measured{20000, 20000, 1000, 300, 194, 357},
                            measured{20000, 20000, 1000, 3000, 1020, 406},
                            measured{all, all, 64, 100000, 9774, 21378, 4},
                            measured{all, all, 1000, 10000, 15212, 156396, 4},
                            measured{all, all / 25, 64, 1000, 145, 1038, 4},
                            measured{all, all / 25, 1000, 10000, 13774, 6180, 4}}) {
    SCOPED_TRACE(std::to_string(m.num_queries) + " queries, min_k " + std::to_string(m.min_k) +
                 " of " + std::to_string(m.num_rows) + " rows, " + std::to_string(m.value_bytes) +
                 " bytes per value");
    const auto estimate = min_k_estimate(
      m.num_queries, m.min_k, m.num_rows < m.dataset_size, m.dataset_size, m.value_bytes);
    EXPECT_EQ(estimate.should_scan(m.num_rows), m.scan_us < m.walks_us);
    EXPECT_NEAR(std::log(estimate.of_walks(m.num_rows) / m.walks_us), 0, 0.37);
    EXPECT_NEAR(
      std::log(estimate.of_scan(m.num_rows) / m.scan_us), 0, m.value_bytes > 2 ? 0.25 : 0.09);
  }
}

// What AUTO chooses for a search with min_k where the estimates are not all that counts.
TEST(CagraMinKScanPlan, ScansForAllRowsAndForSeveralSearches)
{
  namespace min_k_scan   = detail::min_k_scan;
  constexpr uint64_t all = 5000000;
  // All rows that pass the filter: no walk is sure to find the last ones.
  EXPECT_TRUE(min_k_estimate(1, 1000, true).should_scan(1000));
  EXPECT_TRUE(min_k_estimate(1, 1000, true).should_scan(0));
  const auto small = min_k_estimate(1, 1000, true, 20000);
  EXPECT_FALSE(small.should_scan(1100));
  EXPECT_TRUE(small.should_scan(1000));
  // Other searches at the same time: a launch of walks for 64 queries, or a scan for each query
  auto shared              = min_k_estimate(1, 10000, true);
  shared.walks.num_queries = 64;
  EXPECT_LT(min_k_scan::scan_time_us(min_k_estimate(1, 10000, true).scan),
            shared.of_walks(all / 25));
  EXPECT_FALSE(shared.should_scan(all / 25));
  // Several launches of walks
  auto parts              = min_k_estimate(1000, 1000, true);
  const double in_one     = parts.of_walks(all / 25);
  parts.walks.num_queries = 64;
  EXPECT_GT(parts.of_walks(all / 25), in_one);

  // A device that does not report its memory bandwidth
  auto unknown                = min_k_estimate(64, 1000000, false);
  unknown.scan.device         = {82, 1536, 65536, 0};
  unknown.walks.device        = unknown.scan.device;
  constexpr double not_at_all = std::numeric_limits<double>::infinity();
  EXPECT_EQ(unknown.of_scan(all), not_at_all);
  EXPECT_FALSE(unknown.should_scan(all));
  EXPECT_TRUE(unknown.should_scan(1000000));
  // Two matrix products instead of one
  EXPECT_NEAR(min_k_estimate(2048, 100000, true).of_scan(all / 25) /
                min_k_estimate(1024, 100000, true).of_scan(all / 25),
              2,
              0.1);
  // So few rows for each query that hardly any row of the first tile is within its limit
  EXPECT_TRUE(min_k_estimate(1000, 300, true, 20 * all).should_scan(all / 50));
}

// A search with a filter counts the rows that pass if a scan is faster with as many as its
// filtering rate says. Without this rate it takes the pass rate that the index expects, and also
// counts if the walks take long.
TEST(CagraMinKScanPlan, CountsTheRowsThatPassIfItCanMatter)
{
  constexpr uint64_t all = 5000000;
  constexpr float none   = -1;
  const auto one         = min_k_estimate(1, 1000, true);
  const auto few         = min_k_estimate(8, 3000, true);
  const auto some        = min_k_estimate(64, 1000, true);
  const auto many        = min_k_estimate(1000, 1000, true);
  ASSERT_FALSE(some.should_scan(all / 25));
  ASSERT_TRUE(some.should_scan(all / 500));
  ASSERT_FALSE(many.should_scan(all / 25));
  ASSERT_LT(one.of_walks(all), detail::min_k_scan::kCountFromUs);
  ASSERT_LT(few.of_walks(all), detail::min_k_scan::kCountFromUs);
  ASSERT_GT(many.of_walks(all), 3 * detail::min_k_scan::kCountFromUs);
  EXPECT_FALSE(some.is_worth_counting(0.96f, 0));
  EXPECT_TRUE(some.is_worth_counting(0.998f, 0));
  EXPECT_FALSE(some.is_worth_counting(0.96f, 0.002f));
  EXPECT_TRUE(some.is_worth_counting(0.998f, 0.04f));
  EXPECT_FALSE(few.is_worth_counting(none, 0));
  EXPECT_TRUE(few.is_worth_counting(none, 0.001f));
  EXPECT_FALSE(many.is_worth_counting(0.96f, 0));
  EXPECT_TRUE(many.is_worth_counting(none, 0.04f));
  EXPECT_TRUE(many.is_worth_counting(none, 0));
  EXPECT_FALSE(one.is_worth_counting(none, 0));
  EXPECT_FALSE(one.is_worth_counting(none, 0.04f));
  // No row passes: not a rate to expect anything from
  EXPECT_FALSE(one.is_worth_counting(1.0f, 0));
}

// A search with min_k and search_algo::AUTO that scans the rows, as it does for so many of them. In
// the graph of this index, each row has only itself as a neighbor: walks would return rows at
// random.
struct min_k_scan_case {
  int64_t num_rows                    = 20001;
  int64_t dim                         = 16;
  int64_t num_queries                 = 64;
  int64_t min_k                       = 8000;
  int64_t columns                     = 8000;
  double pass_rate                    = 1;     // 1: without a filter
  bool rate_given                     = true;  // false: the search counts the rows that pass
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
  bool source_indices                 = false;
  int64_t filter_bits                 = 0;      // 0: as many as the ids need
  bool not_numbers                    = false;  // in one of 50 rows
  bool whole_numbers                  = false;  // as values: many rows at the same distance
  int64_t groups_in_turn              = 0;      // rows come in turn from as many groups
  int64_t far_rows                    = 0;      // the last ones are far from all others
  bool several_tiles                  = false;  // whether there must be more than one
};

/** At least 100,001 rows, and enough for several tiles on a device with a larger L2 cache than that
 * of the measurements. `row_bytes`: of a row in the matrix product. */
int64_t rows_for_several_tiles(int64_t row_bytes, int64_t num_queries, double pass_rate)
{
  raft::device_resources res;
  const double cache_bytes = raft::resource::get_device_properties(res).l2CacheSize;
  const double rows        = 1.5 * cache_bytes / (row_bytes + 4 * num_queries) / pass_rate;
  return std::max<int64_t>(100001, static_cast<int64_t>(rows));
}

template <typename T, typename OutputIdxT>
void check_min_k_scan(const min_k_scan_case& c)
{
  SCOPED_TRACE(std::to_string(c.num_rows) + " rows of " + std::to_string(c.dim) + " x " +
               std::to_string(sizeof(T)) + " bytes, " + std::to_string(c.num_queries) +
               " queries, min_k " + std::to_string(c.min_k) + ", " + std::to_string(c.columns) +
               " columns, pass rate " + std::to_string(c.pass_rate) + ", metric " +
               std::to_string(static_cast<int>(c.metric)) + ", source indices " +
               std::to_string(c.source_indices) + ", " + std::to_string(8 * sizeof(OutputIdxT)) +
               "-bit indices, whole numbers " + std::to_string(c.whole_numbers) + ", groups " +
               std::to_string(c.groups_in_turn) + ", far rows " + std::to_string(c.far_rows));
  raft::device_resources res;
  const auto stream = raft::resource::get_cuda_stream(res);
  std::mt19937 gen(7);
  std::normal_distribution<float> normal;
  auto random_rows = [&](int64_t n, int64_t far_rows) {
    std::vector<T> rows(n * c.dim);
    for (int64_t i = 0; i < n; i++) {
      for (int64_t d = 0; d < c.dim; d++) {
        float x = normal(gen) + 0.5f * static_cast<float>(i % 3);
        if (c.whole_numbers) { x = std::round(x); }
        if (c.groups_in_turn > 0) { x = 0.1f * normal(gen) + (i % c.groups_in_turn); }
        if (i >= n - far_rows) { x += 5; }
        if constexpr (std::is_same_v<T, int8_t>) {
          rows[i * c.dim + d] = static_cast<T>(std::clamp(30 * x, -128.0f, 127.0f));
        } else if constexpr (std::is_same_v<T, uint8_t>) {
          rows[i * c.dim + d] = static_cast<T>(std::clamp(30 * x + 100, 0.0f, 255.0f));
        } else {
          rows[i * c.dim + d] = static_cast<T>(x);
        }
      }
    }
    return rows;
  };
  auto rows          = random_rows(c.num_rows, c.far_rows);
  const auto queries = random_rows(c.num_queries, 0);
  if constexpr (!std::is_integral_v<T>) {
    for (int64_t i = 11; c.not_numbers && i < c.num_rows; i += 50) {
      rows[i * c.dim] = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
    }
  }

  auto device_rows = raft::make_device_matrix<T, int64_t>(res, c.num_rows, c.dim);
  raft::copy(device_rows.data_handle(), rows.data(), rows.size(), stream);
  cuvs::neighbors::test::padded_device_matrix_for_cagra<T> padded(
    res, raft::make_const_mdspan(device_rows.view()));
  constexpr int64_t degree = 16;
  std::vector<uint32_t> graph(c.num_rows * degree), ids(c.num_rows);
  for (int64_t i = 0; i < c.num_rows; i++) {
    std::fill_n(graph.begin() + i * degree, degree, static_cast<uint32_t>(i));
    ids[i] = static_cast<uint32_t>(c.source_indices ? 2 * (c.num_rows - i) : i);
  }
  cagra::device_padded_index<T, uint32_t> index(
    res,
    c.metric,
    padded.view,
    raft::make_host_matrix_view<const uint32_t, int64_t>(graph.data(), c.num_rows, degree));
  if (c.source_indices) {
    index.update_source_indices(
      res, raft::make_host_vector_view<const uint32_t, int64_t>(ids.data(), c.num_rows));
  }
  const int64_t num_bits = c.filter_bits > 0 ? c.filter_bits : 2 * c.num_rows + 1;
  std::vector<uint32_t> words((num_bits + 31) / 32, 0u);
  std::uniform_real_distribution<double> uniform;
  for (int64_t i = 0; i < num_bits; i++) {
    if (uniform(gen) < c.pass_rate) { words[i / 32] |= 1u << (i % 32); }
  }
  // What comes after the last bit has no meaning.
  if (num_bits % 32 != 0) { words.back() |= ~0u << (num_bits % 32); }
  auto device_words = raft::make_device_vector<uint32_t, int64_t>(res, words.size());
  raft::copy(device_words.data_handle(), words.data(), words.size(), stream);

  cagra::search_params params;
  params.algo             = cagra::search_algo::AUTO;
  params.filter_expansion = cagra::filter_expansion_mode::PASSING_TWO_HOP;
  params.min_k            = static_cast<uint32_t>(c.min_k);
  if (c.pass_rate < 1 && c.rate_given) {
    params.filtering_rate = static_cast<float>(std::min(1 - c.pass_rate, 0.999));
  }
  auto device_queries = raft::make_device_matrix<T, int64_t>(res, c.num_queries, c.dim);
  raft::copy(device_queries.data_handle(), queries.data(), queries.size(), stream);
  auto device_ids  = raft::make_device_matrix<OutputIdxT, int64_t>(res, c.num_queries, c.columns);
  auto device_dist = raft::make_device_matrix<float, int64_t>(res, c.num_queries, c.columns);
  auto search      = [&](const auto& filter) {
    cagra::search(res,
                  params,
                  index,
                  raft::make_const_mdspan(device_queries.view()),
                  device_ids.view(),
                  device_dist.view(),
                  filter);
  };
  if (c.pass_rate < 1) {
    search(cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>(
      cuvs::core::bitset_view<uint32_t, int64_t>(device_words.data_handle(), num_bits)));
  } else {
    search(cuvs::neighbors::filtering::none_sample_filter{});
  }
  std::vector<OutputIdxT> found(c.num_queries * c.columns);
  std::vector<float> distances(found.size());
  raft::copy(found.data(), device_ids.data_handle(), found.size(), stream);
  raft::copy(distances.data(), device_dist.data_handle(), distances.size(), stream);
  raft::resource::sync_stream(res);

  auto passes = [&](int64_t i) {
    return c.pass_rate >= 1 || (ids[i] < num_bits && ((words[ids[i] / 32] >> (ids[i] % 32)) & 1));
  };
  const bool inner_product = c.metric == cuvs::distance::DistanceType::InnerProduct;
  const bool cosine        = c.metric == cuvs::distance::DistanceType::CosineExpanded;
  double least_recall      = 1;
  uint32_t num_tiles       = 1;
  std::vector<double> expected(c.num_rows), ranked;
  std::vector<char> seen(c.num_rows);
  for (int64_t q = 0; q < c.num_queries; q += std::max<int64_t>(1, c.num_queries / 40)) {
    ranked.clear();
    double largest = 1;
    for (int64_t i = 0; i < c.num_rows; i++) {
      double l2 = 0, product = 0, row_norm = 0, query_norm = 0;
      for (int64_t d = 0; d < c.dim; d++) {
        const double x = static_cast<float>(rows[i * c.dim + d]);
        const double y = static_cast<float>(queries[q * c.dim + d]);
        l2 += (x - y) * (x - y);
        product += x * y;
        row_norm += x * x;
        query_norm += y * y;
      }
      expected[i] = cosine          ? 1 - product / std::sqrt(row_norm * query_norm)
                    : inner_product ? product
                                    : l2;
      if (!cosine && !std::isnan(row_norm)) { largest = std::max(largest, row_norm + query_norm); }
      if (passes(i)) {
        const double rank = inner_product ? -expected[i] : expected[i];
        ranked.push_back(std::isnan(rank) ? std::numeric_limits<double>::infinity() : rank);
      }
    }
    if (q == 0) {
      const int64_t batches =
        raft::div_rounding_up_safe<int64_t>(c.num_queries, detail::min_k_scan::kMaxBatchQueries);
      const auto& device = raft::resource::get_device_properties(res);
      num_tiles          = detail::min_k_scan::make_plan(
                    ranked.size(),
                    std::min<uint64_t>(c.min_k, ranked.size()),
                    raft::div_rounding_up_safe<int64_t>(c.num_queries, batches),
                    cagra_required_row_width<T>(c.dim) * std::max<size_t>(sizeof(T), 2),
                    std::max(0, device.l2CacheSize),
                    device.multiProcessorCount)
                    .num_tiles;
    }
    const auto wanted      = std::min<int64_t>(c.min_k, ranked.size());
    const double tolerance = 2e-5 * largest;
    double last            = 0;
    if (wanted > 0) {
      std::nth_element(ranked.begin(), ranked.begin() + wanted - 1, ranked.end());
      last = ranked[wanted - 1];
    }
    std::fill(seen.begin(), seen.end(), 0);
    int64_t near = 0;
    for (int64_t j = 0; j < c.columns; j++) {
      const auto id        = static_cast<int64_t>(found[q * c.columns + j]);
      const float distance = distances[q * c.columns + j];
      if (j >= wanted) {
        ASSERT_EQ(id, int64_t{invalid_row}) << "query " << q << ", column " << j;
        ASSERT_TRUE(inner_product ? distance < -1e30f : distance > 1e30f) << distance;
        continue;
      }
      const int64_t i = c.source_indices ? c.num_rows - id / 2 : id;
      ASSERT_TRUE(i >= 0 && i < c.num_rows && ids[i] == id) << "query " << q << ", id " << id;
      ASSERT_TRUE(passes(i)) << "query " << q << ", row " << i;
      ASSERT_EQ(seen[i], 0) << "query " << q << " has row " << i << " twice";
      seen[i]           = 1;
      const double rank = inner_product ? -expected[i] : expected[i];
      if (std::isnan(rank)) {
        ASSERT_TRUE(std::isnan(distance)) << "query " << q << ", row " << i;
        near += std::isinf(last);
      } else {
        ASSERT_NEAR(distance, expected[i], tolerance) << "query " << q << ", row " << i;
        near += rank <= last + tolerance;
      }
    }
    if (wanted > 0) {
      least_recall =
        std::min(least_recall, static_cast<double>(near) / static_cast<double>(wanted));
    }
  }
  if (c.several_tiles) { EXPECT_GT(num_tiles, 1u); }
  // One tile: exactly the nearest rows. With several ones, a scan may miss a few of them.
  EXPECT_GE(least_recall, num_tiles == 1 ? 1.0 : 0.95) << num_tiles << " tiles";
}

// Every type of rows and ids, with each metric and filter.
TEST(CagraMinKScan, ReturnsTheNearestRows)
{
  using cuvs::distance::DistanceType;
  if (!min_k_can_scan()) { GTEST_SKIP() << "This device does not report its memory bandwidth."; }
  for (auto metric :
       {DistanceType::L2Expanded, DistanceType::InnerProduct, DistanceType::CosineExpanded}) {
    for (double pass_rate : {1.0, 0.5}) {
      for (bool source_indices : {false, true}) {
        min_k_scan_case c;
        c.metric         = metric;
        c.pass_rate      = pass_rate;
        c.source_indices = source_indices;
        c.columns        = source_indices ? 8001 : 8000;
        check_min_k_scan<float, uint32_t>(c);
        c.dim = 17;
        check_min_k_scan<half, int64_t>(c);
        check_min_k_scan<int8_t, uint32_t>(c);
        c.dim = 3;
        check_min_k_scan<uint8_t, int64_t>(c);
      }
    }
  }
}

// All rows that pass the filter if there are fewer than min_k, and no row if none pass.
TEST(CagraMinKScan, FewerRowsThanMinK)
{
  if (!min_k_can_scan()) { GTEST_SKIP() << "This device does not report its memory bandwidth."; }
  for (double pass_rate : {1.0, 0.1, 0.001, 0.0}) {
    for (int64_t num_queries : {1, 64}) {
      min_k_scan_case c;
      c.pass_rate   = pass_rate;
      c.num_queries = num_queries;
      c.min_k       = c.num_rows;
      c.columns     = c.num_rows;
      if (num_queries == 1) { c.dim = 17; }  // the query is no multiple of 16 bytes
      check_min_k_scan<float, uint32_t>(c);
    }
  }
}

// Rows without a bit in the filter do not pass. Rows with values that are not numbers are the last.
TEST(CagraMinKScan, ShortFiltersAndRowsThatAreNotNumbers)
{
  if (!min_k_can_scan()) { GTEST_SKIP() << "This device does not report its memory bandwidth."; }
  min_k_scan_case c;
  c.pass_rate   = 0.9;
  c.filter_bits = 12345;
  c.min_k       = 12345;
  c.columns     = 12345;
  check_min_k_scan<float, uint32_t>(c);
  c.filter_bits = 0;
  c.not_numbers = true;
  check_min_k_scan<half, uint32_t>(c);
  c.min_k   = 19000;  // all rows that pass
  c.columns = 20000;
  check_min_k_scan<float, int64_t>(c);
}

// Several tiles, and more queries than one matrix product takes. The search counts the rows that
// pass, as the walks would take long.
TEST(CagraMinKScan, ManyRowsAndQueries)
{
  using cuvs::distance::DistanceType;
  if (!min_k_can_scan()) { GTEST_SKIP() << "This device does not report its memory bandwidth."; }
  for (auto metric :
       {DistanceType::L2Expanded, DistanceType::InnerProduct, DistanceType::CosineExpanded}) {
    min_k_scan_case c;
    c.metric        = metric;
    c.rate_given    = false;
    c.dim           = 8;
    c.num_queries   = 1101;  // in two parts
    c.num_rows      = rows_for_several_tiles(32, 551, 0.45);
    c.min_k         = c.num_rows * 3 / 20;
    c.columns       = c.min_k + 1;
    c.several_tiles = true;
    check_min_k_scan<half, uint32_t>(c);
    c.pass_rate      = 0.6;
    c.source_indices = true;
    c.filter_bits    = c.num_rows * 3 / 2;  // none for one of four source indices
    check_min_k_scan<float, int64_t>(c);
  }
}

// The same with many rows at the same distance, or at one that is not a number, and with min_k up
// to nearly all rows that pass.
TEST(CagraMinKScan, ManyRowsAtTheSameDistance)
{
  if (!min_k_can_scan()) { GTEST_SKIP() << "This device does not report its memory bandwidth."; }
  min_k_scan_case c;
  c.dim           = 4;
  c.num_queries   = 300;
  c.pass_rate     = 0.9;
  c.num_rows      = rows_for_several_tiles(16, c.num_queries, c.pass_rate);
  c.several_tiles = true;
  c.whole_numbers = true;
  for (double share : {0.05, 0.6}) {
    c.min_k   = static_cast<int64_t>(share * c.num_rows);
    c.columns = c.min_k;
    check_min_k_scan<half, uint32_t>(c);
  }
  c.whole_numbers = false;
  c.not_numbers   = true;
  for (double share : {0.86, 0.89}) {  // 90% of the rows pass, and about 88.2% are numbers too
    c.min_k   = static_cast<int64_t>(share * c.num_rows);
    c.columns = c.min_k;
    check_min_k_scan<float, uint32_t>(c);
  }
}

// The same with rows that are not in a random order: in turn from some groups, like the vectors of
// one item each, or with the last ones far away and min_k up to all others. The number of rows is
// no multiple of a power of two, so that there are many last rows (min_k_scan::plan).
TEST(CagraMinKScan, RowsInAnyOrder)
{
  if (!min_k_can_scan()) { GTEST_SKIP() << "This device does not report its memory bandwidth."; }
  min_k_scan_case c;
  c.dim              = 32;
  c.num_queries      = 10;
  const int64_t rows = rows_for_several_tiles(64, c.num_queries, 1);
  c.several_tiles    = true;
  for (int64_t groups : {4, 8}) {
    c.num_rows       = rows | 4095;
    c.min_k          = c.num_rows * 3 / 4;
    c.columns        = c.min_k;
    c.groups_in_turn = groups;
    check_min_k_scan<half, uint32_t>(c);
  }
  c.groups_in_turn = 0;
  c.num_rows       = std::max<int64_t>(100001, rows / 2) | 4095;
  c.far_rows       = c.num_rows / 400;
  c.min_k          = c.num_rows - c.far_rows;
  c.columns        = c.min_k;
  check_min_k_scan<half, uint32_t>(c);
}

// The launcher selects the resident variant of the small multi-CTA entry point only when it runs
// the grid in fewer waves of thread blocks. The cases are the 64-query grids of itopk_size 1536 (48
// blocks a query, 3,072 blocks) and 2048 (64 a query, 4,096), as in k = 300 and k = 1000
// searches, on a B200 (148 multiprocessors, 24 blocks each with the default variant, 32 with the
// resident variant) and on GPUs with fewer multiprocessors.
TEST(CagraMultiCtaResidentVariant, PrefersFewerWaves)
{
  using cuvs::neighbors::cagra::detail::multi_cta_search::prefer_resident_variant;
  using cuvs::neighbors::cagra::detail::multi_cta_search::waves_of_thread_blocks;
  EXPECT_EQ(waves_of_thread_blocks(3072, 148, 24), 1u);
  EXPECT_EQ(waves_of_thread_blocks(4096, 148, 24), 2u);
  EXPECT_EQ(waves_of_thread_blocks(3553, 148, 24), 2u);
  EXPECT_EQ(waves_of_thread_blocks(1, 148, 0), 0u);
  EXPECT_FALSE(prefer_resident_variant(3072, 148, 24, 32));  // one wave either way
  EXPECT_TRUE(prefer_resident_variant(4096, 148, 24, 32));   // two waves against one
  EXPECT_TRUE(prefer_resident_variant(3072, 110, 24, 32));   // two against one
  EXPECT_FALSE(prefer_resident_variant(3072, 84, 24, 32));   // two waves either way
  EXPECT_TRUE(prefer_resident_variant(3072, 38, 24, 32));    // four against three
  // Thread or shared memory limits that bind at the default cap: no block to gain.
  EXPECT_FALSE(prefer_resident_variant(4096, 84, 23, 23));
  // A resident variant that holds fewer blocks.
  EXPECT_FALSE(prefer_resident_variant(4096, 84, 24, 20));
  // No blocks for the default variant (the occupancy query failed): keep the default.
  EXPECT_FALSE(prefer_resident_variant(4096, 148, 0, 32));
  // An empty grid.
  EXPECT_FALSE(prefer_resident_variant(0, 148, 24, 32));
}

// The kernel entry point that each multi-CTA launcher runs
// (search_multi_cta_kernel_launcher_jit.cuh) by thread block size (small: at most
// kSmallBlockMaxThreads threads), variant and traversal (PASSING_TWO_HOP with or without stepping
// stones, or SCORE_ALL), and the register cap of its link. With search_params::min_k, each
// traversal is linked with both caps of kMinKRegisters.
struct multi_cta_launcher_case {
  bool small;
  bool resident;
  bool two_hop;
  bool stones;
  const char* entry_point;
  const char* max_registers;
  uint32_t min_k_registers = 0;
};

constexpr multi_cta_launcher_case multi_cta_launcher_cases[] = {
  {false, false, false, false, "search_multi_cta_score_all", "64"},
  {false, false, true, false, "search_multi_cta_two_hop", "64"},
  {false, false, true, true, "search_multi_cta_stones", "64"},
  {true, false, false, false, "search_multi_cta_small_score_all", "40"},
  {true, false, true, false, "search_multi_cta_small_two_hop", "40"},
  {true, false, true, true, "search_multi_cta_small_stones", "40"},
  {true, true, false, false, "search_multi_cta_small_score_all", "32"},
  {true, true, true, false, "search_multi_cta_small_two_hop", "32"},
  {true, true, true, true, "search_multi_cta_small_stones", "32"},
  {false, false, false, false, "search_multi_cta_min_k_score_all", "96", 96},
  {false, false, false, false, "search_multi_cta_min_k_score_all", "64", 64},
  {false, false, true, false, "search_multi_cta_min_k_two_hop", "96", 96},
  {false, false, true, false, "search_multi_cta_min_k_two_hop", "64", 64},
};

std::string describe(multi_cta_launcher_case const& c)
{
  return std::string(c.small ? "small" : "up to 1024 threads") + (c.resident ? ", resident" : "") +
         (c.two_hop ? ", PASSING_TWO_HOP" : ", SCORE_ALL") + (c.stones ? " with stones" : "") +
         (c.min_k_registers > 0 ? ", min_k with " + std::to_string(c.min_k_registers) : "");
}

// The multi-CTA planner of a launcher, with its link options (protected in the planner).
struct multi_cta_planner_of : detail::multi_cta_search::CagraMultiCtaSearchPlanner<
                                cuvs::neighbors::detail::tag_f,
                                cuvs::neighbors::detail::tag_index_u32,
                                detail::tag_dist_f,
                                cuvs::neighbors::detail::tag_index_u32,
                                cuvs::neighbors::detail::tag_f,
                                detail::tag_codebook_none,
                                detail::tag_cagra_jit_sample_filter_link_absent> {
  explicit multi_cta_planner_of(multi_cta_launcher_case const& c)
    : CagraMultiCtaSearchPlanner(cuvs::distance::DistanceType::L2Expanded,
                                 /*team_size=*/8,
                                 /*dataset_block_dim=*/128,
                                 /*is_vpq=*/false,
                                 /*pq_bits=*/0,
                                 /*pq_len=*/0,
                                 c.small,
                                 c.resident,
                                 c.two_hop,
                                 c.stones,
                                 c.min_k_registers)
  {
  }

  std::vector<std::string> const& link_options() const { return this->linktime_extra_options; }
};

// Each launcher runs its own entry point, links it alone (-kernels-used names it, and only it) and
// sets the register cap of its size and variant.
TEST(CagraMultiCtaEntryPoints, EachLauncherNamesItsKernel)
{
  for (auto const& c : multi_cta_launcher_cases) {
    SCOPED_TRACE(describe(c));
    multi_cta_planner_of planner(c);
    EXPECT_EQ(planner.entrypoint, c.entry_point);
    std::vector<std::string> kernels_used;
    std::string cap;
    for (auto const& option : planner.link_options()) {
      if (option.rfind("-kernels-used=", 0) == 0) { kernels_used.push_back(option.substr(14)); }
      if (option.rfind("-maxrregcount=", 0) == 0) { cap = option.substr(14); }
    }
    EXPECT_EQ(kernels_used, std::vector<std::string>{c.entry_point});
    EXPECT_EQ(cap, c.max_registers);
  }
}

// The kernels of a linked cubin, an ELF64 image: the names of its sections .text.<kernel>.
std::vector<std::string> cubin_kernels(std::vector<char> const& image)
{
  auto read = [&image](std::size_t offset, auto value) {
    std::memcpy(&value, image.data() + offset, sizeof(value));
    return value;
  };
  // ELF64 header: e_shoff at 0x28, e_shentsize, e_shnum and e_shstrndx at 0x3a, 0x3c and 0x3e.
  // Section header: sh_name at 0 and sh_offset at 0x18.
  const auto shoff     = read(0x28, uint64_t{});
  const auto shentsize = read(0x3a, uint16_t{});
  const auto shnum     = read(0x3c, uint16_t{});
  const auto shstrndx  = read(0x3e, uint16_t{});
  const auto strings   = read(shoff + std::size_t{shstrndx} * shentsize + 0x18, uint64_t{});
  std::vector<std::string> kernels;
  for (uint16_t i = 0; i < shnum; i++) {
    const std::string name(image.data() + strings +
                           read(shoff + std::size_t{i} * shentsize, uint32_t{}));
    if (name.rfind(".text.", 0) == 0) { kernels.push_back(name.substr(6)); }
  }
  std::sort(kernels.begin(), kernels.end());
  return kernels;
}

// The link of each launcher keeps the kernel that the launcher runs and no other. The fragment
// holds a kernel named like each multi-CTA entry point and is linked the way
// rtcx::algorithm_planner links a launcher: -lto, -arch of the device, then the planner's options.
// -kernels-used keeps every kernel whose name contains the given name, so the cubin would also hold
// the entry points whose names contain the launcher's.
TEST(CagraMultiCtaEntryPoints, EachLinkKeepsOnlyTheKernelItRuns)
{
  const std::vector<std::string> names{"search_multi_cta_score_all",
                                       "search_multi_cta_small_score_all",
                                       "search_multi_cta_two_hop",
                                       "search_multi_cta_small_two_hop",
                                       "search_multi_cta_stones",
                                       "search_multi_cta_small_stones",
                                       "search_multi_cta_min_k_score_all",
                                       "search_multi_cta_min_k_two_hop"};
  std::string code;
  for (auto const& name : names) {
    code += "extern \"C\" __global__ void " + name + "(int* out) { out[threadIdx.x] = 1; }\n";
  }
  auto fragment = rtcx::nvrtc_compiler().compile("cagra_multi_cta_entry_point_names", code);

  int device = 0;
  int major  = 0;
  int minor  = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  const std::string arch = "-arch=sm_" + std::to_string(major * 10 + minor);

  for (auto const& c : multi_cta_launcher_cases) {
    SCOPED_TRACE(describe(c));
    multi_cta_planner_of planner(c);
    std::vector<const char*> options{"-lto", arch.c_str()};
    for (auto const& option : planner.link_options()) {
      options.push_back(option.c_str());
    }
    nvJitLinkHandle handle{};
    ASSERT_EQ(nvJitLinkCreate(&handle, static_cast<uint32_t>(options.size()), options.data()),
              NVJITLINK_SUCCESS);
    fragment->add_to(handle);
    ASSERT_EQ(nvJitLinkComplete(handle), NVJITLINK_SUCCESS);
    size_t size = 0;
    ASSERT_EQ(nvJitLinkGetLinkedCubinSize(handle, &size), NVJITLINK_SUCCESS);
    std::vector<char> cubin(size);
    ASSERT_EQ(nvJitLinkGetLinkedCubin(handle, cubin.data()), NVJITLINK_SUCCESS);
    ASSERT_EQ(nvJitLinkDestroy(&handle), NVJITLINK_SUCCESS);
    ASSERT_GE(cubin.size(), 64u);
    ASSERT_EQ(std::string(cubin.data(), 4), "\177ELF");
    EXPECT_EQ(cubin_kernels(cubin), std::vector<std::string>{c.entry_point});

    // The launcher looks its kernel up by the name of its entry point.
    cudaLibrary_t library{};
    ASSERT_EQ(cudaLibraryLoadData(&library, cubin.data(), nullptr, nullptr, 0, nullptr, nullptr, 0),
              cudaSuccess);
    cudaKernel_t kernel{};
    EXPECT_EQ(cudaLibraryGetKernel(&kernel, library, planner.entrypoint.c_str()), cudaSuccess);
    RAFT_CUDA_TRY(cudaLibraryUnload(library));
  }
}

}  // namespace
}  // namespace cuvs::neighbors::cagra
