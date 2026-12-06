/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../../../src/neighbors/detail/neighbors_device_intrinsics.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/cagra.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cuvs::neighbors::cagra {
namespace {

constexpr int64_t n_rows    = 5000;
constexpr int64_t n_dim     = 16;
constexpr int64_t n_queries = 32;

using sort_config = std::tuple<size_t, size_t>;  // itopk_size, search_width

/** One of every size of the itopk list, and the radix sort. */
const std::vector<sort_config> some_sort_configs = {
  {64, 1}, {128, 4}, {256, 8}, {512, 1}, {256, 12}};

/** The rows that a search returned to one query, without the empty slots. */
using row_list = std::vector<std::pair<float, uint32_t>>;

/** Reads the filter words behind filter_data. */
const std::string bitset_udf_source = R"cpp(
  __device__ bool cuvs_filter_udf(uint32_t, source_index_t source_id, void* filter_data)
  {
    return (static_cast<const uint32_t*>(filter_data)[source_id / 32] >> (source_id % 32)) & 1u;
  }
)cpp";

/**
 * A filter that passes `n_passing` random rows of the first `size` rows, on the host and on the
 * device.
 */
struct test_filter {
  test_filter(raft::resources const& res, int64_t size, int64_t n_passing, uint32_t seed)
    : size(size),
      host_words((size + 31) / 32, 0u),
      words(raft::make_device_vector<uint32_t, int64_t>(res, host_words.size()))
  {
    std::vector<uint32_t> ids(size);
    for (int64_t i = 0; i < size; i++) {
      ids[i] = i;
    }
    std::mt19937 gen(seed);
    std::shuffle(ids.begin(), ids.end(), gen);
    for (int64_t i = 0; i < n_passing; i++) {
      host_words[ids[i] / 32] |= 1u << (ids[i] % 32);
    }
    raft::copy(words.data_handle(),
               host_words.data(),
               host_words.size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }

  bool passes(uint32_t row) const
  {
    return row < size && ((host_words[row / 32] >> (row % 32)) & 1u);
  }

  cuvs::core::bitset_view<uint32_t, int64_t> view()
  {
    return cuvs::core::bitset_view<uint32_t, int64_t>(words.data_handle(), size);
  }

  int64_t size;
  std::vector<uint32_t> host_words;
  raft::device_vector<uint32_t, int64_t> words;
};

class CagraFilterSingleCta : public ::testing::Test {
 protected:
  void SetUp() override
  {
    // The coordinates are integers and small enough for every distance to be exact in FP32. A query
    // with the same distance to two rows is replaced. So the search has one possible result.
    std::mt19937 gen(1234);
    std::uniform_int_distribution<int> coordinate(-500, 500);
    for (int64_t i = 0; i < n_rows * n_dim; i++) {
      host_rows.push_back(coordinate(gen));
    }
    while (static_cast<int64_t>(host_queries.size()) < n_queries * n_dim) {
      const int64_t q = host_queries.size() / n_dim;
      for (int64_t d = 0; d < n_dim; d++) {
        host_queries.push_back(coordinate(gen));
      }
      row_list all;
      for (int64_t i = 0; i < n_rows; i++) {
        all.emplace_back(distance(q, i), i);
      }
      std::sort(all.begin(), all.end());
      if (std::adjacent_find(all.begin(), all.end(), [](auto const& x, auto const& y) {
            return x.first == y.first;
          }) != all.end()) {
        host_queries.resize(q * n_dim);
      }
    }
    auto stream = raft::resource::get_cuda_stream(res);
    rows.emplace(raft::make_device_matrix<float, int64_t>(res, n_rows, n_dim));
    queries.emplace(raft::make_device_matrix<float, int64_t>(res, n_queries, n_dim));
    raft::copy(rows->data_handle(), host_rows.data(), host_rows.size(), stream);
    raft::copy(queries->data_handle(), host_queries.data(), host_queries.size(), stream);
    index.emplace(build(0, n_rows));
  }

  device_padded_index<float, uint32_t> build(int64_t first_row,
                                             int64_t size,
                                             size_t graph_degree = 32)
  {
    cagra::index_params params;
    params.metric                    = cuvs::distance::DistanceType::L2Expanded;
    params.graph_degree              = graph_degree;
    params.intermediate_graph_degree = 2 * graph_degree;
    params.graph_build_params =
      cagra::graph_build_params::nn_descent_params(params.intermediate_graph_degree);
    return cagra::build(
      res,
      params,
      make_device_padded_dataset_view(res,
                                      raft::make_device_matrix_view<const float, int64_t>(
                                        rows->data_handle() + first_row * n_dim, size, n_dim)));
  }

  search_params params(search_algo algo, size_t itopk_size, size_t search_width, size_t iterations)
  {
    search_params p;
    p.algo           = algo;
    p.itopk_size     = itopk_size;
    p.search_width   = search_width;
    p.max_iterations = iterations;
    return p;
  }

  float distance(int64_t query, int64_t row) const
  {
    float sum = 0;
    for (int64_t d = 0; d < n_dim; d++) {
      const float x = host_rows[row * n_dim + d] - host_queries[query * n_dim + d];
      sum += x * x;
    }
    return sum;
  }

  /** Searches `index` and returns the slots of all queries. */
  std::vector<std::pair<float, uint32_t>> search(search_params const& p,
                                                 device_padded_index<float, uint32_t> const& index,
                                                 int64_t k,
                                                 filtering::base_filter const& filter)
  {
    auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
    cagra::search(res,
                  p,
                  index,
                  raft::make_const_mdspan(queries->view()),
                  neighbors.view(),
                  distances.view(),
                  filter);
    return to_host(neighbors, distances);
  }

  std::vector<std::pair<float, uint32_t>> to_host(
    raft::device_matrix<uint32_t, int64_t> const& neighbors,
    raft::device_matrix<float, int64_t> const& distances)
  {
    std::vector<uint32_t> ids(neighbors.size());
    std::vector<float> dists(distances.size());
    auto stream = raft::resource::get_cuda_stream(res);
    raft::copy(ids.data(), neighbors.data_handle(), ids.size(), stream);
    raft::copy(dists.data(), distances.data_handle(), dists.size(), stream);
    raft::resource::sync_stream(res);
    std::vector<std::pair<float, uint32_t>> slots(ids.size());
    for (size_t i = 0; i < ids.size(); i++) {
      slots[i] = {dists[i], ids[i]};
    }
    return slots;
  }

  /**
   * Expects that the list of every query has only rows that pass the filter, with their distances
   * in ascending order, no row twice, and empty slots only at the end. Returns the lists without
   * the empty slots.
   */
  template <typename Passes>
  std::vector<row_list> expect_valid_lists(std::vector<std::pair<float, uint32_t>> const& slots,
                                           Passes passes)
  {
    const int64_t k = slots.size() / n_queries;
    std::vector<row_list> lists(n_queries);
    int64_t n_filtered = 0, n_twice = 0, n_holes = 0, n_unsorted = 0, n_wrong_distance = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      std::vector<uint32_t> ids;
      bool empty = false;
      for (int64_t i = 0; i < k; i++) {
        const auto [dist, id] = slots[q * k + i];
        if (id >= n_rows) {
          empty = true;
          continue;
        }
        n_holes += empty;
        n_filtered += !passes(id);
        n_unsorted += !lists[q].empty() && dist < lists[q].back().first;
        n_wrong_distance += dist != distance(q, id);
        lists[q].emplace_back(dist, id);
        ids.push_back(id);
      }
      std::sort(ids.begin(), ids.end());
      n_twice += ids.end() - std::unique(ids.begin(), ids.end());
    }
    EXPECT_EQ(n_filtered, 0) << "rows that do not pass the filter";
    EXPECT_EQ(n_twice, 0) << "rows returned twice";
    EXPECT_EQ(n_holes, 0) << "rows after an empty slot";
    EXPECT_EQ(n_unsorted, 0) << "distances out of order";
    EXPECT_EQ(n_wrong_distance, 0) << "distances that are not those of the row";
    return lists;
  }

  /**
   * The rows that the walk over `index` finds, nearest first and at most itopk_size per query: a
   * model on the host of the search with a filter. The rows of `index` start at `first_row`.
   */
  std::vector<row_list> walk(search_params const& p,
                             device_padded_index<float, uint32_t> const& index,
                             test_filter const& filter,
                             int64_t first_row = 0)
  {
    const int64_t degree = index.graph().extent(1);
    std::vector<uint32_t> graph(index.graph().size());
    raft::copy(graph.data(),
               index.graph().data_handle(),
               graph.size(),
               raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    struct node {
      float dist;
      uint32_t id;
      bool is_parent;
    };
    std::vector<row_list> lists(n_queries);
    for (int64_t q = 0; q < n_queries; q++) {
      std::vector<bool> visited(index.size(), false);
      std::vector<node> list;
      auto visit = [&](uint32_t id) {
        if (!visited[id]) { list.push_back({distance(q, first_row + id), id, false}); }
        visited[id] = true;
      };
      auto remove_filtered = [&](bool parents) {
        std::erase_if(
          list, [&](node const& x) { return x.is_parent == parents && !filter.passes(x.id); });
      };
      for (uint64_t i = 0; i < p.itopk_size + p.search_width * degree; i++) {
        visit(cuvs::neighbors::detail::device::xorshift64(i ^ p.rand_xor_mask) % index.size());
      }
      for (size_t iteration = 1;; iteration++) {
        if (iteration == p.max_iterations) { remove_filtered(false); }
        std::sort(
          list.begin(), list.end(), [](auto const& x, auto const& y) { return x.dist < y.dist; });
        list.resize(std::min(list.size(), p.itopk_size));
        if (iteration == p.max_iterations) { break; }
        std::vector<uint32_t> parents;
        for (auto& x : list) {
          if (!x.is_parent && parents.size() < p.search_width) {
            x.is_parent = true;
            parents.push_back(x.id);
          }
        }
        if (parents.empty()) { break; }
        for (auto parent : parents) {
          for (int64_t i = 0; i < degree; i++) {
            visit(graph[parent * degree + i]);
          }
        }
        remove_filtered(true);
      }
      for (auto const& x : list) {
        lists[q].emplace_back(x.dist, static_cast<uint32_t>(first_row + x.id));
      }
    }
    return lists;
  }

  void expect_first_rows(std::vector<row_list> const& lists,
                         std::vector<row_list> const& reference,
                         int64_t k)
  {
    int64_t n_different = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      auto want = reference[q];
      want.resize(std::min<size_t>(want.size(), k));
      n_different += lists[q] != want;
    }
    EXPECT_EQ(n_different, 0) << "queries without the nearest rows that the walk finds";
  }

  double recall(std::vector<row_list> const& lists, int64_t k, test_filter const& filter)
  {
    int64_t n_found = 0, n_expected = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      row_list exact;
      for (uint32_t i = 0; i < filter.size; i++) {
        if (filter.passes(i)) { exact.emplace_back(distance(q, i), i); }
      }
      std::sort(exact.begin(), exact.end());
      exact.resize(std::min<size_t>(exact.size(), k));
      n_expected += exact.size();
      for (auto const& row : lists[q]) {
        n_found += std::any_of(exact.begin(), exact.end(), [&](auto const& other) {
          return other.second == row.second;
        });
      }
    }
    return n_expected == 0 ? 1.0 : static_cast<double>(n_found) / n_expected;
  }

  raft::resources res;
  std::vector<float> host_rows;
  std::vector<float> host_queries;
  std::optional<raft::device_matrix<float, int64_t>> rows;
  std::optional<raft::device_matrix<float, int64_t>> queries;
  std::optional<device_padded_index<float, uint32_t>> index;
};

// With a graph degree of 32, the values of itopk_size and search_width select every way to sort the
// itopk list (64, 128, 256 or 512 entries) and the candidates (64, 128 or 256 entries, and the
// radix sort for more than 256).
class CagraFilterSingleCtaSorts : public CagraFilterSingleCta,
                                  public ::testing::WithParamInterface<sort_config> {};

TEST_P(CagraFilterSingleCtaSorts, ReturnsTheRowsThatTheSearchFound)
{
  const auto [itopk_size, search_width] = GetParam();
  for (int64_t n_passing : {int64_t{0}, int64_t{3}, int64_t{50}, n_rows / 2, n_rows}) {
    test_filter filter(res, n_rows, n_passing, 7);
    // The last value is more than any walk needs.
    for (size_t iterations : {1, 2, 5, 20, 400}) {
      const auto p    = params(search_algo::SINGLE_CTA, itopk_size, search_width, iterations);
      const auto want = walk(p, *index, filter);
      for (int64_t k : {1, 10, 50, static_cast<int>(itopk_size) - 1}) {
        if (k > static_cast<int64_t>(itopk_size)) { continue; }
        SCOPED_TRACE("passing rows " + std::to_string(n_passing) + ", max_iterations " +
                     std::to_string(iterations) + ", k " + std::to_string(k));
        const auto got =
          expect_valid_lists(search(p, *index, k, filtering::bitset_filter(filter.view())),
                             [&](uint32_t row) { return filter.passes(row); });
        expect_first_rows(got, want, k);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(CagraFilterSingleCta,
                         CagraFilterSingleCtaSorts,
                         ::testing::Combine(::testing::Values(32, 64, 128, 256, 320, 512),
                                            ::testing::Values(1, 2, 4, 8, 12)));

// The recall against the exact filtered neighbors must be that of MULTI_KERNEL, also with the
// default number of iterations.
TEST_F(CagraFilterSingleCta, RecallIsThatOfMultiKernel)
{
  for (auto [itopk_size, search_width] : some_sort_configs) {
    for (auto [k, n_passing, iterations] :
         {std::tuple{10, 100, 100}, std::tuple{10, 500, 0}, std::tuple{50, 2500, 0}}) {
      SCOPED_TRACE("itopk_size " + std::to_string(itopk_size) + ", search_width " +
                   std::to_string(search_width) + ", passing rows " + std::to_string(n_passing));
      test_filter filter(res, n_rows, n_passing, 11);
      const filtering::bitset_filter sample_filter(filter.view());
      auto p         = params(search_algo::SINGLE_CTA, itopk_size, search_width, iterations);
      const auto got = recall(expect_valid_lists(search(p, *index, k, sample_filter),
                                                 [&](uint32_t row) { return filter.passes(row); }),
                              k,
                              filter);
      p.algo         = search_algo::MULTI_KERNEL;
      std::vector<row_list> lists(n_queries);
      const auto slots = search(p, *index, k, sample_filter);
      for (size_t i = 0; i < slots.size(); i++) {
        lists[i / k].push_back(slots[i]);
      }
      EXPECT_GE(got, recall(lists, k, filter) - 0.02);
      if (itopk_size == 512) { EXPECT_GE(got, n_passing == 100 ? 0.85 : 0.99); }
    }
  }
}

// The number of candidates need not be a multiple of the warp size.
TEST_F(CagraFilterSingleCta, GraphDegreeOf20)
{
  constexpr int64_t k    = 10;
  const auto small_graph = build(0, n_rows, 20);
  for (int64_t n_passing : {50, 2500}) {
    test_filter filter(res, n_rows, n_passing, 23);
    for (auto [itopk_size, search_width] : some_sort_configs) {
      for (size_t iterations : {1, 20}) {
        SCOPED_TRACE("passing rows " + std::to_string(n_passing) + ", itopk_size " +
                     std::to_string(itopk_size) + ", search_width " + std::to_string(search_width) +
                     ", max_iterations " + std::to_string(iterations));
        // 40, 100, 180, 40 and 260 candidates
        const auto p = params(search_algo::SINGLE_CTA, itopk_size, search_width + 1, iterations);
        const auto got =
          expect_valid_lists(search(p, small_graph, k, filtering::bitset_filter(filter.view())),
                             [&](uint32_t row) { return filter.passes(row); });
        expect_first_rows(got, walk(p, small_graph, filter), k);
      }
    }
  }
}

TEST_F(CagraFilterSingleCta, UdfFilter)
{
  constexpr int64_t k = 10;
  for (int64_t n_passing : {3, 50, 2500}) {
    test_filter filter(res, n_rows, n_passing, 13);
    for (auto [itopk_size, search_width] :
         {sort_config{64, 1}, sort_config{512, 4}, sort_config{256, 12}}) {
      SCOPED_TRACE("passing rows " + std::to_string(n_passing) + ", itopk_size " +
                   std::to_string(itopk_size) + ", search_width " + std::to_string(search_width));
      const auto p   = params(search_algo::SINGLE_CTA, itopk_size, search_width, 20);
      const auto got = expect_valid_lists(
        search(
          p, *index, k, filtering::udf_filter(bitset_udf_source, filter.words.data_handle(), 0.5f)),
        [&](uint32_t row) { return filter.passes(row); });
      expect_first_rows(got, walk(p, *index, filter), k);
    }
  }
}

TEST_F(CagraFilterSingleCta, PersistentKernel)
{
  struct run {
    search_params params;
    int64_t k;
    raft::device_matrix<uint32_t, int64_t> neighbors;
    raft::device_matrix<float, int64_t> distances;
  };
  test_filter filter(res, n_rows, 500, 17);
  std::vector<run> runs;
  for (auto [itopk_size, search_width] : some_sort_configs) {
    for (int64_t k : {10, 50}) {
      auto p                    = params(search_algo::SINGLE_CTA, itopk_size, search_width, 20);
      p.persistent              = true;
      p.persistent_lifetime     = 2.0f;
      p.persistent_device_usage = 0.5f;
      runs.push_back(run{p,
                         k,
                         raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k),
                         raft::make_device_matrix<float, int64_t>(res, n_queries, k)});
    }
  }
  for (auto& r : runs) {
    cagra::search(res,
                  r.params,
                  *index,
                  raft::make_const_mdspan(queries->view()),
                  r.neighbors.view(),
                  r.distances.view(),
                  filtering::bitset_filter(filter.view()));
  }
  for (auto& r : runs) {
    SCOPED_TRACE("itopk_size " + std::to_string(r.params.itopk_size) + ", search_width " +
                 std::to_string(r.params.search_width) + ", k " + std::to_string(r.k));
    const auto got = expect_valid_lists(to_host(r.neighbors, r.distances),
                                        [&](uint32_t row) { return filter.passes(row); });
    expect_first_rows(got, walk(r.params, *index, filter), r.k);
  }
}

TEST_F(CagraFilterSingleCta, MultiPartition)
{
  // Partitions with few passing rows, with many and with none.
  const std::vector<int64_t> sizes     = {1000, 2500, 1500};
  const std::vector<int64_t> n_passing = {20, 1250, 0};
  std::vector<int64_t> first_row       = {0, 1000, 3500};
  std::vector<device_padded_index<float, uint32_t>> indexes;
  std::vector<test_filter> filters;
  for (size_t i = 0; i < sizes.size(); i++) {
    indexes.push_back(build(first_row[i], sizes[i]));
    filters.emplace_back(res, sizes[i], n_passing[i], 19 + i);
  }
  std::vector<const cagra::index<float, uint32_t>*> index_pointers;
  std::vector<cuvs::core::bitset_view<uint32_t, int64_t>> bitsets;
  for (size_t i = 0; i < sizes.size(); i++) {
    index_pointers.push_back(&indexes[i]);
    bitsets.push_back(filters[i].view());
  }
  auto passes = [&](uint32_t row) {
    const int i = row < 1000 ? 0 : (row < 3500 ? 1 : 2);
    return filters[i].passes(row - first_row[i]);
  };

  for (auto [itopk_size, search_width] : some_sort_configs) {
    // The lists of the partitions are merged in another way when k is larger than 256.
    for (int64_t k : {10, 50, static_cast<int>(itopk_size) - 1}) {
      SCOPED_TRACE("itopk_size " + std::to_string(itopk_size) + ", search_width " +
                   std::to_string(search_width) + ", k " + std::to_string(k));
      const auto p = params(search_algo::SINGLE_CTA, itopk_size, search_width, 20);
      std::vector<row_list> want(n_queries);
      for (size_t i = 0; i < sizes.size(); i++) {
        const auto lists = walk(p, indexes[i], filters[i], first_row[i]);
        for (int64_t q = 0; q < n_queries; q++) {
          want[q].insert(want[q].end(), lists[q].begin(), lists[q].end());
        }
      }
      for (auto& list : want) {
        std::sort(list.begin(), list.end());
      }

      auto partitions = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k);
      auto neighbors  = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k);
      auto distances  = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
      cagra::search(res,
                    p,
                    index_pointers,
                    raft::make_const_mdspan(queries->view()),
                    partitions.view(),
                    neighbors.view(),
                    distances.view(),
                    bitsets);
      auto slots         = to_host(neighbors, distances);
      const auto part_of = to_host(partitions, distances);
      for (size_t i = 0; i < slots.size(); i++) {
        if (slots[i].second < n_rows) { slots[i].second += first_row[part_of[i].second]; }
      }
      expect_first_rows(expect_valid_lists(slots, passes), want, k);
    }
  }
}

}  // namespace
}  // namespace cuvs::neighbors::cagra
