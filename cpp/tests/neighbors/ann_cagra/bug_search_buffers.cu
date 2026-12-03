/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../cagra_padded_build_helpers.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/composite/index.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace cuvs::neighbors::cagra {
namespace {

constexpr int64_t n_rows         = 300;
constexpr int64_t dim            = 16;
constexpr int64_t k              = 10;
constexpr uint32_t invalid_index = 0xffffffffu;

/**
 * A workspace that records the peak of the allocated bytes and checks that nothing is written to
 * the bytes after each allocation.
 */
class checked_workspace {
 public:
  explicit checked_workspace(raft::resources& res)
  {
    raft::resource::set_workspace_resource(
      res,
      raft::mr::device_resource{rmm::mr::callback_memory_resource(
        [this](cuda::stream_ref, std::size_t bytes, std::size_t, void*) {
          auto* ptr = static_cast<uint8_t*>(upstream_.allocate_sync(bytes + guard_bytes));
          RAFT_CUDA_TRY(cudaMemset(ptr + bytes, guard_value, guard_bytes));
          allocated_bytes_ += bytes;
          peak_bytes = std::max(peak_bytes, allocated_bytes_);
          return static_cast<void*>(ptr);
        },
        [this](cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t, void*) {
          std::vector<uint8_t> guard(guard_bytes);
          RAFT_CUDA_TRY_NO_THROW(cudaStreamSynchronize(stream.get()));
          RAFT_CUDA_TRY_NO_THROW(cudaMemcpy(
            guard.data(), static_cast<uint8_t*>(ptr) + bytes, guard_bytes, cudaMemcpyDeviceToHost));
          if (std::any_of(
                guard.begin(), guard.end(), [](uint8_t byte) { return byte != guard_value; })) {
            overruns++;
          }
          allocated_bytes_ -= bytes;
          upstream_.deallocate_sync(ptr, bytes + guard_bytes);
        })});
  }

  std::size_t peak_bytes = 0;
  int overruns           = 0;

 private:
  static constexpr std::size_t guard_bytes = 1 << 20;
  static constexpr uint8_t guard_value     = 0xAB;
  rmm::mr::cuda_memory_resource upstream_;
  std::size_t allocated_bytes_ = 0;
};

class CagraSearchBuffersTest : public ::testing::TestWithParam<search_algo> {
 protected:
  void SetUp() override
  {
    std::mt19937 gen(1234);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> rows(n_rows * dim);
    for (auto& x : rows) {
      x = uniform(gen);
    }
    dataset.emplace(raft::make_device_matrix<float, int64_t>(res, n_rows, dim));
    raft::copy(
      dataset->data_handle(), rows.data(), rows.size(), raft::resource::get_cuda_stream(res));

    cagra::index_params index_params;
    index_params.graph_degree              = 32;
    index_params.intermediate_graph_degree = 64;
    padded.emplace(res, raft::make_const_mdspan(dataset->view()));
    index.emplace(cagra::build(res, index_params, padded->view));

    std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
    for (int64_t row : passing_rows) {
      words[row / 32] |= 1u << (row % 32);
    }
    few_rows.emplace(raft::make_device_vector<uint32_t, int64_t>(res, words.size()));
    raft::copy(
      few_rows->data_handle(), words.data(), words.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }

  // Query i is row i % n_rows of the dataset, so its nearest row is known.
  raft::device_matrix<float, int64_t> make_queries(int64_t n_queries)
  {
    auto queries = raft::make_device_matrix<float, int64_t>(res, n_queries, dim);
    for (int64_t i = 0; i < n_queries; i += n_rows) {
      raft::copy(queries.data_handle() + i * dim,
                 dataset->data_handle(),
                 std::min(n_rows, n_queries - i) * dim,
                 raft::resource::get_cuda_stream(res));
    }
    return queries;
  }

  // Enough iterations to use every row as a parent.
  static search_params wide_params()
  {
    search_params params;
    params.algo           = GetParam();
    params.itopk_size     = 512;
    params.max_iterations = n_rows + 100;
    return params;
  }

  filtering::bitset_filter<uint32_t, int64_t> few_rows_filter()
  {
    return filtering::bitset_filter<uint32_t, int64_t>(
      cuvs::core::bitset_view<uint32_t, int64_t>(few_rows->data_handle(), n_rows));
  }

  template <typename OutT>
  std::vector<OutT> to_host(raft::device_matrix<OutT, int64_t> const& matrix)
  {
    std::vector<OutT> out(matrix.size());
    raft::copy(out.data(), matrix.data_handle(), out.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    return out;
  }

  template <typename OutT>
  std::vector<OutT> search(raft::resources const& search_res,
                           search_params const& params,
                           int64_t n_queries,
                           int64_t n_neighbors,
                           filtering::base_filter const& filter = filtering::none_sample_filter{})
  {
    auto queries   = make_queries(n_queries);
    auto neighbors = raft::make_device_matrix<OutT, int64_t>(res, n_queries, n_neighbors);
    auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, n_neighbors);
    raft::resource::sync_stream(res);
    cagra::search(search_res,
                  params,
                  *index,
                  raft::make_const_mdspan(queries.view()),
                  neighbors.view(),
                  distances.view(),
                  filter);
    raft::resource::sync_stream(search_res);
    return to_host(neighbors);
  }

  // Expects every index to be one of `rows`, at most once per query, or an index of `empty`, and
  // nearly all of `rows` to be found: a filtered search can miss some.
  template <typename OutT>
  static void expect_rows_or_empty(std::vector<OutT> const& found,
                                   int64_t n_neighbors,
                                   std::set<OutT> const& rows,
                                   std::set<OutT> const& empty)
  {
    const int64_t n_queries = found.size() / n_neighbors;
    int64_t n_found         = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      std::set<OutT> seen;
      for (int64_t i = q * n_neighbors; i < (q + 1) * n_neighbors; i++) {
        if (empty.count(found[i]) > 0) { continue; }
        EXPECT_EQ(rows.count(found[i]), 1u) << "query " << q << " returned " << found[i];
        EXPECT_TRUE(seen.insert(found[i]).second) << "query " << q << " returned " << found[i];
        n_found++;
      }
    }
    EXPECT_GE(n_found, n_queries * static_cast<int64_t>(rows.size()) * 9 / 10);
  }

  template <typename OutT>
  void expect_source_indices_of_the_passing_rows()
  {
    const auto found = search<OutT>(res, wide_params(), 32, k, few_rows_filter());
    expect_rows_or_empty<OutT>(
      found, k, {passing_rows.begin(), passing_rows.end()}, {static_cast<OutT>(invalid_index)});
  }

  const std::vector<int64_t> passing_rows{17, 123, 250};
  raft::resources res;
  std::optional<raft::device_matrix<float, int64_t>> dataset;
  std::optional<cuvs::neighbors::test::padded_device_matrix_for_cagra<float>> padded;
  std::optional<cagra::index<float, uint32_t>> index;
  std::optional<raft::device_vector<uint32_t, int64_t>> few_rows;
};

// The search selects the k nearest rows as 32-bit indices. With 64-bit output indices it selects
// them into a buffer of its own, which must hold k indices per query.
TEST_P(CagraSearchBuffersTest, WideOutputIndicesStayInTheBuffers)
{
  constexpr int64_t n_queries = 64;
  for (int64_t n_neighbors : {10, 33, 200}) {
    raft::resources search_res;
    checked_workspace workspace(search_res);
    const auto found = search<int64_t>(search_res, wide_params(), n_queries, n_neighbors);
    EXPECT_EQ(workspace.overruns, 0) << "k " << n_neighbors;
    EXPECT_GT(workspace.peak_bytes, 0u);
    for (int64_t q = 0; q < n_queries; q++) {
      EXPECT_EQ(found[q * n_neighbors], q) << "k " << n_neighbors;
    }
  }
}

TEST_P(CagraSearchBuffersTest, HashTablesUseOneWordPerEntry)
{
  constexpr int64_t n_queries = 16;
  auto params                 = wide_params();
  params.hashmap_mode         = hash_mode::HASH;
  params.hashmap_min_bitlen   = 18;
  raft::resources search_res;
  checked_workspace workspace(search_res);
  const auto found = search<uint32_t>(search_res, params, n_queries, k);
  for (int64_t q = 0; q < n_queries; q++) {
    EXPECT_EQ(found[q * k], q);
  }
  EXPECT_EQ(workspace.overruns, 0);
  // The hash tables are the largest buffers of this search by far.
  const std::size_t hash_bytes = (std::size_t{1} << 18) * n_queries * sizeof(uint32_t);
  EXPECT_GE(workspace.peak_bytes, hash_bytes);
  EXPECT_LT(workspace.peak_bytes, hash_bytes * 3 / 2);
}

// 4,097 queries whose hash tables have 2^20 entries each exceed the 2^32 entries that the MULTI_CTA
// and MULTI_KERNEL kernels can address. SINGLE_CTA has no such limit, but such a search takes 16
// GiB of memory.
TEST_P(CagraSearchBuffersTest, TooManyHashTableEntriesPerBatchAreRejected)
{
  if (GetParam() == search_algo::SINGLE_CTA) { GTEST_SKIP(); }
  constexpr int64_t n_queries = 4097;
  auto params                 = wide_params();
  params.hashmap_mode         = hash_mode::HASH;
  params.hashmap_min_bitlen   = 20;
  raft::resources search_res;
  checked_workspace workspace(search_res);
  for (size_t max_queries : {size_t{0}, size_t{n_queries}, size_t{1} << 16}) {
    params.max_queries = max_queries;
    try {
      search<uint32_t>(search_res, params, n_queries, k);
      ADD_FAILURE() << "max_queries " << max_queries << " was not rejected";
    } catch (raft::logic_error const& e) {
      EXPECT_NE(std::string(e.what()).find("max_queries"), std::string::npos) << e.what();
    }
  }
  // The search fails before it allocates the hash tables.
  EXPECT_LT(workspace.peak_bytes, std::size_t{1} << 30);

  params.max_queries = 64;
  const auto found   = search<uint32_t>(search_res, params, n_queries, k);
  for (int64_t q = 0; q < n_queries; q++) {
    ASSERT_EQ(found[q * k], q % n_rows);
  }
}

// The same limit holds when the search returns its result slots without selecting the top-k.
TEST_P(CagraSearchBuffersTest, TooManyHashTableEntriesPerBatchAreRejectedForAllSlots)
{
  if (GetParam() != search_algo::MULTI_CTA) { GTEST_SKIP(); }
  auto params               = wide_params();
  params.itopk_size         = 32;
  params.filter_expansion   = filter_expansion_mode::PASSING_TWO_HOP;
  params.select_topk        = false;
  params.hashmap_min_bitlen = 20;
  try {
    search<uint32_t>(res, params, 4097, 32, few_rows_filter());
    ADD_FAILURE() << "the search was not rejected";
  } catch (raft::logic_error const& e) {
    EXPECT_NE(std::string(e.what()).find("max_queries"), std::string::npos) << e.what();
  }
}

// A multi-partition search has one hash table per query and partition.
TEST_P(CagraSearchBuffersTest, TooManyHashTableEntriesOfAllPartitionsAreRejected)
{
  if (GetParam() != search_algo::MULTI_CTA) { GTEST_SKIP(); }
  constexpr int64_t n_queries = 2049;
  auto params                 = wide_params();
  params.hashmap_min_bitlen   = 20;
  auto queries                = make_queries(n_queries);
  auto partitions             = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k);
  auto neighbors              = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, k);
  auto distances              = raft::make_device_matrix<float, int64_t>(res, n_queries, k);
  auto search_partitions      = [&] {
    cagra::search(res,
                  params,
                  std::vector<const cagra::index<float, uint32_t>*>(2, &*index),
                  raft::make_const_mdspan(queries.view()),
                  partitions.view(),
                  neighbors.view(),
                  distances.view());
  };
  try {
    search_partitions();
    ADD_FAILURE() << "the search was not rejected";
  } catch (raft::logic_error const& e) {
    EXPECT_NE(std::string(e.what()).find("max_queries"), std::string::npos) << e.what();
  }

  params.max_queries = 64;
  search_partitions();
  const auto found = to_host(neighbors);
  for (int64_t q = 0; q < n_queries; q++) {
    ASSERT_EQ(found[q * k], q % n_rows);
  }
}

// When fewer than k rows pass the filter, the empty result slots have no source index to read.
TEST_P(CagraSearchBuffersTest, EmptySlotsHaveNoSourceIndex)
{
  // Node i of the graph is row n_rows - 1 - i of the source dataset. The filter is over source
  // rows.
  std::vector<uint32_t> source(n_rows);
  for (int64_t i = 0; i < n_rows; i++) {
    source[i] = static_cast<uint32_t>(n_rows - 1 - i);
  }
  index->update_source_indices(
    res, raft::make_host_vector_view<const uint32_t, int64_t>(source.data(), n_rows));
  expect_source_indices_of_the_passing_rows<uint32_t>();
  expect_source_indices_of_the_passing_rows<int64_t>();
}

// A composite index adds the number of rows of the preceding children to the indices of a child. An
// empty slot of a child must not become the index of a row.
TEST_P(CagraSearchBuffersTest, EmptySlotsOfACompositeIndexStayEmpty)
{
  // All empty slots have the same distance. With these sizes the selection also takes empty slots
  // of the children after the first one, whose indices get an offset.
  constexpr int64_t n_queries = 32, n_neighbors = 64, n_children = 4;
  auto queries   = make_queries(n_queries);
  auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, n_neighbors);
  auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, n_neighbors);
  cuvs::neighbors::composite::composite_index<float, uint32_t> composite(
    std::vector<cagra::device_padded_index<float, uint32_t>*>(n_children, &*index));
  composite.search(res,
                   wide_params(),
                   raft::make_const_mdspan(queries.view()),
                   neighbors.view(),
                   distances.view(),
                   few_rows_filter());
  std::set<uint32_t> rows;
  for (int64_t child = 0; child < n_children; child++) {
    for (int64_t row : passing_rows) {
      rows.insert(static_cast<uint32_t>(child * n_rows + row));
    }
  }
  // The children have one or the other index in an empty slot.
  expect_rows_or_empty<uint32_t>(
    to_host(neighbors), n_neighbors, rows, {invalid_index, invalid_index >> 1});
}

INSTANTIATE_TEST_SUITE_P(Algorithms,
                         CagraSearchBuffersTest,
                         ::testing::Values(search_algo::SINGLE_CTA,
                                           search_algo::MULTI_CTA,
                                           search_algo::MULTI_KERNEL));

}  // namespace
}  // namespace cuvs::neighbors::cagra
