/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#include "test_utils.cuh"
#include "../../../cpp/src/neighbors/detail/cagra/pass_rate_degree.hpp"
#include "../../src/core/interop.hpp"
#include <array>
#include <cstddef>
#include <cuvs/core/c_api.h>
#include <cuvs/core/dataset.h>
#include <cuvs/distance/distance.hpp>
#include <cuvs/preprocessing/quantize/bbq.h>
#include <dlpack/dlpack.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <cstring>
#include <cuvs/neighbors/cagra.h>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/hnsw.h>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/math.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/serialize.hpp>
#include <raft/matrix/argmin.cuh>
#include <raft/matrix/linewise_op.cuh>
#include <sys/types.h>

#include <raft/random/make_blobs.cuh>

namespace {

template <typename T>
auto make_device_matrix_tensor(T* data, int64_t rows, int64_t columns) -> DLManagedTensor
{
  DLManagedTensor tensor{};
  cuvs::core::to_dlpack(raft::make_device_matrix_view<T, int64_t>(data, rows, columns), &tensor);
  return tensor;
}

template <typename T>
auto make_device_vector_tensor(T* data, int64_t size) -> DLManagedTensor
{
  DLManagedTensor tensor{};
  cuvs::core::to_dlpack(raft::make_device_vector_view<T, int64_t>(data, size), &tensor);
  return tensor;
}

void free_tensor(DLManagedTensor& tensor)
{
  if (tensor.deleter != nullptr) { tensor.deleter(&tensor); }
}

auto graph_degree_of(cuvsCagraIndex_t index) -> int64_t
{
  int64_t degree = -1;
  EXPECT_EQ(cuvsCagraIndexGetGraphDegree(index, &degree), CUVS_SUCCESS) << cuvsGetLastErrorText();
  return degree;
}

auto expected_pass_rate_of(cuvsCagraIndex_t index) -> float
{
  float rate = -1.0f;
  EXPECT_EQ(cuvsCagraIndexGetExpectedPassRate(index, &rate), CUVS_SUCCESS)
    << cuvsGetLastErrorText();
  return rate;
}

void set_small_dataset_build_params(cuvsCagraIndexParams_t params)
{
  // These fixtures have fewer rows than even the smallest IVF-PQ codebook (16 centroids).
  delete static_cast<cuvsIvfPqParams*>(params->graph_build_params);
  params->graph_build_params = nullptr;
  params->build_algo         = NN_DESCENT;
}

}  // namespace

float dataset[4][2] = {{0.74021935, 0.9209938},
                       {0.03902049, 0.9689629},
                       {0.92514056, 0.4463501},
                       {0.6673192, 0.10993068}};
float queries[4][2] = {{0.48216683, 0.0428398},
                       {0.5084142, 0.6545497},
                       {0.51260436, 0.2643005},
                       {0.05198065, 0.5789965}};

uint32_t filter[1] = {0b1001};  // index 1 and 2 are removed

uint32_t neighbors_exp[4] = {3, 0, 3, 1};
float distances_exp[4]    = {0.03878258, 0.12472608, 0.04776672, 0.15224178};

uint32_t neighbors_exp_filtered[4] = {3, 0, 3, 0};
float distances_exp_filtered[4]    = {0.03878258, 0.12472608, 0.04776672, 0.59063464};

std::vector<uint64_t> neighbors_exp_disk = {3, 0, 3, 1};
std::vector<float> distances_exp_disk    = {0.03878258, 0.12472608, 0.04776672, 0.15224178};

TEST(CagraC, VariableGraphDegreeFractionFromHnswParams)
{
  cuvsCagraIndexParams_t params;
  ASSERT_EQ(cuvsCagraIndexParamsCreate(&params), CUVS_SUCCESS);
  EXPECT_EQ(params->variable_graph_degree_fraction, 1.0);

  // The fraction chosen by the C++ heuristics must be carried over to the C struct.
  ASSERT_EQ(cuvsCagraIndexParamsFromHnswParams(
              params, 10000, 128, 16, 100, CUVS_CAGRA_HEURISTIC_SAME_GRAPH_FOOTPRINT, L2Expanded),
            CUVS_SUCCESS);
  EXPECT_LT(params->variable_graph_degree_fraction, 1.0);

  ASSERT_EQ(cuvsCagraIndexParamsFromHnswParams(
              params,
              10000,
              128,
              16,
              100,
              CUVS_CAGRA_HEURISTIC_SIMILAR_SEARCH_PERFORMANCE,
              L2Expanded),
            CUVS_SUCCESS);
  EXPECT_EQ(params->variable_graph_degree_fraction, 1.0);

  ASSERT_EQ(cuvsCagraIndexParamsDestroy(params), CUVS_SUCCESS);
}

TEST(CagraC, BuildSearch)
{
  // create cuvsResources_t
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  // create dataset DLTensor
  DLManagedTensor dataset_tensor;
  dataset_tensor.dl_tensor.data               = dataset;
  dataset_tensor.dl_tensor.device.device_type = kDLCPU;
  dataset_tensor.dl_tensor.ndim               = 2;
  dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  dataset_tensor.dl_tensor.dtype.bits         = 32;
  dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t dataset_shape[2]                    = {4, 2};
  dataset_tensor.dl_tensor.shape              = dataset_shape;
  dataset_tensor.dl_tensor.strides            = nullptr;

  // create index
  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);

  // build index
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);
  cuvsDataset_t dataset_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &dataset_tensor, &dataset_view), CUVS_SUCCESS);
  {
    bool is_owning = true;
    ASSERT_EQ(cuvsDatasetGetIsOwning(dataset_view, &is_owning), CUVS_SUCCESS);
    EXPECT_FALSE(is_owning);
  }
  ASSERT_EQ(cuvsCagraBuild(res, build_params, dataset_view, index), CUVS_SUCCESS);
  EXPECT_EQ(cuvsCagraUpdateDataset(res, dataset_view, index), CUVS_ERROR);

  // Host build yields a host index. Copy the host tensor into caller-owned device-padded storage
  // to produce a search-ready device-padded index.
  cuvsDataset_t padded_dataset_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &dataset_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &padded_dataset_owner),
            CUVS_SUCCESS);
  {
    bool is_owning = false;
    ASSERT_EQ(cuvsDatasetGetIsOwning(padded_dataset_owner, &is_owning), CUVS_SUCCESS);
    EXPECT_TRUE(is_owning);
  }
  cuvsCagraIndex_t owner_built_index;
  ASSERT_EQ(cuvsCagraIndexCreate(&owner_built_index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, padded_dataset_owner, owner_built_index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraIndexDestroy(owner_built_index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset_owner, index), CUVS_SUCCESS);

  // create queries DLTensor
  rmm::device_uvector<float> queries_d(4 * 2, stream);
  raft::copy(queries_d.data(), (float*)queries, 4 * 2, stream);

  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {4, 2};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  // create neighbors DLTensor
  rmm::device_uvector<uint32_t> neighbors_d(4, stream);

  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLUInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 32;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t neighbors_shape[2]                    = {4, 1};
  neighbors_tensor.dl_tensor.shape              = neighbors_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  // create distances DLTensor
  rmm::device_uvector<float> distances_d(4, stream);

  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t distances_shape[2]                    = {4, 1};
  distances_tensor.dl_tensor.shape              = distances_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = (uintptr_t)NULL;

  // search index
  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  ASSERT_EQ(cuvsCagraSearch(
              res, search_params, index, &queries_tensor, &neighbors_tensor, &distances_tensor, filter),
            CUVS_SUCCESS);

  // verify output
  ASSERT_TRUE(
    cuvs::devArrMatchHost(neighbors_exp, neighbors_d.data(), 4, cuvs::Compare<uint32_t>()));
  ASSERT_TRUE(cuvs::devArrMatchHost(
    distances_exp, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));

  // de-allocate index and res
  cuvsCagraSearchParamsDestroy(search_params);
  cuvsDatasetDestroy(dataset_view);
  cuvsDatasetDestroy(padded_dataset_owner);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsCagraIndexDestroy(index);
  cuvsResourcesDestroy(res);
}

TEST(CagraC, BuildBbqGraphAndAttachDataset)
{
  constexpr int64_t n_rows = 64;
  constexpr int64_t dim    = 32;

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  cudaStream_t stream;
  ASSERT_EQ(cuvsStreamGet(res, &stream), CUVS_SUCCESS);

  rmm::device_uvector<uint8_t> codes(n_rows * dim, stream);
  rmm::device_uvector<float> lower(n_rows, stream);
  rmm::device_uvector<float> upper(n_rows, stream);
  rmm::device_uvector<float> corrections(n_rows, stream);
  rmm::device_uvector<int32_t> sums(n_rows, stream);
  rmm::device_uvector<float> centroid(dim, stream);
  rmm::device_uvector<float> delta(n_rows, stream);
  rmm::device_uvector<float> sum_delta(n_rows, stream);
  rmm::device_uvector<float> row_norm(n_rows, stream);
  rmm::device_uvector<float> dense(n_rows * dim, stream);
  ASSERT_EQ(cudaMemsetAsync(codes.data(), 0, codes.size(), stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(lower.data(), 0, lower.size() * sizeof(float), stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(upper.data(), 0, upper.size() * sizeof(float), stream), cudaSuccess);
  ASSERT_EQ(
    cudaMemsetAsync(corrections.data(), 0, corrections.size() * sizeof(float), stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(sums.data(), 0, sums.size() * sizeof(int32_t), stream), cudaSuccess);
  ASSERT_EQ(
    cudaMemsetAsync(centroid.data(), 0, centroid.size() * sizeof(float), stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(delta.data(), 0, delta.size() * sizeof(float), stream), cudaSuccess);
  ASSERT_EQ(
    cudaMemsetAsync(sum_delta.data(), 0, sum_delta.size() * sizeof(float), stream), cudaSuccess);
  ASSERT_EQ(
    cudaMemsetAsync(row_norm.data(), 0, row_norm.size() * sizeof(float), stream), cudaSuccess);
  ASSERT_EQ(cudaMemsetAsync(dense.data(), 0, dense.size() * sizeof(float), stream), cudaSuccess);

  auto codes_tensor       = make_device_matrix_tensor(codes.data(), n_rows, dim);
  auto lower_tensor       = make_device_vector_tensor(lower.data(), n_rows);
  auto upper_tensor       = make_device_vector_tensor(upper.data(), n_rows);
  auto corrections_tensor = make_device_vector_tensor(corrections.data(), n_rows);
  auto sums_tensor        = make_device_vector_tensor(sums.data(), n_rows);
  auto centroid_tensor    = make_device_vector_tensor(centroid.data(), dim);
  auto delta_tensor       = make_device_vector_tensor(delta.data(), n_rows);
  auto sum_delta_tensor   = make_device_vector_tensor(sum_delta.data(), n_rows);
  auto row_norm_tensor    = make_device_vector_tensor(row_norm.data(), n_rows);
  auto dense_tensor       = make_device_matrix_tensor(dense.data(), n_rows, dim);

  cuvsBbqQuantizer_t quantizer;
  ASSERT_EQ(cuvsBbqQuantizerCreateView(&codes_tensor,
                                       &lower_tensor,
                                       &upper_tensor,
                                       &corrections_tensor,
                                       &sums_tensor,
                                       &centroid_tensor,
                                       &delta_tensor,
                                       &sum_delta_tensor,
                                       &row_norm_tensor,
                                       CUVS_BBQ_CODE_LAYOUT_PACKED_8B,
                                       L2Expanded,
                                       0.0f,
                                       &quantizer),
            CUVS_SUCCESS);

  cuvsDataset_t bbq_dataset;
  ASSERT_EQ(cuvsDatasetMakeBbqView(res, &quantizer, 1, &bbq_dataset), CUVS_SUCCESS);

  cuvsCagraIndexParams_t params;
  ASSERT_EQ(cuvsCagraIndexParamsCreate(&params), CUVS_SUCCESS);
  params->metric                    = L2Expanded;
  params->build_algo                = NN_DESCENT;
  params->graph_degree              = 8;
  params->intermediate_graph_degree = 16;
  params->nn_descent_niter          = 5;

  cuvsCagraIndex_t index;
  ASSERT_EQ(cuvsCagraIndexCreate(&index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, params, bbq_dataset, index), CUVS_SUCCESS);

  DLManagedTensor graph_tensor{};
  ASSERT_EQ(cuvsCagraIndexGetGraph(index, &graph_tensor), CUVS_SUCCESS);
  ASSERT_EQ(graph_tensor.dl_tensor.shape[0], n_rows);
  ASSERT_EQ(graph_tensor.dl_tensor.shape[1], params->graph_degree);
  std::vector<uint32_t> graph(n_rows * params->graph_degree);
  raft::copy(graph.data(),
             static_cast<uint32_t*>(graph_tensor.dl_tensor.data),
             graph.size(),
             stream);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  for (auto neighbor : graph) {
    EXPECT_LT(neighbor, static_cast<uint32_t>(n_rows));
  }

  rmm::device_uvector<float> query(dim, stream);
  rmm::device_uvector<uint32_t> neighbors(1, stream);
  rmm::device_uvector<float> distances(1, stream);
  ASSERT_EQ(cudaMemsetAsync(query.data(), 0, query.size() * sizeof(float), stream), cudaSuccess);
  auto query_tensor     = make_device_matrix_tensor(query.data(), 1, dim);
  auto neighbors_tensor = make_device_matrix_tensor(neighbors.data(), 1, 1);
  auto distances_tensor = make_device_matrix_tensor(distances.data(), 1, 1);
  cuvsCagraSearchParams_t search_params;
  ASSERT_EQ(cuvsCagraSearchParamsCreate(&search_params), CUVS_SUCCESS);
  cuvsFilter filter{.addr = 0, .type = NO_FILTER};
  EXPECT_EQ(cuvsCagraSearch(res,
                           search_params,
                           index,
                           &query_tensor,
                           &neighbors_tensor,
                           &distances_tensor,
                           filter),
            CUVS_ERROR);
  EXPECT_NE(std::string(cuvsGetLastErrorText()).find("BBQ-built"), std::string::npos);

  cuvsDataset_t padded_dataset;
  ASSERT_EQ(cuvsDatasetMakePaddedView(res, &dense_tensor, &padded_dataset), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset, index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraSearch(res,
                            search_params,
                            index,
                            &query_tensor,
                            &neighbors_tensor,
                            &distances_tensor,
                            filter),
            CUVS_SUCCESS);

  ASSERT_EQ(cuvsCagraSearchParamsDestroy(search_params), CUVS_SUCCESS);
  if (graph_tensor.deleter != nullptr) { graph_tensor.deleter(&graph_tensor); }
  ASSERT_EQ(cuvsCagraIndexDestroy(index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsDatasetDestroy(padded_dataset), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraIndexParamsDestroy(params), CUVS_SUCCESS);
  ASSERT_EQ(cuvsDatasetDestroy(bbq_dataset), CUVS_SUCCESS);
  ASSERT_EQ(cuvsBbqQuantizerDestroy(quantizer), CUVS_SUCCESS);
  ASSERT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);

  free_tensor(codes_tensor);
  free_tensor(lower_tensor);
  free_tensor(upper_tensor);
  free_tensor(corrections_tensor);
  free_tensor(sums_tensor);
  free_tensor(centroid_tensor);
  free_tensor(delta_tensor);
  free_tensor(sum_delta_tensor);
  free_tensor(row_norm_tensor);
  free_tensor(dense_tensor);
  free_tensor(query_tensor);
  free_tensor(neighbors_tensor);
  free_tensor(distances_tensor);
}

// CAGRA operations that need a search-ready index must reject host / non-device-padded
// datasets rather than succeeding and producing undefined behavior.
TEST(CagraC, DatasetContractFailures)
{
  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  cudaStream_t stream;
  ASSERT_EQ(cuvsStreamGet(res, &stream), CUVS_SUCCESS);

  DLManagedTensor host_tensor{};
  host_tensor.dl_tensor.data               = dataset;
  host_tensor.dl_tensor.device.device_type = kDLCPU;
  host_tensor.dl_tensor.ndim               = 2;
  host_tensor.dl_tensor.dtype              = {kDLFloat, 32, 1};
  int64_t host_shape[2]                    = {4, 2};
  host_tensor.dl_tensor.shape              = host_shape;

  cuvsCagraIndexParams_t build_params;
  ASSERT_EQ(cuvsCagraIndexParamsCreate(&build_params), CUVS_SUCCESS);
  set_small_dataset_build_params(build_params);
  cuvsCagraIndex_t host_index;
  ASSERT_EQ(cuvsCagraIndexCreate(&host_index), CUVS_SUCCESS);
  cuvsDataset_t host_standard_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &host_tensor, &host_standard_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, host_standard_view, host_index), CUVS_SUCCESS);

  // UpdateDataset requires a device-padded dataset.
  EXPECT_EQ(cuvsCagraUpdateDataset(res, host_standard_view, host_index), CUVS_ERROR);

  cuvsDataset_t host_padded_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &host_tensor, CUVS_DATASET_MEM_TYPE_HOST, &host_padded_owner),
            CUVS_SUCCESS);
  EXPECT_EQ(cuvsCagraUpdateDataset(res, host_padded_owner, host_index), CUVS_ERROR);

  rmm::device_uvector<float> queries_d(8, stream);
  raft::copy(queries_d.data(), reinterpret_cast<float*>(queries), 8, stream);
  DLManagedTensor queries_tensor{};
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype              = {kDLFloat, 32, 1};
  int64_t queries_shape[2]                    = {4, 2};
  queries_tensor.dl_tensor.shape              = queries_shape;

  rmm::device_uvector<uint32_t> neighbors_d(4, stream);
  DLManagedTensor neighbors_tensor{};
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype              = {kDLUInt, 32, 1};
  int64_t neighbors_shape[2]                    = {4, 1};
  neighbors_tensor.dl_tensor.shape              = neighbors_shape;

  rmm::device_uvector<float> distances_d(4, stream);
  DLManagedTensor distances_tensor{};
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype              = {kDLFloat, 32, 1};
  int64_t distances_shape[2]                    = {4, 1};
  distances_tensor.dl_tensor.shape              = distances_shape;

  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = 0;
  cuvsCagraSearchParams_t search_params;
  ASSERT_EQ(cuvsCagraSearchParamsCreate(&search_params), CUVS_SUCCESS);

  EXPECT_EQ(cuvsCagraSearch(res,
                            search_params,
                            host_index,
                            &queries_tensor,
                            &neighbors_tensor,
                            &distances_tensor,
                            filter),
            CUVS_ERROR);
  // hnswlib search runs on the host, so a host index serializes straight from its own host
  // vectors -- no device-padded dataset required.
  EXPECT_EQ(cuvsCagraSerializeToHnswlib(res, "/tmp/cagra_host_index.hnsw", host_index),
            CUVS_SUCCESS);
  std::remove("/tmp/cagra_host_index.hnsw");

  // Device-standard indexes are mergeable but not extendable; extend needs device-padded.
  rmm::device_uvector<float> device_dataset(8, stream);
  raft::copy(device_dataset.data(), reinterpret_cast<float*>(dataset), 8, stream);
  DLManagedTensor device_tensor       = host_tensor;
  device_tensor.dl_tensor.data        = device_dataset.data();
  device_tensor.dl_tensor.device.device_type = kDLCUDA;

  cuvsCagraIndex_t device_standard_index;
  ASSERT_EQ(cuvsCagraIndexCreate(&device_standard_index), CUVS_SUCCESS);
  cuvsDataset_t device_standard_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &device_tensor, &device_standard_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, device_standard_view, device_standard_index),
            CUVS_SUCCESS);

  cuvsDataset_t device_padded_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &device_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &device_padded_owner),
            CUVS_SUCCESS);
  cuvsCagraExtendParams_t extend_params;
  ASSERT_EQ(cuvsCagraExtendParamsCreate(&extend_params), CUVS_SUCCESS);
  EXPECT_EQ(
    cuvsCagraExtend(res, extend_params, device_padded_owner, 4, device_standard_index),
    CUVS_ERROR);

  // Host indexes are not mergeable.
  cuvsCagraIndex_t host_index_2;
  ASSERT_EQ(cuvsCagraIndexCreate(&host_index_2), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, host_standard_view, host_index_2), CUVS_SUCCESS);
  cuvsCagraIndex_t merge_out;
  ASSERT_EQ(cuvsCagraIndexCreate(&merge_out), CUVS_SUCCESS);
  cuvsDataset_t merged_dataset;
  ASSERT_EQ(cuvsDatasetCreate(&merged_dataset), CUVS_SUCCESS);
  cuvsCagraIndex_t host_indices[2] = {host_index, host_index_2};
  EXPECT_EQ(
    cuvsCagraMerge(res, build_params, host_indices, 2, filter, merged_dataset, merge_out),
    CUVS_ERROR);

  ASSERT_EQ(cuvsCagraExtendParamsDestroy(extend_params), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraSearchParamsDestroy(search_params), CUVS_SUCCESS);
  ASSERT_EQ(cuvsDatasetDestroy(host_standard_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsDatasetDestroy(host_padded_owner), CUVS_SUCCESS);
  ASSERT_EQ(cuvsDatasetDestroy(device_standard_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsDatasetDestroy(device_padded_owner), CUVS_SUCCESS);
  ASSERT_EQ(cuvsDatasetDestroy(merged_dataset), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraIndexParamsDestroy(build_params), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraIndexDestroy(host_index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraIndexDestroy(host_index_2), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraIndexDestroy(device_standard_index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraIndexDestroy(merge_out), CUVS_SUCCESS);
  ASSERT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

TEST(CagraC, UpdateHostPadded)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  float host_dataset[16]  = {0, 0, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 3, 3, 0, 0};
  int64_t dataset_shape[] = {4, 4};
  DLManagedTensor host_tensor{};
  host_tensor.dl_tensor.data               = host_dataset;
  host_tensor.dl_tensor.device.device_type = kDLCPU;
  host_tensor.dl_tensor.ndim               = 2;
  host_tensor.dl_tensor.dtype              = {kDLFloat, 32, 1};
  host_tensor.dl_tensor.shape              = dataset_shape;

  cuvsDataset_t host_view;
  ASSERT_EQ(cuvsDatasetMakePaddedView(res, &host_tensor, &host_view), CUVS_SUCCESS);
  float host_standard_dataset[8] = {0, 0, 1, 1, 2, 2, 3, 3};
  int64_t standard_shape[]       = {4, 2};
  DLManagedTensor host_standard_tensor = host_tensor;
  host_standard_tensor.dl_tensor.data  = host_standard_dataset;
  host_standard_tensor.dl_tensor.shape = standard_shape;
  cuvsDataset_t host_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &host_standard_tensor, CUVS_DATASET_MEM_TYPE_HOST, &host_owner),
            CUVS_SUCCESS);
  {
    cuvsDatasetMemType_t mem_type{};
    ASSERT_EQ(cuvsDatasetGetMemType(host_owner, &mem_type), CUVS_SUCCESS);
    EXPECT_EQ(mem_type, CUVS_DATASET_MEM_TYPE_HOST);
  }
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);
  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, host_view, index), CUVS_SUCCESS);

  auto serialized_path =
    "/tmp/cuvs-cagra-host-padded-" + std::to_string(getpid()) + ".bin";
  ASSERT_EQ(cuvsCagraSerializeGraphAndDataset(res, serialized_path.c_str(), index), CUVS_SUCCESS);
  cuvsCagraIndex_t loaded_index;
  ASSERT_EQ(cuvsCagraIndexCreate(&loaded_index), CUVS_SUCCESS);
  cuvsDataset_t loaded_dataset = nullptr;
  ASSERT_EQ(cuvsCagraDeserializeGraphAndDataset(
              res, serialized_path.c_str(), loaded_index, &loaded_dataset),
            CUVS_SUCCESS)
    << cuvsGetLastErrorText();
  ASSERT_NE(loaded_dataset, nullptr);
  {
    cuvsDatasetMemType_t mem_type{};
    cuvsDatasetLayout_t layout{};
    ASSERT_EQ(cuvsDatasetGetMemType(loaded_dataset, &mem_type), CUVS_SUCCESS);
    ASSERT_EQ(cuvsDatasetGetLayout(loaded_dataset, &layout), CUVS_SUCCESS);
    EXPECT_EQ(mem_type, CUVS_DATASET_MEM_TYPE_HOST);
    EXPECT_EQ(layout, CUVS_DATASET_LAYOUT_PADDED);
  }
  cuvsCagraIndexDestroy(loaded_index);
  cuvsDatasetDestroy(loaded_dataset);
  std::filesystem::remove(serialized_path);

  rmm::device_uvector<float> device_dataset(16, stream);
  raft::copy(device_dataset.data(), host_dataset, 16, stream);
  DLManagedTensor device_tensor              = host_tensor;
  device_tensor.dl_tensor.data               = device_dataset.data();
  device_tensor.dl_tensor.device.device_type = kDLCUDA;
  cuvsDataset_t device_to_host_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &device_tensor, CUVS_DATASET_MEM_TYPE_HOST, &device_to_host_owner),
            CUVS_SUCCESS);
  {
    cuvsDatasetMemType_t mem_type{};
    cuvsDatasetLayout_t layout{};
    ASSERT_EQ(cuvsDatasetGetMemType(device_to_host_owner, &mem_type), CUVS_SUCCESS);
    ASSERT_EQ(cuvsDatasetGetLayout(device_to_host_owner, &layout), CUVS_SUCCESS);
    EXPECT_EQ(mem_type, CUVS_DATASET_MEM_TYPE_HOST);
    EXPECT_EQ(layout, CUVS_DATASET_LAYOUT_PADDED);
  }
  cuvsDataset_t device_view;
  ASSERT_EQ(cuvsDatasetMakePaddedView(res, &device_tensor, &device_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, device_view, index), CUVS_SUCCESS);

  auto device_serialized_path =
    "/tmp/cuvs-cagra-device-padded-" + std::to_string(getpid()) + ".bin";
  ASSERT_EQ(
    cuvsCagraSerializeGraphAndDataset(res, device_serialized_path.c_str(), index), CUVS_SUCCESS);
  cuvsCagraIndex_t loaded_device_index;
  ASSERT_EQ(cuvsCagraIndexCreate(&loaded_device_index), CUVS_SUCCESS);
  cuvsDataset_t loaded_device_dataset = nullptr;
  ASSERT_EQ(cuvsCagraDeserializeGraphAndDataset(
              res, device_serialized_path.c_str(), loaded_device_index, &loaded_device_dataset),
            CUVS_SUCCESS)
    << cuvsGetLastErrorText();
  ASSERT_NE(loaded_device_dataset, nullptr);
  {
    cuvsDatasetMemType_t mem_type{};
    cuvsDatasetLayout_t layout{};
    ASSERT_EQ(cuvsDatasetGetMemType(loaded_device_dataset, &mem_type), CUVS_SUCCESS);
    ASSERT_EQ(cuvsDatasetGetLayout(loaded_device_dataset, &layout), CUVS_SUCCESS);
    EXPECT_EQ(mem_type, CUVS_DATASET_MEM_TYPE_DEVICE);
    EXPECT_EQ(layout, CUVS_DATASET_LAYOUT_PADDED);
  }

  cuvsCagraIndexDestroy(loaded_device_index);
  cuvsDatasetDestroy(loaded_device_dataset);
  std::filesystem::remove(device_serialized_path);

  cuvsDatasetDestroy(device_view);
  cuvsDatasetDestroy(host_view);
  cuvsDatasetDestroy(host_owner);
  cuvsDatasetDestroy(device_to_host_owner);
  cuvsCagraIndexDestroy(index);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsResourcesDestroy(res);
}

TEST(CagraC, BuildExtendSearch)
{
  // create cuvsResources_t
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  raft::resources handle;

  const int32_t dimensions = 16;
  // main_data_size needs to be >= 128 (see issue #486)
  const int32_t main_data_size       = 1024;
  const int32_t additional_data_size = 64;
  const int32_t num_queries          = 4;

  // create random data for datasets and queries
  rmm::device_uvector<float> random_data_d(
    (main_data_size + additional_data_size + num_queries) * dimensions, stream);
  rmm::device_uvector<int32_t> random_labels_d(
    (main_data_size + additional_data_size + num_queries) * dimensions, stream);

  raft::random::make_blobs<float, int32_t>(
    random_data_d.data(),
    random_labels_d.data(),
    main_data_size + additional_data_size + num_queries,
    dimensions,
    static_cast<int32_t>(10),
    stream,
    true,
    nullptr,
    nullptr,
    1.0f,
    true,
    -10.0f,
    10.0f,
    42ULL,
    raft::random::GenPC);

  // create  dataset DLTensor
  rmm::device_uvector<float> main_d(main_data_size * dimensions, stream);
  rmm::device_uvector<int32_t> main_labels_d(main_data_size, stream);
  raft::copy(main_d.data(), random_data_d.data(), main_data_size * dimensions, stream);
  DLManagedTensor dataset_tensor;
  dataset_tensor.dl_tensor.data               = main_d.data();
  dataset_tensor.dl_tensor.device.device_type = kDLCUDA;
  dataset_tensor.dl_tensor.ndim               = 2;
  dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  dataset_tensor.dl_tensor.dtype.bits         = 32;
  dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t dataset_shape[2]                    = {main_data_size, dimensions};
  dataset_tensor.dl_tensor.shape              = dataset_shape;
  dataset_tensor.dl_tensor.strides            = nullptr;

  // create additional dataset (concatenated into extended_dataset below)
  rmm::device_uvector<float> additional_d(additional_data_size * dimensions, stream);
  raft::copy(additional_d.data(),
             random_data_d.data() + main_d.size(),
             additional_data_size * dimensions,
             stream);

  // create index
  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);

  // build index
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  cuvsDataset_t dataset_view;
  ASSERT_EQ(cuvsDatasetMakePaddedView(res, &dataset_tensor, &dataset_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, dataset_view, index), CUVS_SUCCESS);

  cuvsStreamSync(res);

  // Extend requires a device-padded extended dataset; a standard view must fail.
  {
    cuvsDataset_t standard_extended;
    ASSERT_EQ(cuvsDatasetMakeStandardView(res, &dataset_tensor, &standard_extended), CUVS_SUCCESS);
    cuvsCagraExtendParams_t bad_extend_params;
    ASSERT_EQ(cuvsCagraExtendParamsCreate(&bad_extend_params), CUVS_SUCCESS);
    EXPECT_EQ(cuvsCagraExtend(res, bad_extend_params, standard_extended, main_data_size, index),
              CUVS_ERROR);
    ASSERT_EQ(cuvsCagraExtendParamsDestroy(bad_extend_params), CUVS_SUCCESS);
    ASSERT_EQ(cuvsDatasetDestroy(standard_extended), CUVS_SUCCESS);
  }

  // extend index — caller concatenates old || new into extended_dataset first
  cuvsCagraExtendParams_t extend_params;
  cuvsCagraExtendParamsCreate(&extend_params);
  rmm::device_uvector<float> extended_d((main_data_size + additional_data_size) * dimensions, stream);
  raft::copy(extended_d.data(), main_d.data(), main_data_size * dimensions, stream);
  raft::copy(extended_d.data() + main_data_size * dimensions,
             additional_d.data(),
             additional_data_size * dimensions,
             stream);
  DLManagedTensor extended_dataset_tensor;
  extended_dataset_tensor.dl_tensor.data               = extended_d.data();
  extended_dataset_tensor.dl_tensor.device.device_type = kDLCUDA;
  extended_dataset_tensor.dl_tensor.ndim               = 2;
  extended_dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  extended_dataset_tensor.dl_tensor.dtype.bits         = 32;
  extended_dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t extended_dataset_shape[2]                    = {main_data_size + additional_data_size,
                                                           dimensions};
  extended_dataset_tensor.dl_tensor.shape              = extended_dataset_shape;
  extended_dataset_tensor.dl_tensor.strides            = nullptr;
  cuvsDataset_t extended_dataset_view;
  ASSERT_EQ(cuvsDatasetMakePaddedView(res, &extended_dataset_tensor, &extended_dataset_view),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraExtend(res, extend_params, extended_dataset_view, main_data_size, index),
            CUVS_SUCCESS);

  // create queries DLTensor
  rmm::device_uvector<float> queries_d(num_queries * dimensions, stream);
  raft::copy(queries_d.data(),
             random_data_d.data() + (main_data_size + additional_data_size) * dimensions,
             num_queries * dimensions,
             stream);
  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {4, dimensions};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  // create pairwise distance matrix for dataset and queries
  auto pairwise_distance_dataset_input =
    raft::make_device_matrix<float>(handle, main_data_size + additional_data_size, dimensions);

  raft::copy(pairwise_distance_dataset_input.data_handle(), main_d.data(), main_d.size(), stream);
  raft::copy(pairwise_distance_dataset_input.data_handle() + main_d.size(),
             additional_d.data(),
             additional_d.size(),
             stream);

  auto pairwise_distance_queries_input =
    raft::make_device_matrix<float>(handle, num_queries, dimensions);

  raft::copy(pairwise_distance_queries_input.data_handle(),
             (float*)queries_d.data(),
             num_queries * dimensions,
             stream);

  auto pairwise_distances =
    raft::make_device_matrix<float>(handle, num_queries, (main_data_size + additional_data_size));
  auto metric = cuvs::distance::DistanceType::L2Expanded;

  cuvs::distance::pairwise_distance(handle,
                                    pairwise_distance_queries_input.view(),
                                    pairwise_distance_dataset_input.view(),

                                    pairwise_distances.view(),
                                    metric);

  auto min_cols =
    raft::make_device_vector<uint32_t, uint32_t>(handle, pairwise_distances.extent(0));

  auto distances_const_view = raft::make_device_matrix_view<const float, uint32_t>(
    pairwise_distances.data_handle(), pairwise_distances.extent(0), pairwise_distances.extent(1));

  raft::matrix::argmin(handle, distances_const_view, min_cols.view());

  float min_cols_distances[num_queries];

  for (uint32_t i = 0; i < min_cols.extent(0); i++) {
    uint32_t mc           = min_cols(i);
    min_cols_distances[i] = pairwise_distances(i, mc);
  }

  // create neighbors DLTensor
  rmm::device_uvector<uint32_t> neighbors_d(4, stream);

  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLUInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 32;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t neighbors_shape[2]                    = {num_queries, 1};
  neighbors_tensor.dl_tensor.shape              = neighbors_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  // create distances DLTensor
  rmm::device_uvector<float> distances_d(4, stream);

  distances_d.resize(4, stream);

  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t distances_shape[2]                    = {num_queries, 1};
  distances_tensor.dl_tensor.shape              = distances_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = (uintptr_t)NULL;

  // search index
  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  ASSERT_EQ(cuvsCagraSearch(
              res, search_params, index, &queries_tensor, &neighbors_tensor, &distances_tensor, filter),
            CUVS_SUCCESS);

  ASSERT_TRUE(
    cuvs::devArrMatch(min_cols.data_handle(), neighbors_d.data(), 4, cuvs::Compare<uint32_t>()));

  // check distances
  ASSERT_TRUE(cuvs::devArrMatchHost(
    min_cols_distances, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));

  // de-allocate index and res
  cuvsCagraSearchParamsDestroy(search_params);
  cuvsDatasetDestroy(dataset_view);
  cuvsDatasetDestroy(extended_dataset_view);
  cuvsCagraExtendParamsDestroy(extend_params);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsCagraIndexDestroy(index);
  cuvsResourcesDestroy(res);
}

TEST(CagraC, BuildSearchFiltered)
{
  // create cuvsResources_t
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  // create dataset DLTensor
  DLManagedTensor dataset_tensor;
  dataset_tensor.dl_tensor.data               = dataset;
  dataset_tensor.dl_tensor.device.device_type = kDLCPU;
  dataset_tensor.dl_tensor.ndim               = 2;
  dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  dataset_tensor.dl_tensor.dtype.bits         = 32;
  dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t dataset_shape[2]                    = {4, 2};
  dataset_tensor.dl_tensor.shape              = dataset_shape;
  dataset_tensor.dl_tensor.strides            = nullptr;

  // create index
  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);

  // build index
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);
  cuvsDataset_t dataset_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &dataset_tensor, &dataset_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, dataset_view, index), CUVS_SUCCESS);

  // Host build yields a host index. Attach a caller-provided device padded dataset
  // to produce a search-ready device padded index.
  rmm::device_uvector<float> dataset_d(4 * 2, stream);
  raft::copy(dataset_d.data(), (float*)dataset, 4 * 2, stream);
  DLManagedTensor device_dataset_tensor = dataset_tensor;
  device_dataset_tensor.dl_tensor.data               = dataset_d.data();
  device_dataset_tensor.dl_tensor.device.device_type = kDLCUDA;
  device_dataset_tensor.dl_tensor.device.device_id   = 0;
  cuvsDataset_t padded_dataset_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &device_dataset_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &padded_dataset_owner),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset_owner, index), CUVS_SUCCESS);

  // create queries DLTensor
  rmm::device_uvector<float> queries_d(4 * 2, stream);
  raft::copy(queries_d.data(), (float*)queries, 4 * 2, stream);

  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {4, 2};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  // create neighbors DLTensor
  rmm::device_uvector<uint32_t> neighbors_d(4, stream);

  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLUInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 32;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t neighbors_shape[2]                    = {4, 1};
  neighbors_tensor.dl_tensor.shape              = neighbors_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  // create distances DLTensor
  rmm::device_uvector<float> distances_d(4, stream);

  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t distances_shape[2]                    = {4, 1};
  distances_tensor.dl_tensor.shape              = distances_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  // create filter DLTensor
  rmm::device_uvector<uint32_t> filter_d(1, stream);
  raft::copy(filter_d.data(), filter, 1, stream);

  cuvsFilter filter;

  DLManagedTensor filter_tensor;
  filter_tensor.dl_tensor.data               = filter_d.data();
  filter_tensor.dl_tensor.device.device_type = kDLCUDA;
  filter_tensor.dl_tensor.ndim               = 1;
  filter_tensor.dl_tensor.dtype.code         = kDLUInt;
  filter_tensor.dl_tensor.dtype.bits         = 32;
  filter_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t filter_shape[1]                    = {1};
  filter_tensor.dl_tensor.shape              = filter_shape;
  filter_tensor.dl_tensor.strides            = nullptr;

  filter.type = BITSET;
  filter.addr = (uintptr_t)&filter_tensor;

  // search index
  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  ASSERT_EQ(cuvsCagraSearch(
              res, search_params, index, &queries_tensor, &neighbors_tensor, &distances_tensor, filter),
            CUVS_SUCCESS);
  // verify output
  ASSERT_TRUE(cuvs::devArrMatchHost(
    neighbors_exp_filtered, neighbors_d.data(), 4, cuvs::Compare<uint32_t>()));
  ASSERT_TRUE(cuvs::devArrMatchHost(
    distances_exp_filtered, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));

  // de-allocate index and res
  cuvsCagraSearchParamsDestroy(search_params);
  cuvsDatasetDestroy(dataset_view);
  cuvsDatasetDestroy(padded_dataset_owner);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsCagraIndexDestroy(index);
  cuvsResourcesDestroy(res);
}

// The filter parameters of cuvsCagraSearchParams: filtering_rate, filter_expansion
// (CUVS_CAGRA_FILTER_PASSING_TWO_HOP) and query_bitsets (one bitset per query).
TEST(CagraC, BuildSearchFilterExpansionAndQueryBitsets)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  constexpr int n_rows = 4, dim = 2, n_queries = 4, k = 1;

  // create dataset DLTensor
  DLManagedTensor dataset_tensor;
  dataset_tensor.dl_tensor.data               = dataset;
  dataset_tensor.dl_tensor.device.device_type = kDLCPU;
  dataset_tensor.dl_tensor.ndim               = 2;
  dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  dataset_tensor.dl_tensor.dtype.bits         = 32;
  dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t dataset_shape[2]                    = {n_rows, dim};
  dataset_tensor.dl_tensor.shape              = dataset_shape;
  dataset_tensor.dl_tensor.strides            = nullptr;

  // build index
  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);
  cuvsDataset_t dataset_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &dataset_tensor, &dataset_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, dataset_view, index), CUVS_SUCCESS);

  // Host build yields a host index. Attach a device padded dataset to make it searchable.
  cuvsDataset_t padded_dataset_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &dataset_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &padded_dataset_owner),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset_owner, index), CUVS_SUCCESS);

  rmm::device_uvector<float> queries_d(n_queries * dim, stream);
  raft::copy(queries_d.data(), (float*)queries, n_queries * dim, stream);
  rmm::device_uvector<uint32_t> neighbors_d(n_queries * k, stream);
  rmm::device_uvector<float> distances_d(n_queries * k, stream);
  auto queries_tensor   = make_device_matrix_tensor(queries_d.data(), n_queries, dim);
  auto neighbors_tensor = make_device_matrix_tensor(neighbors_d.data(), n_queries, k);
  auto distances_tensor = make_device_matrix_tensor(distances_d.data(), n_queries, k);

  // `filter` passes rows 0 and 3; `other_filter` passes rows 1 and 2.
  uint32_t other_filter[1] = {0b0110};
  rmm::device_uvector<uint32_t> filter_d(1, stream);
  rmm::device_uvector<uint32_t> other_filter_d(1, stream);
  raft::copy(filter_d.data(), filter, 1, stream);
  raft::copy(other_filter_d.data(), other_filter, 1, stream);
  auto filter_tensor = make_device_vector_tensor(filter_d.data(), 1);
  cuvsFilter prefilter{.addr = (uintptr_t)&filter_tensor, .type = BITSET};

  auto search = [&](cuvsCagraSearchParams_t params) {
    return cuvsCagraSearch(
      res, params, index, &queries_tensor, &neighbors_tensor, &distances_tensor, prefilter);
  };
  auto expect_filtered_results = [&]() {
    ASSERT_TRUE(cuvs::devArrMatchHost(
      neighbors_exp_filtered, neighbors_d.data(), 4, cuvs::Compare<uint32_t>()));
    ASSERT_TRUE(cuvs::devArrMatchHost(
      distances_exp_filtered, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));
  };

  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  // Defaults: automatic filtering rate (0), CUVS_CAGRA_FILTER_SCORE_ALL, no per-query bitsets and
  // the automatic number of bridges of CUVS_CAGRA_FILTER_PASSING_TWO_HOP (0).
  ASSERT_EQ(search_params->filtering_rate, 0.0f);
  ASSERT_EQ(search_params->filter_expansion, CUVS_CAGRA_FILTER_SCORE_ALL);
  ASSERT_EQ(search_params->query_bitsets, (uintptr_t)0);
  ASSERT_EQ(search_params->two_hop_bridges, 0u);

  // CUVS_CAGRA_FILTER_PASSING_TWO_HOP finds the same neighbors and does not need a filtering
  // rate. cuvsCagraSearchParamsCreate leaves algo at SINGLE_CTA, so algo is set to MULTI_CTA.
  search_params->algo             = MULTI_CTA;
  search_params->filter_expansion = CUVS_CAGRA_FILTER_PASSING_TWO_HOP;
  ASSERT_EQ(search(search_params), CUVS_SUCCESS);
  expect_filtered_results();
  // Following only the bridge nearest to the query, or every bridge, finds them too.
  for (uint32_t bridges : {1u, static_cast<uint32_t>(CUVS_CAGRA_TWO_HOP_EVERY_BRIDGE)}) {
    search_params->two_hop_bridges = bridges;
    ASSERT_EQ(search(search_params), CUVS_SUCCESS);
    expect_filtered_results();
  }
  search_params->two_hop_bridges = 0;

  // One bitset per query: rows 1 and 2 pass for queries 0 and 1, rows 0 and 3 pass for query 2,
  // and the null pointer leaves query 3 unfiltered. The bitset of `prefilter` is not read.
  uintptr_t bitset_pointers[4] = {(uintptr_t)other_filter_d.data(),
                                  (uintptr_t)other_filter_d.data(),
                                  (uintptr_t)filter_d.data(),
                                  (uintptr_t)0};
  rmm::device_uvector<uintptr_t> bitset_pointers_d(n_queries, stream);
  raft::copy(bitset_pointers_d.data(), bitset_pointers, n_queries, stream);
  // Queries 0 and 1 return row 2, the nearer of rows 1 and 2. Query 2 returns row 3, as in
  // neighbors_exp_filtered, and query 3 returns row 1, as in neighbors_exp.
  uint32_t neighbors_exp_per_query[4] = {2, 2, 3, 1};
  float distances_exp_per_query[4]    = {0.35904629, 0.21700793, 0.04776672, 0.15224178};
  auto expect_per_query_results       = [&]() {
    ASSERT_TRUE(cuvs::devArrMatchHost(
      neighbors_exp_per_query, neighbors_d.data(), 4, cuvs::Compare<uint32_t>()));
    ASSERT_TRUE(cuvs::devArrMatchHost(
      distances_exp_per_query, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));
  };
  search_params->query_bitsets = (uintptr_t)bitset_pointers_d.data();
  ASSERT_EQ(search(search_params), CUVS_SUCCESS);
  expect_per_query_results();

  // With CUVS_CAGRA_FILTER_SCORE_ALL, itopk_size is increased by the filtering rate, which is
  // not computed from per-query bitsets: the search must fail until filtering_rate is set.
  search_params->filter_expansion = CUVS_CAGRA_FILTER_SCORE_ALL;
  ASSERT_EQ(search(search_params), CUVS_ERROR);
  search_params->filtering_rate = 0.5f;
  ASSERT_EQ(search(search_params), CUVS_SUCCESS);
  expect_per_query_results();

  // Only MULTI_CTA reads query_bitsets; any other algorithm must fail instead of ignoring them.
  search_params->algo = SINGLE_CTA;
  ASSERT_EQ(search(search_params), CUVS_ERROR);

  // de-allocate index and res
  free_tensor(queries_tensor);
  free_tensor(neighbors_tensor);
  free_tensor(distances_tensor);
  free_tensor(filter_tensor);
  cuvsCagraSearchParamsDestroy(search_params);
  cuvsDatasetDestroy(dataset_view);
  cuvsDatasetDestroy(padded_dataset_owner);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsCagraIndexDestroy(index);
  cuvsResourcesDestroy(res);
}

// `two_hop_bridges` of cuvsCagraSearchParams reaches the search. The rows are 100 clusters of
// 100 rows so wide that they overlap, so the graph is connected and which rows a search reaches
// depends on how many bridges it follows; the filter passes 1% of the rows, spread uniformly.
// With one thread block per query (itopk_size 32) and that filter, the search is repeatable: the
// same parameters return the same neighbors, and following only the bridge nearest to the query
// returns other neighbors than following every bridge. If the value did not reach the search,
// both searches would follow the automatic number of bridges and return the same neighbors.
TEST(CagraC, TwoHopBridgesReachTheSearch)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  constexpr int64_t n_rows = 10000, dim = 16, per_cluster = 100, n_queries = 32, k = 10;
  constexpr int64_t n_clusters = n_rows / per_cluster;
  std::mt19937 gen(1234);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 1.0f);
  std::vector<float> centers(n_clusters * dim);
  for (auto& x : centers) {
    x = uniform(gen);
  }
  std::vector<float> rows(n_rows * dim);
  for (int64_t i = 0; i < n_rows; i++) {
    for (int64_t d = 0; d < dim; d++) {
      rows[i * dim + d] = centers[(i / per_cluster) * dim + d] + noise(gen);
    }
  }
  std::vector<float> host_queries(n_queries * dim);
  for (int64_t q = 0; q < n_queries; q++) {
    const int64_t c = gen() % n_clusters;
    for (int64_t d = 0; d < dim; d++) {
      host_queries[q * dim + d] = centers[c * dim + d] + noise(gen);
    }
  }
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i++) {
    if (gen() % 100 == 0) { words[i / 32] |= 1u << (i % 32); }
  }

  DLManagedTensor dataset_tensor{};
  dataset_tensor.dl_tensor.data               = rows.data();
  dataset_tensor.dl_tensor.device.device_type = kDLCPU;
  dataset_tensor.dl_tensor.ndim               = 2;
  dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  dataset_tensor.dl_tensor.dtype.bits         = 32;
  dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t dataset_shape[2]                    = {n_rows, dim};
  dataset_tensor.dl_tensor.shape              = dataset_shape;
  dataset_tensor.dl_tensor.strides            = nullptr;

  // Graph degree 32, built with NN-descent, as in the C++ tests of two_hop_bridges.
  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);
  build_params->graph_degree              = 32;
  build_params->intermediate_graph_degree = 64;
  cuvsDataset_t dataset_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &dataset_tensor, &dataset_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, dataset_view, index), CUVS_SUCCESS);
  cuvsDataset_t padded_dataset_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &dataset_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &padded_dataset_owner),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset_owner, index), CUVS_SUCCESS);

  rmm::device_uvector<float> queries_d(n_queries * dim, stream);
  raft::copy(queries_d.data(), host_queries.data(), n_queries * dim, stream);
  rmm::device_uvector<uint32_t> neighbors_d(n_queries * k, stream);
  rmm::device_uvector<float> distances_d(n_queries * k, stream);
  rmm::device_uvector<uint32_t> filter_d(words.size(), stream);
  raft::copy(filter_d.data(), words.data(), words.size(), stream);
  auto queries_tensor   = make_device_matrix_tensor(queries_d.data(), n_queries, dim);
  auto neighbors_tensor = make_device_matrix_tensor(neighbors_d.data(), n_queries, k);
  auto distances_tensor = make_device_matrix_tensor(distances_d.data(), n_queries, k);
  auto filter_tensor =
    make_device_vector_tensor(filter_d.data(), static_cast<int64_t>(words.size()));
  cuvsFilter prefilter{.addr = (uintptr_t)&filter_tensor, .type = BITSET};

  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  search_params->algo             = MULTI_CTA;
  search_params->filter_expansion = CUVS_CAGRA_FILTER_PASSING_TWO_HOP;
  search_params->itopk_size       = 32;
  search_params->max_iterations   = 20;
  auto search = [&](uint32_t bridges) {
    search_params->two_hop_bridges = bridges;
    EXPECT_EQ(cuvsCagraSearch(res,
                              search_params,
                              index,
                              &queries_tensor,
                              &neighbors_tensor,
                              &distances_tensor,
                              prefilter),
              CUVS_SUCCESS);
    std::vector<uint32_t> found(n_queries * k);
    raft::copy(found.data(), neighbors_d.data(), found.size(), stream);
    cuvsStreamSync(res);
    return found;
  };
  const auto one_bridge   = search(1);
  const auto every_bridge = search(CUVS_CAGRA_TWO_HOP_EVERY_BRIDGE);
  EXPECT_EQ(search(1), one_bridge);
  EXPECT_EQ(search(CUVS_CAGRA_TWO_HOP_EVERY_BRIDGE), every_bridge);
  EXPECT_NE(one_bridge, every_bridge);
  for (uint32_t row : every_bridge) {
    EXPECT_TRUE(row == 0xffffffffu || (row < n_rows && ((words[row / 32] >> (row % 32)) & 1u)))
      << "returned row " << row;
  }

  free_tensor(queries_tensor);
  free_tensor(neighbors_tensor);
  free_tensor(distances_tensor);
  free_tensor(filter_tensor);
  cuvsCagraSearchParamsDestroy(search_params);
  cuvsDatasetDestroy(dataset_view);
  cuvsDatasetDestroy(padded_dataset_owner);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsCagraIndexDestroy(index);
  cuvsResourcesDestroy(res);
}

// two_hop_stone_gate reaches the search: cuvsCagraSearchParamsCreate sets 0 (automatic, which adds
// no stepping stones yet), the search with stepping stones (4) returns other rows than the search
// without them (-1, never), each repeatably, and a gate that is not a number is rejected. A uniform
// 1% filter gives a parent node about 0.3 passing neighbors, so the gate of 4 is open in nearly
// every step. Stones need the nearest bridges, which two_hop_bridges = 8 selects: at this pass rate
// the automatic number follows every bridge. two_hop_low_latency and min_k are checked on the same
// index.
TEST(CagraC, TwoHopStoneGateReachesTheSearch)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  constexpr int64_t n_rows = 10000, dim = 16, per_cluster = 100, n_queries = 32, k = 10;
  constexpr int64_t n_clusters = n_rows / per_cluster;
  std::mt19937 gen(4321);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 1.0f);
  std::vector<float> centers(n_clusters * dim);
  for (auto& x : centers) {
    x = uniform(gen);
  }
  std::vector<float> rows(n_rows * dim);
  for (int64_t i = 0; i < n_rows; i++) {
    for (int64_t d = 0; d < dim; d++) {
      rows[i * dim + d] = centers[(i / per_cluster) * dim + d] + noise(gen);
    }
  }
  std::vector<float> host_queries(n_queries * dim);
  for (int64_t q = 0; q < n_queries; q++) {
    const int64_t c = gen() % n_clusters;
    for (int64_t d = 0; d < dim; d++) {
      host_queries[q * dim + d] = centers[c * dim + d] + noise(gen);
    }
  }
  std::vector<uint32_t> words((n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i++) {
    if (gen() % 100 == 0) { words[i / 32] |= 1u << (i % 32); }
  }

  DLManagedTensor dataset_tensor{};
  dataset_tensor.dl_tensor.data               = rows.data();
  dataset_tensor.dl_tensor.device.device_type = kDLCPU;
  dataset_tensor.dl_tensor.ndim               = 2;
  dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  dataset_tensor.dl_tensor.dtype.bits         = 32;
  dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t dataset_shape[2]                    = {n_rows, dim};
  dataset_tensor.dl_tensor.shape              = dataset_shape;
  dataset_tensor.dl_tensor.strides            = nullptr;

  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);
  build_params->graph_degree              = 32;
  build_params->intermediate_graph_degree = 64;
  cuvsDataset_t dataset_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &dataset_tensor, &dataset_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, dataset_view, index), CUVS_SUCCESS);
  cuvsDataset_t padded_dataset_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &dataset_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &padded_dataset_owner),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset_owner, index), CUVS_SUCCESS);

  rmm::device_uvector<float> queries_d(n_queries * dim, stream);
  raft::copy(queries_d.data(), host_queries.data(), n_queries * dim, stream);
  rmm::device_uvector<uint32_t> neighbors_d(n_queries * k, stream);
  rmm::device_uvector<float> distances_d(n_queries * k, stream);
  rmm::device_uvector<uint32_t> filter_d(words.size(), stream);
  raft::copy(filter_d.data(), words.data(), words.size(), stream);
  auto queries_tensor   = make_device_matrix_tensor(queries_d.data(), n_queries, dim);
  auto neighbors_tensor = make_device_matrix_tensor(neighbors_d.data(), n_queries, k);
  auto distances_tensor = make_device_matrix_tensor(distances_d.data(), n_queries, k);
  auto filter_tensor =
    make_device_vector_tensor(filter_d.data(), static_cast<int64_t>(words.size()));
  cuvsFilter prefilter{.addr = (uintptr_t)&filter_tensor, .type = BITSET};

  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  EXPECT_EQ(search_params->two_hop_stone_gate, 0.0f);
  EXPECT_FALSE(search_params->two_hop_low_latency);
  EXPECT_EQ(search_params->min_k, 0u);
  search_params->algo             = MULTI_CTA;
  search_params->filter_expansion = CUVS_CAGRA_FILTER_PASSING_TWO_HOP;
  search_params->itopk_size       = 32;
  search_params->max_iterations   = 20;
  search_params->two_hop_bridges  = 8;
  auto run = [&](float gate) {
    search_params->two_hop_stone_gate = gate;
    return cuvsCagraSearch(
      res, search_params, index, &queries_tensor, &neighbors_tensor, &distances_tensor, prefilter);
  };
  auto search = [&](float gate) {
    EXPECT_EQ(run(gate), CUVS_SUCCESS) << "two_hop_stone_gate " << gate;
    std::vector<uint32_t> found(n_queries * k);
    raft::copy(found.data(), neighbors_d.data(), found.size(), stream);
    cuvsStreamSync(res);
    return found;
  };
  const auto with_stones    = search(4.0f);
  const auto without_stones = search(-1.0f);  // never: no stepping stones
  EXPECT_EQ(search(4.0f), with_stones);
  EXPECT_EQ(search(-1.0f), without_stones);
  EXPECT_NE(with_stones, without_stones);
  for (uint32_t row : with_stones) {
    EXPECT_TRUE(row == 0xffffffffu || (row < n_rows && ((words[row / 32] >> (row % 32)) & 1u)))
      << "returned row " << row;
  }
  EXPECT_NE(run(std::numeric_limits<float>::quiet_NaN()), CUVS_SUCCESS);

  // two_hop_low_latency reaches the search as well. With one query per launch and the automatic
  // max_iterations, the one thread block of itopk_size 32 becomes 9 (one per 1,024 rows) with fewer
  // iterations, which find other rows.
  search_params->max_queries    = 1;
  search_params->max_iterations = 0;
  const auto one_thread_block   = search(-1.0f);
  EXPECT_EQ(search(-1.0f), one_thread_block);
  search_params->two_hop_low_latency = true;
  const auto more_thread_blocks      = search(-1.0f);
  EXPECT_NE(more_thread_blocks, one_thread_block);
  for (uint32_t row : more_thread_blocks) {
    EXPECT_TRUE(row == 0xffffffffu || (row < n_rows && ((words[row / 32] >> (row % 32)) & 1u)))
      << "returned row " << row;
  }
  search_params->two_hop_low_latency = false;
  search_params->max_queries         = 0;

  // min_k reaches the search: the 200 columns of a query hold at least 100 unique rows that pass
  // the filter, and then the empty columns. A min_k above the number of columns is rejected. Every
  // 20th row passes from here on, since the first filter passes only about 100 rows.
  words.assign(words.size(), 0u);
  for (int64_t i = 0; i < n_rows; i += 20) {
    words[i / 32] |= 1u << (i % 32);
  }
  raft::copy(filter_d.data(), words.data(), words.size(), stream);
  constexpr int64_t n_columns = 200, least = 100;
  rmm::device_uvector<uint32_t> wide_neighbors_d(n_queries * n_columns, stream);
  rmm::device_uvector<float> wide_distances_d(n_queries * n_columns, stream);
  auto wide_neighbors = make_device_matrix_tensor(wide_neighbors_d.data(), n_queries, n_columns);
  auto wide_distances = make_device_matrix_tensor(wide_distances_d.data(), n_queries, n_columns);
  auto run_min_k      = [&](uint32_t min_k) {
    search_params->min_k = min_k;
    return cuvsCagraSearch(
      res, search_params, index, &queries_tensor, &wide_neighbors, &wide_distances, prefilter);
  };
  EXPECT_NE(run_min_k(n_columns + 1), CUVS_SUCCESS);
  ASSERT_EQ(run_min_k(least), CUVS_SUCCESS) << cuvsGetLastErrorText();
  std::vector<uint32_t> wide(n_queries * n_columns);
  raft::copy(wide.data(), wide_neighbors_d.data(), wide.size(), stream);
  cuvsStreamSync(res);
  for (int64_t q = 0; q < n_queries; q++) {
    std::set<uint32_t> found;
    int64_t n_found = 0;
    for (int64_t j = 0; j < n_columns; j++) {
      const uint32_t row = wide[q * n_columns + j];
      if (row == 0xffffffffu) { continue; }
      EXPECT_EQ(n_found, j) << "query " << q << " has an empty column before a row";
      n_found++;
      found.insert(row);
      EXPECT_TRUE(row < n_rows && ((words[row / 32] >> (row % 32)) & 1u)) << "returned row " << row;
    }
    EXPECT_EQ(static_cast<int64_t>(found.size()), n_found) << "query " << q;
    EXPECT_GE(n_found, least) << "query " << q;
  }
  free_tensor(wide_neighbors);
  free_tensor(wide_distances);

  free_tensor(queries_tensor);
  free_tensor(neighbors_tensor);
  free_tensor(distances_tensor);
  free_tensor(filter_tensor);
  cuvsCagraSearchParamsDestroy(search_params);
  cuvsDatasetDestroy(dataset_view);
  cuvsDatasetDestroy(padded_dataset_owner);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsCagraIndexDestroy(index);
  cuvsResourcesDestroy(res);
}

// cuvsCagraSearchParamsSetTraversal and cuvsCagraSearchParamsSetTraversalInt8:
// defaults, argument checks, and a search of an FP16 index that walks INT8
// codes.
TEST(CagraC, SearchInt8Traversal)
{
  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  cudaStream_t stream;
  ASSERT_EQ(cuvsStreamGet(res, &stream), CUVS_SUCCESS);

  // Row i is 0 except for the value i / 16 in dimension 0, and its code is i
  // times 1 / 16.
  constexpr int64_t n_rows = 64, dim = 8, n_queries = 2, k = 1;
  constexpr float scale = 1.0f / 16.0f;
  std::vector<half> rows(n_rows * dim, __float2half(0.0f));
  std::vector<int8_t> codes(n_rows * dim, 0);
  for (int64_t i = 0; i < n_rows; i++) {
    rows[i * dim]  = __float2half(i * scale);
    codes[i * dim] = static_cast<int8_t>(i);
  }
  std::vector<half> host_queries(n_queries * dim, __float2half(0.0f));
  host_queries[0]   = __float2half(5 * scale);
  host_queries[dim] = __float2half(40 * scale);

  rmm::device_uvector<half> rows_d(rows.size(), stream);
  rmm::device_uvector<int8_t> codes_d(codes.size(), stream);
  rmm::device_uvector<half> queries_d(host_queries.size(), stream);
  rmm::device_uvector<uint32_t> neighbors_d(n_queries * k, stream);
  rmm::device_uvector<float> distances_d(n_queries * k, stream);
  raft::copy(rows_d.data(), rows.data(), rows.size(), stream);
  raft::copy(codes_d.data(), codes.data(), codes.size(), stream);
  raft::copy(queries_d.data(), host_queries.data(), host_queries.size(), stream);
  auto rows_tensor      = make_device_matrix_tensor(rows_d.data(), n_rows, dim);
  auto queries_tensor   = make_device_matrix_tensor(queries_d.data(), n_queries, dim);
  auto neighbors_tensor = make_device_matrix_tensor(neighbors_d.data(), n_queries, k);
  auto distances_tensor = make_device_matrix_tensor(distances_d.data(), n_queries, k);

  cuvsCagraIndexParams_t build_params;
  ASSERT_EQ(cuvsCagraIndexParamsCreate(&build_params), CUVS_SUCCESS);
  set_small_dataset_build_params(build_params);
  cuvsDataset_t padded_dataset;
  // Rows of 8 FP16 values are 16 bytes wide, which is the row width that CAGRA search requires.
  ASSERT_EQ(cuvsDatasetMakePaddedView(res, &rows_tensor, &padded_dataset), CUVS_SUCCESS)
    << cuvsGetLastErrorText();
  cuvsCagraIndex_t index;
  ASSERT_EQ(cuvsCagraIndexCreate(&index), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, padded_dataset, index), CUVS_SUCCESS)
    << cuvsGetLastErrorText();

  cuvsCagraSearchParams_t params;
  ASSERT_EQ(cuvsCagraSearchParamsCreate(&params), CUVS_SUCCESS);
  EXPECT_EQ(params->traversal, (uint32_t)CUVS_CAGRA_TRAVERSAL_DATASET);
  EXPECT_EQ(params->traversal_data, (uintptr_t)0);
  EXPECT_EQ(params->traversal_scale, 1.0f);

  // Argument checks; a rejected call leaves the parameters unchanged.
  EXPECT_EQ(cuvsCagraSearchParamsSetTraversal(params, 4, codes_d.data(), dim, scale, nullptr),
            CUVS_ERROR);
  EXPECT_EQ(cuvsCagraSearchParamsSetTraversal(
              params, CUVS_CAGRA_TRAVERSAL_INT8, nullptr, dim, scale, nullptr),
            CUVS_ERROR);
  EXPECT_EQ(cuvsCagraSearchParamsSetTraversalInt8(params, 2, nullptr), CUVS_ERROR);
  const float* dim_scales = distances_d.data();  // only the address is used here
  EXPECT_EQ(cuvsCagraSearchParamsSetTraversalInt8(params, 0, dim_scales), CUVS_ERROR);
  EXPECT_EQ(params->traversal, (uint32_t)CUVS_CAGRA_TRAVERSAL_DATASET);
  EXPECT_EQ(params->traversal_dim_scales, (uintptr_t)0);

  // Another kind clears the INT8 options.
  ASSERT_EQ(cuvsCagraSearchParamsSetTraversalInt8(
              params, CUVS_CAGRA_TRAVERSAL_INT8_CONSTANT_NORM, dim_scales),
            CUVS_SUCCESS);
  EXPECT_EQ(params->traversal_dim_scales, (uintptr_t)dim_scales);
  ASSERT_EQ(cuvsCagraSearchParamsSetTraversal(
              params, CUVS_CAGRA_TRAVERSAL_DATASET, nullptr, 0, 1.0f, nullptr),
            CUVS_SUCCESS);
  EXPECT_EQ(params->traversal_flags, 0u);
  EXPECT_EQ(params->traversal_dim_scales, (uintptr_t)0);

  // The codes are doubled by the scale, so the distances show that they are
  // read: query 0 is 5 / 16, between rows 2 and 3 of the codes, and query 1 is
  // 40 / 16, row 20.
  ASSERT_EQ(cuvsCagraSearchParamsSetTraversal(
              params, CUVS_CAGRA_TRAVERSAL_INT8, codes_d.data(), dim, 2 * scale, nullptr),
            CUVS_SUCCESS);
  cuvsFilter no_filter{.addr = 0, .type = NO_FILTER};
  ASSERT_EQ(cuvsCagraSearch(
              res, params, index, &queries_tensor, &neighbors_tensor, &distances_tensor, no_filter),
            CUVS_SUCCESS)
    << cuvsGetLastErrorText();
  std::vector<uint32_t> neighbors_h(n_queries * k);
  std::vector<float> distances_h(n_queries * k);
  raft::copy(neighbors_h.data(), neighbors_d.data(), neighbors_h.size(), stream);
  raft::copy(distances_h.data(), distances_d.data(), distances_h.size(), stream);
  ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
  EXPECT_TRUE(neighbors_h[0] == 2 || neighbors_h[0] == 3) << neighbors_h[0];
  EXPECT_NEAR(distances_h[0], scale * scale, 1e-4);
  EXPECT_EQ(neighbors_h[1], 20u);
  EXPECT_NEAR(distances_h[1], 0.0f, 1e-4);

  free_tensor(rows_tensor);
  free_tensor(queries_tensor);
  free_tensor(neighbors_tensor);
  free_tensor(distances_tensor);
  cuvsCagraSearchParamsDestroy(params);
  cuvsCagraIndexDestroy(index);
  cuvsDatasetDestroy(padded_dataset);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsResourcesDestroy(res);
}

TEST(CagraC, BuildMergeSearch)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  float dataset[7][2] = {{0.74021935f, 0.92099380f},
                         {0.03902049f, 0.96896291f},
                         {0.92514056f, 0.44635010f},
                         {0.12345678f, 0.87654321f},
                         {0.50112233f, 0.33221100f},
                         {0.66731918f, 0.10993068f},
                         {0.77777777f, 0.88888888f}};

  float* main_data_ptr       = &dataset[0][0];
  float* additional_data_ptr = &dataset[4][0];
  float* query_data_ptr      = &dataset[6][0];

  rmm::device_uvector<float> main_d(8, stream);
  rmm::device_uvector<float> additional_d(6, stream);
  rmm::device_uvector<float> queries_d(2, stream);
  raft::copy(main_d.data(), main_data_ptr, 8, stream);
  raft::copy(additional_d.data(), additional_data_ptr, 6, stream);
  raft::copy(queries_d.data(), query_data_ptr, 2, stream);

  DLManagedTensor main_dataset_tensor;
  int64_t main_shape[2]                            = {4, 2};
  main_dataset_tensor.dl_tensor.data               = main_d.data();
  main_dataset_tensor.dl_tensor.device.device_type = kDLCUDA;
  main_dataset_tensor.dl_tensor.device.device_id   = 0;
  main_dataset_tensor.dl_tensor.ndim               = 2;
  main_dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  main_dataset_tensor.dl_tensor.dtype.bits         = 32;
  main_dataset_tensor.dl_tensor.dtype.lanes        = 1;
  main_dataset_tensor.dl_tensor.shape              = main_shape;
  main_dataset_tensor.dl_tensor.strides            = nullptr;

  DLManagedTensor additional_dataset_tensor = main_dataset_tensor;
  int64_t additional_shape[2]               = {3, 2};
  additional_dataset_tensor.dl_tensor.data  = additional_d.data();
  additional_dataset_tensor.dl_tensor.shape = additional_shape;

  DLManagedTensor query_tensor = main_dataset_tensor;
  int64_t query_shape[2]       = {1, 2};
  query_tensor.dl_tensor.data  = queries_d.data();
  query_tensor.dl_tensor.shape = query_shape;

  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);
  cuvsCagraIndex_t index_main, index_add;
  cuvsCagraIndexCreate(&index_main);
  cuvsCagraIndexCreate(&index_add);
  cuvsDataset_t main_dataset_view;
  cuvsDataset_t additional_dataset_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &main_dataset_tensor, &main_dataset_view),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsDatasetMakeStandardView(
              res, &additional_dataset_tensor, &additional_dataset_view),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, main_dataset_view, index_main),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(
              res, build_params, additional_dataset_view, index_add),
            CUVS_SUCCESS);
  EXPECT_EQ(cuvsCagraUpdateDataset(res, main_dataset_view, index_main), CUVS_ERROR);

  cuvsCagraIndex_t index_merged;
  cuvsCagraIndexCreate(&index_merged);

  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = 0;

  cuvsCagraIndex_t index_array[2] = {index_main, index_add};
  cuvsDataset_t merged_dataset;
  ASSERT_EQ(cuvsDatasetCreate(&merged_dataset), CUVS_SUCCESS);
  cuvsCagraMergeParams_t merge_params;
  ASSERT_EQ(cuvsCagraMergeParamsCreate(&merge_params), CUVS_SUCCESS);
  EXPECT_EQ(merge_params->algo, CUVS_CAGRA_MERGE_AUTO);
  merge_params->algo = CUVS_CAGRA_MERGE_REBUILD;
  ASSERT_EQ(cuvsCagraMergeWithParams(
              res, build_params, merge_params, index_array, 2, filter, merged_dataset, index_merged),
            CUVS_SUCCESS);
  {
    cuvsDatasetMemType_t mem_type{};
    cuvsDatasetLayout_t layout{};
    ASSERT_EQ(cuvsDatasetGetMemType(merged_dataset, &mem_type), CUVS_SUCCESS);
    ASSERT_EQ(cuvsDatasetGetLayout(merged_dataset, &layout), CUVS_SUCCESS);
    EXPECT_EQ(layout, CUVS_DATASET_LAYOUT_STANDARD);
    EXPECT_EQ(mem_type, CUVS_DATASET_MEM_TYPE_DEVICE);
  }

  // Merge of standard-layout device inputs yields a standard index. Under the explicit C API
  // contract, attach a padded dataset before calling search.
  rmm::device_uvector<float> merged_d(14, stream);
  raft::copy(merged_d.data(), main_d.data(), main_d.size(), stream);
  raft::copy(merged_d.data() + main_d.size(), additional_d.data(), additional_d.size(), stream);

  DLManagedTensor merged_dataset_tensor;
  int64_t merged_shape[2]                            = {7, 2};
  merged_dataset_tensor.dl_tensor.data               = merged_d.data();
  merged_dataset_tensor.dl_tensor.device.device_type = kDLCUDA;
  merged_dataset_tensor.dl_tensor.device.device_id   = 0;
  merged_dataset_tensor.dl_tensor.ndim               = 2;
  merged_dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  merged_dataset_tensor.dl_tensor.dtype.bits         = 32;
  merged_dataset_tensor.dl_tensor.dtype.lanes        = 1;
  merged_dataset_tensor.dl_tensor.shape              = merged_shape;
  merged_dataset_tensor.dl_tensor.strides            = nullptr;

  cuvsDataset_t padded_dataset_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &merged_dataset_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &padded_dataset_owner),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset_owner, index_merged), CUVS_SUCCESS);

  int64_t merged_dim = -1;
  ASSERT_EQ(cuvsCagraIndexGetDims(index_merged, &merged_dim), CUVS_SUCCESS);
  EXPECT_EQ(merged_dim, 2);

  DLManagedTensor neighbors_tensor, distances_tensor;
  rmm::device_uvector<int64_t> neighbors_d(1, stream);
  rmm::device_uvector<float> distances_d(1, stream);
  int64_t neighbors_shape[2]             = {1, 1};
  int64_t distances_shape[2]             = {1, 1};
  neighbors_tensor.dl_tensor.data        = neighbors_d.data();
  neighbors_tensor.dl_tensor.device      = main_dataset_tensor.dl_tensor.device;
  neighbors_tensor.dl_tensor.ndim        = 2;
  neighbors_tensor.dl_tensor.dtype.code  = kDLInt;
  neighbors_tensor.dl_tensor.dtype.bits  = 64;
  neighbors_tensor.dl_tensor.dtype.lanes = 1;
  neighbors_tensor.dl_tensor.shape       = neighbors_shape;
  neighbors_tensor.dl_tensor.strides     = nullptr;
  distances_tensor.dl_tensor.data        = distances_d.data();
  distances_tensor.dl_tensor.device      = main_dataset_tensor.dl_tensor.device;
  distances_tensor.dl_tensor.ndim        = 2;
  distances_tensor.dl_tensor.dtype.code  = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits  = 32;
  distances_tensor.dl_tensor.dtype.lanes = 1;
  distances_tensor.dl_tensor.shape       = distances_shape;
  distances_tensor.dl_tensor.strides     = nullptr;

  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  (*search_params).itopk_size = 1;

  ASSERT_EQ(cuvsCagraSearch(res,
                            search_params,
                            index_merged,
                            &query_tensor,
                            &neighbors_tensor,
                            &distances_tensor,
                            filter),
            CUVS_SUCCESS);

  int64_t neighbor_host = -1;
  float distance_host   = 1.0f;
  raft::copy(&neighbor_host, neighbors_d.data(), 1, stream);
  raft::copy(&distance_host, distances_d.data(), 1, stream);
  cudaStreamSynchronize(stream);

  EXPECT_EQ(neighbor_host, 6);
  EXPECT_NEAR(distance_host, 0.0f, 1e-6);

  cuvsCagraSearchParamsDestroy(search_params);
  cuvsCagraMergeParamsDestroy(merge_params);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsCagraIndexDestroy(index_merged);
  cuvsCagraIndexDestroy(index_add);
  cuvsCagraIndexDestroy(index_main);
  cuvsDatasetDestroy(padded_dataset_owner);
  cuvsDatasetDestroy(additional_dataset_view);
  cuvsDatasetDestroy(main_dataset_view);
  cuvsDatasetDestroy(merged_dataset);
  cuvsResourcesDestroy(res);
}

TEST(CagraC, BuildSearchACEMemory)
{
  // create cuvsResources_t
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  // create dataset DLTensor
  DLManagedTensor dataset_tensor;
  dataset_tensor.dl_tensor.data               = dataset;
  dataset_tensor.dl_tensor.device.device_type = kDLCPU;
  dataset_tensor.dl_tensor.ndim               = 2;
  dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  dataset_tensor.dl_tensor.dtype.bits         = 32;
  dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t dataset_shape[2]                    = {4, 2};
  dataset_tensor.dl_tensor.shape              = dataset_shape;
  dataset_tensor.dl_tensor.strides            = nullptr;

  // create index
  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);

  // build index with ACE memory mode
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  build_params->build_algo = ACE;

  cuvsAceParams_t ace_params;
  cuvsAceParamsCreate(&ace_params);
  ace_params->npartitions = 2;
  ace_params->ef_construction = 120;
  ace_params->use_disk = false;

  build_params->graph_build_params = ace_params;
  cuvsDataset_t dataset_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &dataset_tensor, &dataset_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, dataset_view, index), CUVS_SUCCESS);

  // Host build yields a host index. Attach a caller-provided device padded dataset
  // to produce a search-ready device padded index.
  rmm::device_uvector<float> dataset_d(4 * 2, stream);
  raft::copy(dataset_d.data(), (float*)dataset, 4 * 2, stream);
  DLManagedTensor device_dataset_tensor = dataset_tensor;
  device_dataset_tensor.dl_tensor.data               = dataset_d.data();
  device_dataset_tensor.dl_tensor.device.device_type = kDLCUDA;
  device_dataset_tensor.dl_tensor.device.device_id   = 0;
  cuvsDataset_t padded_dataset_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &device_dataset_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &padded_dataset_owner),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset_owner, index), CUVS_SUCCESS);

  // create queries DLTensor
  rmm::device_uvector<float> queries_d(4 * 2, stream);
  raft::copy(queries_d.data(), (float*)queries, 4 * 2, stream);

  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {4, 2};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  // create neighbors DLTensor
  rmm::device_uvector<uint32_t> neighbors_d(4, stream);

  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLUInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 32;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t neighbors_shape[2]                    = {4, 1};
  neighbors_tensor.dl_tensor.shape              = neighbors_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  // create distances DLTensor
  rmm::device_uvector<float> distances_d(4, stream);

  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t distances_shape[2]                    = {4, 1};
  distances_tensor.dl_tensor.shape              = distances_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = (uintptr_t)NULL;

  // search index
  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  ASSERT_EQ(cuvsCagraSearch(
              res, search_params, index, &queries_tensor, &neighbors_tensor, &distances_tensor, filter),
            CUVS_SUCCESS);

  // verify output
  ASSERT_TRUE(
    cuvs::devArrMatchHost(neighbors_exp, neighbors_d.data(), 4, cuvs::Compare<uint32_t>()));
  ASSERT_TRUE(cuvs::devArrMatchHost(
    distances_exp, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));

  // de-allocate index and res
  cuvsCagraSearchParamsDestroy(search_params);
  cuvsDatasetDestroy(dataset_view);
  cuvsDatasetDestroy(padded_dataset_owner);
  cuvsCagraIndexParamsDestroy(build_params);
  cuvsCagraIndexDestroy(index);
  cuvsResourcesDestroy(res);
}

TEST(CagraC, BuildSearchACEDisk)
{
  // create cuvsResources_t
  cuvsResources_t res;
  cuvsResourcesCreate(&res);

  // create dataset DLTensor
  DLManagedTensor dataset_tensor;
  dataset_tensor.dl_tensor.data               = dataset;
  dataset_tensor.dl_tensor.device.device_type = kDLCPU;
  dataset_tensor.dl_tensor.ndim               = 2;
  dataset_tensor.dl_tensor.dtype.code         = kDLFloat;
  dataset_tensor.dl_tensor.dtype.bits         = 32;
  dataset_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t dataset_shape[2]                    = {4, 2};
  dataset_tensor.dl_tensor.shape              = dataset_shape;
  dataset_tensor.dl_tensor.strides            = nullptr;

  // create index
  cuvsCagraIndex_t index;
  cuvsCagraIndexCreate(&index);

  // build index with ACE memory mode
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  build_params->build_algo = ACE;

  cuvsAceParams_t ace_params;
  cuvsAceParamsCreate(&ace_params);
  ace_params->npartitions = 2;
  ace_params->ef_construction = 120;
  ace_params->use_disk = true;
  ace_params->build_dir = strdup("/tmp/cagra_ace_test_disk");

  build_params->graph_build_params = ace_params;
  cuvsDataset_t dataset_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &dataset_tensor, &dataset_view), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, build_params, dataset_view, index), CUVS_SUCCESS);

  // Convert CAGRA index to HNSW (automatically serializes to disk for ACE)
  cuvsHnswIndex_t hnsw_index_ser;
  cuvsHnswIndexCreate(&hnsw_index_ser);
  cuvsHnswIndexParams_t hnsw_params;
  cuvsHnswIndexParamsCreate(&hnsw_params);

  cuvsHnswFromCagra(res, hnsw_params, index, hnsw_index_ser);
  ASSERT_NE(hnsw_index_ser->addr, 0);
  cuvsHnswIndexDestroy(hnsw_index_ser);

  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries;
  queries_tensor.dl_tensor.device.device_type = kDLCPU;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {4, 2};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  // create neighbors DLTensor
  std::vector<uint64_t> neighbors(4);

  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCPU;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLUInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 64;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t neighbors_shape[2]                    = {4, 1};
  neighbors_tensor.dl_tensor.shape              = neighbors_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  // create distances DLTensor
  std::vector<float> distances(4);

  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances.data();
  distances_tensor.dl_tensor.device.device_type = kDLCPU;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t distances_shape[2]                    = {4, 1};
  distances_tensor.dl_tensor.shape              = distances_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  // Deserialize the HNSW index from disk for search
  cuvsHnswIndex_t hnsw_index;
  cuvsHnswIndexCreate(&hnsw_index);
  hnsw_index->dtype = index->dtype;

  // Use the actual dimension from the dataset
  int dim = dataset_tensor.dl_tensor.shape[1];
  cuvsHnswDeserialize(res, hnsw_params, "/tmp/cagra_ace_test_disk/hnsw_index.bin", dim, L2Expanded, hnsw_index);
  ASSERT_NE(hnsw_index->addr, 0);

  // Search the HNSW index
  cuvsHnswSearchParams_t search_params;
  cuvsHnswSearchParamsCreate(&search_params);
  cuvsHnswSearch(
    res, search_params, hnsw_index, &queries_tensor, &neighbors_tensor, &distances_tensor);

  // Verify output
  ASSERT_TRUE(cuvs::hostVecMatch(neighbors_exp_disk, neighbors, cuvs::Compare<uint64_t>()));
  ASSERT_TRUE(cuvs::hostVecMatch(distances_exp_disk, distances, cuvs::CompareApprox<float>(0.001f)));

  cuvsCagraIndexParamsDestroy(build_params);
  cuvsDatasetDestroy(dataset_view);
  cuvsCagraIndexDestroy(index);
  cuvsHnswSearchParamsDestroy(search_params);
  cuvsHnswIndexParamsDestroy(hnsw_params);
  cuvsHnswIndexDestroy(hnsw_index);
  cuvsResourcesDestroy(res);
}

TEST(CagraC, SerializeHostStandardAllDtypes) {
  auto round_trip = [](auto type_tag, DLDataType dtype, const char *suffix) {
    using T = decltype(type_tag);
    cuvsResources_t res;
    ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);

    std::array<T, 8> values{};
    for (std::size_t i = 0; i < values.size(); ++i) {
      if constexpr (std::is_same_v<T, half>) {
        values[i] = __float2half(static_cast<float>(i));
      } else {
        values[i] = static_cast<T>(i);
      }
    }
    int64_t shape[2] = {4, 2};
    DLManagedTensor tensor{};
    tensor.dl_tensor.data = values.data();
    tensor.dl_tensor.device.device_type = kDLCPU;
    tensor.dl_tensor.ndim = 2;
    tensor.dl_tensor.dtype = dtype;
    tensor.dl_tensor.shape = shape;

    cuvsDataset_t dataset_view;
    ASSERT_EQ(cuvsDatasetMakeStandardView(res, &tensor, &dataset_view),
              CUVS_SUCCESS);
    cuvsCagraIndexParams_t params;
    ASSERT_EQ(cuvsCagraIndexParamsCreate(&params), CUVS_SUCCESS);
    set_small_dataset_build_params(params);
    cuvsCagraIndex_t index;
    ASSERT_EQ(cuvsCagraIndexCreate(&index), CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraBuild(res, params, dataset_view, index), CUVS_SUCCESS);

    auto path = "/tmp/cuvs-cagra-host-standard-" + std::string(suffix) + "-" +
                std::to_string(getpid()) + ".bin";
    ASSERT_EQ(cuvsCagraSerializeGraphAndDataset(res, path.c_str(), index),
              CUVS_SUCCESS);

    cuvsCagraIndex_t loaded;
    ASSERT_EQ(cuvsCagraIndexCreate(&loaded), CUVS_SUCCESS);
    cuvsDataset_t loaded_dataset = nullptr;
    ASSERT_EQ(cuvsCagraDeserializeGraphAndDataset(res, path.c_str(), loaded,
                                                  &loaded_dataset),
              CUVS_SUCCESS)
      << cuvsGetLastErrorText();
    ASSERT_NE(loaded_dataset, nullptr);
    {
      DLDataType loaded_dtype{};
      cuvsDatasetMemType_t mem_type{};
      cuvsDatasetLayout_t layout{};
      ASSERT_EQ(cuvsDatasetGetDtype(loaded_dataset, &loaded_dtype), CUVS_SUCCESS);
      ASSERT_EQ(cuvsDatasetGetMemType(loaded_dataset, &mem_type), CUVS_SUCCESS);
      ASSERT_EQ(cuvsDatasetGetLayout(loaded_dataset, &layout), CUVS_SUCCESS);
      EXPECT_EQ(loaded_dtype.code, dtype.code);
      EXPECT_EQ(loaded_dtype.bits, dtype.bits);
      EXPECT_EQ(loaded_dtype.lanes, 1);
      EXPECT_EQ(mem_type, CUVS_DATASET_MEM_TYPE_HOST);
      EXPECT_EQ(layout, CUVS_DATASET_LAYOUT_STANDARD);
    }
    int64_t size = 0;
    int64_t dim = 0;
    EXPECT_EQ(cuvsCagraIndexGetSize(loaded, &size), CUVS_SUCCESS);
    EXPECT_EQ(cuvsCagraIndexGetDims(loaded, &dim), CUVS_SUCCESS);
    EXPECT_EQ(size, 4);
    EXPECT_EQ(dim, 2);

    // The index is non-owning: both objects are independently destroyable.
    cuvsCagraIndexDestroy(loaded);
    cuvsDatasetDestroy(loaded_dataset);
    cuvsCagraIndexDestroy(index);
    cuvsCagraIndexParamsDestroy(params);
    cuvsDatasetDestroy(dataset_view);
    cuvsResourcesDestroy(res);
    std::filesystem::remove(path);
  };

  round_trip(float{}, {kDLFloat, 32, 1}, "f32");
  round_trip(half{}, {kDLFloat, 16, 1}, "f16");
  round_trip(int8_t{}, {kDLInt, 8, 1}, "i8");
  round_trip(uint8_t{}, {kDLUInt, 8, 1}, "u8");
}

TEST(CagraC, ExplicitSerializationSemantics) {
  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  cudaStream_t stream;
  ASSERT_EQ(cuvsStreamGet(res, &stream), CUVS_SUCCESS);

  int64_t dataset_shape[2] = {4, 2};
  DLManagedTensor host_tensor{};
  host_tensor.dl_tensor.data = dataset;
  host_tensor.dl_tensor.device.device_type = kDLCPU;
  host_tensor.dl_tensor.ndim = 2;
  host_tensor.dl_tensor.dtype = {kDLFloat, 32, 1};
  host_tensor.dl_tensor.shape = dataset_shape;

  cuvsDataset_t host_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &host_tensor, &host_view),
            CUVS_SUCCESS);
  cuvsCagraIndexParams_t params;
  ASSERT_EQ(cuvsCagraIndexParamsCreate(&params), CUVS_SUCCESS);
  set_small_dataset_build_params(params);
  cuvsCagraIndex_t source;
  ASSERT_EQ(cuvsCagraIndexCreate(&source), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraBuild(res, params, host_view, source), CUVS_SUCCESS);

  auto prefix = "/tmp/cuvs-cagra-explicit-" + std::to_string(getpid());
  auto full_path = prefix + "-full.bin";
  auto graph_path = prefix + "-graph.bin";
  ASSERT_EQ(cuvsCagraSerializeGraphAndDataset(res, full_path.c_str(), source),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraSerializeGraph(res, graph_path.c_str(), source),
            CUVS_SUCCESS);

  auto expect_search = [&](cuvsCagraIndex_t index) {
    rmm::device_uvector<float> queries_d(8, stream);
    raft::copy(queries_d.data(), reinterpret_cast<float *>(queries), 8, stream);
    int64_t queries_shape[2] = {4, 2};
    DLManagedTensor queries_tensor{};
    queries_tensor.dl_tensor.data = queries_d.data();
    queries_tensor.dl_tensor.device.device_type = kDLCUDA;
    queries_tensor.dl_tensor.ndim = 2;
    queries_tensor.dl_tensor.dtype = {kDLFloat, 32, 1};
    queries_tensor.dl_tensor.shape = queries_shape;

    rmm::device_uvector<uint32_t> neighbors_d(4, stream);
    int64_t result_shape[2] = {4, 1};
    DLManagedTensor neighbors_tensor{};
    neighbors_tensor.dl_tensor.data = neighbors_d.data();
    neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
    neighbors_tensor.dl_tensor.ndim = 2;
    neighbors_tensor.dl_tensor.dtype = {kDLUInt, 32, 1};
    neighbors_tensor.dl_tensor.shape = result_shape;

    rmm::device_uvector<float> distances_d(4, stream);
    DLManagedTensor distances_tensor{};
    distances_tensor.dl_tensor.data = distances_d.data();
    distances_tensor.dl_tensor.device.device_type = kDLCUDA;
    distances_tensor.dl_tensor.ndim = 2;
    distances_tensor.dl_tensor.dtype = {kDLFloat, 32, 1};
    distances_tensor.dl_tensor.shape = result_shape;

    cuvsCagraSearchParams_t search_params;
    ASSERT_EQ(cuvsCagraSearchParamsCreate(&search_params), CUVS_SUCCESS);
    cuvsFilter no_filter{0, NO_FILTER};
    ASSERT_EQ(cuvsCagraSearch(res, search_params, index, &queries_tensor,
                              &neighbors_tensor, &distances_tensor, no_filter),
              CUVS_SUCCESS);
    EXPECT_TRUE(cuvs::devArrMatchHost(neighbors_exp, neighbors_d.data(), 4,
                                      cuvs::Compare<uint32_t>()));
    cuvsCagraSearchParamsDestroy(search_params);
  };

  cuvsCagraIndex_t loaded;
  ASSERT_EQ(cuvsCagraIndexCreate(&loaded), CUVS_SUCCESS);
  cuvsDataset_t loaded_dataset = nullptr;
  ASSERT_EQ(cuvsCagraDeserializeGraphAndDataset(res, full_path.c_str(), loaded,
                                                &loaded_dataset),
            CUVS_SUCCESS)
    << cuvsGetLastErrorText();
  ASSERT_NE(loaded_dataset, nullptr);
  {
    cuvsDatasetMemType_t mem_type{};
    cuvsDatasetLayout_t layout{};
    ASSERT_EQ(cuvsDatasetGetMemType(loaded_dataset, &mem_type), CUVS_SUCCESS);
    ASSERT_EQ(cuvsDatasetGetLayout(loaded_dataset, &layout), CUVS_SUCCESS);
    EXPECT_EQ(mem_type, CUVS_DATASET_MEM_TYPE_HOST);
    EXPECT_EQ(layout, CUVS_DATASET_LAYOUT_STANDARD);
  }

  // Dataset-requiring failures leave a populated destination and output
  // unchanged.
  auto loaded_addr = loaded->addr;
  cuvsDataset_t no_dataset = nullptr;
  EXPECT_EQ(cuvsCagraDeserializeGraphAndDataset(res, graph_path.c_str(), loaded,
                                                &no_dataset),
            CUVS_ERROR);
  EXPECT_EQ(loaded->addr, loaded_addr);
  EXPECT_EQ(no_dataset, nullptr);
  EXPECT_EQ(cuvsCagraDeserializeGraphAndDataset(res, full_path.c_str(), loaded,
                                                nullptr),
            CUVS_ERROR);
  EXPECT_EQ(loaded->addr, loaded_addr);
  auto populated_output = loaded_dataset;
  EXPECT_EQ(cuvsCagraDeserializeGraphAndDataset(res, full_path.c_str(), loaded,
                                                &populated_output),
            CUVS_ERROR);
  EXPECT_EQ(populated_output, loaded_dataset);
  EXPECT_EQ(loaded->addr, loaded_addr);

  auto truncated_path = prefix + "-truncated.bin";
  auto truncated_payload_path = prefix + "-truncated-payload.bin";
  auto bad_dtype_path = prefix + "-bad-dtype.bin";
  auto bad_kind_path = prefix + "-bad-kind.bin";
  std::filesystem::copy_file(full_path, truncated_payload_path);
  auto const full_size = std::filesystem::file_size(truncated_payload_path);
  std::filesystem::resize_file(truncated_payload_path, full_size - 1);
  {
    std::ofstream truncated(truncated_path, std::ios::binary);
    truncated.write("xx", 2);
    std::ofstream bad_dtype(bad_dtype_path, std::ios::binary);
    char unsupported_dtype[4] = {'<', 'i', '2', '\0'};
    bad_dtype.write(unsupported_dtype, 4);

    std::filesystem::copy_file(full_path, bad_kind_path);
    std::fstream bad_kind(
      bad_kind_path, std::ios::in | std::ios::out | std::ios::binary);
    raft::resources parse_res;
    bad_kind.seekg(4);
    static_cast<void>(raft::deserialize_scalar<int>(parse_res, bad_kind));
    auto const kind_position = bad_kind.tellg();
    uint32_t unsupported_kind = 99;
    bad_kind.seekp(kind_position);
    raft::serialize_scalar(parse_res, bad_kind, unsupported_kind);
  }
  EXPECT_EQ(cuvsCagraDeserializeGraph(res, truncated_path.c_str(), loaded),
            CUVS_ERROR);
  EXPECT_EQ(loaded->addr, loaded_addr);
  EXPECT_EQ(cuvsCagraDeserializeGraph(res, truncated_payload_path.c_str(), loaded),
            CUVS_ERROR);
  EXPECT_EQ(loaded->addr, loaded_addr);
  EXPECT_EQ(cuvsCagraDeserializeGraph(res, bad_dtype_path.c_str(), loaded),
            CUVS_ERROR);
  EXPECT_EQ(loaded->addr, loaded_addr);
  EXPECT_EQ(cuvsCagraDeserializeGraph(res, bad_kind_path.c_str(), loaded),
            CUVS_ERROR);
  EXPECT_EQ(loaded->addr, loaded_addr);

  // Graph-only mode also accepts a graph-and-dataset file and discards its
  // payload safely.
  cuvsCagraIndex_t graph_from_full;
  ASSERT_EQ(cuvsCagraIndexCreate(&graph_from_full), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraDeserializeGraph(res, full_path.c_str(), graph_from_full),
            CUVS_SUCCESS);
  auto sentinel_path = prefix + "-sentinel.bin";
  {
    std::ofstream sentinel(sentinel_path, std::ios::binary);
    sentinel << "sentinel";
  }
  EXPECT_EQ(cuvsCagraSerializeGraphAndDataset(res, sentinel_path.c_str(),
                                              graph_from_full),
            CUVS_ERROR);
  std::ifstream sentinel(sentinel_path, std::ios::binary);
  std::string sentinel_contents;
  sentinel >> sentinel_contents;
  EXPECT_EQ(sentinel_contents, "sentinel");

  // A graph-only file becomes search-ready after attaching a caller-owned
  // padded dataset.
  cuvsCagraIndex_t graph_only;
  ASSERT_EQ(cuvsCagraIndexCreate(&graph_only), CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraDeserializeGraph(res, graph_path.c_str(), graph_only),
            CUVS_SUCCESS);
  rmm::device_uvector<float> device_dataset(8, stream);
  raft::copy(device_dataset.data(), reinterpret_cast<float *>(dataset), 8,
             stream);
  DLManagedTensor device_tensor = host_tensor;
  device_tensor.dl_tensor.data = device_dataset.data();
  device_tensor.dl_tensor.device.device_type = kDLCUDA;
  cuvsDataset_t external_owner;
  ASSERT_EQ(cuvsDatasetMakePadded(
              res, &device_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &external_owner),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, external_owner, loaded), CUVS_SUCCESS);
  expect_search(loaded);

  ASSERT_EQ(cuvsCagraUpdateDataset(res, external_owner, graph_only),
            CUVS_SUCCESS);
  expect_search(graph_only);

  cuvsCagraIndexDestroy(graph_only);
  cuvsDatasetDestroy(external_owner);
  cuvsCagraIndexDestroy(graph_from_full);
  cuvsCagraIndexDestroy(loaded);
  cuvsDatasetDestroy(loaded_dataset);
  cuvsCagraIndexDestroy(source);
  cuvsCagraIndexParamsDestroy(params);
  cuvsDatasetDestroy(host_view);
  cuvsResourcesDestroy(res);
  std::filesystem::remove(full_path);
  std::filesystem::remove(graph_path);
  std::filesystem::remove(truncated_path);
  std::filesystem::remove(truncated_payload_path);
  std::filesystem::remove(bad_dtype_path);
  std::filesystem::remove(sentinel_path);
  std::filesystem::remove(bad_kind_path);
}

// With an expected_pass_rate the build chooses the degrees that are at their defaults and keeps the
// others. The index keeps the rate when a dataset is attached, and so do its files.
TEST(CagraC, ExpectedPassRate)
{
  using cuvs::neighbors::cagra::detail::graph_degree_for_pass_rate;
  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);

  constexpr int64_t n_rows = 1000, dim = 8;
  std::mt19937 gen(1234);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> rows(n_rows * dim);
  for (auto& x : rows) {
    x = uniform(gen);
  }
  int64_t shape[2] = {n_rows, dim};
  DLManagedTensor tensor{};
  tensor.dl_tensor.data               = rows.data();
  tensor.dl_tensor.device.device_type = kDLCPU;
  tensor.dl_tensor.ndim               = 2;
  tensor.dl_tensor.dtype              = {kDLFloat, 32, 1};
  tensor.dl_tensor.shape              = shape;
  cuvsDataset_t host_view;
  ASSERT_EQ(cuvsDatasetMakeStandardView(res, &tensor, &host_view), CUVS_SUCCESS);

  cuvsCagraIndexParams_t params;
  ASSERT_EQ(cuvsCagraIndexParamsCreate(&params), CUVS_SUCCESS);
  EXPECT_EQ(params->expected_pass_rate, 0.0f);
  const size_t default_degree = params->graph_degree;
  set_small_dataset_build_params(params);

  cuvsCagraIndex_t index;
  ASSERT_EQ(cuvsCagraIndexCreate(&index), CUVS_SUCCESS);
  auto build = [&](float rate, size_t graph_degree) {
    params->expected_pass_rate = rate;
    params->graph_degree       = graph_degree;
    return cuvsCagraBuild(res, params, host_view, index);
  };
  auto const prefix     = "/tmp/cuvs-cagra-pass-rate-" + std::to_string(getpid());
  auto const full_path  = prefix + "-full.bin";
  auto const graph_path = prefix + "-graph.bin";
  cuvsCagraIndex_t loaded;
  ASSERT_EQ(cuvsCagraIndexCreate(&loaded), CUVS_SUCCESS);
  auto expect_rate_in_files = [&](float rate) {
    ASSERT_EQ(cuvsCagraSerializeGraphAndDataset(res, full_path.c_str(), index), CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraSerializeGraph(res, graph_path.c_str(), index), CUVS_SUCCESS);
    cuvsDataset_t loaded_dataset = nullptr;
    ASSERT_EQ(cuvsCagraDeserializeGraphAndDataset(res, full_path.c_str(), loaded, &loaded_dataset),
              CUVS_SUCCESS)
      << cuvsGetLastErrorText();
    EXPECT_EQ(expected_pass_rate_of(loaded), rate);
    // The rate follows the dataset in the file, also for a reader that skips the dataset.
    for (auto const& path : {full_path, graph_path}) {
      ASSERT_EQ(cuvsCagraDeserializeGraph(res, path.c_str(), loaded), CUVS_SUCCESS)
        << cuvsGetLastErrorText();
      EXPECT_EQ(expected_pass_rate_of(loaded), rate) << path;
    }
    cuvsDatasetDestroy(loaded_dataset);
  };

  // No rate: the default degree.
  ASSERT_EQ(build(0.0f, default_degree), CUVS_SUCCESS) << cuvsGetLastErrorText();
  EXPECT_EQ(graph_degree_of(index), static_cast<int64_t>(default_degree));
  EXPECT_EQ(expected_pass_rate_of(index), 0.0f);
  expect_rate_in_files(0.0f);

  // A rate: the degree for it in place of the default one.
  for (float rate : {1.0f, 0.1f, 0.001f}) {
    ASSERT_EQ(build(rate, default_degree), CUVS_SUCCESS) << cuvsGetLastErrorText();
    EXPECT_EQ(graph_degree_of(index), static_cast<int64_t>(graph_degree_for_pass_rate(rate)))
      << "expected_pass_rate " << rate;
    EXPECT_EQ(expected_pass_rate_of(index), rate);
  }

  // A rate and a degree: the given degree. The index has the rate all the same.
  constexpr size_t given_degree = 20;
  ASSERT_EQ(build(0.1f, given_degree), CUVS_SUCCESS) << cuvsGetLastErrorText();
  EXPECT_EQ(graph_degree_of(index), static_cast<int64_t>(given_degree));
  EXPECT_EQ(expected_pass_rate_of(index), 0.1f);
  expect_rate_in_files(0.1f);

  cuvsDataset_t padded_dataset;
  ASSERT_EQ(cuvsDatasetMakePadded(res, &tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &padded_dataset),
            CUVS_SUCCESS);
  ASSERT_EQ(cuvsCagraUpdateDataset(res, padded_dataset, index), CUVS_SUCCESS);
  EXPECT_EQ(expected_pass_rate_of(index), 0.1f);
  expect_rate_in_files(0.1f);

  // Not a fraction of the rows: no index is built.
  for (float rate : {-0.1f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_EQ(build(rate, default_degree), CUVS_ERROR) << "expected_pass_rate " << rate;
  }

  cuvsCagraIndexDestroy(loaded);
  cuvsCagraIndexDestroy(index);
  cuvsCagraIndexParamsDestroy(params);
  cuvsDatasetDestroy(padded_dataset);
  cuvsDatasetDestroy(host_view);
  cuvsResourcesDestroy(res);
  std::filesystem::remove(full_path);
  std::filesystem::remove(graph_path);
}

// A merged index has the expected_pass_rate of the merge params, and the degree for it. Without
// one, it has the lowest rate of the inputs, if all have one, and the degree of the inputs.
TEST(CagraC, MergeExpectedPassRate)
{
  using cuvs::neighbors::cagra::detail::graph_degree_for_pass_rate;
  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  cudaStream_t stream;
  ASSERT_EQ(cuvsStreamGet(res, &stream), CUVS_SUCCESS);

  constexpr int64_t n_rows = 1000, dim = 8;
  std::mt19937 gen(1234);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> rows(2 * n_rows * dim);
  for (auto& x : rows) {
    x = uniform(gen);
  }
  rmm::device_uvector<float> rows_d(rows.size(), stream);
  raft::copy(rows_d.data(), rows.data(), rows.size(), stream);

  cuvsCagraIndexParams_t params;
  ASSERT_EQ(cuvsCagraIndexParamsCreate(&params), CUVS_SUCCESS);
  const auto default_degree = static_cast<int64_t>(params->graph_degree);
  set_small_dataset_build_params(params);

  DLManagedTensor tensors[2];
  cuvsDataset_t views[2];
  cuvsCagraIndex_t inputs[2];
  for (int i = 0; i < 2; i++) {
    tensors[i] = make_device_matrix_tensor(rows_d.data() + i * n_rows * dim, n_rows, dim);
    ASSERT_EQ(cuvsDatasetMakeStandardView(res, &tensors[i], &views[i]), CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraIndexCreate(&inputs[i]), CUVS_SUCCESS);
  }
  cuvsCagraMergeParams_t merge_params;
  ASSERT_EQ(cuvsCagraMergeParamsCreate(&merge_params), CUVS_SUCCESS);
  cuvsFilter no_filter{0, NO_FILTER};

  // The inputs have a given degree: Fastener, which AUTO prefers, adds only a few edges per row,
  // and so needs inputs whose degree is not far below that of the merged index.
  constexpr int64_t input_degree = 48;
  const int64_t degree_for_rate  = graph_degree_for_pass_rate(0.2f);
  ASSERT_NE(degree_for_rate, input_degree);
  struct rates {
    float of_params, of_inputs[2], expected;
    int64_t degree;
  };
  for (auto const& c : {rates{0.2f, {0.1f, 0.1f}, 0.2f, degree_for_rate},
                        rates{0.0f, {0.1f, 0.1f}, 0.1f, input_degree},
                        rates{0.0f, {0.1f, 0.2f}, 0.1f, input_degree},
                        rates{0.0f, {0.1f, 0.0f}, 0.0f, default_degree}}) {
    params->graph_degree = input_degree;
    for (int i = 0; i < 2; i++) {
      params->expected_pass_rate = c.of_inputs[i];
      ASSERT_EQ(cuvsCagraBuild(res, params, views[i], inputs[i]), CUVS_SUCCESS)
        << cuvsGetLastErrorText();
    }
    params->graph_degree       = default_degree;
    params->expected_pass_rate = c.of_params;
    for (auto algo : {CUVS_CAGRA_MERGE_AUTO, CUVS_CAGRA_MERGE_REBUILD}) {
      merge_params->algo = algo;
      cuvsDataset_t merged_dataset;
      ASSERT_EQ(cuvsDatasetCreate(&merged_dataset), CUVS_SUCCESS);
      cuvsCagraIndex_t merged;
      ASSERT_EQ(cuvsCagraIndexCreate(&merged), CUVS_SUCCESS);
      ASSERT_EQ(cuvsCagraMergeWithParams(
                  res, params, merge_params, inputs, 2, no_filter, merged_dataset, merged),
                CUVS_SUCCESS)
        << cuvsGetLastErrorText();
      EXPECT_EQ(expected_pass_rate_of(merged), c.expected) << "algo " << algo;
      EXPECT_EQ(graph_degree_of(merged), c.degree) << "algo " << algo;
      cuvsCagraIndexDestroy(merged);
      cuvsDatasetDestroy(merged_dataset);
    }
  }

  cuvsCagraMergeParamsDestroy(merge_params);
  cuvsCagraIndexParamsDestroy(params);
  for (int i = 0; i < 2; i++) {
    cuvsCagraIndexDestroy(inputs[i]);
    cuvsDatasetDestroy(views[i]);
    free_tensor(tensors[i]);
  }
  cuvsResourcesDestroy(res);
}

// The index in a file can have source indices beyond its number of rows, and the filter a bit for
// each of them. With as many columns as rows, a search with min_k scans: it returns every row that
// passes.
TEST(CagraC, MinKSourceIndicesBeyondTheRows)
{
  constexpr int64_t n_rows = 2000, dim = 16, degree = 16, n_queries = 32, n_columns = n_rows;
  std::mt19937 gen(1234);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> rows(n_rows * dim);
  for (auto& x : rows) {
    x = uniform(gen);
  }
  const auto path = "/tmp/cuvs-cagra-min-k-source-" + std::to_string(getpid()) + ".bin";
  {
    // C has no function that sets source indices. Row i is source row 3 * i. In this graph, each
    // row has only itself as a neighbor: a scan does not read it.
    raft::device_resources handle;
    auto rows_d = raft::make_device_matrix<float, int64_t>(handle, n_rows, dim);
    raft::copy(
      rows_d.data_handle(), rows.data(), rows.size(), raft::resource::get_cuda_stream(handle));
    std::vector<uint32_t> graph(n_rows * degree), source(n_rows);
    for (int64_t i = 0; i < n_rows; i++) {
      std::fill_n(graph.begin() + i * degree, degree, static_cast<uint32_t>(i));
      source[i] = static_cast<uint32_t>(3 * i);
    }
    cuvs::neighbors::cagra::device_padded_index<float, uint32_t> index(
      handle,
      cuvs::distance::DistanceType::L2Expanded,
      cuvs::neighbors::make_device_padded_dataset_view(handle,
                                                       raft::make_const_mdspan(rows_d.view())),
      raft::make_host_matrix_view<const uint32_t, int64_t>(graph.data(), n_rows, degree));
    index.update_source_indices(
      handle, raft::make_host_vector_view<const uint32_t, int64_t>(source.data(), n_rows));
    cuvs::neighbors::cagra::serialize(handle, path, index, true);
  }

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
  cudaStream_t stream;
  ASSERT_EQ(cuvsStreamGet(res, &stream), CUVS_SUCCESS);
  cuvsCagraIndex_t index;
  ASSERT_EQ(cuvsCagraIndexCreate(&index), CUVS_SUCCESS);
  cuvsDataset_t loaded = nullptr;
  ASSERT_EQ(cuvsCagraDeserializeGraphAndDataset(res, path.c_str(), index, &loaded), CUVS_SUCCESS)
    << cuvsGetLastErrorText();

  // Every second row passes.
  std::vector<uint32_t> words((3 * n_rows + 31) / 32, 0u);
  for (int64_t i = 0; i < n_rows; i += 2) {
    words[3 * i / 32] |= 1u << (3 * i % 32);
  }
  rmm::device_uvector<uint32_t> words_d(words.size(), stream);
  raft::copy(words_d.data(), words.data(), words.size(), stream);
  rmm::device_uvector<float> queries_d(n_queries * dim, stream);
  raft::copy(queries_d.data(), rows.data(), queries_d.size(), stream);
  rmm::device_uvector<uint32_t> neighbors_d(n_queries * n_columns, stream);
  rmm::device_uvector<float> distances_d(n_queries * n_columns, stream);
  auto words_tensor     = make_device_vector_tensor(words_d.data(), words_d.size());
  auto queries_tensor   = make_device_matrix_tensor(queries_d.data(), n_queries, dim);
  auto neighbors_tensor = make_device_matrix_tensor(neighbors_d.data(), n_queries, n_columns);
  auto distances_tensor = make_device_matrix_tensor(distances_d.data(), n_queries, n_columns);
  cuvsCagraSearchParams_t params;
  ASSERT_EQ(cuvsCagraSearchParamsCreate(&params), CUVS_SUCCESS);
  params->algo             = AUTO;
  params->filter_expansion = CUVS_CAGRA_FILTER_PASSING_TWO_HOP;
  params->min_k            = n_columns;
  cuvsFilter prefilter{.addr = (uintptr_t)&words_tensor, .type = BITSET};
  ASSERT_EQ(cuvsCagraSearch(
              res, params, index, &queries_tensor, &neighbors_tensor, &distances_tensor, prefilter),
            CUVS_SUCCESS)
    << cuvsGetLastErrorText();
  std::vector<uint32_t> found(n_queries * n_columns);
  raft::copy(found.data(), neighbors_d.data(), found.size(), stream);
  cuvsStreamSync(res);
  for (int64_t q = 0; q < n_queries; q++) {
    std::set<uint32_t> ids(found.begin() + q * n_columns, found.begin() + (q + 1) * n_columns);
    ids.erase(0xffffffffu);
    EXPECT_EQ(ids.size(), static_cast<size_t>(n_rows / 2)) << "query " << q;
    for (uint32_t id : ids) {
      EXPECT_TRUE(id < 3 * n_rows && id % 6 == 0) << "query " << q << " returned row " << id;
    }
  }

  free_tensor(words_tensor);
  free_tensor(queries_tensor);
  free_tensor(neighbors_tensor);
  free_tensor(distances_tensor);
  cuvsCagraSearchParamsDestroy(params);
  cuvsCagraIndexDestroy(index);
  cuvsDatasetDestroy(loaded);
  cuvsResourcesDestroy(res);
  std::filesystem::remove(path);
}

// Multi-partition search splits the known 4-row dataset into two contiguous 2-row partitions
// (partition p holds global rows [2*p, 2*p+2)). The result is reported as a per-partition
// (partition_id, local ordinal) pair, which decodes to the global index as 2*partition_id +
// neighbor. So the global answers stay neighbors_exp = {3, 0, 3, 1}, i.e.:
//   partition_ids = {1, 0, 1, 0}, local neighbors = {1, 0, 1, 1}.
TEST(CagraC, BuildSearchMultiPartition)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  constexpr uint32_t num_partitions = 2;
  constexpr int part_rows = 2, dim = 2, n_queries = 4, k = 1;

  // Build one index per contiguous 2-row slice of the host dataset.
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);

  cuvsCagraIndex_t indices[num_partitions];
  cuvsDataset_t part_views[num_partitions]         = {};
  cuvsDataset_t part_padded_owners[num_partitions] = {};
  for (uint32_t p = 0; p < num_partitions; p++) {
    DLManagedTensor part_tensor;
    part_tensor.dl_tensor.data               = &dataset[p * part_rows][0];
    part_tensor.dl_tensor.device.device_type = kDLCPU;
    part_tensor.dl_tensor.ndim               = 2;
    part_tensor.dl_tensor.dtype.code         = kDLFloat;
    part_tensor.dl_tensor.dtype.bits         = 32;
    part_tensor.dl_tensor.dtype.lanes        = 1;
    int64_t part_shape[2]                    = {part_rows, dim};
    part_tensor.dl_tensor.shape              = part_shape;
    part_tensor.dl_tensor.strides            = nullptr;

    cuvsCagraIndexCreate(&indices[p]);
    ASSERT_EQ(cuvsDatasetMakeStandardView(res, &part_tensor, &part_views[p]), CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraBuild(res, build_params, part_views[p], indices[p]), CUVS_SUCCESS);

    // The host build yields a host index; multi-partition search needs every partition to carry a
    // device-padded dataset.
    ASSERT_EQ(cuvsDatasetMakePadded(
                res, &part_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &part_padded_owners[p]),
              CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraUpdateDataset(res, part_padded_owners[p], indices[p]), CUVS_SUCCESS);
  }

  // queries (device)
  rmm::device_uvector<float> queries_d(n_queries * dim, stream);
  raft::copy(queries_d.data(), (float*)queries, n_queries * dim, stream);
  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {n_queries, dim};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  // partition_ids output (device, uint32)
  rmm::device_uvector<uint32_t> partition_ids_d(n_queries * k, stream);
  DLManagedTensor partition_ids_tensor;
  partition_ids_tensor.dl_tensor.data               = partition_ids_d.data();
  partition_ids_tensor.dl_tensor.device.device_type = kDLCUDA;
  partition_ids_tensor.dl_tensor.ndim               = 2;
  partition_ids_tensor.dl_tensor.dtype.code         = kDLUInt;
  partition_ids_tensor.dl_tensor.dtype.bits         = 32;
  partition_ids_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t out_shape[2]                              = {n_queries, k};
  partition_ids_tensor.dl_tensor.shape              = out_shape;
  partition_ids_tensor.dl_tensor.strides            = nullptr;

  // neighbors output (device, uint32 local ordinal)
  rmm::device_uvector<uint32_t> neighbors_d(n_queries * k, stream);
  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLUInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 32;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  neighbors_tensor.dl_tensor.shape              = out_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  // distances output (device, float)
  rmm::device_uvector<float> distances_d(n_queries * k, stream);
  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  distances_tensor.dl_tensor.shape              = out_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  ASSERT_EQ(cuvsCagraSearchMultiPartition(res,
                                          search_params,
                                          num_partitions,
                                          indices,
                                          &queries_tensor,
                                          &partition_ids_tensor,
                                          &neighbors_tensor,
                                          &distances_tensor,
                                          /* filters = */ nullptr),
            CUVS_SUCCESS);

  uint32_t partition_ids_exp[4] = {1, 0, 1, 0};
  uint32_t neighbors_exp_mp[4]  = {1, 0, 1, 1};
  ASSERT_TRUE(cuvs::devArrMatchHost(
    partition_ids_exp, partition_ids_d.data(), 4, cuvs::Compare<uint32_t>()));
  ASSERT_TRUE(
    cuvs::devArrMatchHost(neighbors_exp_mp, neighbors_d.data(), 4, cuvs::Compare<uint32_t>()));
  ASSERT_TRUE(cuvs::devArrMatchHost(
    distances_exp, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));

  cuvsCagraSearchParamsDestroy(search_params);
  cuvsCagraIndexParamsDestroy(build_params);
  for (uint32_t p = 0; p < num_partitions; p++) {
    cuvsCagraIndexDestroy(indices[p]);
    cuvsDatasetDestroy(part_padded_owners[p]);
    cuvsDatasetDestroy(part_views[p]);
  }
  cuvsResourcesDestroy(res);
}

// Same as BuildSearchMultiPartition, but requesting int64 neighbor ordinals to exercise the
// int64 neighbor dispatch (matching the single-partition search coverage).
TEST(CagraC, BuildSearchMultiPartitionInt64Neighbors)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  constexpr uint32_t num_partitions = 2;
  constexpr int part_rows = 2, dim = 2, n_queries = 4, k = 1;

  // Build one index per contiguous 2-row slice of the host dataset.
  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);

  cuvsCagraIndex_t indices[num_partitions];
  cuvsDataset_t part_views[num_partitions]         = {};
  cuvsDataset_t part_padded_owners[num_partitions] = {};
  for (uint32_t p = 0; p < num_partitions; p++) {
    DLManagedTensor part_tensor;
    part_tensor.dl_tensor.data               = &dataset[p * part_rows][0];
    part_tensor.dl_tensor.device.device_type = kDLCPU;
    part_tensor.dl_tensor.ndim               = 2;
    part_tensor.dl_tensor.dtype.code         = kDLFloat;
    part_tensor.dl_tensor.dtype.bits         = 32;
    part_tensor.dl_tensor.dtype.lanes        = 1;
    int64_t part_shape[2]                    = {part_rows, dim};
    part_tensor.dl_tensor.shape              = part_shape;
    part_tensor.dl_tensor.strides            = nullptr;

    cuvsCagraIndexCreate(&indices[p]);
    ASSERT_EQ(cuvsDatasetMakeStandardView(res, &part_tensor, &part_views[p]), CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraBuild(res, build_params, part_views[p], indices[p]), CUVS_SUCCESS);

    // The host build yields a host index; multi-partition search needs every partition to carry a
    // device-padded dataset.
    ASSERT_EQ(cuvsDatasetMakePadded(
                res, &part_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &part_padded_owners[p]),
              CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraUpdateDataset(res, part_padded_owners[p], indices[p]), CUVS_SUCCESS);
  }

  // queries (device)
  rmm::device_uvector<float> queries_d(n_queries * dim, stream);
  raft::copy(queries_d.data(), (float*)queries, n_queries * dim, stream);
  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {n_queries, dim};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  // partition_ids output (device, uint32)
  rmm::device_uvector<uint32_t> partition_ids_d(n_queries * k, stream);
  DLManagedTensor partition_ids_tensor;
  partition_ids_tensor.dl_tensor.data               = partition_ids_d.data();
  partition_ids_tensor.dl_tensor.device.device_type = kDLCUDA;
  partition_ids_tensor.dl_tensor.ndim               = 2;
  partition_ids_tensor.dl_tensor.dtype.code         = kDLUInt;
  partition_ids_tensor.dl_tensor.dtype.bits         = 32;
  partition_ids_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t out_shape[2]                              = {n_queries, k};
  partition_ids_tensor.dl_tensor.shape              = out_shape;
  partition_ids_tensor.dl_tensor.strides            = nullptr;

  // neighbors output (device, int64 local ordinal)
  rmm::device_uvector<int64_t> neighbors_d(n_queries * k, stream);
  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 64;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  neighbors_tensor.dl_tensor.shape              = out_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  // distances output (device, float)
  rmm::device_uvector<float> distances_d(n_queries * k, stream);
  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  distances_tensor.dl_tensor.shape              = out_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  ASSERT_EQ(cuvsCagraSearchMultiPartition(res,
                                          search_params,
                                          num_partitions,
                                          indices,
                                          &queries_tensor,
                                          &partition_ids_tensor,
                                          &neighbors_tensor,
                                          &distances_tensor,
                                          /* filters = */ nullptr),
            CUVS_SUCCESS);

  uint32_t partition_ids_exp[4] = {1, 0, 1, 0};
  int64_t neighbors_exp_mp[4]   = {1, 0, 1, 1};
  ASSERT_TRUE(cuvs::devArrMatchHost(
    partition_ids_exp, partition_ids_d.data(), 4, cuvs::Compare<uint32_t>()));
  ASSERT_TRUE(
    cuvs::devArrMatchHost(neighbors_exp_mp, neighbors_d.data(), 4, cuvs::Compare<int64_t>()));
  ASSERT_TRUE(cuvs::devArrMatchHost(
    distances_exp, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));

  cuvsCagraSearchParamsDestroy(search_params);
  cuvsCagraIndexParamsDestroy(build_params);
  for (uint32_t p = 0; p < num_partitions; p++) {
    cuvsCagraIndexDestroy(indices[p]);
    cuvsDatasetDestroy(part_padded_owners[p]);
    cuvsDatasetDestroy(part_views[p]);
  }
  cuvsResourcesDestroy(res);
}

// Filtered multi-partition search: the combined bitset is addressed by the global index
// (partition_offset[p] + local), so filtering global rows 1 and 2 (bitset 0b1001) matches the
// single-index filtered case. Global answers stay neighbors_exp_filtered = {3, 0, 3, 0}:
//   partition_ids = {1, 0, 1, 0}, local neighbors = {1, 0, 1, 0}.
TEST(CagraC, BuildSearchMultiPartitionFiltered)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  constexpr uint32_t num_partitions = 2;
  constexpr int part_rows = 2, dim = 2, n_queries = 4, k = 1;

  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);

  cuvsCagraIndex_t indices[num_partitions];
  cuvsDataset_t part_views[num_partitions]         = {};
  cuvsDataset_t part_padded_owners[num_partitions] = {};
  for (uint32_t p = 0; p < num_partitions; p++) {
    DLManagedTensor part_tensor;
    part_tensor.dl_tensor.data               = &dataset[p * part_rows][0];
    part_tensor.dl_tensor.device.device_type = kDLCPU;
    part_tensor.dl_tensor.ndim               = 2;
    part_tensor.dl_tensor.dtype.code         = kDLFloat;
    part_tensor.dl_tensor.dtype.bits         = 32;
    part_tensor.dl_tensor.dtype.lanes        = 1;
    int64_t part_shape[2]                    = {part_rows, dim};
    part_tensor.dl_tensor.shape              = part_shape;
    part_tensor.dl_tensor.strides            = nullptr;

    cuvsCagraIndexCreate(&indices[p]);
    ASSERT_EQ(cuvsDatasetMakeStandardView(res, &part_tensor, &part_views[p]), CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraBuild(res, build_params, part_views[p], indices[p]), CUVS_SUCCESS);

    // The host build yields a host index; multi-partition search needs every partition to carry a
    // device-padded dataset.
    ASSERT_EQ(cuvsDatasetMakePadded(
                res, &part_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &part_padded_owners[p]),
              CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraUpdateDataset(res, part_padded_owners[p], indices[p]), CUVS_SUCCESS);
  }

  rmm::device_uvector<float> queries_d(n_queries * dim, stream);
  raft::copy(queries_d.data(), (float*)queries, n_queries * dim, stream);
  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {n_queries, dim};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  rmm::device_uvector<uint32_t> partition_ids_d(n_queries * k, stream);
  int64_t out_shape[2] = {n_queries, k};
  DLManagedTensor partition_ids_tensor;
  partition_ids_tensor.dl_tensor.data               = partition_ids_d.data();
  partition_ids_tensor.dl_tensor.device.device_type = kDLCUDA;
  partition_ids_tensor.dl_tensor.ndim               = 2;
  partition_ids_tensor.dl_tensor.dtype.code         = kDLUInt;
  partition_ids_tensor.dl_tensor.dtype.bits         = 32;
  partition_ids_tensor.dl_tensor.dtype.lanes        = 1;
  partition_ids_tensor.dl_tensor.shape              = out_shape;
  partition_ids_tensor.dl_tensor.strides            = nullptr;

  rmm::device_uvector<uint32_t> neighbors_d(n_queries * k, stream);
  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLUInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 32;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  neighbors_tensor.dl_tensor.shape              = out_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  rmm::device_uvector<float> distances_d(n_queries * k, stream);
  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  distances_tensor.dl_tensor.shape              = out_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  // Each partition supplies its OWN bitset (one bit per row in that partition). Keeping global rows
  // 0 and 3 (removing 1 and 2) => partition 0 keeps local row 0 (0b01), partition 1 keeps local
  // row 1 (0b10).
  uint32_t part0_bits[1] = {0b01u};
  uint32_t part1_bits[1] = {0b10u};
  rmm::device_uvector<uint32_t> part0_bitset_d(1, stream);
  rmm::device_uvector<uint32_t> part1_bitset_d(1, stream);
  raft::copy(part0_bitset_d.data(), part0_bits, 1, stream);
  raft::copy(part1_bitset_d.data(), part1_bits, 1, stream);

  int64_t part_bitset_shape[1] = {1};
  DLManagedTensor part0_bitset_tensor;
  part0_bitset_tensor.dl_tensor.data               = part0_bitset_d.data();
  part0_bitset_tensor.dl_tensor.device.device_type = kDLCUDA;
  part0_bitset_tensor.dl_tensor.ndim               = 1;
  part0_bitset_tensor.dl_tensor.dtype.code         = kDLUInt;
  part0_bitset_tensor.dl_tensor.dtype.bits         = 32;
  part0_bitset_tensor.dl_tensor.dtype.lanes        = 1;
  part0_bitset_tensor.dl_tensor.shape              = part_bitset_shape;
  part0_bitset_tensor.dl_tensor.strides            = nullptr;
  DLManagedTensor part1_bitset_tensor              = part0_bitset_tensor;
  part1_bitset_tensor.dl_tensor.data               = part1_bitset_d.data();

  // One filter per partition, each over that partition's own bitset.
  cuvsFilter filters[num_partitions];
  filters[0].type = BITSET;
  filters[0].addr = (uintptr_t)&part0_bitset_tensor;
  filters[1].type = BITSET;
  filters[1].addr = (uintptr_t)&part1_bitset_tensor;

  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  ASSERT_EQ(cuvsCagraSearchMultiPartition(res,
                                          search_params,
                                          num_partitions,
                                          indices,
                                          &queries_tensor,
                                          &partition_ids_tensor,
                                          &neighbors_tensor,
                                          &distances_tensor,
                                          filters),
            CUVS_SUCCESS);

  uint32_t partition_ids_exp[4] = {1, 0, 1, 0};
  uint32_t neighbors_exp_mp[4]  = {1, 0, 1, 0};
  ASSERT_TRUE(cuvs::devArrMatchHost(
    partition_ids_exp, partition_ids_d.data(), 4, cuvs::Compare<uint32_t>()));
  ASSERT_TRUE(
    cuvs::devArrMatchHost(neighbors_exp_mp, neighbors_d.data(), 4, cuvs::Compare<uint32_t>()));
  ASSERT_TRUE(cuvs::devArrMatchHost(
    distances_exp_filtered, distances_d.data(), 4, cuvs::CompareApprox<float>(0.001f)));

  cuvsCagraSearchParamsDestroy(search_params);
  cuvsCagraIndexParamsDestroy(build_params);
  for (uint32_t p = 0; p < num_partitions; p++) {
    cuvsCagraIndexDestroy(indices[p]);
    cuvsDatasetDestroy(part_padded_owners[p]);
    cuvsDatasetDestroy(part_views[p]);
  }
  cuvsResourcesDestroy(res);
}

// MULTI_KERNEL is intentionally unsupported in the multi-partition path; the call must return an
// error rather than silently falling back. (cuvsError_t: CUVS_SUCCESS == 1, CUVS_ERROR == 0.)
TEST(CagraC, SearchMultiPartitionMultiKernelRejected)
{
  cuvsResources_t res;
  cuvsResourcesCreate(&res);
  cudaStream_t stream;
  cuvsStreamGet(res, &stream);

  constexpr uint32_t num_partitions = 2;
  constexpr int part_rows = 2, dim = 2, n_queries = 4, k = 1;

  cuvsCagraIndexParams_t build_params;
  cuvsCagraIndexParamsCreate(&build_params);
  set_small_dataset_build_params(build_params);

  cuvsCagraIndex_t indices[num_partitions];
  cuvsDataset_t part_views[num_partitions]         = {};
  cuvsDataset_t part_padded_owners[num_partitions] = {};
  for (uint32_t p = 0; p < num_partitions; p++) {
    DLManagedTensor part_tensor;
    part_tensor.dl_tensor.data               = &dataset[p * part_rows][0];
    part_tensor.dl_tensor.device.device_type = kDLCPU;
    part_tensor.dl_tensor.ndim               = 2;
    part_tensor.dl_tensor.dtype.code         = kDLFloat;
    part_tensor.dl_tensor.dtype.bits         = 32;
    part_tensor.dl_tensor.dtype.lanes        = 1;
    int64_t part_shape[2]                    = {part_rows, dim};
    part_tensor.dl_tensor.shape              = part_shape;
    part_tensor.dl_tensor.strides            = nullptr;

    cuvsCagraIndexCreate(&indices[p]);
    ASSERT_EQ(cuvsDatasetMakeStandardView(res, &part_tensor, &part_views[p]), CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraBuild(res, build_params, part_views[p], indices[p]), CUVS_SUCCESS);

    // The host build yields a host index; multi-partition search needs every partition to carry a
    // device-padded dataset.
    ASSERT_EQ(cuvsDatasetMakePadded(
                res, &part_tensor, CUVS_DATASET_MEM_TYPE_DEVICE, &part_padded_owners[p]),
              CUVS_SUCCESS);
    ASSERT_EQ(cuvsCagraUpdateDataset(res, part_padded_owners[p], indices[p]), CUVS_SUCCESS);
  }

  rmm::device_uvector<float> queries_d(n_queries * dim, stream);
  raft::copy(queries_d.data(), (float*)queries, n_queries * dim, stream);
  DLManagedTensor queries_tensor;
  queries_tensor.dl_tensor.data               = queries_d.data();
  queries_tensor.dl_tensor.device.device_type = kDLCUDA;
  queries_tensor.dl_tensor.ndim               = 2;
  queries_tensor.dl_tensor.dtype.code         = kDLFloat;
  queries_tensor.dl_tensor.dtype.bits         = 32;
  queries_tensor.dl_tensor.dtype.lanes        = 1;
  int64_t queries_shape[2]                    = {n_queries, dim};
  queries_tensor.dl_tensor.shape              = queries_shape;
  queries_tensor.dl_tensor.strides            = nullptr;

  rmm::device_uvector<uint32_t> partition_ids_d(n_queries * k, stream);
  rmm::device_uvector<uint32_t> neighbors_d(n_queries * k, stream);
  rmm::device_uvector<float> distances_d(n_queries * k, stream);
  int64_t out_shape[2] = {n_queries, k};

  DLManagedTensor partition_ids_tensor;
  partition_ids_tensor.dl_tensor.data               = partition_ids_d.data();
  partition_ids_tensor.dl_tensor.device.device_type = kDLCUDA;
  partition_ids_tensor.dl_tensor.ndim               = 2;
  partition_ids_tensor.dl_tensor.dtype.code         = kDLUInt;
  partition_ids_tensor.dl_tensor.dtype.bits         = 32;
  partition_ids_tensor.dl_tensor.dtype.lanes        = 1;
  partition_ids_tensor.dl_tensor.shape              = out_shape;
  partition_ids_tensor.dl_tensor.strides            = nullptr;

  DLManagedTensor neighbors_tensor;
  neighbors_tensor.dl_tensor.data               = neighbors_d.data();
  neighbors_tensor.dl_tensor.device.device_type = kDLCUDA;
  neighbors_tensor.dl_tensor.ndim               = 2;
  neighbors_tensor.dl_tensor.dtype.code         = kDLUInt;
  neighbors_tensor.dl_tensor.dtype.bits         = 32;
  neighbors_tensor.dl_tensor.dtype.lanes        = 1;
  neighbors_tensor.dl_tensor.shape              = out_shape;
  neighbors_tensor.dl_tensor.strides            = nullptr;

  DLManagedTensor distances_tensor;
  distances_tensor.dl_tensor.data               = distances_d.data();
  distances_tensor.dl_tensor.device.device_type = kDLCUDA;
  distances_tensor.dl_tensor.ndim               = 2;
  distances_tensor.dl_tensor.dtype.code         = kDLFloat;
  distances_tensor.dl_tensor.dtype.bits         = 32;
  distances_tensor.dl_tensor.dtype.lanes        = 1;
  distances_tensor.dl_tensor.shape              = out_shape;
  distances_tensor.dl_tensor.strides            = nullptr;

  cuvsCagraSearchParams_t search_params;
  cuvsCagraSearchParamsCreate(&search_params);
  search_params->algo = MULTI_KERNEL;

  ASSERT_EQ(cuvsCagraSearchMultiPartition(res,
                                          search_params,
                                          num_partitions,
                                          indices,
                                          &queries_tensor,
                                          &partition_ids_tensor,
                                          &neighbors_tensor,
                                          &distances_tensor,
                                          nullptr),
            CUVS_ERROR);

  cuvsCagraSearchParamsDestroy(search_params);
  cuvsCagraIndexParamsDestroy(build_params);
  for (uint32_t p = 0; p < num_partitions; p++) {
    cuvsCagraIndexDestroy(indices[p]);
    cuvsDatasetDestroy(part_padded_owners[p]);
    cuvsDatasetDestroy(part_views[p]);
  }
  cuvsResourcesDestroy(res);
}
