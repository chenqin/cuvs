/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include "search_multi_cta_kernel_launcher_jit.cuh"
#include "search_multi_cta_min_k.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_set>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

/** Whether this process launches `kernel` for the first time. */
inline bool first_launch_of(const void* kernel)
{
  static std::mutex mutex;
  static std::unordered_set<const void*> launched;
  const std::lock_guard<std::mutex> lock(mutex);
  return launched.insert(kernel).second;
}

template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterT>
void select_and_run_min_k(const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
                          raft::device_matrix_view<const IndexT, int64_t, raft::row_major> graph,
                          const SourceIndexT* source_indices_ptr,
                          IndexT* indices_ptr,       // [num_queries, params.num_columns]
                          DistanceT* distances_ptr,  // [num_queries, params.num_columns]
                          const DataT* queries_ptr,  // [num_queries, dataset_dim]
                          uint32_t num_queries,
                          uint32_t* num_executed_iterations,  // [num_queries]
                          const search_params& ps,
                          min_k_kernel_params params,
                          const min_k_plan& plan,
                          uint32_t smem_size,
                          uint32_t* query_memory_ptr,  // [num_queries, min_k_query_words()]
                          SampleFilterT sample_filter,
                          cudaStream_t stream)
{
  auto filter_payload = extract_cagra_sample_filter<SourceIndexT>(sample_filter, stream);
  set_cagra_filter_flags(filter_payload, sample_filter, ps);
  // Ranking the bridges of a step would score every one of them, which costs more than the shorter
  // second hop saves. So a step goes on from every bridge, and there are no stepping stones.
  params.query_id_offset = filter_payload.query_id_offset;

  const bool two_hop = (filter_payload.flags & kCagraFilterPassingTwoHop) != 0;
  auto get_launcher  = [&](uint32_t registers) {
    return make_cagra_multi_cta_jit_launcher<DataT,
                                              IndexT,
                                              DistanceT,
                                              SourceIndexT,
                                              sample_filter_jit_tag_t<SampleFilterT>>(
      dataset_desc,
      make_cagra_sample_filter_udf_fragment<SourceIndexT>(sample_filter),
      /*small=*/false,
      /*resident=*/false,
      two_hop,
      /*stones=*/false,
      registers);
  };
  auto launcher = get_launcher(plan.registers);
  if (!launcher) { RAFT_FAIL("Failed to get JIT launcher"); }
  // Linking a kernel takes much longer than a search. A launch of another size can be planned for
  // the other register cap, so the first search links the kernels of both.
  if (first_launch_of(launcher.get())) {
    for (uint32_t registers : kMinKRegisters) {
      if (registers != plan.registers) { get_launcher(registers); }
    }
  }

  RAFT_CUDA_TRY(
    cudaMemsetAsync(query_memory_ptr,
                    0,
                    min_k_query_words(params.scored_words) * num_queries * sizeof(uint32_t),
                    stream));

  dim3 block_dims(plan.block_size, 1, 1);
  dim3 grid_dims(plan.num_walks, num_queries, 1);
  const dataset_descriptor_base_t<DataT, IndexT, DistanceT>* dev_desc =
    dataset_desc.dev_ptr(stream);

  using kernel_t = search_multi_cta_min_k_kernel_func_t<DataT, IndexT, DistanceT, SourceIndexT>;
  auto kernel    = raft::kernel_ref<kernel_t>{launcher->get_kernel()};
  cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<kernel_t>(
    smem_size,
    [&] {
      raft::launch_kernel({stream, smem_size},
                          grid_dims,
                          block_dims,
                          kernel,
                          indices_ptr,
                          distances_ptr,
                          dev_desc,
                          queries_ptr,
                          graph.data_handle(),
                          source_indices_ptr,
                          query_memory_ptr,
                          num_executed_iterations,
                          static_cast<IndexT>(graph.extent(0)),
                          params,
                          filter_payload);
    },
    kernel.handle);
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
