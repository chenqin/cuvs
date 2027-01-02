/*
 * SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-Proprietary
 */

#pragma once

#include "search_multi_cta_min_k.hpp"

#include <raft/core/resource/device_id.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

/**
 * What the device of `res` can do at a time, for the plan of a search with search_params::min_k.
 * Read once per thread and device.
 */
inline const min_k_device& get_min_k_device(raft::resources const& res)
{
  thread_local std::unordered_map<int, min_k_device> cache;
  const int id = raft::resource::get_device_id(res);
  if (auto found = cache.find(id); found != cache.end()) { return found->second; }
  auto attribute = [id](cudaDeviceAttr attr) {
    int value = 0;
    RAFT_CUDA_TRY(cudaDeviceGetAttribute(&value, attr, id));
    return static_cast<uint32_t>(std::max(0, value));
  };
  min_k_device device;
  device.num_sms          = attribute(cudaDevAttrMultiProcessorCount);
  device.threads_per_sm   = attribute(cudaDevAttrMaxThreadsPerMultiProcessor);
  device.registers_per_sm = attribute(cudaDevAttrMaxRegistersPerMultiprocessor);
  // Two transfers per clock (in kHz), each as wide as the memory bus (in bits).
  device.bytes_per_us =
    2e-3 * attribute(cudaDevAttrMemoryClockRate) * (attribute(cudaDevAttrGlobalMemoryBusWidth) / 8);
  return cache.emplace(id, device).first->second;
}

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
