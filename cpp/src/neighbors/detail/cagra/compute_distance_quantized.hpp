/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// Descriptors for a quantized traversal (search_params::traversal): the standard descriptor of
// an FP16 dataset whose data pointer and pitch name the codes instead. pq_bits 8 (FP8 E4M3) or 4
// (NVFP4) with pq_len 1 selects the JIT compute_distance fragment that decodes them
// (jit_lto_kernels/compute_distance_impl.cuh); pq_bits 8 with pq_len 2 selects the INT8 fragments
// (jit_lto_kernels/int8_traversal_impl.cuh).

#include "compute_distance_standard-impl.cuh"
#include "factory.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/custom_resource.hpp>

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

namespace cuvs::neighbors::cagra::detail {

/**
 * Identifies the codes of a quantized traversal and their options (never 0). The persistent runner
 * compares it, because neither the graph nor the plan differs between a search of the dataset and
 * one of the codes (`dataset_descriptor_host::codes_key`).
 */
inline auto traversal_codes_key(const search_params& params) -> uint64_t
{
  uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &params.traversal_scale, sizeof(scale_bits));
  uint64_t h = 0;
  for (uint64_t v : {uint64_t(params.traversal),
                     reinterpret_cast<uint64_t>(params.traversal_data),
                     reinterpret_cast<uint64_t>(params.traversal_row_scales),
                     uint64_t(params.traversal_row_bytes),
                     uint64_t(scale_bits),
                     uint64_t(params.traversal_flags),
                     reinterpret_cast<uint64_t>(params.traversal_dim_scales)}) {
    // splitmix64
    h += v + 0x9e3779b97f4a7c15ull;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    h ^= h >> 31;
  }
  return h != 0 ? h : 1;
}

template <uint32_t TeamSize, uint32_t DatasetBlockDim>
auto make_quantized_descriptor(const search_params& params,
                               uint32_t size,
                               uint32_t dim,
                               cuvs::distance::DistanceType metric)
  -> dataset_descriptor_host<half, uint32_t, float>
{
  using desc_type =
    standard_dataset_descriptor_t<TeamSize, DatasetBlockDim, half, uint32_t, float, float>;
  desc_type desc{
    reinterpret_cast<const half*>(params.traversal_data),
    size,
    dim,
    params.traversal_row_bytes,
    params.traversal == traversal_codes::NVFP4 ? nullptr : params.traversal_row_scales};
  uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &params.traversal_scale, sizeof(scale_bits));
  desc.args.extra_word2 = scale_bits;
  if (params.traversal == traversal_codes::INT8) {
    // INT8 options for int8_traversal_impl.cuh: bit 31 of the row size = constant row norm, the
    // per-dimension scales in the descriptor's spare pointer (read by the query setup only).
    if (params.traversal_flags & kTraversalInt8ConstantNorm) {
      desc.args.extra_word1 |= 0x80000000u;
    }
    desc.extra_ptr3 = const_cast<float*>(params.traversal_dim_scales);
  }
  // pq_bits / pq_len select the JIT fragments: FP8 8 / 1, NVFP4 4 / 1, INT8 8 / 2 (no codebook).
  const uint32_t bits = params.traversal == traversal_codes::NVFP4 ? 4u : 8u;
  const uint32_t len  = params.traversal == traversal_codes::INT8 ? 2u : 1u;
  // The descriptor holds no device function addresses here (JIT-LTO links compute_distance), so
  // a copy of the host object initializes the device one.
  dataset_descriptor_host<half, uint32_t, float> host{
    desc,
    [desc](dataset_descriptor_base_t<half, uint32_t, float>* dev_ptr, cuda::stream_ref stream) {
      RAFT_CUDA_TRY(
        cudaMemcpyAsync(dev_ptr, &desc, sizeof(desc), cudaMemcpyHostToDevice, stream.get()));
    },
    metric,
    DatasetBlockDim,
    false,
    bits,
    len};
  host.codes_key = traversal_codes_key(params);
  return host;
}

/** The quantized traversal's descriptor, cached by the codes' address like the dataset's. */
inline auto quantized_descriptor_init_with_cache(const raft::resources& res,
                                                 const search_params& params,
                                                 uint32_t size,
                                                 uint32_t dim,
                                                 cuvs::distance::DistanceType metric)
  -> dataset_descriptor_host<half, uint32_t, float>
{
  RAFT_EXPECTS(params.traversal == traversal_codes::FP8_E4M3 ||
                 params.traversal == traversal_codes::NVFP4 ||
                 params.traversal == traversal_codes::INT8,
               "CAGRA quantized traversal: unknown code kind");
  RAFT_EXPECTS(params.traversal_data != nullptr && params.traversal_row_bytes > 0,
               "CAGRA quantized traversal needs codes and their row size");
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::L2Unexpanded,
               "CAGRA quantized traversal supports only L2 metrics");
  RAFT_EXPECTS(std::isfinite(params.traversal_scale) && params.traversal_scale > 0.0f,
               "CAGRA quantized traversal needs a positive scale");
  const bool fp8  = params.traversal == traversal_codes::FP8_E4M3;
  const bool int8 = params.traversal == traversal_codes::INT8;
  // A thread reads 16 codes at a time: 16 bytes (FP8) or 8 bytes and a scale byte (NVFP4); INT8
  // reads 8 bytes at a time.
  // With a constant row norm the INT8 codes may cover only the leading dimensions (the rest of the
  // query must be zero): any multiple of 8 up to the dimensions.
  const bool cnorm    = int8 && (params.traversal_flags & kTraversalInt8ConstantNorm) != 0;
  const uint32_t need = fp8    ? (dim + 15) / 16 * 16
                        : int8 ? (cnorm ? 8u : (dim + 7) / 8 * 8)
                               : (dim + 15) / 16 * 9;
  RAFT_EXPECTS(!int8 || params.traversal_row_bytes < 0x80000000u,
               "CAGRA INT8 traversal: row size too large");
  RAFT_EXPECTS(params.traversal_dim_scales == nullptr || int8,
               "CAGRA quantized traversal: dimension scales need the INT8 kind");
  // compute_distance_int8_impl sums the squared codes without the dimension scales, so the rows'
  // |x|^2 term would be wrong.
  RAFT_EXPECTS(params.traversal_dim_scales == nullptr || cnorm,
               "CAGRA INT8 traversal: dimension scales need kTraversalInt8ConstantNorm");
  RAFT_EXPECTS(params.traversal_row_bytes >= need,
               "CAGRA quantized traversal: rows of %u bytes, %u dimensions need %u",
               params.traversal_row_bytes,
               dim,
               need);
  RAFT_EXPECTS(params.traversal_row_bytes % (fp8 ? 16 : 8) == 0,
               "CAGRA quantized traversal: the row size must be a multiple of %u bytes",
               fp8 ? 16u : 8u);
  RAFT_EXPECTS(reinterpret_cast<uintptr_t>(params.traversal_data) % 16 == 0,
               "CAGRA quantized traversal: the codes must be aligned to 16 bytes");
  // The INT8 query (setup_workspace_int8_impl) is dim bytes plus 8 in the FP32 query's space.
  RAFT_EXPECTS(!int8 || dim >= 4, "CAGRA INT8 traversal needs at least 4 dimensions");

  // As the standard descriptors: the block dimension nearest the dimensions, its team size
  // unless the search asks for another.
  uint32_t team = 0, block = 0;
  double best = -1.0;
  for (auto [t, b] : {std::pair{8u, 128u},
                      std::pair{16u, 256u},
                      std::pair{32u, 512u},
                      std::pair{8u, 256u},
                      std::pair{8u, 512u},
                      std::pair{16u, 128u},
                      std::pair{16u, 512u},
                      std::pair{32u, 128u},
                      std::pair{32u, 256u}}) {
    const bool natural = (t == 8 && b == 128) || (t == 16 && b == 256) || (t == 32 && b == 512);
    if (params.team_size != 0 ? params.team_size != t : !natural) { continue; }
    const double p = 1.0 / (0.1 + std::abs(double(dim) - double(b)));
    if (p > best) {
      best  = p;
      team  = t;
      block = b;
    }
  }
  RAFT_EXPECTS(team != 0,
               "CAGRA quantized traversal: team size %u is not built",
               static_cast<unsigned>(params.team_size));

  descriptor_cache::key key{
    reinterpret_cast<uint64_t>(params.traversal_data),
    reinterpret_cast<uint64_t>(fp8 || int8 ? params.traversal_row_scales : nullptr),
    uint64_t(size),
    dim,
    params.traversal_row_bytes,
    team,
    uint32_t(metric),
    0x100u + uint32_t(params.traversal) + (int8 ? (params.traversal_flags << 12) : 0u)};
  {
    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &params.traversal_scale, sizeof(scale_bits));
    key.norms_ptr ^= uint64_t(scale_bits) << 32;
    if (int8) {
      const auto ds = reinterpret_cast<uint64_t>(params.traversal_dim_scales);
      key.norms_ptr ^= (ds << 17) | (ds >> 47);
    }
  }
  auto& cache =
    raft::resource::get_custom_resource<descriptor_cache::store<half, uint32_t, float>>(res)->value;
  dataset_descriptor_host<half, uint32_t, float> desc;
  if (cache.get(key, &desc)) { return desc; }
  switch (team * 1000 + block) {
    case 8128: desc = make_quantized_descriptor<8, 128>(params, size, dim, metric); break;
    case 8256: desc = make_quantized_descriptor<8, 256>(params, size, dim, metric); break;
    case 8512: desc = make_quantized_descriptor<8, 512>(params, size, dim, metric); break;
    case 16128: desc = make_quantized_descriptor<16, 128>(params, size, dim, metric); break;
    case 16256: desc = make_quantized_descriptor<16, 256>(params, size, dim, metric); break;
    case 16512: desc = make_quantized_descriptor<16, 512>(params, size, dim, metric); break;
    case 32128: desc = make_quantized_descriptor<32, 128>(params, size, dim, metric); break;
    case 32256: desc = make_quantized_descriptor<32, 256>(params, size, dim, metric); break;
    default: desc = make_quantized_descriptor<32, 512>(params, size, dim, metric); break;
  }
  cache.set(key, desc);
  return desc;
}

}  // namespace cuvs::neighbors::cagra::detail
