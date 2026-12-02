/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// INT8 traversal (search_params::traversal = 3) of an FP16 index: the setup_workspace and
// compute_distance fragments, kept apart from the shared impl headers so that adding them does not
// rebuild every other JIT fragment. Selected by pq_bits 8 / pq_len 2 without a codebook
// (int8_traversal_matrix.json).

#include "../../neighbors_device_intrinsics.cuh"
#include "../compute_distance_standard-impl.cuh"
#include "../compute_distance_standard.hpp"
#include "../device_memory_ops.hpp"

#include <raft/util/integer_utils.hpp>

namespace cuvs::neighbors::cagra::detail {

RAFT_DEVICE_INLINE_FUNCTION void int8_ldg_cg_u64(uint2& x, const void* addr)
{
  asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(x.x), "=r"(x.y) : "l"(addr));
}

/*
 * INT8 traversal (search_params::traversal INT8): the descriptor copy of the standard setup, then
 * the query as int8 bytes (round(q / qs), qs = max|q| / 127, zero past dim up to a multiple of the
 * block dimension) at smem_ws_ptr, followed by qs and |q|^2 as FP32; see
 * compute_distance_int8_impl. Every thread computes qs and |q|^2 itself (the query is a few
 * hundred bytes), so no block reduction is needed; the caller synchronizes after the setup.
 */
template <typename DescriptorT>
_RAFT_DEVICE __noinline__ auto setup_workspace_int8_impl(
  const DescriptorT* that,
  void* smem_ptr,
  const typename DescriptorT::DATA_T* queries_ptr,
  uint32_t query_id) -> const DescriptorT*
{
  using word_type                 = uint32_t;
  constexpr auto kDatasetBlockDim = DescriptorT::kDatasetBlockDim;
  auto* r                         = reinterpret_cast<DescriptorT*>(smem_ptr);
  auto* buf                       = reinterpret_cast<uint32_t*>(r + 1);
  if (r != that) {
    constexpr uint32_t kCount = sizeof(DescriptorT) / sizeof(word_type);
    using blob_type           = word_type[kCount];
    auto& src                 = reinterpret_cast<const blob_type&>(*that);
    auto& dst                 = reinterpret_cast<blob_type&>(*r);
    for (uint32_t i = threadIdx.x; i < kCount; i += blockDim.x) {
      dst[i] = src[i];
    }
    const auto smem_ptr_offset =
      reinterpret_cast<uint8_t*>(&(r->args.smem_ws_ptr)) - reinterpret_cast<uint8_t*>(r);
    if (threadIdx.x == uint32_t(smem_ptr_offset / sizeof(word_type))) {
      r->args.smem_ws_ptr = uint32_t(__cvta_generic_to_shared(buf));
    }
    __syncthreads();
  }
  const uint32_t dim     = r->args.dim;
  const uint32_t buf_len = raft::round_up_safe<uint32_t>(dim, kDatasetBlockDim);
  // Per-dimension scales (search_params::traversal_dim_scales): q . x = sum (q_d s_d) c_d, so the
  // query is scaled before it is quantized.
  const float* dscale = reinterpret_cast<const float*>(r->extra_ptr3);
  queries_ptr += dim * query_id;
  float qmax = 0.0f, qn = 0.0f;
  for (uint32_t i = 0; i < dim; i++) {
    const float u = static_cast<float>(queries_ptr[i]);
    const float v = dscale != nullptr ? u * __ldg(dscale + i) : u;
    qmax          = fmaxf(qmax, fabsf(v));
    qn            = fmaf(u, u, qn);
  }
  const float inv = qmax > 0.0f ? 127.0f / qmax : 0.0f;
  for (uint32_t w = threadIdx.x; w < buf_len / 4; w += blockDim.x) {
    uint32_t packed = 0;
#pragma unroll
    for (uint32_t b = 0; b < 4; b++) {
      const uint32_t i = 4 * w + b;
      int32_t c        = 0;
      if (i < dim) {
        float v = static_cast<float>(queries_ptr[i]);
        if (dscale != nullptr) { v *= __ldg(dscale + i); }
        c = __float2int_rn(v * inv);
        c = max(-127, min(127, c));
      }
      packed |= (static_cast<uint32_t>(c) & 0xffu) << (8 * b);
    }
    buf[w] = packed;
  }
  if (threadIdx.x == 0) {
    reinterpret_cast<float*>(buf)[buf_len / 4]     = qmax / 127.0f;
    reinterpret_cast<float*>(buf)[buf_len / 4 + 1] = qn;
  }
  return r;
}

/*
 * INT8 traversal: one signed byte per dimension, value = code * traversal_scale (* the row's FP32
 * scale when traversal_row_scales is given). setup_workspace_int8_impl leaves the query in shared
 * memory as int8 bytes (round(q / qs), qs = max|q| / 127) followed by qs and |q|^2 (FP32), so the
 * distance is integer dot products (dp4a), no decode:
 *   |x - q|^2 ~ s^2 sum c^2 - 2 s qs sum c qi + |q|^2.
 * A team's thread takes 8 dimensions (8 bytes) at a time.
 */
template <typename DescriptorT>
_RAFT_DEVICE __noinline__ auto compute_distance_int8_impl(
  const typename DescriptorT::args_t args, const typename DescriptorT::INDEX_T dataset_index) ->
  typename DescriptorT::DISTANCE_T
{
  using DISTANCE_T                = typename DescriptorT::DISTANCE_T;
  constexpr auto kTeamSize        = DescriptorT::kTeamSize;
  constexpr auto kDatasetBlockDim = DescriptorT::kDatasetBlockDim;
  // Bit 31 of the row size: every row has the same norm (search_params::traversal_flags), so the
  // |x|^2 term is dropped and the codes may cover only the leading `pitch` dimensions.
  const uint32_t pitch = args.extra_word1 & 0x7fffffffu;
  const bool cnorm     = (args.extra_word1 & 0x80000000u) != 0;
  const auto* row      = reinterpret_cast<const uint8_t*>(args.extra_ptr1) +
                    static_cast<uint64_t>(pitch) * dataset_index;
  float scale = __uint_as_float(args.extra_word2);
  if (args.extra_ptr2 != nullptr) {
    scale *= __ldg(reinterpret_cast<const float*>(args.extra_ptr2) + dataset_index);
  }
  const uint32_t dim  = args.dim < pitch ? args.dim : pitch;
  const uint32_t qptr = args.smem_ws_ptr;
  const uint32_t lane = threadIdx.x % kTeamSize;
  int32_t dot = 0, nrm = 0;
  if (cnorm) {
    for (uint32_t e0 = lane * 8; e0 < dim; e0 += kTeamSize * 8) {
      uint2 w;
      int8_ldg_cg_u64(w, row + e0);
      uint32_t q0, q1;
      device::lds(q0, qptr + e0);
      device::lds(q1, qptr + e0 + 4);
      dot = __dp4a(static_cast<int>(w.x), static_cast<int>(q0), dot);
      dot = __dp4a(static_cast<int>(w.y), static_cast<int>(q1), dot);
    }
  } else {
    for (uint32_t e0 = lane * 8; e0 < dim; e0 += kTeamSize * 8) {
      uint2 w;
      int8_ldg_cg_u64(w, row + e0);
      uint32_t q0, q1;
      device::lds(q0, qptr + e0);
      device::lds(q1, qptr + e0 + 4);
      dot = __dp4a(static_cast<int>(w.x), static_cast<int>(q0), dot);
      nrm = __dp4a(static_cast<int>(w.x), static_cast<int>(w.x), nrm);
      dot = __dp4a(static_cast<int>(w.y), static_cast<int>(q1), dot);
      nrm = __dp4a(static_cast<int>(w.y), static_cast<int>(w.y), nrm);
    }
  }
  const uint32_t tail = qptr + raft::round_up_safe<uint32_t>(args.dim, kDatasetBlockDim);
  float qs, qn;
  device::lds(qs, tail);
  device::lds(qn, tail + 4);
  DISTANCE_T r = scale * (scale * static_cast<float>(nrm) - 2.0f * qs * static_cast<float>(dot));
  if (lane == 0) { r += qn; }
  return r;
}

}  // namespace cuvs::neighbors::cagra::detail
