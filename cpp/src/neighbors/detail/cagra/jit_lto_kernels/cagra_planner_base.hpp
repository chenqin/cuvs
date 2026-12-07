/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

#pragma once

#include <cuvs/detail/jit_lto/cagra/cagra_fragments.hpp>
#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <cuvs/distance/distance.hpp>
#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>
#include <rtcx/algorithm_planner.hpp>

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::neighbors::cagra::detail {

template <typename DataTag_,
          typename IndexTag_,
          typename DistanceTag_,
          typename QueryTag_,
          typename CodebookTag_,
          typename SampleFilterJitTag_ = tag_cagra_jit_sample_filter_link_absent>
struct CagraPlannerBase : rtcx::algorithm_planner {
  using DataTag            = DataTag_;
  using IndexTag           = IndexTag_;
  using DistanceTag        = DistanceTag_;
  using QueryTag           = QueryTag_;
  using CodebookTag        = CodebookTag_;
  using SampleFilterJitTag = SampleFilterJitTag_;

  explicit CagraPlannerBase(std::string entrypoint, rtcx::launcher_jit_cache& jit_cache)
    : rtcx::algorithm_planner(std::move(entrypoint), jit_cache)
  {
    // Profiling and tuning: extra nvJitLink options for the CAGRA search kernels, space-separated,
    // for every CAGRA entry point (CUVS_CAGRA_JIT_LINK_OPTIONS) and for one
    // (CUVS_CAGRA_JIT_LINK_OPTIONS_<entrypoint>, e.g. _search_single_cta), for example
    // "-lineinfo" (with a -lineinfo build) or "-maxrregcount=40". Read once per process, since
    // the launchers are cached by their fragments.
    for (const std::string& name :
         {std::string("CUVS_CAGRA_JIT_LINK_OPTIONS"),
          std::string("CUVS_CAGRA_JIT_LINK_OPTIONS_") + this->entrypoint}) {
      for (std::string& option : link_options_from_env(name)) {
        this->linktime_extra_options.push_back(std::move(option));
      }
    }
  }

  /// The space-separated words of the environment variable `name` (none if it is unset).
  static std::vector<std::string> link_options_from_env(const std::string& name)
  {
    std::vector<std::string> result;
    const char* options = std::getenv(name.c_str());
    if (options == nullptr) { return result; }
    std::istringstream words(options);
    for (std::string option; words >> option;) {
      result.push_back(option);
    }
    return result;
  }

  /// Standard codebook: workspace fragments always use `pq_bits=0`, `pq_len=0`.
  template <typename CB                                                  = CodebookTag,
            std::enable_if_t<std::is_same_v<CB, tag_codebook_none>, int> = 0>
  void add_setup_workspace_device_function(uint32_t team_size,
                                           uint32_t dataset_block_dim,
                                           uint32_t traversal_bits = 0,
                                           uint32_t traversal_len  = 0)
  {
    // INT8 traversal (pq_bits 8, pq_len 2, no codebook): its own setup puts an int8 query in
    // shared memory. FP8 / NVFP4 traversals use the standard (FP32 query) setup.
    if (traversal_bits == 8 && traversal_len == 2) {
      if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_h> &&
                    std::is_same_v<QueryTag, cuvs::neighbors::detail::tag_f>) {
        dispatch_cagra_standard_team_dim(
          team_size, dataset_block_dim, [&]<uint32_t TeamSz, uint32_t Dim>() {
            // Quantized traversals are built for teams of 8, 16 and 32 only
            // (compute_distance_quantized.hpp never selects the 2- and 4-thread teams).
            if constexpr (TeamSz < 8) {
              RAFT_FAIL("CAGRA quantized traversal: no %u-thread team", TeamSz);
            } else {
              this->add_static_fragment<fragment_tag_setup_workspace<DataTag,
                                                                     IndexTag,
                                                                     DistanceTag,
                                                                     QueryTag,
                                                                     CodebookTag,
                                                                     TeamSz,
                                                                     Dim,
                                                                     8u,
                                                                     2u,
                                                                     tag_smem_f16>>();
            }
          });
        return;
      } else {
        RAFT_FAIL("CAGRA INT8 traversal needs an FP16 dataset");
      }
    }
    auto add = [&]<uint32_t TeamSz, uint32_t Dim, uint32_t PqBitsV, uint32_t PqLenV>() {
      this->add_static_fragment<fragment_tag_setup_workspace<DataTag,
                                                             IndexTag,
                                                             DistanceTag,
                                                             QueryTag,
                                                             CodebookTag,
                                                             TeamSz,
                                                             Dim,
                                                             PqBitsV,
                                                             PqLenV,
                                                             tag_smem_f16>>();
    };
    dispatch_cagra_standard_team_dim(
      team_size, dataset_block_dim, [&add]<uint32_t TeamSz, uint32_t Dim>() {
        add.template operator()<TeamSz, Dim, 0u, 0u>();
      });
  }

  /// VPQ (`tag_codebook_half`): JIT matrix fixes `pq_bits=8`; only `pq_len` is selected at runtime.
  template <typename CB                                                  = CodebookTag,
            std::enable_if_t<std::is_same_v<CB, tag_codebook_half>, int> = 0>
  void add_setup_workspace_device_function(uint32_t team_size,
                                           uint32_t dataset_block_dim,
                                           uint32_t pq_len,
                                           cuvs::neighbors::cagra::internal_dtype smem_dtype)
  {
    if (pq_len != 2 && pq_len != 4 && pq_len != 8) {
      RAFT_FAIL("CAGRA JIT VPQ setup_workspace expects pq_len in {2,4,8} (matrix uses pq_bits=8)");
    }
    auto add =
      [&]<uint32_t TeamSz, uint32_t Dim, uint32_t PqBitsV, uint32_t PqLenV, typename SmemTag>() {
        this->add_static_fragment<fragment_tag_setup_workspace<DataTag,
                                                               IndexTag,
                                                               DistanceTag,
                                                               QueryTag,
                                                               CodebookTag,
                                                               TeamSz,
                                                               Dim,
                                                               PqBitsV,
                                                               PqLenV,
                                                               SmemTag>>();
      };
    auto dispatch_smem = [&]<typename SmemTag>() {
      dispatch_cagra_vpq_team_dim(
        team_size,
        dataset_block_dim,
        pq_len,
        [&add]<uint32_t TeamSz, uint32_t Dim, uint32_t PqBitsV, uint32_t PqLenV>() {
          add.template operator()<TeamSz, Dim, PqBitsV, PqLenV, SmemTag>();
        });
    };
    dispatch_cagra_smem_dtype(smem_dtype, dispatch_smem);
  }

  /// Registers dist_op + normalization + `compute_distance` for standard layout.
  template <typename CB                                                  = CodebookTag,
            std::enable_if_t<std::is_same_v<CB, tag_codebook_none>, int> = 0>
  void add_compute_distance_device_function(cuvs::distance::DistanceType metric,
                                            uint32_t team_size,
                                            uint32_t dataset_block_dim,
                                            uint32_t traversal_bits = 0,
                                            uint32_t traversal_len  = 1)
  {
    // Quantized traversal (search_params::traversal) of an FP16 dataset: the descriptor is the
    // standard one with pq_bits 8 (FP8 E4M3) or 4 (NVFP4) and pq_len 1; only L2 is built.
    if (traversal_bits != 0) {
      if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_h> &&
                    std::is_same_v<QueryTag, cuvs::neighbors::detail::tag_f>) {
        RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                       metric == cuvs::distance::DistanceType::L2Unexpanded,
                     "CAGRA quantized traversal supports only L2 metrics");
        RAFT_EXPECTS(traversal_bits == 8 || traversal_bits == 4,
                     "CAGRA quantized traversal: unknown code width %u",
                     static_cast<unsigned>(traversal_bits));
        dispatch_cagra_standard_team_dim(
          team_size, dataset_block_dim, [&]<uint32_t TeamSz, uint32_t Dim>() {
            if constexpr (TeamSz < 8) {
              RAFT_FAIL("CAGRA quantized traversal: no %u-thread team", TeamSz);
            } else if (traversal_bits == 8 && traversal_len == 2) {
              this->add_static_fragment<fragment_tag_compute_distance<DataTag,
                                                                      IndexTag,
                                                                      DistanceTag,
                                                                      QueryTag,
                                                                      CodebookTag,
                                                                      TeamSz,
                                                                      Dim,
                                                                      8u,
                                                                      2u,
                                                                      tag_smem_f16>>();
            } else if (traversal_bits == 8) {
              this->add_static_fragment<fragment_tag_compute_distance<DataTag,
                                                                      IndexTag,
                                                                      DistanceTag,
                                                                      QueryTag,
                                                                      CodebookTag,
                                                                      TeamSz,
                                                                      Dim,
                                                                      8u,
                                                                      1u,
                                                                      tag_smem_f16>>();
            } else {
              this->add_static_fragment<fragment_tag_compute_distance<DataTag,
                                                                      IndexTag,
                                                                      DistanceTag,
                                                                      QueryTag,
                                                                      CodebookTag,
                                                                      TeamSz,
                                                                      Dim,
                                                                      4u,
                                                                      1u,
                                                                      tag_smem_f16>>();
            }
          });
        return;
      } else {
        RAFT_FAIL("CAGRA quantized traversal needs an FP16 dataset");
      }
    }
    add_dist_op_device_function(metric);
    add_normalization_device_function(metric, team_size, dataset_block_dim);
    auto add = [&]<uint32_t TeamSz, uint32_t Dim, uint32_t PqBitsV, uint32_t PqLenV>() {
      this->add_static_fragment<fragment_tag_compute_distance<DataTag,
                                                              IndexTag,
                                                              DistanceTag,
                                                              QueryTag,
                                                              CodebookTag,
                                                              TeamSz,
                                                              Dim,
                                                              PqBitsV,
                                                              PqLenV,
                                                              tag_smem_f16>>();
    };
    dispatch_cagra_standard_team_dim(
      team_size, dataset_block_dim, [&add]<uint32_t TeamSz, uint32_t Dim>() {
        add.template operator()<TeamSz, Dim, 0u, 0u>();
      });
  }

  /// VPQ: only the `compute_distance` fragment (no standard dist_op / normalization in this path).
  template <typename CB                                                  = CodebookTag,
            std::enable_if_t<std::is_same_v<CB, tag_codebook_half>, int> = 0>
  void add_compute_distance_device_function(uint32_t team_size,
                                            uint32_t dataset_block_dim,
                                            uint32_t pq_len,
                                            cuvs::neighbors::cagra::internal_dtype smem_dtype)
  {
    if (pq_len != 2 && pq_len != 4 && pq_len != 8) {
      RAFT_FAIL("CAGRA JIT VPQ compute_distance expects pq_len in {2,4,8} (matrix uses pq_bits=8)");
    }
    auto add =
      [&]<uint32_t TeamSz, uint32_t Dim, uint32_t PqBitsV, uint32_t PqLenV, typename SmemTag>() {
        this->add_static_fragment<fragment_tag_compute_distance<DataTag,
                                                                IndexTag,
                                                                DistanceTag,
                                                                QueryTag,
                                                                CodebookTag,
                                                                TeamSz,
                                                                Dim,
                                                                PqBitsV,
                                                                PqLenV,
                                                                SmemTag>>();
      };
    auto dispatch_smem = [&]<typename SmemTag>() {
      dispatch_cagra_vpq_team_dim(
        team_size,
        dataset_block_dim,
        pq_len,
        [&add]<uint32_t TeamSz, uint32_t Dim, uint32_t PqBitsV, uint32_t PqLenV>() {
          add.template operator()<TeamSz, Dim, PqBitsV, PqLenV, SmemTag>();
        });
    };
    dispatch_cagra_smem_dtype(smem_dtype, dispatch_smem);
  }

 private:
  template <typename Lambda>
  static void dispatch_cagra_smem_dtype(cuvs::neighbors::cagra::internal_dtype smem_dtype,
                                        Lambda&& l)
  {
    switch (smem_dtype) {
      case cuvs::neighbors::cagra::internal_dtype::F16:
        std::forward<Lambda>(l).template operator()<tag_smem_f16>();
        return;
      case cuvs::neighbors::cagra::internal_dtype::E5M2:
        std::forward<Lambda>(l).template operator()<tag_smem_e5m2>();
        return;
      default: break;
    }
    RAFT_FAIL("Unsupported CAGRA JIT smem_dtype: %u", static_cast<unsigned>(smem_dtype));
  }

  template <typename Lambda>
  static void dispatch_cagra_vpq_team_dim(uint32_t team_size,
                                          uint32_t dataset_block_dim,
                                          uint32_t pq_len,
                                          Lambda&& l)
  {
    switch (pq_len) {
      case 2:
        dispatch_cagra_vpq_pq2_4_team_dim<2u>(
          team_size, dataset_block_dim, std::forward<Lambda>(l));
        return;
      case 4:
        dispatch_cagra_vpq_pq2_4_team_dim<4u>(
          team_size, dataset_block_dim, std::forward<Lambda>(l));
        return;
      case 8:
        dispatch_cagra_vpq_pq8_team_dim(team_size, dataset_block_dim, std::forward<Lambda>(l));
        return;
      default: break;
    }
    RAFT_FAIL("CAGRA JIT VPQ expects pq_len in {2,4,8}; got %u", static_cast<unsigned>(pq_len));
  }

  void add_dist_op_device_function(cuvs::distance::DistanceType metric)
  {
    // dist_op_matrix.json pairs tag_metric_hamming with uint8 query (tag_u8) only; L2/IP/L1 use
    // float query (tag_f). A single switch over metric would still instantiate every case for each
    // QueryTag, pulling in fragment types that have no fatbin (e.g. tag_u8 + L2).
    if constexpr (std::is_same_v<QueryTag, cuvs::neighbors::detail::tag_u8>) {
      if (metric != cuvs::distance::DistanceType::BitwiseHamming) {
        RAFT_FAIL(
          "CAGRA JIT uint8 query layout (tag_u8) only supports BitwiseHamming for dist_op "
          "fragments");
      }
      this->add_static_fragment<fragment_tag_dist_op<QueryTag, DistanceTag, tag_metric_hamming>>();
    } else {
      switch (metric) {
        case cuvs::distance::DistanceType::L2Expanded:
        case cuvs::distance::DistanceType::L2Unexpanded:
          this->add_static_fragment<fragment_tag_dist_op<QueryTag, DistanceTag, tag_metric_l2>>();
          break;
        case cuvs::distance::DistanceType::InnerProduct:
        case cuvs::distance::DistanceType::CosineExpanded:
          // CosineExpanded reuses the InnerProduct dist_op; the cosine normalization is
          // layered on by add_normalization_device_function below.
          this->add_static_fragment<
            fragment_tag_dist_op<QueryTag, DistanceTag, tag_metric_inner_product>>();
          break;
        case cuvs::distance::DistanceType::BitwiseHamming:
          // Matrix only emits hamming dist_op for tag_u8; float-query layout is not built.
          RAFT_FAIL(
            "CAGRA JIT BitwiseHamming dist_op is only registered for uint8_t data / tag_u8 query "
            "layout");
          break;
        case cuvs::distance::DistanceType::L1:
          this->add_static_fragment<fragment_tag_dist_op<QueryTag, DistanceTag, tag_metric_l1>>();
          break;
        default: RAFT_FAIL("Unsupported metric for CAGRA JIT dist_op");
      }
    }
  }

  void add_normalization_device_function(cuvs::distance::DistanceType metric,
                                         uint32_t team_size,
                                         uint32_t dataset_block_dim)
  {
    auto go = [&]<typename NormT>() {
      dispatch_cagra_standard_team_dim(
        team_size, dataset_block_dim, [&]<uint32_t TeamSz, uint32_t Dim>() {
          this->add_static_fragment<fragment_tag_apply_normalization_standard<DataTag,
                                                                              IndexTag,
                                                                              DistanceTag,
                                                                              QueryTag,
                                                                              TeamSz,
                                                                              Dim,
                                                                              NormT>>();
        });
    };
    // tag_u8 is only used for BitwiseHamming query layout; cosine norm fragments are built for
    // float query tag. Use if constexpr so we do not instantiate tag_norm_cosine with tag_u8
    // (a runtime metric check would still pull in those template specializations).
    if constexpr (std::is_same_v<QueryTag, cuvs::neighbors::detail::tag_u8>) {
      go.template operator()<tag_norm_noop>();
    } else if (metric == cuvs::distance::DistanceType::CosineExpanded) {
      go.template operator()<tag_norm_cosine>();
    } else {
      go.template operator()<tag_norm_noop>();
    }
  }

 public:
  // Maps runtime dataset layout (same grid as the JIT matrix) to uint32_t team / block-dim
  // template parameters; CAGRA reads team_size / dataset_block_dim from the host descriptor at
  // planning time.
  template <typename Lambda>
  static void dispatch_cagra_standard_team_dim(uint32_t team_size,
                                               uint32_t dataset_block_dim,
                                               Lambda&& l)
  {
    switch (team_size) {
      case 2:
        if (dataset_block_dim == 32) {
          std::forward<Lambda>(l).template operator()<2u, 32u>();
          return;
        }
        break;
      case 4:
        if (dataset_block_dim == 64) {
          std::forward<Lambda>(l).template operator()<4u, 64u>();
          return;
        }
        break;
      case 8:
        switch (dataset_block_dim) {
          case 128: std::forward<Lambda>(l).template operator()<8u, 128u>(); return;
          case 256: std::forward<Lambda>(l).template operator()<8u, 256u>(); return;
          case 512: std::forward<Lambda>(l).template operator()<8u, 512u>(); return;
          default: break;
        }
        break;
      case 16:
        switch (dataset_block_dim) {
          case 128: std::forward<Lambda>(l).template operator()<16u, 128u>(); return;
          case 256: std::forward<Lambda>(l).template operator()<16u, 256u>(); return;
          case 512: std::forward<Lambda>(l).template operator()<16u, 512u>(); return;
          default: break;
        }
        break;
      case 32:
        switch (dataset_block_dim) {
          case 128: std::forward<Lambda>(l).template operator()<32u, 128u>(); return;
          case 256: std::forward<Lambda>(l).template operator()<32u, 256u>(); return;
          case 512: std::forward<Lambda>(l).template operator()<32u, 512u>(); return;
          default: break;
        }
        break;
      default: break;
    }
    RAFT_FAIL("Unsupported standard team_size / dataset_block_dim for CAGRA JIT: team=%u dim=%u",
              static_cast<unsigned>(team_size),
              static_cast<unsigned>(dataset_block_dim));
  }

  template <uint32_t PqLenV, typename Lambda>
  static void dispatch_cagra_vpq_pq2_4_team_dim(uint32_t team_size,
                                                uint32_t dataset_block_dim,
                                                Lambda&& l)
  {
    switch (team_size) {
      case 8:
        switch (dataset_block_dim) {
          case 128: std::forward<Lambda>(l).template operator()<8u, 128u, 8u, PqLenV>(); return;
          case 256: std::forward<Lambda>(l).template operator()<8u, 256u, 8u, PqLenV>(); return;
          case 512: std::forward<Lambda>(l).template operator()<8u, 512u, 8u, PqLenV>(); return;
          default: break;
        }
        break;
      case 16:
        switch (dataset_block_dim) {
          case 128: std::forward<Lambda>(l).template operator()<16u, 128u, 8u, PqLenV>(); return;
          case 256: std::forward<Lambda>(l).template operator()<16u, 256u, 8u, PqLenV>(); return;
          case 512: std::forward<Lambda>(l).template operator()<16u, 512u, 8u, PqLenV>(); return;
          default: break;
        }
        break;
      case 32:
        switch (dataset_block_dim) {
          case 128: std::forward<Lambda>(l).template operator()<32u, 128u, 8u, PqLenV>(); return;
          case 256: std::forward<Lambda>(l).template operator()<32u, 256u, 8u, PqLenV>(); return;
          case 512: std::forward<Lambda>(l).template operator()<32u, 512u, 8u, PqLenV>(); return;
          default: break;
        }
        break;
      default: break;
    }
    RAFT_FAIL(
      "Unsupported VPQ pq_len=%u team_size / dataset_block_dim for CAGRA JIT: team=%u dim=%u",
      static_cast<unsigned>(PqLenV),
      static_cast<unsigned>(team_size),
      static_cast<unsigned>(dataset_block_dim));
  }

  template <typename Lambda>
  static void dispatch_cagra_vpq_pq8_team_dim(uint32_t team_size,
                                              uint32_t dataset_block_dim,
                                              Lambda&& l)
  {
    switch (team_size) {
      case 4:
        switch (dataset_block_dim) {
          case 128: std::forward<Lambda>(l).template operator()<4u, 128u, 8u, 8u>(); return;
          default: break;
        }
        break;
      case 8:
        switch (dataset_block_dim) {
          case 256: std::forward<Lambda>(l).template operator()<8u, 256u, 8u, 8u>(); return;
          default: break;
        }
        break;
      case 16:
        switch (dataset_block_dim) {
          case 512: std::forward<Lambda>(l).template operator()<16u, 512u, 8u, 8u>(); return;
          default: break;
        }
        break;
      case 32:
        switch (dataset_block_dim) {
          case 1024: std::forward<Lambda>(l).template operator()<32u, 1024u, 8u, 8u>(); return;
          default: break;
        }
        break;
      default: break;
    }
    RAFT_FAIL(
      "Unsupported VPQ pq_len=8 team_size / dataset_block_dim for CAGRA JIT: team=%u dim=%u",
      static_cast<unsigned>(team_size),
      static_cast<unsigned>(dataset_block_dim));
  }

  void add_sample_filter_device_function(
    std::unique_ptr<rtcx::udf_fatbin_fragment> udf_fragment = nullptr)
  {
    if constexpr (std::is_same_v<SampleFilterJitTag_, tag_cagra_jit_sample_filter_link_absent>) {
      RAFT_EXPECTS(udf_fragment == nullptr, "Unexpected CAGRA sample-filter UDF fragment");
    } else if constexpr (std::is_same_v<SampleFilterJitTag_,
                                        cuvs::neighbors::detail::tag_filter_udf>) {
      RAFT_EXPECTS(udf_fragment != nullptr, "CAGRA UDF filter requires a JIT-LTO fragment");
      this->add_fragment(std::move(udf_fragment));
    } else {
      RAFT_EXPECTS(udf_fragment == nullptr, "Built-in CAGRA sample filters use static fragments");
      this->add_static_fragment<fragment_tag_sample_filter<cuvs::neighbors::detail::tag_bitset_u32,
                                                           cuvs::neighbors::detail::tag_index_u32,
                                                           SampleFilterJitTag_>>();
    }
  }
};

}  // namespace cuvs::neighbors::cagra::detail
