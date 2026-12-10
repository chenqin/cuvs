/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */
#pragma once

#include "ann_types.hpp"
#include "blob.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace cuvs::bench {

template <typename CarrierT>
void generate_bernoulli(CarrierT* data,
                        size_t words,
                        double p,
                        std::optional<uint64_t> seed = std::nullopt)
{
  constexpr size_t kBitsPerCarrierValue = sizeof(CarrierT) * 8;
  std::mt19937_64 gen(seed.has_value() ? *seed : std::random_device{}());
  std::bernoulli_distribution d(p);
  for (size_t i = 0; i < words; i++) {
    CarrierT word = 0;
    for (size_t j = 0; j < kBitsPerCarrierValue; j++) {
      word |= CarrierT{d(gen)} << j;
    }
    data[i] = word;
  }
};

template <typename T>
struct ground_truth_map {
  using bitset_carrier_type                      = uint32_t;
  static constexpr uint32_t kMaxQueriesForRecall = 10'000;

  explicit ground_truth_map(std::string file_name,
                            uint32_t n_queries,
                            std::optional<blob<bitset_carrier_type>>& filter_bitset,
                            size_t n_filters               = 1,
                            size_t filter_stride_words     = 0,
                            const uint32_t* query_filters  = nullptr,
                            bool groundtruth_filtered      = false)
    : gt_maps_(n_queries)
  {
    auto ground_truth_set = blob<T>(file_name);
    max_k_                = ground_truth_set.n_cols();
    auto filter           = [&](int query_idx, T i) -> bool {
      if constexpr (std::is_signed_v<T>) {
        if (i < 0) { return false; }
      }
      if (groundtruth_filtered || !filter_bitset.has_value()) { return true; }
      size_t f_id = 0;
      if (query_filters != nullptr) {
        f_id = static_cast<size_t>(query_filters[query_idx]);
        if (f_id == std::numeric_limits<uint32_t>::max()) { return true; }
        if (f_id >= n_filters) {
          throw std::out_of_range("query_filter id out of range in ground_truth_map");
        }
      }
      const auto* bits =
        filter_bitset->data(MemoryType::kHostMmap) + f_id * filter_stride_words;
      const auto ui = static_cast<size_t>(i);
      return (bits[ui >> 5] & (uint32_t{1} << (ui & 31))) != 0;
    };
    // Avoid CPU oversubscription when parallelizing recall calculation loop
    int num_map_building_worker_threads =
      static_cast<int>(std::thread::hardware_concurrency()) - 1;  // -1 for the main thread
    if (num_map_building_worker_threads < 0) { num_map_building_worker_threads = 0; }
    std::vector<std::thread> gt_map_building_workers;
    gt_map_building_workers.reserve(num_map_building_worker_threads);
    int chunk_size    = n_queries / (num_map_building_worker_threads + 1);
    int remainder     = n_queries % (num_map_building_worker_threads + 1);
    stride_           = (n_queries - 1) / kMaxQueriesForRecall + 1;  // round-up division
    auto build_gt_map = [&](int start, int end, int /*tid*/) -> void {
      for (int query_idx = start; query_idx < end; ++query_idx) {
        if (query_idx % stride_) continue;
        uint32_t filtered_rank = 0;
        for (std::uint32_t neighbor_rank = 0; neighbor_rank < max_k_; ++neighbor_rank) {
          auto id = ground_truth_set.data()[query_idx * max_k_ + neighbor_rank];
          if (!filter(query_idx, id)) { continue; }
          if (gt_maps_[query_idx].count(id)) {
            throw std::invalid_argument(
              "Duplicate neighbor id found in ground truth set for query " +
              std::to_string(query_idx));
          }
          gt_maps_[query_idx][id] = static_cast<T>(filtered_rank++);
        }
      }
    };
    // Prewarm any lazily-initialized state on the main thread (e.g. memory-mapped
    // buffers inside `blob<T>::data()`) before dispatching worker threads, so the
    // workers only ever read already-initialized state through `data()`. This
    // protects this parallel section against any future lazy paths added inside
    // blob.hpp that may not be internally synchronized.
    (void)ground_truth_set.data();
    if (filter_bitset.has_value()) { (void)filter_bitset->data(MemoryType::kHostMmap); }
    // launch worker threads
    int start = 0;
    for (int tid = 0; tid < num_map_building_worker_threads; tid++) {
      int end = start + chunk_size;
      if (tid < remainder) { ++end; }
      gt_map_building_workers.emplace_back(build_gt_map, start, end, tid);
      start = end;
    }
    // main thread works on last chunk
    build_gt_map(start, n_queries, num_map_building_worker_threads);
    // join all worker threads
    for (auto& worker : gt_map_building_workers) {
      worker.join();
    }
  }

  [[nodiscard]] auto max_k() const -> uint32_t { return max_k_; }

  [[nodiscard]] auto count_short_queries(uint32_t k) const -> size_t
  {
    size_t n_short = 0;
    for (size_t q = 0; q < gt_maps_.size(); q += static_cast<size_t>(stride_)) {
      if (gt_maps_[q].size() < static_cast<size_t>(k)) { ++n_short; }
    }
    return n_short;
  }

  template <typename index_type>
  [[nodiscard]] auto count_matches(size_t query_idx, const index_type* candidates, uint32_t k) const
    -> std::pair<size_t, size_t>
  {
    if (query_idx >= gt_maps_.size() || gt_maps_[query_idx].empty()) return {0, 0};

    size_t matching = 0;
    if (k <= 128) {
      for (uint32_t i = 0; i < k; ++i) {
        auto act_idx = candidates[i];
        bool dup     = false;
        for (uint32_t j = 0; j < i; ++j) {
          if (candidates[j] == act_idx) {
            dup = true;
            break;
          }
        }
        if (dup) { continue; }
        auto it = gt_maps_[query_idx].find(act_idx);
        if (it != gt_maps_[query_idx].end() && static_cast<uint32_t>(it->second) < k) {
          ++matching;
        }
      }
    } else {
      std::unordered_set<index_type> seen;
      seen.reserve(k);
      for (uint32_t i = 0; i < k; ++i) {
        auto act_idx = candidates[i];
        if (!seen.insert(act_idx).second) { continue; }
        auto it = gt_maps_[query_idx].find(act_idx);
        if (it != gt_maps_[query_idx].end() && static_cast<uint32_t>(it->second) < k) {
          ++matching;
        }
      }
    }
    size_t total = std::min(gt_maps_[query_idx].size(), static_cast<size_t>(k));
    return {matching, total};
  }

 private:
  // Hash maps of {id, filtered_rank} for up to kMaxQueriesForRecall queries in the ground truth set
  std::vector<std::unordered_map<T, T>> gt_maps_;
  uint32_t max_k_ = 0;  // number of nearest neighbors in the ground truth
  int stride_     = 1;
};

template <typename DataT, typename IdxT = int32_t>
struct dataset {
 public:
  using bitset_carrier_type = typename ground_truth_map<IdxT>::bitset_carrier_type;
  static inline constexpr size_t kBitsPerCarrierValue = sizeof(bitset_carrier_type) * 8;

 private:
  std::string name_;
  std::string distance_;
  blob<DataT> base_set_;
  blob<DataT> query_set_;
  std::optional<blob<bitset_carrier_type>> filter_bitset_;
  std::optional<blob<uint32_t>> query_filters_;
  std::optional<ground_truth_map<IdxT>> ground_truth_map_;
  std::optional<size_t> filter_pass_count_;
  std::vector<uint64_t> filter_pass_counts_;
  size_t n_filters_{0};
  size_t filter_words_{0};
  size_t base_n_rows_{0};

  // Protects the lazy mutations of the blobs accessed by multiple threads
  mutable std::mutex mutex_;
  // The dim can be read either from the training set or from the query set.
  // This cache variable is filled from either of the two sets loaded first.
  mutable std::atomic<int> dim_ = -1;

  // Cache the dim value from the passed blob.
  inline void cache_dim(const blob<DataT>& blob) const
  {
    if (dim_.load(std::memory_order_relaxed) == -1) {
      dim_.store(static_cast<int>(blob.n_cols()), std::memory_order_relaxed);
    }
  }

 public:
  dataset(std::string name,
          std::string base_file,
          uint32_t subset_first_row,
          uint32_t subset_size,
          std::string query_file,
          std::string distance,
          std::optional<std::string> groundtruth_neighbors_file,
          std::optional<double> filtering_rate         = std::nullopt,
          std::optional<uint64_t> filter_seed          = std::nullopt,
          std::optional<std::string> filter_file       = std::nullopt,
          bool groundtruth_filtered                    = false,
          std::optional<std::string> query_filter_file = std::nullopt)
    : name_{std::move(name)},
      distance_{std::move(distance)},
      base_set_{base_file, subset_first_row, subset_size},
      query_set_{query_file}
  {
    auto resolve_n_rows = [&]() -> size_t {
      auto r = static_cast<size_t>(subset_size) + static_cast<size_t>(subset_first_row);
      if (subset_size == 0) { r = base_set_size(); }
      return r;
    };

    if (filter_file.has_value()) {
      auto n_rows              = resolve_n_rows();
      base_n_rows_             = n_rows;
      const size_t expected_w  = (n_rows - 1) / kBitsPerCarrierValue + 1;
      blob<bitset_carrier_type> loaded_bitset{*filter_file};
      const size_t f_rows = loaded_bitset.n_rows();
      const size_t f_cols = loaded_bitset.n_cols();
      if (query_filter_file.has_value()) {
        if (f_rows == 0 || f_cols < expected_w) {
          throw std::invalid_argument("multi-filter bitset file too narrow: expected >= " +
                                      std::to_string(expected_w) + " uint32 words per row");
        }
        n_filters_    = f_rows;
        filter_words_ = f_cols;
        query_filters_.emplace(*query_filter_file);
        if (query_filters_->n_rows() != query_set_.n_rows() || query_filters_->n_cols() != 1) {
          throw std::invalid_argument("query_filter_file shape mismatch with query_file");
        }
        const auto* bits = loaded_bitset.data(MemoryType::kHostMmap);
        filter_pass_counts_.resize(n_filters_);
        for (size_t fi = 0; fi < n_filters_; ++fi) {
          filter_pass_counts_[fi] = count_bitset_passing_bits(bits + fi * filter_words_, n_rows);
        }
        const auto* qf = query_filters_->data(MemoryType::kHostMmap);
        for (size_t qi = 0; qi < query_filters_->n_rows(); ++qi) {
          if (qf[qi] != std::numeric_limits<uint32_t>::max() && qf[qi] >= n_filters_) {
            throw std::out_of_range("query_filter_file contains out-of-range filter id");
          }
        }
      } else {
        if (f_rows * f_cols < expected_w) {
          throw std::invalid_argument("filter_file has fewer words than required for base_file");
        }
        n_filters_         = 1;
        filter_words_      = expected_w;
        filter_pass_count_ = count_bitset_passing_bits(
          loaded_bitset.data(MemoryType::kHostMmap), n_rows);
      }
      filter_bitset_.emplace(std::move(loaded_bitset));
    } else if (filtering_rate.has_value()) {
      auto n_rows       = resolve_n_rows();
      base_n_rows_      = n_rows;
      auto bitset_size  = (n_rows - 1) / kBitsPerCarrierValue + 1;
      n_filters_        = 1;
      filter_words_     = bitset_size;
      blob_file<bitset_carrier_type> bitset_blob_file{static_cast<uint32_t>(bitset_size), 1};
      blob_mmap<bitset_carrier_type> bitset_blob{
        std::move(bitset_blob_file), false, HugePages::kDisable};
      generate_bernoulli(const_cast<bitset_carrier_type*>(bitset_blob.data()),
                         bitset_size,
                         1.0 - filtering_rate.value(),
                         filter_seed);
      filter_pass_count_ = count_bitset_passing_bits(bitset_blob.data(), n_rows);
      filter_bitset_.emplace(std::move(bitset_blob));
    }

    if (groundtruth_neighbors_file.has_value()) {
      const uint32_t* qf_ptr =
        query_filters_.has_value() ? query_filters_->data(MemoryType::kHostMmap) : nullptr;
      ground_truth_map_.emplace(ground_truth_map<IdxT>{groundtruth_neighbors_file.value(),
                                                       query_set_.n_rows(),
                                                       filter_bitset_,
                                                       n_filters_,
                                                       filter_words_,
                                                       qf_ptr,
                                                       groundtruth_filtered});
    }
  }

  [[nodiscard]] auto name() const -> std::string { return name_; }
  [[nodiscard]] auto distance() const -> std::string { return distance_; }
  [[nodiscard]] auto dim() const -> int
  {
    auto d = dim_.load(std::memory_order_relaxed);
    if (d > -1) { return d; }
    std::lock_guard<std::mutex> lock(mutex_);
    // Otherwise, try reading both (one of the two sets may be missing)
    try {
      d = static_cast<int>(query_set_.n_cols());
    } catch (const std::runtime_error& e) {
      // Any exception raised above will re-raise next time we try to access the query set.
      query_set_.reset_lazy_state();
      // If the query set is not accessible, use the base set.
      // Don't catch the exception here, because we have nothing else to do anyway.
      d = static_cast<int>(base_set_.n_cols());
    }
    dim_.store(d, std::memory_order_relaxed);
    return d;
  }
  [[nodiscard]] auto max_k() const -> uint32_t
  {
    if (ground_truth_map_.has_value()) { return ground_truth_map_->max_k(); }
    return 0;
  }
  [[nodiscard]] auto base_set_size() const -> size_t
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto r = base_set_.n_rows();
    cache_dim(base_set_);
    return r;
  }
  [[nodiscard]] auto query_set_size() const -> size_t
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto r = query_set_.n_rows();
    cache_dim(query_set_);
    return r;
  }

  [[nodiscard]] auto gt_maps() const -> const std::optional<ground_truth_map<IdxT>>&
  {
    return ground_truth_map_;
  }

  [[nodiscard]] auto query_set() const -> const DataT*
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* r = query_set_.data();
    cache_dim(query_set_);
    return r;
  }
  [[nodiscard]] auto query_set(MemoryType memory_type,
                               HugePages request_hugepages_2mb = HugePages::kDisable) const
    -> const DataT*
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* r = query_set_.data(memory_type, request_hugepages_2mb);
    cache_dim(query_set_);
    return r;
  }

  [[nodiscard]] auto base_set() const -> const DataT*
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* r = base_set_.data();
    cache_dim(base_set_);
    return r;
  }
  [[nodiscard]] auto base_set(MemoryType memory_type,
                              HugePages request_hugepages_2mb = HugePages::kDisable) const
    -> const DataT*
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto* r = base_set_.data(memory_type, request_hugepages_2mb);
    cache_dim(base_set_);
    return r;
  }

  [[nodiscard]] auto filter_bitset() const -> const bitset_carrier_type*
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (filter_bitset_.has_value()) { return filter_bitset_->data(); }
    return nullptr;
  }

  [[nodiscard]] auto filter_bitset(MemoryType memory_type,
                                   HugePages request_hugepages_2mb = HugePages::kDisable) const
    -> const bitset_carrier_type*
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (filter_bitset_.has_value()) {
      return filter_bitset_->data(memory_type, request_hugepages_2mb);
    }
    return nullptr;
  }

  [[nodiscard]] auto filter_pass_count() const -> std::optional<size_t>
  {
    return filter_pass_count_;
  }
  [[nodiscard]] auto filter_pass_counts() const -> const std::vector<uint64_t>&
  {
    return filter_pass_counts_;
  }
  [[nodiscard]] auto n_filters() const -> size_t { return n_filters_; }
  [[nodiscard]] auto filter_words() const -> size_t { return filter_words_; }
  [[nodiscard]] auto base_n_rows() const -> size_t { return base_n_rows_; }
  [[nodiscard]] auto query_filters() const -> const uint32_t*
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (query_filters_.has_value()) { return query_filters_->data(MemoryType::kHostMmap); }
    return nullptr;
  }
};

}  // namespace  cuvs::bench
