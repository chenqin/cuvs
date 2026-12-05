/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Serves filtered CAGRA searches from many caller threads through a shared job queue drained by a
// batching dispatcher thread.
//
//  - A caller submits a job (a query and the device bitset of the rows that query may return) into
//    one lock-free bounded queue. The job is its own ticket: `submit` returns at once, and the
//    caller waits on the ticket when it needs the result.
//  - When one of its CUDA streams is free, the dispatcher takes whatever is queued, up to a batch
//    limit, and makes ONE cagra::search call for the batch with `search_params::query_bitsets` (one
//    bitset pointer per query) and `filter_expansion = PASSING_TWO_HOP`. It queues the copy of the
//    results and an event, and goes on. It polls the events without blocking, hands each result to
//    its ticket and frees the stream. Several batches are in flight on separate streams.
//
// What lets the search call return without waiting for the GPU:
//  - The device memory resource is a pool, and every stream has its own raft handle with its own
//    pooled workspace (`raft::resource::set_workspace_to_pool_resource`). Without a pool the call
//    waits inside the free of its scratch buffers.
//  - The library frees its scratch buffers at return while the kernels are still queued, and the
//    stream's pinned input, pointer array and result buffers are in use until the batch completes,
//    so a stream (with its handle and buffers) takes a new batch only after the event of its
//    previous batch has completed.
//  - The copies use page-locked (pinned) host buffers; a copy to pageable memory waits.
//
// With several GPUs, each GPU gets its own dispatcher thread on the same queue, with its own copy
// of the index and of the bitsets; a ticket then carries a filter id instead of a device address.
//
// Usage: CAGRA_BATCHED_DISPATCH_EXAMPLE [--rows N] [--dim D] [--queries Q] [--callers C]
//                                       [--batch B] [--streams S]
// The exit status is 0 when every check passes.

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/random/make_blobs.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

namespace cagra       = cuvs::neighbors::cagra;
using bitset_filter_t = cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>;
using bitset_view_t   = cuvs::core::bitset_view<uint32_t, int64_t>;

constexpr int64_t top_k = 10;

/** Rows [first, first + n) of a row-major device matrix with `width` columns. */
template <typename T>
auto device_rows(T* data, int64_t first, int64_t n, int64_t width)
{
  return raft::make_device_matrix_view<T, int64_t>(data + first * width, n, width);
}

// The ticket and the queue: plain C++, no CUDA.

/**
 * One search job, and its own ticket: the caller fills the inputs, submits it and waits on it.
 * The dispatcher still touches the ticket (to wake the caller) after `wait` can see the result,
 * so a ticket must stay alive until the dispatcher can no longer notify it: here, until `stop()`.
 */
struct search_ticket {
  enum : int { kIdle, kQueued, kDone, kFailed };

  const float* query     = nullptr;  // host: `dim` values, valid until the ticket is done
  const uint32_t* bitset = nullptr;  // device: the words of this query's filter, valid until done
  uint32_t* neighbors    = nullptr;  // host: `top_k` ids, written by the dispatcher
  float* distances       = nullptr;  // host: `top_k` distances, written by the dispatcher
  std::atomic<int> state{kIdle};

  /** Sleep until the dispatcher has finished the job. True when it succeeded. */
  bool wait() const
  {
    int s = state.load(std::memory_order_acquire);
    while (s == kQueued) {
      state.wait(s, std::memory_order_acquire);
      s = state.load(std::memory_order_acquire);
    }
    return s == kDone;
  }

  /** Dispatcher: publish the result and wake the caller. */
  void finish(bool ok)
  {
    state.store(ok ? kDone : kFailed, std::memory_order_release);
    state.notify_all();
  }
};

/**
 * A bounded multi-producer / multi-consumer queue of tickets (D. Vyukov's ring: one sequence number
 * per cell). Neither side takes a lock or blocks; a caller that finds the ring full retries, which
 * is the back-pressure. `signal_` lets an idle dispatcher sleep until the next submit.
 */
class job_queue {
 public:
  explicit job_queue(size_t capacity) : cells_(capacity), mask_(capacity - 1)
  {
    if (capacity < 2 || (capacity & mask_) != 0) {
      throw std::invalid_argument("job_queue: the capacity must be a power of two");
    }
    for (size_t i = 0; i < capacity; i++) {
      cells_[i].seq.store(i, std::memory_order_relaxed);
    }
  }

  /** Caller: queue a ticket. Returns at once, unless the ring is full: then it retries. */
  void submit(search_ticket& t)
  {
    t.state.store(search_ticket::kQueued, std::memory_order_relaxed);
    while (!try_push(&t)) {
      std::this_thread::yield();
    }
    signal_.fetch_add(1, std::memory_order_release);
    signal_.notify_one();
  }

  bool try_pop(search_ticket*& t)
  {
    size_t pos = tail_.load(std::memory_order_relaxed);
    for (;;) {
      cell& c       = cells_[pos & mask_];
      size_t seq    = c.seq.load(std::memory_order_acquire);
      auto distance = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos + 1);
      if (distance == 0) {
        if (tail_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
          t = c.ticket;
          c.seq.store(pos + mask_ + 1, std::memory_order_release);
          return true;
        }
      } else if (distance < 0) {
        return false;  // empty
      } else {
        pos = tail_.load(std::memory_order_relaxed);
      }
    }
  }

  /** Dispatcher: read the signal, look at the queue, then sleep with `wait_for_jobs(signal)`. */
  [[nodiscard]] uint32_t signal() const { return signal_.load(std::memory_order_acquire); }
  void wait_for_jobs(uint32_t seen) const { signal_.wait(seen, std::memory_order_acquire); }

  /**
   * No more submits: wakes the dispatcher so that it ends once the queue is drained. Call it only
   * after every submit has returned (main joins the callers first); a later job may never be run.
   */
  void close()
  {
    closed_.store(true, std::memory_order_release);
    signal_.fetch_add(1, std::memory_order_release);
    signal_.notify_all();
  }
  [[nodiscard]] bool closed() const { return closed_.load(std::memory_order_acquire); }

 private:
  struct cell {
    std::atomic<size_t> seq;
    search_ticket* ticket = nullptr;
  };

  bool try_push(search_ticket* t)
  {
    size_t pos = head_.load(std::memory_order_relaxed);
    for (;;) {
      cell& c       = cells_[pos & mask_];
      size_t seq    = c.seq.load(std::memory_order_acquire);
      auto distance = static_cast<intptr_t>(seq) - static_cast<intptr_t>(pos);
      if (distance == 0) {
        if (head_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
          c.ticket = t;
          c.seq.store(pos + 1, std::memory_order_release);
          return true;
        }
      } else if (distance < 0) {
        return false;  // full
      } else {
        pos = head_.load(std::memory_order_relaxed);
      }
    }
  }

  std::vector<cell> cells_;
  const size_t mask_;
  alignas(64) std::atomic<size_t> head_{0};
  alignas(64) std::atomic<size_t> tail_{0};
  alignas(64) std::atomic<uint32_t> signal_{0};
  std::atomic<bool> closed_{false};
};

// The dispatcher: one thread per GPU, a few streams, one cagra::search call per batch.

/** A raft handle on `stream` with a workspace pool of its own. */
raft::device_resources make_stream_resources(rmm::cuda_stream const& stream, size_t workspace_bytes)
{
  raft::device_resources res;
  raft::resource::set_cuda_stream(res, cuda::stream_ref{stream.value()});
  raft::resource::set_workspace_to_pool_resource(res, workspace_bytes);
  return res;
}

/**
 * One stream of the dispatcher and everything one batch on it needs. The input is gathered into a
 * pinned buffer laid out like the device buffer, [bitset pointers][padding][queries], so a batch
 * goes to the device in one copy. The pointer array is read by the search kernels, so it must stay
 * valid until the batch's event has completed.
 */
struct stream_slot {
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};  // first: destroyed last
  raft::device_resources res;
  cudaEvent_t done = nullptr;
  int64_t queries_offset;  // bytes: where the queries start in the input buffers
  raft::pinned_vector<uint8_t, int64_t> h_input;
  raft::device_vector<uint8_t, int64_t> d_input;
  raft::device_matrix<uint32_t, int64_t> d_neighbors;
  raft::device_matrix<float, int64_t> d_distances;
  raft::pinned_matrix<uint32_t, int64_t> h_neighbors;
  raft::pinned_matrix<float, int64_t> h_distances;
  std::vector<search_ticket*> tickets;  // the batch gathered or in flight
  bool busy = false;                    // a batch is in flight

  stream_slot(int64_t max_batch, int64_t dim, size_t workspace_bytes)
    : res(make_stream_resources(stream, workspace_bytes)),
      queries_offset((max_batch * int64_t(sizeof(void*)) + 255) / 256 * 256),
      h_input(raft::make_pinned_vector<uint8_t, int64_t>(
        res, queries_offset + max_batch * dim * int64_t(sizeof(float)))),
      d_input(raft::make_device_vector<uint8_t, int64_t>(res, h_input.size())),
      d_neighbors(raft::make_device_matrix<uint32_t, int64_t>(res, max_batch, top_k)),
      d_distances(raft::make_device_matrix<float, int64_t>(res, max_batch, top_k)),
      h_neighbors(raft::make_pinned_matrix<uint32_t, int64_t>(res, max_batch, top_k)),
      h_distances(raft::make_pinned_matrix<float, int64_t>(res, max_batch, top_k))
  {
    RAFT_CUDA_TRY(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    tickets.reserve(max_batch);
  }
  ~stream_slot()  // not copyable: rmm::cuda_stream is move-only
  {
    stream.synchronize_no_throw();
    cudaEventDestroy(done);
  }
};

class batch_dispatcher {
 public:
  /**
   * `index` and `params` are those of every batch. `placeholder_bitset` is the bitset of the
   * `bitset_filter` passed with every call: it selects the filtered search, but with
   * `query_bitsets` its bits are not read. The library keeps a device copy of every distinct bitset
   * filter it is given for the life of the process, so the dispatcher passes the same filter object
   * with every call and never makes a new bitset_filter per batch.
   */
  batch_dispatcher(int device,
                   cagra::index<float, uint32_t> const& index,
                   cagra::search_params const& params,
                   const uint32_t* placeholder_bitset,
                   job_queue& queue,
                   int n_streams,
                   int64_t max_batch)
    : device_(device),
      index_(index),
      params_(params),
      filter_(bitset_view_t(const_cast<uint32_t*>(placeholder_bitset), index.size())),
      queue_(queue),
      max_batch_(max_batch)
  {
    RAFT_CUDA_TRY(cudaSetDevice(device_));
    // Scratch of one batch, with room to spare; a batch that needs more fails with out_of_memory.
    const size_t workspace_bytes = size_t(256) << 20;
    for (int i = 0; i < n_streams; i++) {
      slots_.push_back(std::make_unique<stream_slot>(max_batch, index.dim(), workspace_bytes));
    }
  }

  void start()
  {
    thread_ = std::thread([this] { run(); });
  }
  /** After every submit has returned: close the queue, let the dispatcher drain it, join it. */
  void stop()
  {
    queue_.close();
    if (thread_.joinable()) { thread_.join(); }
  }
  ~batch_dispatcher() { stop(); }

  int64_t batches() const { return batches_; }
  int64_t jobs() const { return jobs_; }
  int peak_in_flight() const { return peak_in_flight_; }

 private:
  void run()
  {
    RAFT_CUDA_TRY(cudaSetDevice(device_));
    for (;;) {
      // Read the queue's signal and state before looking at the queue, so that a job submitted
      // after this point always wakes the sleep below.
      const uint32_t seen = queue_.signal();
      const bool no_more  = queue_.closed();
      bool progress       = false;
      bool queue_may_hold = true;  // until a pop finds it empty
      int in_flight       = 0;

      // 1. Finished batches: hand out the results and free the stream.
      for (auto& s : slots_) {
        if (s->busy && poll(*s)) { progress = true; }
      }
      // 2. Free streams: take what is queued, up to the batch limit, and launch it.
      for (auto& s : slots_) {
        if (!s->busy && queue_may_hold) {
          search_ticket* t = nullptr;
          while (int64_t(s->tickets.size()) < max_batch_ && queue_.try_pop(t)) {
            s->tickets.push_back(t);
          }
          if (s->tickets.empty()) {
            queue_may_hold = false;
          } else {
            gather(*s);
            launch(*s);
            progress = true;
          }
        }
        in_flight += s->busy ? 1 : 0;
      }

      if (progress) { continue; }
      if (in_flight > 0) {
        // Only the GPU can make progress: poll again shortly. A latency-critical server would spin
        // or yield here instead of sleeping.
        std::this_thread::sleep_for(std::chrono::microseconds(20));
      } else if (no_more) {
        return;  // closed, drained, nothing in flight
      } else {
        queue_.wait_for_jobs(seen);  // idle: sleep until a caller submits
      }
    }
  }

  /** Copy the batch's bitset pointers and queries into the pinned input buffer. */
  void gather(stream_slot& s)
  {
    auto* pointers    = reinterpret_cast<const uint32_t**>(s.h_input.data_handle());
    auto* queries     = reinterpret_cast<float*>(s.h_input.data_handle() + s.queries_offset);
    const int64_t dim = index_.dim();
    for (size_t i = 0; i < s.tickets.size(); i++) {
      pointers[i] = s.tickets[i]->bitset;
      std::memcpy(queries + i * dim, s.tickets[i]->query, dim * sizeof(float));
    }
  }

  /** Queue the whole batch on the stream: input copy, search, result copies, event. No waits. */
  void launch(stream_slot& s)
  {
    const auto n      = int64_t(s.tickets.size());
    const int64_t dim = index_.dim();
    auto stream       = raft::resource::get_cuda_stream(s.res);  // raft::copy is asynchronous
    try {
      raft::copy(s.d_input.data_handle(),
                 s.h_input.data_handle(),
                 s.queries_offset + n * dim * sizeof(float),
                 stream);
      cagra::search_params p = params_;
      p.query_bitsets        = reinterpret_cast<const uint32_t* const*>(s.d_input.data_handle());
      auto queries = reinterpret_cast<const float*>(s.d_input.data_handle() + s.queries_offset);
      cagra::search(s.res,
                    p,
                    index_,
                    device_rows(queries, 0, n, dim),
                    device_rows(s.d_neighbors.data_handle(), 0, n, top_k),
                    device_rows(s.d_distances.data_handle(), 0, n, top_k),
                    filter_);
      raft::copy(s.h_neighbors.data_handle(), s.d_neighbors.data_handle(), n * top_k, stream);
      raft::copy(s.h_distances.data_handle(), s.d_distances.data_handle(), n * top_k, stream);
      RAFT_CUDA_TRY(cudaEventRecord(s.done, stream.get()));
      s.busy = true;
    } catch (std::exception const& e) {
      std::cerr << "batch of " << n << " failed: " << e.what() << std::endl;
      s.stream.synchronize_no_throw();  // the input copy may still read the pinned buffer
      finish_batch(s, false);
      return;
    }
    // Batches in flight: this one and the earlier ones whose events have not completed. Had the
    // search call waited for the GPU, the earlier ones would be done and this would stay at 1.
    int in_flight = 1;
    for (auto& o : slots_) {
      in_flight += (o.get() != &s && o->busy && cudaEventQuery(o->done) == cudaErrorNotReady);
    }
    peak_in_flight_ = std::max(peak_in_flight_.load(), in_flight);
  }

  /** Non-blocking: if the stream's batch has finished, hand out its results. */
  bool poll(stream_slot& s)
  {
    const cudaError_t status = cudaEventQuery(s.done);
    if (status == cudaErrorNotReady) { return false; }
    if (status != cudaSuccess) {
      std::cerr << "batch failed on the GPU: " << cudaGetErrorString(status) << std::endl;
    }
    finish_batch(s, status == cudaSuccess);
    return true;
  }

  /** Hand the results of the stream's batch (or its failure) to the tickets; free the stream. */
  void finish_batch(stream_slot& s, bool ok)
  {
    for (size_t i = 0; ok && i < s.tickets.size(); i++) {
      std::copy_n(s.h_neighbors.data_handle() + i * top_k, top_k, s.tickets[i]->neighbors);
      std::copy_n(s.h_distances.data_handle() + i * top_k, top_k, s.tickets[i]->distances);
    }
    if (ok) {
      batches_ += 1;
      jobs_ += int64_t(s.tickets.size());
    }
    for (auto* t : s.tickets) {
      t->finish(ok);
    }
    s.tickets.clear();
    s.busy = false;
  }

  int device_;
  cagra::index<float, uint32_t> const& index_;
  cagra::search_params params_;
  bitset_filter_t filter_;
  job_queue& queue_;
  int64_t max_batch_;
  std::vector<std::unique_ptr<stream_slot>> slots_;
  std::thread thread_;
  std::atomic<int64_t> batches_{0}, jobs_{0};
  std::atomic<int> peak_in_flight_{0};
};

// Data, filters, exact answers and checks.

__host__ __device__ inline uint64_t mix64(uint64_t x)
{
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

/**
 * One random bitset per query, `words_per_query` words each. Query q passes each row with its own
 * probability, between 10% and 30%. One thread writes one word.
 */
__global__ void make_random_bitsets(
  uint32_t* words, int64_t n_queries, int64_t n_rows, int64_t words_per_query, uint64_t seed)
{
  const int64_t w = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (w >= n_queries * words_per_query) { return; }
  const int64_t q         = w / words_per_query;
  const int64_t first_row = (w % words_per_query) * 32;
  const double pass_rate =
    0.10 + 0.20 * double(mix64(seed ^ uint64_t(q)) >> 11) / double(1ull << 53);
  const auto threshold = uint32_t(pass_rate * 4294967295.0);
  uint32_t word        = 0;
  for (int b = 0; b < 32 && first_row + b < n_rows; b++) {
    if (uint32_t(mix64(seed + uint64_t(q) * uint64_t(n_rows) + uint64_t(first_row + b)) >> 32) <
        threshold) {
      word |= 1u << b;
    }
  }
  words[w] = word;
}

/**
 * Checks one pass: every returned id passes its query's filter, no id is repeated, every query has
 * k results. Prints what it found and returns the recall against the exact answers.
 */
double check(char const* name,
             std::vector<uint32_t> const& ids,
             std::vector<uint32_t> const& bitsets,
             std::vector<int64_t> const& truth,
             int64_t n_rows,
             bool& ok)
{
  const auto n_queries       = int64_t(ids.size()) / top_k;
  const auto words_per_query = int64_t(bitsets.size()) / n_queries;
  int64_t short_lists = 0, failing = 0, repeated = 0, hits = 0, expected_total = 0;
  for (int64_t q = 0; q < n_queries; q++) {
    const uint32_t* bits = bitsets.data() + q * words_per_query;
    std::unordered_set<uint32_t> seen, expected;
    for (int64_t j = 0; j < top_k; j++) {
      if (truth[q * top_k + j] >= 0) { expected.insert(uint32_t(truth[q * top_k + j])); }
    }
    bool short_list = false;
    for (int64_t j = 0; j < top_k; j++) {
      const uint32_t id = ids[q * top_k + j];
      if (id >= uint32_t(n_rows)) {  // an empty slot
        short_list = true;
        continue;
      }
      failing += ((bits[id / 32] >> (id % 32)) & 1u) == 0;
      repeated += !seen.insert(id).second;
      hits += int64_t(expected.count(id));
    }
    short_lists += short_list;
    expected_total += int64_t(expected.size());
  }
  const double recall = expected_total ? double(hits) / double(expected_total) : 1.0;
  const bool passed   = short_lists == 0 && failing == 0 && repeated == 0;
  std::cout << (passed ? "PASS  " : "FAIL  ") << name << ": recall " << recall
            << ", ids failing their filter " << failing << ", repeated ids " << repeated
            << ", queries with fewer than k results " << short_lists << std::endl;
  ok = ok && passed;
  return recall;
}

struct options {
  int64_t rows = 200000, dim = 128, queries = 4096, callers = 8, batch = 64, streams = 4;
};

options parse(int argc, char** argv)
{
  options o;
  std::pair<std::string, int64_t*> flags[] = {{"--rows", &o.rows},
                                              {"--dim", &o.dim},
                                              {"--queries", &o.queries},
                                              {"--callers", &o.callers},
                                              {"--batch", &o.batch},
                                              {"--streams", &o.streams}};
  for (int i = 1; i < argc; i += 2) {
    auto f = std::find_if(
      std::begin(flags), std::end(flags), [&](auto const& f) { return f.first == argv[i]; });
    if (f == std::end(flags) || i + 1 >= argc) {
      throw std::invalid_argument(std::string("bad option ") + argv[i]);
    }
    *f->second = std::stoll(argv[i + 1]);
  }
  // Query rows whose length is a multiple of 16 bytes need no padding, so all the queries of a
  // batch go in one launch; other widths are padded and searched one query at a time.
  if (o.dim % 4 != 0) { throw std::invalid_argument("--dim must be a multiple of 4"); }
  if (o.rows < 1000 || o.queries < 1 || o.callers < 1 || o.batch < 1 || o.streams < 1) {
    throw std::invalid_argument("rows >= 1000; queries, callers, batch and streams >= 1");
  }
  return o;
}

}  // namespace

int main(int argc, char** argv)
{
  options o;
  try {
    o = parse(argc, argv);
  } catch (std::exception const& e) {
    std::cerr << e.what() << "\nusage: " << argv[0]
              << " [--rows N] [--dim D] [--queries Q] [--callers C] [--batch B] [--streams S]"
              << std::endl;
    return 2;
  }
  using clock  = std::chrono::steady_clock;
  auto seconds = [](clock::time_point t) {
    return std::chrono::duration<double>(clock::now() - t).count();
  };

  raft::device_resources res;
  // A pool for every device allocation: needed for cagra::search to return before its work is done.
  rmm::mr::pool_memory_resource pool_mr(rmm::mr::get_current_device_resource_ref(),
                                        1024 * 1024 * 1024ull);
  rmm::mr::set_current_device_resource(pool_mr);
  auto stream = raft::resource::get_cuda_stream(res);

  // Rows and queries from the same 64 random clusters, whose centers are close enough for the
  // clusters to overlap (and the graph to be connected); the queries are the last o.queries rows.
  auto points = raft::make_device_matrix<float, int64_t>(res, o.rows + o.queries, o.dim);
  auto labels = raft::make_device_vector<int64_t, int64_t>(res, o.rows + o.queries);
  raft::random::make_blobs<float, int64_t, raft::layout_c_contiguous>(
    res, points.view(), labels.view(), 64, std::nullopt, std::nullopt, 1.0f, true, -1.0f, 1.0f);
  auto dataset = device_rows<const float>(points.data_handle(), 0, o.rows, o.dim);
  auto queries = device_rows<const float>(points.data_handle(), o.rows, o.queries, o.dim);
  std::vector<float> host_queries(o.queries * o.dim);  // callers hold their queries on the host
  raft::copy(host_queries.data(), queries.data_handle(), host_queries.size(), stream);

  // One bitset per query, laid out one after the other on the device.
  const int64_t words_per_query = (o.rows + 31) / 32;
  const int64_t n_words         = o.queries * words_per_query;
  auto bitsets                  = raft::make_device_vector<uint32_t, int64_t>(res, n_words);
  make_random_bitsets<<<(n_words + 255) / 256, 256, 0, stream.get()>>>(
    bitsets.data_handle(), o.queries, o.rows, words_per_query, 42);
  RAFT_CUDA_TRY(cudaGetLastError());
  std::vector<uint32_t> host_bitsets(n_words);
  raft::copy(host_bitsets.data(), bitsets.data_handle(), n_words, stream);
  auto bitset_of = [&](int64_t q) { return bitsets.data_handle() + q * words_per_query; };
  auto filter_of = [&](int64_t q) { return bitset_filter_t(bitset_view_t(bitset_of(q), o.rows)); };

  std::cout << o.rows << " rows of " << o.dim << " dimensions, " << o.queries
            << " queries, each with its own random filter passing 10% to 30% of the rows, k "
            << top_k << std::endl;

  // The graph index. Degree 32 suits the two-hop walk (see the CAGRA guide).
  auto started = clock::now();
  cagra::index_params index_params;
  index_params.graph_degree              = 32;
  index_params.intermediate_graph_degree = 64;
  auto index =
    cagra::build(res, index_params, cuvs::neighbors::make_device_padded_dataset_view(res, dataset));
  raft::resource::sync_stream(res);
  std::cout << "CAGRA index built in " << seconds(started) << " s" << std::endl;

  // Exact answers: one filtered brute-force search per query.
  auto exact_index =
    cuvs::neighbors::brute_force::build(res, cuvs::neighbors::brute_force::index_params{}, dataset);
  auto truth_dev  = raft::make_device_matrix<int64_t, int64_t>(res, o.queries, top_k);
  auto truth_dist = raft::make_device_matrix<float, int64_t>(res, o.queries, top_k);
  for (int64_t q = 0; q < o.queries; q++) {
    cuvs::neighbors::brute_force::search(res,
                                         cuvs::neighbors::brute_force::search_params{},
                                         exact_index,
                                         device_rows(queries.data_handle(), q, 1, o.dim),
                                         device_rows(truth_dev.data_handle(), q, 1, top_k),
                                         device_rows(truth_dist.data_handle(), q, 1, top_k),
                                         filter_of(q));
  }
  std::vector<int64_t> truth(o.queries * top_k);
  raft::copy(truth.data(), truth_dev.data_handle(), truth.size(), stream);
  raft::resource::sync_stream(res);

  // The search settings of both passes: the two-hop walk, which only MULTI_CTA implements.
  cagra::search_params params;
  params.algo                 = cagra::search_algo::MULTI_CTA;
  params.filter_expansion     = cagra::filter_expansion_mode::PASSING_TWO_HOP;
  params.itopk_size           = 128;
  params.num_random_samplings = 2;

  // (a) Reference: one cagra::search per query with its own bitset_filter (no query_bitsets). Each
  // distinct bitset_filter leaves a device copy of itself cached in the library, so a server should
  // pass per-request filters through query_bitsets rather than make a new bitset_filter each time.
  auto ref_dev    = raft::make_device_matrix<uint32_t, int64_t>(res, o.queries, top_k);
  auto ref_dist   = raft::make_device_matrix<float, int64_t>(res, o.queries, top_k);
  auto search_one = [&](int64_t q) {
    cagra::search(res,
                  params,
                  index,
                  device_rows(queries.data_handle(), q, 1, o.dim),
                  device_rows(ref_dev.data_handle(), q, 1, top_k),
                  device_rows(ref_dist.data_handle(), q, 1, top_k),
                  filter_of(q));
  };
  search_one(0);  // the first call loads the kernel
  raft::resource::sync_stream(res);
  started = clock::now();
  for (int64_t q = 0; q < o.queries; q++) {
    search_one(q);
  }
  raft::resource::sync_stream(res);
  const double ref_seconds = seconds(started);
  std::vector<uint32_t> ref_ids(o.queries * top_k);
  raft::copy(ref_ids.data(), ref_dev.data_handle(), ref_ids.size(), stream);
  raft::resource::sync_stream(res);

  // (b) The queue: callers submit, one dispatcher thread batches. The tickets and the queue are
  // declared before the dispatcher, so they outlive it.
  std::vector<uint32_t> batched_ids(o.queries * top_k, 0xffffffffu);
  std::vector<float> batched_dist(o.queries * top_k);
  std::vector<search_ticket> tickets(o.queries);
  for (int64_t q = 0; q < o.queries; q++) {
    tickets[q].query     = host_queries.data() + q * o.dim;
    tickets[q].bitset    = bitset_of(q);
    tickets[q].neighbors = batched_ids.data() + q * top_k;
    tickets[q].distances = batched_dist.data() + q * top_k;
  }

  job_queue queue(1024);
  int device = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  batch_dispatcher dispatcher(device, index, params, bitset_of(0), queue, o.streams, o.batch);
  dispatcher.start();

  // Caller c submits queries c, c + callers, ... and gets a ticket for each at once; then it waits
  // on its tickets. A server thread would do other work in between.
  std::atomic<int64_t> failed{0};
  started = clock::now();
  std::vector<std::thread> callers;
  for (int c = 0; c < o.callers; c++) {
    callers.emplace_back([&, c] {
      for (int64_t q = c; q < o.queries; q += o.callers) {
        queue.submit(tickets[q]);
      }
      for (int64_t q = c; q < o.queries; q += o.callers) {
        if (!tickets[q].wait()) { failed++; }
      }
    });
  }
  for (auto& t : callers) {
    t.join();
  }
  const double batched_seconds = seconds(started);
  dispatcher.stop();

  std::cout << "(a) one cagra::search per query: " << o.queries / ref_seconds << " queries/s\n"
            << "(b) " << o.callers << " callers through the queue, batches of up to " << o.batch
            << " on " << o.streams << " streams: " << o.queries / batched_seconds << " queries/s, "
            << dispatcher.batches() << " batches, mean batch "
            << double(dispatcher.jobs()) / std::max<int64_t>(1, dispatcher.batches()) << ", up to "
            << dispatcher.peak_in_flight() << " batches in flight at once" << std::endl;

  bool ok = failed == 0 && dispatcher.jobs() == o.queries;
  std::cout << (ok ? "PASS  " : "FAIL  ") << "every ticket completed" << std::endl;
  const double ref     = check("(a)", ref_ids, host_bitsets, truth, o.rows, ok);
  const double batched = check("(b)", batched_ids, host_bitsets, truth, o.rows, ok);
  // A query's result in a batch is a different random draw than alone: allow a small difference.
  const bool close = batched >= ref - 0.02;
  std::cout << (close ? "PASS  " : "FAIL  ") << "batched recall at most 0.02 below the reference"
            << std::endl;
  return ok && close ? 0 : 1;
}
