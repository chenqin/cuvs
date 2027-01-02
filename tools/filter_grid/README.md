# Reproducible Filtered CAGRA Benchmark Suite (`tools/filter_grid`)

This directory contains the end-to-end reproduction scripts used to compare CAGRA filtered search modes (`SCORE_ALL` tuned vs stock vs `PASSING_TWO_HOP` with/without stepping stones vs `AUTO`) on `cuvs-bench` (`CUVS_CAGRA_ANN_BENCH`), including per-query filter sweeps (`query_bitsets`) and `fsbench` / unmodified-upstream cross-checks.

## What Was Fixed in `cuvs-bench`

- **C++ parser & runner (`cpp/bench/ann/src/`)**:
  - Parse `filter_expansion`, `two_hop_bridges`, `two_hop_stone_gate`, `num_random_samplings`, `filtering_rate` (numeric or `"known"`), and `label`; strictly reject unknown search keys via `kAllowedKeys`.
  - Support `filter_seed` (reproducible Bernoulli bitsets), `filter_file` (`.u32bin` bitsets), `groundtruth_filtered` (`filtered_rank` + `-1` sentinel handling + `gt_short_queries`), `query_filter_file` (Stage 3 per-query filters), `Recall_se`, and `latency_p50_ms` / `latency_p99_ms`.
  - Portable C++20 `if constexpr` traits so the same harness compiles cleanly on both two-hop forks and unmodified upstream cuVS (`99f8f00e66`).
- **Python driver & generators (`python/cuvs_bench/`)**:
  - Forward `dtype`, `filtering_rate`, `filter_seed`, `filter_file`, `groundtruth_filtered`, and `query_filter_file` to the C++ config JSON.
  - List-of-blocks parameter grids, `--gbench-args`, `--search-timeout`, `.partial.json` preservation, and `single_cta && itopk > 512` search constraints.
  - `python -m cuvs_bench.generate_filters` (`uniform`, `clustered`, `mixed`, `from-fsbench`, `--emit-queries near`) and GPU-accelerated `python -m cuvs_bench.generate_groundtruth` with `--filter-bitset` / `--query-filters`.

## Quick Verification / Unit Tests

```bash
pytest python/cuvs_bench/cuvs_bench/tests/test_cpp_gbench.py -k "not dry_run"
```

## Running the Repro Grid

1. Build `cuvs-bench` (`BUILD_CUVS_BENCH=ON`):
   Produces `<build>/bench/ann/CUVS_CAGRA_ANN_BENCH` and `<build>/bench/ann/CUVS_BRUTE_FORCE_ANN_BENCH`.

2. Prepare datasets and run core/full filter sweeps (`run_grid.py`):

```bash
python3 tools/filter_grid/run_grid.py \
  --data-root /w/data \
  --run-dir /w/runs/deep10M_core_d32 \
  --exe-dir /w/build/bench/ann \
  --dataset deep10M-f16 \
  --index-name cagra_d32 \
  --degree 32 --inter-degree 64 \
  --matrix core \
  --stages screen,refine,timing,finals \
  --gpu 0
```

3. Generate CSVs, Pareto frontiers, per-cell Markdown reports, `overview.md`, and `crosscheck.md`:

```bash
python3 tools/filter_grid/summarize.py \
  --run-dir /w/runs/deep10M_core_d32 /w/runs/deep10M_core_d64 /w/runs/synth46M_core_d32 /w/runs/upstream_spot_d32 /w/runs/stage3_synth46M \
  --out-dir /w/summary
```

4. Additional helper scripts:
   - `run_upstream_and_g11.py`: 6-cell unmodified upstream (`99f8f00e66`) spot check & Stage 1 vs Stage 2 ground-truth depth gate.
   - `run_stage3_and_crosscheck.py` & `fix_d5000_and_gate12.py`: Stage 3 per-query filters (`d5000`, `rand01`, `rand1`, `rand10`) and Gate 12 `fsbench` cross-check.
   - `run_second_seed_and_shared_labels.py`: alternate-seed uniform repeatability (`u01b`, `u04b`, `u16b`) and shared `d5000` label bitsets.

## Comparing `two_hop_low_latency` off and on

`two_hop_low_latency` changes the plan of `PASSING_TWO_HOP` searches with `MULTI_CTA` when a call has few queries (see "Filter expansion" in `fern/pages/neighbors/cagra.md`). The benchmark binary runs the same configuration with both values through `--override_kv`; `run_grid.py` and `summarize.py` do not know the key, so keep these runs out of their run directories.

1. Write a configuration such as `low_latency.json`. The first entry only warms up both kernels: with `true` the search runs another kernel entry point, whose first call includes its link.

```json
{
  "dataset": {
    "name": "<name>",
    "base_file": "<rows.f16bin>",
    "query_file": "<queries.f16bin>",
    "distance": "euclidean",
    "dtype": "half",
    "filter_file": "<filters.u32bin>",
    "query_filter_file": "<filter id per query>",
    "groundtruth_neighbors_file": "<filtered ground truth>",
    "groundtruth_filtered": true
  },
  "search_basic_param": {"batch_size": 1, "k": 10},
  "index": [
    {
      "name": "cagra",
      "algo": "cuvs_cagra",
      "build_param": {"graph_degree": 32, "intermediate_graph_degree": 64},
      "file": "<index file>",
      "search_params": [
        {"label": "warmup", "algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_stone_gate": 4, "itopk": 64},
        {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_stone_gate": 4, "itopk": 64},
        {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_stone_gate": 4, "itopk": 128},
        {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_stone_gate": 4, "itopk": 256},
        {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_stone_gate": 4, "itopk": 512}
      ]
    }
  ]
}
```

2. Run it with both values. All cases run with `false` first, then all with `true`:

```bash
<build>/bench/ann/CUVS_CAGRA_ANN_BENCH --search \
  --data_prefix=<data dir> --index_prefix=<index dir> \
  --override_kv=two_hop_low_latency:false:true \
  --benchmark_min_time=2560x --benchmark_out_format=json --benchmark_out=low_latency.out.json \
  low_latency.json
```

Compare `Recall`, `items_per_second`, `latency_p50_ms` and `latency_p99_ms` at equal recall, not only at equal `itopk`: with `true` the same `itopk` usually finds more. Repeat the run in separate processes.

3. Run it again with larger batches. With `"batch_size"` 8 every case above is still a small launch on a GPU with 148 multiprocessors. With `"batch_size"` 64 the cases with `itopk` 256 and 512 are not, so these two must give the same results and the same speed with both values.

4. Run several callers with `--mode=throughput --threads=1:8`. The option plans each call as if it had the GPU to itself, so also try `"max_queries"` set to the number of callers. This mode reports the mean time of a call (`Latency`), not the percentiles.

The benchmark binary always uses a memory pool. An application without one also pays for allocating and freeing the larger buffers of each call, so its speedup is smaller.

## Measuring `min_k`

With `min_k` a search returns at least that many rows near a query, in no order, instead of the `k` nearest (see "Candidate generation with `min_k`" in `fern/pages/neighbors/cagra.md`). `k` of `search_basic_param` is the number of result columns, so set it to the same number, for example `{"batch_size": 64, "k": 10000}` with these entries in the configuration above:

```json
[
  {"label": "warmup", "algo": "multi_cta", "filter_expansion": "passing_two_hop", "min_k": 10000},
  {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "min_k": 10000},
  {"algo": "auto", "filter_expansion": "passing_two_hop", "min_k": 10000}
]
```

`multi_cta` always walks over the graph. `auto` takes the way that the search estimates to be faster, walks or a scan of all rows that pass the filter.

`items_per_second` counts queries: `k` times as many rows are returned per second. `Recall` is the share of the `k` nearest rows among them, and is only reported when the ground truth has at least `k` columns. `itopk` has no part in these searches.
