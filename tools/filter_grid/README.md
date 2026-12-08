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
