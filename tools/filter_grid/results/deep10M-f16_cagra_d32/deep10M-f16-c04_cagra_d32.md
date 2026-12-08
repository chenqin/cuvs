# deep10M-f16 / c04 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.04, actual=0.04000, source=`file=filters/c04/filter.u32bin`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b64` (batch=64, threads=1, stage=screen)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 15,615 | 16,739 | 0.9071 +/- 0.0025 | 26008 | multi_cta | 4.099 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7895 +/- 0.0037 | 2048 | multi_cta | 1.757 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 170,791 | 171,611 | 0.9102 +/- 0.0022 | 323 | multi_cta | 0.375 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 165,489 | 166,793 | 0.9086 +/- 0.0022 | 323 | multi_cta | 0.387 | tie | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 162,585 | 163,978 | 0.9096 +/- 0.0022 | 323 | multi_cta | 0.394 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 145,014 | 149,807 | 0.9135 +/- 0.0022 | 512 | multi_cta | 0.441 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **10.94x** (range 10.94x..10.94x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 8,072 | 9,879 | 0.9622 +/- 0.0016 | 52016 | multi_cta | 7.929 | - | itopk=52016,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7895 +/- 0.0037 | 2048 | multi_cta | 1.757 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 72,757 | 73,112 | 0.9582 +/- 0.0015 | 645 | multi_cta | 0.880 | - | itopk=645,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 112,711 | 116,219 | 0.9553 +/- 0.0015 | 1024 | multi_cta | 0.568 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 108,400 | 117,202 | 0.9549 +/- 0.0015 | 1024 | multi_cta | 0.590 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 58,655 | 66,569 | 0.9537 +/- 0.0015 | 1024 | multi_cta | 1.091 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **9.01x** (range 9.01x..9.01x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **13.96x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,174 | 3,748 | 0.9944 +/- 0.0006 | 131072 | multi_cta | 20.167 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7895 +/- 0.0037 | 2048 | multi_cta | 1.757 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 22,644 | 25,094 | 0.9910 +/- 0.0005 | 4096 | multi_cta | 2.826 | - | itopk=4096,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 38,496 | 38,654 | 0.9903 +/- 0.0005 | 4096 | multi_cta | 1.663 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 38,029 | 38,160 | 0.9903 +/- 0.0005 | 4096 | multi_cta | 1.683 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9874 +/- 0.0007 | 4096 | multi_cta | 2.010 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **7.14x** (range 7.14x..7.14x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **12.13x** | - | - | - | - | - | - | - |
