# deep10M-f16 / u08 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.08, actual=0.07999, source=`seed=1008`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b1` (batch=1, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 4,465 | 4,465 | 0.9292 +/- 0.0011 | 256 | multi_cta | 0.224 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,327 | 4,327 | 0.9493 +/- 0.0010 | 64 | single_cta | 0.231 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,222 | 3,403 | 0.9911 +/- 0.0004 | 256 | multi_cta | 0.310 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,218 | 3,218 | 0.9923 +/- 0.0004 | 256 | multi_cta | 0.311 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 4,095 | 4,095 | 0.9292 +/- 0.0011 | 256 | multi_cta | 0.244 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,989 | 3,989 | 0.9494 +/- 0.0010 | 64 | single_cta | 0.251 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.72x** (range 0.72x..0.72x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,273 | 4,313 | 0.9567 +/- 0.0009 | 323 | multi_cta | 0.234 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,973 | 4,318 | 0.9773 +/- 0.0006 | 128 | single_cta | 0.253 | noisy(14.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,222 | 3,304 | 0.9911 +/- 0.0004 | 256 | multi_cta | 0.310 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 3,218 | 3,218 | 0.9923 +/- 0.0004 | 256 | multi_cta | 0.311 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,921 | 3,971 | 0.9589 +/- 0.0008 | 323 | multi_cta | 0.255 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 3,924 | 3,986 | 0.9620 +/- 0.0008 | 81 | single_cta | 0.255 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.75x** (range 0.75x..0.77x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,769 | 3,809 | 0.9929 +/- 0.0003 | 1024 | multi_cta | 0.265 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,551 | 3,630 | 0.9929 +/- 0.0003 | 256 | single_cta | 0.283 | noisy(12.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 3,222 | 3,224 | 0.9911 +/- 0.0004 | 256 | multi_cta | 0.310 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 3,218 | 3,218 | 0.9923 +/- 0.0004 | 256 | multi_cta | 0.311 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 3,510 | 3,545 | 0.9929 +/- 0.0003 | 1024 | multi_cta | 0.285 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,508 | 3,546 | 0.9928 +/- 0.0003 | 256 | single_cta | 0.285 | noisy(4.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.85x** (range 0.85x..0.88x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 252,476 | 252,476 | 0.9292 +/- 0.0011 | 256 | multi_cta | 0.253 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 245,999 | 245,999 | 0.9493 +/- 0.0010 | 800 | multi_cta | 0.260 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 189,476 | 189,476 | 0.9909 +/- 0.0004 | 256 | multi_cta | 0.338 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 186,575 | 186,575 | 0.9924 +/- 0.0003 | 256 | multi_cta | 0.343 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 233,172 | 233,172 | 0.9292 +/- 0.0011 | 256 | multi_cta | 0.274 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 228,244 | 228,244 | 0.9493 +/- 0.0010 | 64 | multi_cta | 0.280 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.75x** (range 0.74x..0.76x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 242,905 | 244,658 | 0.9562 +/- 0.0009 | 323 | multi_cta | 0.263 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 222,472 | 245,416 | 0.9774 +/- 0.0006 | 1600 | multi_cta | 0.289 | noisy(20.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 189,476 | 189,476 | 0.9909 +/- 0.0004 | 256 | multi_cta | 0.338 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 186,575 | 186,575 | 0.9924 +/- 0.0003 | 256 | multi_cta | 0.343 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 222,096 | 224,727 | 0.9586 +/- 0.0009 | 323 | multi_cta | 0.288 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 222,194 | 227,904 | 0.9625 +/- 0.0008 | 81 | multi_cta | 0.288 | noisy(5.2%) | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.78x** (range 0.78x..0.79x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 175,416 | 180,642 | 0.9928 +/- 0.0003 | 1024 | multi_cta | 0.365 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 168,266 | 178,014 | 0.9928 +/- 0.0003 | 3201 | multi_cta | 0.381 | noisy(15.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 189,476 | 189,476 | 0.9909 +/- 0.0004 | 256 | multi_cta | 0.338 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 186,575 | 186,575 | 0.9924 +/- 0.0003 | 256 | multi_cta | 0.343 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 165,952 | 170,568 | 0.9928 +/- 0.0003 | 1024 | multi_cta | 0.386 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 165,943 | 171,051 | 0.9927 +/- 0.0003 | 256 | multi_cta | 0.386 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.08x** (range 1.07x..1.09x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 722,161 | 818,877 | 0.9295 +/- 0.0014 | 256 | multi_cta | 0.753 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 625,650 | 625,650 | 0.9494 +/- 0.0012 | 800 | multi_cta | 0.875 | noisy(5.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 809,098 | 954,092 | 0.9443 +/- 0.0014 | 51 | single_cta | 0.668 | noisy(78.4%) | itopk=51,sw=2,it=0,rs=2 |
| 0.90 | twohop_stones | 560,657 | 560,657 | 0.9483 +/- 0.0013 | 40 | single_cta | 0.960 | noisy(63.0%) | itopk=40,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 714,718 | 714,718 | 0.9295 +/- 0.0014 | 256 | multi_cta | 0.767 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 621,970 | 621,970 | 0.9494 +/- 0.0012 | 64 | multi_cta | 0.862 | noisy(4.1%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.12x** (range 0.42x..1.14x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 583,067 | 618,666 | 0.9563 +/- 0.0011 | 323 | multi_cta | 0.925 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 398,813 | 620,843 | 0.9775 +/- 0.0008 | 1600 | multi_cta | 1.495 | noisy(27.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 403,443 | 753,027 | 0.9854 +/- 0.0006 | 128 | multi_cta | 1.315 | noisy(13.8%) | itopk=128,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 336,786 | 552,034 | 0.9924 +/- 0.0004 | 256 | multi_cta | 1.569 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 584,764 | 622,722 | 0.9586 +/- 0.0011 | 323 | multi_cta | 0.945 | noisy(3.3%) | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 532,352 | 617,807 | 0.9626 +/- 0.0010 | 81 | multi_cta | 1.007 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.69x** (range 0.61x..0.70x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 300,512 | 322,372 | 0.9928 +/- 0.0004 | 1024 | multi_cta | 1.857 | tie,noisy(3.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 284,205 | 305,134 | 0.9928 +/- 0.0004 | 3201 | multi_cta | 2.001 | noisy(51.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 341,797 | 351,318 | 0.9908 +/- 0.0005 | 256 | multi_cta | 1.554 | tie,noisy(10.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 336,786 | 349,127 | 0.9924 +/- 0.0004 | 256 | multi_cta | 1.569 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 294,100 | 317,869 | 0.9928 +/- 0.0004 | 1024 | multi_cta | 1.794 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 295,841 | 317,399 | 0.9927 +/- 0.0004 | 256 | multi_cta | 1.783 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.14x** (range 1.01x..1.17x) | - | - | - | - | - | tie | - |
