# synth46M-f16p72 / rand1 (`shard0_d32`, k=10, run=`stage3_synth46M`)

- **Shape / Regime**: `per_query_uniform` / `per_query` (nominal pass=0.01, actual=0.01000, source=`file=fsbench/rand1/filters.u32bin`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b1` (batch=1, threads=1, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,603 | 3,623 | 0.9285 +/- 0.0098 | 12800 | multi_cta | 0.278 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 3,123 | 3,168 | 0.9652 +/- 0.0072 | 4096 | multi_cta | 0.320 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,171 | 2,736 | 0.9945 +/- 0.0016 | 16384 | multi_cta | 0.461 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,841 | 2,841 | 0.9445 +/- 0.0096 | 256 | multi_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **0.60x** (range 0.60x..0.60x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.79x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,286 | 3,390 | 0.9605 +/- 0.0074 | 25600 | multi_cta | 0.304 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,123 | 3,134 | 0.9652 +/- 0.0072 | 4096 | multi_cta | 0.320 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,171 | 2,437 | 0.9945 +/- 0.0016 | 16384 | multi_cta | 0.461 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,799 | 2,837 | 0.9980 +/- 0.0009 | 4096 | multi_cta | 0.357 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.66x** (range 0.66x..0.66x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.85x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,184 | 3,188 | 0.9914 +/- 0.0033 | 102400 | multi_cta | 0.314 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 2,865 | 2,930 | 0.9953 +/- 0.0023 | 16384 | multi_cta | 0.349 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,171 | 2,198 | 0.9945 +/- 0.0016 | 16384 | multi_cta | 0.461 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 2,799 | 2,805 | 0.9980 +/- 0.0009 | 4096 | multi_cta | 0.357 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **0.68x** (range 0.68x..0.68x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.88x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 78,287 | 131,722 | 0.9672 +/- 0.0066 | 25600 | multi_cta | 0.818 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 58,787 | 83,509 | 0.9289 +/- 0.0118 | 1024 | multi_cta | 1.089 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 132,453 | 132,453 | 0.9437 +/- 0.0101 | 256 | multi_cta | 0.483 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **0.75x** (range 0.75x..0.75x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.69x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 78,287 | 91,957 | 0.9672 +/- 0.0066 | 25600 | multi_cta | 0.818 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 25,490 | 43,287 | 0.9742 +/- 0.0052 | 2048 | multi_cta | 2.511 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 121,660 | 129,837 | 0.9695 +/- 0.0070 | 512 | multi_cta | 0.526 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.33x** (range 0.33x..0.33x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.55x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 32,670 | 42,522 | 0.9934 +/- 0.0026 | 102400 | multi_cta | 1.959 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 14,830 | 17,491 | 0.9922 +/- 0.0021 | 8192 | multi_cta | 4.316 | tie | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 31,490 | 77,541 | 0.9922 +/- 0.0039 | 2048 | multi_cta | 2.033 | tie | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **0.45x** (range 0.45x..0.45x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.96x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 62,910 | 121,086 | 0.9362 +/- 0.0088 | 12800 | multi_cta | 8.367 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 70,995 | 75,469 | 0.9284 +/- 0.0114 | 1024 | multi_cta | 9.573 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 168,789 | 169,524 | 0.9031 +/- 0.0128 | 128 | multi_cta | 3.711 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **1.13x** (range 1.13x..1.13x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **2.68x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 53,542 | 58,776 | 0.9674 +/- 0.0062 | 25600 | multi_cta | 11.636 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 37,257 | 55,443 | 0.9753 +/- 0.0047 | 2048 | multi_cta | 17.259 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 146,537 | 160,096 | 0.9697 +/- 0.0064 | 512 | multi_cta | 4.249 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.70x** (range 0.70x..0.70x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **2.74x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 42,549 | 43,392 | 0.9927 +/- 0.0023 | 102400 | multi_cta | 14.509 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 18,760 | 20,937 | 0.9915 +/- 0.0021 | 8192 | multi_cta | 34.671 | tie | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 39,828 | 88,172 | 0.9923 +/- 0.0030 | 2048 | multi_cta | 13.454 | tie | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **0.44x** (range 0.44x..0.44x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.94x** | - | - | - | - | - | - | - |
