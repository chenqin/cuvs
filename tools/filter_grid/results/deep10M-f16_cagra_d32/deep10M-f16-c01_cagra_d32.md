# deep10M-f16 / c01 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.01, actual=0.01000, source=`file=filters/c01/filter.u32bin`)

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
| 0.90 | scoreall | 1,881 | 1,881 | 0.9049 +/- 0.0024 | 131072 | multi_cta | 0.532 | - | itopk=131072,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.5354 +/- 0.0045 | 2048 | single_cta | 0.300 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,226 | 2,513 | 0.9609 +/- 0.0013 | 4096 | multi_cta | 0.449 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 2,761 | 2,852 | 0.9088 +/- 0.0021 | 1625 | multi_cta | 0.362 | - | itopk=1625,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 2,558 | 2,635 | 0.9088 +/- 0.0021 | 1625 | multi_cta | 0.391 | - | itopk=1625,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **1.18x** (range 1.18x..1.19x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.47x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,305 | 1,307 | 0.9502 +/- 0.0017 | 208064 | multi_cta | 0.767 | - | itopk=208064,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.5354 +/- 0.0045 | 2048 | single_cta | 0.300 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,226 | 2,277 | 0.9609 +/- 0.0013 | 4096 | multi_cta | 0.449 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 2,565 | 2,601 | 0.9592 +/- 0.0011 | 4096 | multi_cta | 0.390 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 2,294 | 2,368 | 0.9895 +/- 0.0004 | 16384 | multi_cta | 0.436 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **1.71x** (range 1.70x..1.71x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.97x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 449 | 621 | 0.9983 +/- 0.0002 | 262144 | multi_cta | 2.227 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5354 +/- 0.0045 | 2048 | single_cta | 0.300 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9882 +/- 0.0004 | 32768 | multi_cta | 0.732 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9895 +/- 0.0004 | 16384 | multi_cta | 0.407 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9895 +/- 0.0004 | 16384 | multi_cta | 0.436 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,072 | 3,072 | 0.9009 +/- 0.0071 | 131072 | multi_cta | 2.961 | noisy(9.0%) | itopk=131072,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.5337 +/- 0.0127 | 2048 | single_cta | 0.934 | noisy(18.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 17,333 | 17,333 | 0.9398 +/- 0.0048 | 2048 | multi_cta | 0.467 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 20,718 | 21,558 | 0.9089 +/- 0.0059 | 1625 | multi_cta | 0.391 | - | itopk=1625,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 18,849 | 19,792 | 0.9089 +/- 0.0059 | 1625 | multi_cta | 0.430 | - | itopk=1625,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **5.64x** (range 5.46x..6.04x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **6.74x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,669 | 1,921 | 0.9675 +/- 0.0039 | 262144 | multi_cta | 5.773 | noisy(13.6%) | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5337 +/- 0.0127 | 2048 | single_cta | 0.934 | noisy(18.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 14,849 | 16,139 | 0.9611 +/- 0.0035 | 4096 | multi_cta | 0.542 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 14,863 | 15,946 | 0.9593 +/- 0.0032 | 4096 | multi_cta | 0.543 | noisy(9.9%) | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 13,689 | 14,465 | 0.9610 +/- 0.0035 | 4096 | multi_cta | 0.589 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **8.90x** (range 8.50x..9.84x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **8.91x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 630 | 896 | 0.9983 +/- 0.0006 | 262144 | multi_cta | 15.568 | noisy(10.1%) | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5337 +/- 0.0127 | 2048 | single_cta | 0.934 | noisy(18.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9882 +/- 0.0011 | 32768 | multi_cta | 3.519 | noisy(48.1%) | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9893 +/- 0.0011 | 16384 | multi_cta | 1.623 | noisy(23.6%) | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9892 +/- 0.0011 | 16384 | multi_cta | 1.801 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,486 | 2,810 | 0.9226 +/- 0.0022 | 165140 | multi_cta | 3.218 | - | itopk=165140,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5383 +/- 0.0045 | 204800 | multi_cta | 0.650 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 19,240 | 19,240 | 0.9158 +/- 0.0022 | 3251 | multi_cta | 0.416 | - | itopk=3251,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 21,626 | 21,626 | 0.9048 +/- 0.0021 | 1290 | multi_cta | 0.370 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 20,088 | 20,088 | 0.9048 +/- 0.0021 | 1290 | multi_cta | 0.398 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **7.74x** (range 7.72x..7.75x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **8.70x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,569 | 1,934 | 0.9677 +/- 0.0014 | 262144 | multi_cta | 5.099 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5383 +/- 0.0045 | 204800 | multi_cta | 0.650 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,636 | 11,441 | 0.9909 +/- 0.0003 | 32768 | multi_cta | 2.200 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 19,116 | 19,307 | 0.9642 +/- 0.0010 | 4096 | multi_cta | 0.418 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 10,258 | 12,719 | 0.9607 +/- 0.0012 | 2048 | multi_cta | 0.780 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **2.32x** (range 2.32x..2.32x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **12.18x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 582 | 806 | 0.9981 +/- 0.0003 | 262144 | multi_cta | 13.756 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5383 +/- 0.0045 | 204800 | multi_cta | 0.650 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 3,636 | 3,809 | 0.9909 +/- 0.0003 | 32768 | multi_cta | 2.200 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 8,309 | 8,600 | 0.9907 +/- 0.0004 | 16384 | multi_cta | 0.963 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 8,110 | 8,164 | 0.9908 +/- 0.0004 | 16384 | multi_cta | 0.986 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **6.25x** (range 6.25x..6.25x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **14.29x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,705 | 3,072 | 0.9226 +/- 0.0022 | 165140 | multi_cta | 23.657 | - | itopk=165140,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5406 +/- 0.0045 | 204800 | multi_cta | 3.349 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 67,049 | 67,049 | 0.9142 +/- 0.0022 | 2048 | multi_cta | 0.955 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 106,892 | 111,347 | 0.9119 +/- 0.0020 | 1290 | multi_cta | 0.599 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 101,879 | 105,972 | 0.9119 +/- 0.0020 | 1290 | multi_cta | 0.628 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **24.78x** (range 24.74x..25.26x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **39.51x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,667 | 2,068 | 0.9671 +/- 0.0014 | 262144 | multi_cta | 38.382 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5406 +/- 0.0045 | 204800 | multi_cta | 3.349 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 39,496 | 43,480 | 0.9560 +/- 0.0014 | 4096 | multi_cta | 1.620 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 35,590 | 57,056 | 0.9636 +/- 0.0012 | 2048 | multi_cta | 1.798 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 38,803 | 49,344 | 0.9560 +/- 0.0014 | 4096 | multi_cta | 1.649 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **23.69x** (range 23.67x..23.70x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 608 | 858 | 0.9981 +/- 0.0003 | 262144 | multi_cta | 105.205 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5406 +/- 0.0045 | 204800 | multi_cta | 3.349 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9897 +/- 0.0004 | 32768 | multi_cta | 13.509 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 9,299 | 10,456 | 0.9907 +/- 0.0004 | 16384 | multi_cta | 6.882 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 9,258 | 10,448 | 0.9908 +/- 0.0004 | 16384 | multi_cta | 6.913 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **15.29x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,735 | 3,546 | 0.9225 +/- 0.0028 | 165140 | multi_cta | 188.306 | noisy(20.9%) | itopk=165140,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5397 +/- 0.0057 | 204800 | multi_cta | 25.892 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 86,395 | 86,395 | 0.9142 +/- 0.0028 | 2048 | multi_cta | 6.040 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 126,533 | 147,714 | 0.9116 +/- 0.0026 | 1290 | multi_cta | 4.116 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 126,226 | 148,274 | 0.9117 +/- 0.0026 | 1290 | multi_cta | 4.134 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **31.58x** (range 25.66x..32.35x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **46.26x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,697 | 2,299 | 0.9671 +/- 0.0018 | 262144 | multi_cta | 306.682 | noisy(9.1%) | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5397 +/- 0.0057 | 204800 | multi_cta | 25.892 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 46,496 | 52,268 | 0.9561 +/- 0.0018 | 4096 | multi_cta | 11.138 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 46,201 | 67,402 | 0.9636 +/- 0.0015 | 2048 | multi_cta | 11.304 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 46,743 | 58,713 | 0.9560 +/- 0.0018 | 4096 | multi_cta | 11.110 | noisy(3.5%) | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **27.39x** (range 24.96x..27.78x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 620 | 922 | 0.9981 +/- 0.0003 | 262144 | multi_cta | 840.882 | noisy(10.0%) | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5397 +/- 0.0057 | 204800 | multi_cta | 25.892 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9897 +/- 0.0005 | 32768 | multi_cta | 105.677 | noisy(18.5%) | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 9,555 | 11,370 | 0.9908 +/- 0.0004 | 16384 | multi_cta | 54.131 | noisy(19.7%) | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 9,670 | 11,384 | 0.9908 +/- 0.0004 | 16384 | multi_cta | 54.000 | noisy(19.8%) | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **15.42x** | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,737 | 3,104 | 0.9221 +/- 0.0022 | 165140 | multi_cta | 374.094 | tie | itopk=165140,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 87,026 | 87,026 | 0.9234 +/- 0.0021 | 2048 | multi_cta | 11.767 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 113,114 | 142,448 | 0.9173 +/- 0.0019 | 1290 | multi_cta | 9.053 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 113,679 | 141,277 | 0.9174 +/- 0.0019 | 1290 | multi_cta | 9.008 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **31.79x** (range 31.79x..31.79x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **41.32x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,681 | 2,082 | 0.9669 +/- 0.0014 | 262144 | multi_cta | 608.991 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 46,313 | 57,882 | 0.9606 +/- 0.0013 | 4096 | multi_cta | 22.110 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 46,599 | 66,871 | 0.9659 +/- 0.0011 | 2048 | multi_cta | 21.975 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 46,535 | 67,081 | 0.9665 +/- 0.0011 | 2048 | multi_cta | 22.005 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **27.54x** (range 27.54x..27.54x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **27.71x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 612 | 861 | 0.9980 +/- 0.0002 | 262144 | multi_cta | 1673.451 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9894 +/- 0.0004 | 32768 | multi_cta | 207.606 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 9,475 | 9,762 | 0.9901 +/- 0.0004 | 16384 | multi_cta | 108.077 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 9,472 | 9,760 | 0.9901 +/- 0.0004 | 16384 | multi_cta | 108.103 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **15.48x** | - | - | - | - | - | - | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,737 | 3,104 | 0.9221 +/- 0.0022 | 165140 | multi_cta | 374.094 | tie | itopk=165140,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 87,026 | 87,026 | 0.9234 +/- 0.0021 | 2048 | multi_cta | 11.767 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 113,114 | 142,448 | 0.9173 +/- 0.0019 | 1290 | multi_cta | 9.053 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 113,679 | 141,277 | 0.9174 +/- 0.0019 | 1290 | multi_cta | 9.008 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **31.79x** (range 31.79x..31.79x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **41.32x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,681 | 2,082 | 0.9669 +/- 0.0014 | 262144 | multi_cta | 608.991 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 46,313 | 57,882 | 0.9606 +/- 0.0013 | 4096 | multi_cta | 22.110 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 46,599 | 66,871 | 0.9659 +/- 0.0011 | 2048 | multi_cta | 21.975 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 46,535 | 67,081 | 0.9665 +/- 0.0011 | 2048 | multi_cta | 22.005 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **27.54x** (range 27.54x..27.54x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **27.71x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 612 | 861 | 0.9980 +/- 0.0002 | 262144 | multi_cta | 1673.451 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9894 +/- 0.0004 | 32768 | multi_cta | 207.606 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 9,475 | 9,762 | 0.9901 +/- 0.0004 | 16384 | multi_cta | 108.077 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 9,472 | 9,760 | 0.9901 +/- 0.0004 | 16384 | multi_cta | 108.103 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **15.48x** | - | - | - | - | - | - | - |
