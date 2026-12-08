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

## Batch config: `b1` (batch=1, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,182 | 3,182 | 0.9005 +/- 0.0026 | 26008 | multi_cta | 0.314 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7828 +/- 0.0037 | 2048 | single_cta | 0.286 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,139 | 3,139 | 0.9052 +/- 0.0023 | 323 | multi_cta | 0.319 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 3,031 | 3,031 | 0.9026 +/- 0.0023 | 323 | multi_cta | 0.330 | tie | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 2,945 | 2,945 | 0.9053 +/- 0.0023 | 323 | multi_cta | 0.340 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **0.99x** (range 0.98x..0.99x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 2,679 | 2,761 | 0.9594 +/- 0.0017 | 52016 | multi_cta | 0.373 | - | itopk=52016,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7828 +/- 0.0037 | 2048 | single_cta | 0.286 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,673 | 1,699 | 0.9506 +/- 0.0015 | 512 | multi_cta | 0.598 | - | itopk=512,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 2,817 | 2,834 | 0.9543 +/- 0.0014 | 1024 | multi_cta | 0.355 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,662 | 2,688 | 0.9544 +/- 0.0014 | 1024 | multi_cta | 0.376 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.62x** (range 0.62x..0.63x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.05x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,908 | 2,001 | 0.9941 +/- 0.0006 | 131072 | multi_cta | 0.524 | tie | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7828 +/- 0.0037 | 2048 | single_cta | 0.286 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,401 | 1,415 | 0.9920 +/- 0.0005 | 4096 | multi_cta | 0.714 | tie | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 2,630 | 2,642 | 0.9914 +/- 0.0005 | 4096 | multi_cta | 0.380 | tie | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,491 | 2,497 | 0.9914 +/- 0.0005 | 4096 | multi_cta | 0.401 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.73x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.38x** | - | - | - | - | - | - | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 8,329 | 8,329 | 0.9016 +/- 0.0073 | 26008 | multi_cta | 0.980 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7853 +/- 0.0104 | 2048 | single_cta | 0.466 | noisy(47.3%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,683 | 22,683 | 0.9053 +/- 0.0065 | 323 | multi_cta | 0.357 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 21,853 | 21,853 | 0.9026 +/- 0.0064 | 323 | multi_cta | 0.369 | tie | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 20,849 | 20,849 | 0.9055 +/- 0.0065 | 323 | multi_cta | 0.389 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **2.72x** (range 2.70x..2.74x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 6,376 | 7,668 | 0.9614 +/- 0.0046 | 52016 | multi_cta | 1.278 | noisy(4.0%) | itopk=52016,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7853 +/- 0.0104 | 2048 | single_cta | 0.466 | noisy(47.3%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 13,584 | 16,398 | 0.9661 +/- 0.0033 | 645 | multi_cta | 0.594 | - | itopk=645,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 21,352 | 21,508 | 0.9715 +/- 0.0028 | 1024 | multi_cta | 0.378 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 19,935 | 20,040 | 0.9548 +/- 0.0038 | 1024 | multi_cta | 0.405 | noisy(16.5%) | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **2.13x** (range 2.04x..2.15x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **3.35x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,929 | 3,393 | 0.9943 +/- 0.0016 | 131072 | multi_cta | 2.773 | tie | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7853 +/- 0.0104 | 2048 | single_cta | 0.466 | noisy(47.3%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 9,314 | 9,767 | 0.9921 +/- 0.0014 | 4096 | multi_cta | 0.873 | tie,noisy(98.2%) | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 15,545 | 15,892 | 0.9912 +/- 0.0014 | 4096 | multi_cta | 0.518 | noisy(93.9%) | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 16,219 | 16,339 | 0.9912 +/- 0.0014 | 4096 | multi_cta | 0.501 | noisy(92.1%) | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **3.18x** (range 0.83x..3.20x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **5.31x** | - | - | - | - | - | - | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 11,364 | 11,364 | 0.9048 +/- 0.0026 | 26008 | multi_cta | 0.704 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7890 +/- 0.0036 | 51200 | multi_cta | 0.363 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,781 | 22,781 | 0.9187 +/- 0.0021 | 406 | multi_cta | 0.351 | - | itopk=406,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 22,028 | 22,028 | 0.9193 +/- 0.0020 | 406 | multi_cta | 0.363 | - | itopk=406,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 21,517 | 21,517 | 0.9188 +/- 0.0021 | 406 | multi_cta | 0.372 | - | itopk=406,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **2.00x** (range 2.00x..2.01x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 6,738 | 7,595 | 0.9623 +/- 0.0016 | 52016 | multi_cta | 1.187 | - | itopk=52016,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7890 +/- 0.0036 | 51200 | multi_cta | 0.363 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 11,131 | 11,182 | 0.9564 +/- 0.0015 | 645 | multi_cta | 0.719 | - | itopk=645,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 21,320 | 21,411 | 0.9545 +/- 0.0015 | 1024 | multi_cta | 0.375 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 20,199 | 20,358 | 0.9543 +/- 0.0015 | 1024 | multi_cta | 0.396 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **1.65x** (range 1.64x..1.65x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **3.16x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,933 | 3,243 | 0.9941 +/- 0.0006 | 131072 | multi_cta | 2.728 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7890 +/- 0.0036 | 51200 | multi_cta | 0.363 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9892 +/- 0.0006 | 4096 | multi_cta | 0.851 | - | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 19,629 | 19,648 | 0.9904 +/- 0.0005 | 4096 | multi_cta | 0.408 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 18,622 | 18,639 | 0.9904 +/- 0.0005 | 4096 | multi_cta | 0.430 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **6.69x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 15,680 | 15,680 | 0.9068 +/- 0.0025 | 26008 | multi_cta | 4.082 | tie | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7896 +/- 0.0036 | 51200 | multi_cta | 1.746 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 177,922 | 177,922 | 0.9097 +/- 0.0022 | 323 | multi_cta | 0.360 | tie | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 172,089 | 172,089 | 0.9088 +/- 0.0022 | 323 | multi_cta | 0.372 | tie | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 167,403 | 167,403 | 0.9097 +/- 0.0022 | 323 | multi_cta | 0.382 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **11.35x** (range 11.33x..11.40x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 8,093 | 9,876 | 0.9624 +/- 0.0016 | 52016 | multi_cta | 7.908 | - | itopk=52016,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7896 +/- 0.0036 | 51200 | multi_cta | 1.746 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 74,071 | 74,205 | 0.9581 +/- 0.0015 | 645 | multi_cta | 0.864 | - | itopk=645,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 114,994 | 122,573 | 0.9551 +/- 0.0015 | 1024 | multi_cta | 0.557 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 110,526 | 117,886 | 0.9551 +/- 0.0015 | 1024 | multi_cta | 0.579 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **9.15x** (range 9.14x..9.16x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **14.21x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,236 | 3,779 | 0.9944 +/- 0.0006 | 131072 | multi_cta | 19.776 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7896 +/- 0.0036 | 51200 | multi_cta | 1.746 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9900 +/- 0.0006 | 4096 | multi_cta | 2.514 | - | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 38,428 | 38,646 | 0.9903 +/- 0.0005 | 4096 | multi_cta | 1.665 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 38,343 | 38,478 | 0.9903 +/- 0.0005 | 4096 | multi_cta | 1.669 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **11.87x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 16,079 | 16,079 | 0.9064 +/- 0.0032 | 26008 | multi_cta | 31.881 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7898 +/- 0.0046 | 51200 | multi_cta | 13.129 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 237,803 | 237,803 | 0.9098 +/- 0.0028 | 323 | multi_cta | 2.207 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 235,338 | 235,338 | 0.9089 +/- 0.0028 | 323 | multi_cta | 2.245 | tie | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 241,895 | 241,895 | 0.9097 +/- 0.0028 | 323 | multi_cta | 2.183 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **14.79x** (range 14.67x..14.83x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 9,061 | 11,060 | 0.9621 +/- 0.0021 | 52016 | multi_cta | 62.284 | noisy(15.7%) | itopk=52016,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7898 +/- 0.0046 | 51200 | multi_cta | 13.129 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 140,169 | 168,833 | 0.9582 +/- 0.0019 | 645 | multi_cta | 3.709 | - | itopk=645,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 175,592 | 177,893 | 0.9552 +/- 0.0019 | 1024 | multi_cta | 2.969 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 184,116 | 184,742 | 0.9508 +/- 0.0020 | 512 | multi_cta | 2.845 | - | itopk=512,sw=1,it=64,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **15.47x** (range 14.42x..17.01x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **19.38x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,844 | 4,197 | 0.9944 +/- 0.0008 | 131072 | multi_cta | 156.972 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7898 +/- 0.0046 | 51200 | multi_cta | 13.129 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9900 +/- 0.0007 | 4096 | multi_cta | 15.444 | - | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 43,045 | 43,294 | 0.9902 +/- 0.0007 | 4096 | multi_cta | 12.127 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 43,819 | 44,066 | 0.9902 +/- 0.0007 | 4096 | multi_cta | 11.972 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **11.20x** | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 16,525 | 16,525 | 0.9066 +/- 0.0025 | 26008 | multi_cta | 61.968 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7897 +/- 0.0037 | 51200 | multi_cta | 24.718 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 477,138 | 477,138 | 0.9121 +/- 0.0022 | 323 | multi_cta | 2.146 | noisy(3.9%) | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 428,217 | 428,217 | 0.9116 +/- 0.0022 | 323 | multi_cta | 2.391 | noisy(3.6%) | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 489,499 | 489,499 | 0.9120 +/- 0.0022 | 323 | multi_cta | 2.092 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **28.87x** (range 28.78x..29.95x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 8,318 | 10,189 | 0.9622 +/- 0.0016 | 52016 | multi_cta | 123.102 | tie | itopk=52016,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7897 +/- 0.0037 | 51200 | multi_cta | 24.718 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 184,397 | 215,064 | 0.9594 +/- 0.0014 | 645 | multi_cta | 5.553 | tie | itopk=645,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 176,169 | 185,920 | 0.9543 +/- 0.0015 | 1024 | multi_cta | 5.813 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 204,897 | 209,065 | 0.9510 +/- 0.0016 | 512 | multi_cta | 4.998 | - | itopk=512,sw=1,it=64,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **22.17x** (range 22.14x..22.17x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 3,280 | 3,897 | 0.9945 +/- 0.0006 | 131072 | multi_cta | 312.202 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7897 +/- 0.0037 | 51200 | multi_cta | 24.718 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9897 +/- 0.0006 | 4096 | multi_cta | 30.061 | - | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 43,408 | 43,798 | 0.9904 +/- 0.0005 | 4096 | multi_cta | 23.590 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 43,359 | 43,660 | 0.9904 +/- 0.0005 | 4096 | multi_cta | 23.617 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **13.23x** | - | - | - | - | - | - | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 16,564 | 16,564 | 0.9066 +/- 0.0025 | 26008 | multi_cta | 495.221 | noisy(10.0%) | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7906 +/- 0.0036 | 51200 | multi_cta | 196.622 | noisy(22.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 507,469 | 507,469 | 0.9121 +/- 0.0022 | 323 | multi_cta | 16.217 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 463,563 | 463,563 | 0.9114 +/- 0.0022 | 323 | multi_cta | 17.799 | noisy(5.0%) | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 546,341 | 546,341 | 0.9122 +/- 0.0022 | 323 | multi_cta | 15.185 | noisy(3.3%) | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **30.64x** (range 27.24x..30.83x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 9,899 | 12,109 | 0.9623 +/- 0.0016 | 52016 | multi_cta | 983.612 | noisy(16.6%) | itopk=52016,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7906 +/- 0.0036 | 51200 | multi_cta | 196.622 | noisy(22.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 207,616 | 245,746 | 0.9590 +/- 0.0014 | 645 | multi_cta | 40.336 | - | itopk=645,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 181,009 | 199,163 | 0.9544 +/- 0.0015 | 1024 | multi_cta | 45.483 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 235,333 | 242,219 | 0.9511 +/- 0.0016 | 512 | multi_cta | 35.667 | - | itopk=512,sw=1,it=64,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **20.97x** (range 20.86x..25.05x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 4,053 | 4,719 | 0.9945 +/- 0.0006 | 131072 | multi_cta | 2496.675 | noisy(9.6%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7906 +/- 0.0036 | 51200 | multi_cta | 196.622 | noisy(22.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9897 +/- 0.0006 | 4096 | multi_cta | 235.744 | - | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 43,840 | 44,180 | 0.9904 +/- 0.0005 | 4096 | multi_cta | 187.719 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 43,687 | 44,120 | 0.9904 +/- 0.0005 | 4096 | multi_cta | 187.564 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **10.82x** | - | - | - | - | - | - | - |
