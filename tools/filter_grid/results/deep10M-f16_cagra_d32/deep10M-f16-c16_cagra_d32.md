# deep10M-f16 / c16 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.16, actual=0.16000, source=`file=filters/c16/filter.u32bin`)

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
| 0.90 | scoreall | 3,504 | 3,504 | 0.9013 +/- 0.0026 | 3251 | multi_cta | 0.285 | - | itopk=3251,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 3,371 | 3,603 | 0.9306 +/- 0.0022 | 2048 | single_cta | 0.298 | noisy(12.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,150 | 3,150 | 0.9548 +/- 0.0014 | 256 | multi_cta | 0.317 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,040 | 3,040 | 0.9551 +/- 0.0014 | 256 | multi_cta | 0.329 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,974 | 2,974 | 0.9548 +/- 0.0014 | 256 | multi_cta | 0.336 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,975 | 2,975 | 0.9554 +/- 0.0014 | 256 | single_cta | 0.336 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.90x** (range 0.90x..0.90x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,088 | 3,119 | 0.9539 +/- 0.0018 | 8192 | multi_cta | 0.324 | tie | itopk=8192,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.9306 +/- 0.0022 | 2048 | single_cta | 0.298 | noisy(12.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,150 | 3,150 | 0.9548 +/- 0.0014 | 256 | multi_cta | 0.317 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 3,040 | 3,040 | 0.9551 +/- 0.0014 | 256 | multi_cta | 0.329 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,974 | 2,974 | 0.9548 +/- 0.0014 | 256 | multi_cta | 0.336 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 2,975 | 2,975 | 0.9554 +/- 0.0014 | 256 | single_cta | 0.336 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.02x** (range 1.02x..1.02x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 2,805 | 2,817 | 0.9916 +/- 0.0007 | 32768 | multi_cta | 0.356 | tie | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9306 +/- 0.0022 | 2048 | single_cta | 0.298 | noisy(12.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9899 +/- 0.0006 | 512 | multi_cta | 0.639 | tie | itopk=512,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 2,756 | 2,769 | 0.9911 +/- 0.0006 | 1024 | multi_cta | 0.363 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,620 | 2,634 | 0.9913 +/- 0.0006 | 1024 | multi_cta | 0.382 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9554 +/- 0.0014 | 256 | single_cta | 0.336 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.98x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 86,326 | 86,326 | 0.9048 +/- 0.0026 | 3251 | multi_cta | 0.741 | - | itopk=3251,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 61,431 | 88,725 | 0.9337 +/- 0.0022 | 12800 | multi_cta | 1.043 | noisy(5.9%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 181,817 | 181,817 | 0.9583 +/- 0.0013 | 256 | multi_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 175,371 | 175,371 | 0.9578 +/- 0.0013 | 256 | multi_cta | 0.365 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 172,375 | 172,375 | 0.9584 +/- 0.0013 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 172,366 | 172,366 | 0.9584 +/- 0.0013 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **2.11x** (range 2.10x..2.11x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 40,803 | 43,882 | 0.9573 +/- 0.0018 | 8192 | multi_cta | 1.569 | tie | itopk=8192,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.9337 +/- 0.0022 | 12800 | multi_cta | 1.043 | noisy(5.9%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 181,817 | 181,817 | 0.9583 +/- 0.0013 | 256 | multi_cta | 0.352 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 175,371 | 175,371 | 0.9578 +/- 0.0013 | 256 | multi_cta | 0.365 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 172,375 | 172,375 | 0.9584 +/- 0.0013 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 172,366 | 172,366 | 0.9584 +/- 0.0013 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **4.46x** (range 4.39x..4.47x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 12,067 | 13,807 | 0.9925 +/- 0.0007 | 32768 | multi_cta | 5.304 | tie | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9337 +/- 0.0022 | 12800 | multi_cta | 1.043 | noisy(5.9%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 70,825 | 74,115 | 0.9903 +/- 0.0006 | 512 | multi_cta | 0.904 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 110,703 | 121,609 | 0.9923 +/- 0.0005 | 1024 | multi_cta | 0.578 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 107,230 | 116,912 | 0.9922 +/- 0.0005 | 1024 | multi_cta | 0.597 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9584 +/- 0.0013 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **5.87x** (range 5.87x..5.89x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **9.17x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 105,030 | 105,030 | 0.9045 +/- 0.0033 | 3251 | multi_cta | 5.022 | noisy(6.3%) | itopk=3251,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 71,330 | 117,263 | 0.9337 +/- 0.0027 | 12800 | multi_cta | 7.789 | noisy(19.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 331,659 | 430,248 | 0.9588 +/- 0.0016 | 256 | multi_cta | 1.635 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 509,488 | 509,488 | 0.9214 +/- 0.0023 | 102 | multi_cta | 1.042 | - | itopk=102,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 330,071 | 425,488 | 0.9588 +/- 0.0016 | 256 | multi_cta | 1.612 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 331,892 | 331,892 | 0.9589 +/- 0.0016 | 256 | multi_cta | 1.624 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **3.16x** (range 3.10x..3.38x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **4.85x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 48,735 | 53,913 | 0.9571 +/- 0.0022 | 8192 | multi_cta | 10.737 | tie,noisy(6.5%) | itopk=8192,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.9337 +/- 0.0027 | 12800 | multi_cta | 7.789 | noisy(19.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 331,659 | 346,458 | 0.9588 +/- 0.0016 | 256 | multi_cta | 1.635 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 314,050 | 368,095 | 0.9609 +/- 0.0015 | 256 | multi_cta | 1.689 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 330,071 | 344,289 | 0.9588 +/- 0.0016 | 256 | multi_cta | 1.612 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 331,892 | 331,892 | 0.9589 +/- 0.0016 | 256 | multi_cta | 1.624 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **6.81x** (range 6.35x..6.92x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 12,406 | 14,906 | 0.9926 +/- 0.0009 | 32768 | multi_cta | 41.466 | tie,noisy(8.7%) | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9337 +/- 0.0027 | 12800 | multi_cta | 7.789 | noisy(19.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 174,396 | 178,112 | 0.9903 +/- 0.0007 | 512 | multi_cta | 3.012 | tie,noisy(32.3%) | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 170,561 | 192,870 | 0.9922 +/- 0.0006 | 1024 | multi_cta | 3.064 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 171,198 | 194,474 | 0.9921 +/- 0.0007 | 1024 | multi_cta | 3.139 | noisy(7.8%) | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9589 +/- 0.0016 | 256 | multi_cta | 1.624 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **14.06x** (range 9.21x..14.16x) | - | - | - | - | - | tie | - |
