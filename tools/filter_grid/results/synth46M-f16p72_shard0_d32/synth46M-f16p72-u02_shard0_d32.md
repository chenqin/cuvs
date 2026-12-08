# synth46M-f16p72 / u02 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.02, actual=0.01999, source=`seed=1007`)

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
| 0.90 | scoreall | 3,522 | 3,556 | 0.9098 +/- 0.0018 | 1024 | multi_cta | 0.284 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 3,472 | 3,619 | 0.9327 +/- 0.0016 | 128 | single_cta | 0.289 | noisy(13.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,098 | 3,111 | 0.9044 +/- 0.0024 | 256 | multi_cta | 0.323 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 3,508 | 3,508 | 0.9477 +/- 0.0016 | 256 | multi_cta | 0.285 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 3,076 | 3,076 | 0.9621 +/- 0.0012 | 2048 | multi_cta | 0.325 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,465 | 3,465 | 0.9157 +/- 0.0018 | 102 | single_cta | 0.289 | - | itopk=102,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.88x** (range 0.87x..0.88x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.00x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,368 | 3,404 | 0.9624 +/- 0.0012 | 2048 | multi_cta | 0.297 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,449 | 3,460 | 0.9664 +/- 0.0012 | 256 | single_cta | 0.291 | noisy(12.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,038 | 3,048 | 0.9540 +/- 0.0016 | 512 | multi_cta | 0.329 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 3,486 | 3,494 | 0.9514 +/- 0.0016 | 256 | multi_cta | 0.287 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 3,076 | 3,076 | 0.9621 +/- 0.0012 | 2048 | multi_cta | 0.325 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.9329 +/- 0.0016 | 128 | single_cta | 0.298 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.90x** (range 0.90x..0.90x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.04x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,346 | 2,077 | 0.9917 +/- 0.0006 | 2048 | multi_cta | 0.743 | tie | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 2,741 | 2,785 | 0.9941 +/- 0.0005 | 1024 | single_cta | 0.365 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,131 | 2,170 | 0.9916 +/- 0.0005 | 2048 | multi_cta | 0.469 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 3,171 | 3,206 | 0.9957 +/- 0.0004 | 2048 | multi_cta | 0.315 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 1,298 | 1,935 | 0.9917 +/- 0.0006 | 2048 | multi_cta | 0.770 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9329 +/- 0.0016 | 128 | single_cta | 0.298 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.58x** (range 1.58x..1.59x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **2.36x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 165,236 | 165,236 | 0.9017 +/- 0.0019 | 1024 | multi_cta | 0.387 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 165,859 | 170,045 | 0.9356 +/- 0.0016 | 6402 | multi_cta | 0.387 | noisy(16.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 178,169 | 179,185 | 0.9079 +/- 0.0024 | 256 | multi_cta | 0.359 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 196,602 | 196,602 | 0.9459 +/- 0.0017 | 256 | multi_cta | 0.326 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 123,606 | 123,606 | 0.9646 +/- 0.0012 | 2048 | multi_cta | 0.518 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 168,017 | 168,017 | 0.9194 +/- 0.0017 | 102 | multi_cta | 0.381 | - | itopk=102,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.08x** (range 1.08x..1.09x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.19x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 130,908 | 139,546 | 0.9646 +/- 0.0012 | 2048 | multi_cta | 0.489 | noisy(3.9%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 120,250 | 145,535 | 0.9679 +/- 0.0012 | 12804 | multi_cta | 0.532 | noisy(7.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 162,138 | 162,410 | 0.9530 +/- 0.0016 | 512 | multi_cta | 0.395 | noisy(4.8%) | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 195,004 | 195,256 | 0.9508 +/- 0.0016 | 256 | multi_cta | 0.328 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 123,606 | 123,606 | 0.9646 +/- 0.0012 | 2048 | multi_cta | 0.518 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.9356 +/- 0.0016 | 128 | multi_cta | 0.396 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.24x** (range 1.18x..1.29x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.49x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 53,397 | 64,359 | 0.9921 +/- 0.0006 | 2048 | multi_cta | 1.199 | tie | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 43,306 | 57,881 | 0.9944 +/- 0.0005 | 1024 | multi_cta | 1.478 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 68,177 | 71,600 | 0.9911 +/- 0.0005 | 2048 | multi_cta | 0.939 | tie,noisy(5.6%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 82,967 | 134,951 | 0.9955 +/- 0.0004 | 2048 | multi_cta | 0.771 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 52,125 | 61,684 | 0.9921 +/- 0.0006 | 2048 | multi_cta | 1.228 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9356 +/- 0.0016 | 128 | multi_cta | 0.396 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.28x** (range 1.23x..1.30x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.55x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 289,639 | 289,639 | 0.9036 +/- 0.0023 | 1024 | multi_cta | 1.809 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 231,360 | 299,990 | 0.9354 +/- 0.0020 | 6402 | multi_cta | 2.333 | noisy(18.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 318,602 | 318,732 | 0.9079 +/- 0.0030 | 256 | multi_cta | 1.660 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 355,337 | 563,904 | 0.9457 +/- 0.0021 | 256 | multi_cta | 1.487 | noisy(3.2%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 197,067 | 197,067 | 0.9460 +/- 0.0019 | 512 | single_cta | 2.684 | noisy(4.6%) | itopk=512,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 286,821 | 286,821 | 0.9200 +/- 0.0022 | 102 | multi_cta | 1.857 | noisy(4.1%) | itopk=102,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.10x** (range 1.08x..1.13x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.23x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 170,463 | 190,908 | 0.9687 +/- 0.0014 | 2048 | multi_cta | 3.075 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 169,002 | 203,024 | 0.9676 +/- 0.0015 | 12804 | multi_cta | 3.162 | noisy(7.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 263,551 | 266,060 | 0.9531 +/- 0.0020 | 512 | multi_cta | 1.987 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 353,032 | 353,390 | 0.9508 +/- 0.0020 | 256 | multi_cta | 1.490 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 177,243 | 192,664 | 0.9641 +/- 0.0015 | 2048 | multi_cta | 2.966 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.9357 +/- 0.0020 | 128 | multi_cta | 2.184 | noisy(5.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.55x** (range 1.49x..1.56x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **2.07x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 68,535 | 79,050 | 0.9919 +/- 0.0007 | 2048 | multi_cta | 7.566 | tie | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 51,310 | 70,807 | 0.9943 +/- 0.0006 | 1024 | multi_cta | 10.207 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 89,618 | 95,876 | 0.9912 +/- 0.0007 | 2048 | multi_cta | 5.822 | tie,noisy(3.3%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 96,204 | 197,424 | 0.9955 +/- 0.0005 | 2048 | multi_cta | 5.406 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 68,725 | 78,655 | 0.9919 +/- 0.0007 | 2048 | multi_cta | 7.581 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9357 +/- 0.0020 | 128 | multi_cta | 2.184 | noisy(5.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.31x** (range 1.26x..1.34x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.40x** | - | - | - | - | - | - | - |
