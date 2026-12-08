# deep10M-f16 / u04 (`cagra_d64`, k=10, run=`deep10M_core_d64`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.04, actual=0.03990, source=`seed=1003`)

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
| 0.90 | scoreall | 29,853 | 29,853 | 0.9531 +/- 0.0025 | 512 | multi_cta | 0.278 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 21,820 | 21,820 | 0.9937 +/- 0.0008 | 256 | single_cta | 0.527 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 23,672 | 23,672 | 0.9658 +/- 0.0023 | 161 | multi_cta | 0.342 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 14,964 | 14,964 | 0.9957 +/- 0.0007 | 512 | multi_cta | 0.876 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 11,272 | 11,272 | 0.9867 +/- 0.0013 | 1024 | multi_cta | 1.061 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 9,063 | 9,063 | 0.9939 +/- 0.0008 | 256 | single_cta | 1.231 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.79x** (range 0.79x..0.79x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 29,853 | 29,853 | 0.9531 +/- 0.0025 | 512 | multi_cta | 0.278 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 21,820 | 21,820 | 0.9937 +/- 0.0008 | 256 | single_cta | 0.527 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 23,672 | 23,672 | 0.9658 +/- 0.0023 | 161 | multi_cta | 0.342 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 14,964 | 14,964 | 0.9957 +/- 0.0007 | 512 | multi_cta | 0.876 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 11,272 | 11,272 | 0.9867 +/- 0.0013 | 1024 | multi_cta | 1.061 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 9,063 | 9,063 | 0.9939 +/- 0.0008 | 256 | single_cta | 1.231 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.79x** (range 0.79x..0.79x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 20,653 | 22,033 | 0.9969 +/- 0.0006 | 2048 | multi_cta | 0.562 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 21,820 | 21,820 | 0.9937 +/- 0.0008 | 256 | single_cta | 0.527 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 20,022 | 20,404 | 0.9928 +/- 0.0010 | 512 | multi_cta | 0.587 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 14,964 | 14,964 | 0.9957 +/- 0.0007 | 512 | multi_cta | 0.876 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9867 +/- 0.0013 | 1024 | multi_cta | 1.061 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 9,063 | 9,063 | 0.9939 +/- 0.0008 | 256 | single_cta | 1.231 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.97x** (range 0.97x..0.97x) | - | - | - | - | - | - | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 29,267 | 29,267 | 0.9021 +/- 0.0036 | 256 | multi_cta | 0.277 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 28,105 | 28,105 | 0.9677 +/- 0.0020 | 32 | single_cta | 0.289 | noisy(16.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 20,672 | 20,672 | 0.9973 +/- 0.0005 | 256 | multi_cta | 0.390 | noisy(18.5%) | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 20,633 | 20,633 | 0.9973 +/- 0.0005 | 256 | multi_cta | 0.392 | noisy(17.3%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 25,640 | 26,447 | 0.9754 +/- 0.0017 | 406 | multi_cta | 0.316 | noisy(21.6%) | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 25,471 | 25,471 | 0.9681 +/- 0.0020 | 32 | single_cta | 0.320 | noisy(12.6%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.71x** (range 0.59x..0.72x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 28,587 | 28,693 | 0.9588 +/- 0.0023 | 323 | multi_cta | 0.283 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 28,105 | 28,105 | 0.9677 +/- 0.0020 | 32 | single_cta | 0.289 | noisy(16.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 20,672 | 20,672 | 0.9973 +/- 0.0005 | 256 | multi_cta | 0.390 | noisy(18.5%) | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 20,633 | 20,633 | 0.9973 +/- 0.0005 | 256 | multi_cta | 0.392 | noisy(17.3%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 25,640 | 25,912 | 0.9754 +/- 0.0017 | 406 | multi_cta | 0.316 | noisy(21.6%) | itopk=406,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 25,471 | 25,471 | 0.9681 +/- 0.0020 | 32 | single_cta | 0.320 | noisy(12.6%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.72x** (range 0.60x..0.74x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 26,112 | 26,560 | 0.9967 +/- 0.0006 | 1024 | multi_cta | 0.315 | tie,noisy(45.6%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 16,466 | 17,344 | 0.9954 +/- 0.0007 | 128 | single_cta | 0.798 | noisy(63.1%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 20,672 | 20,672 | 0.9973 +/- 0.0005 | 256 | multi_cta | 0.390 | tie,noisy(18.5%) | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 20,633 | 20,633 | 0.9973 +/- 0.0005 | 256 | multi_cta | 0.392 | tie,noisy(17.3%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 24,836 | 24,942 | 0.9922 +/- 0.0009 | 645 | multi_cta | 0.329 | noisy(38.8%) | itopk=645,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 24,163 | 24,839 | 0.9954 +/- 0.0007 | 128 | single_cta | 0.338 | noisy(38.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.79x** (range 0.66x..1.32x) | - | - | - | - | - | tie | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 29,591 | 30,118 | 0.9549 +/- 0.0008 | 323 | multi_cta | 0.270 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 28,736 | 28,736 | 0.9650 +/- 0.0007 | 802 | multi_cta | 0.278 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 23,118 | 23,118 | 0.9444 +/- 0.0010 | 32 | single_cta | 0.346 | - | itopk=32,sw=2,it=0,rs=2 |
| 0.90 | twohop_stones | 20,879 | 20,879 | 0.9973 +/- 0.0002 | 256 | multi_cta | 0.383 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 26,544 | 27,545 | 0.9731 +/- 0.0006 | 406 | multi_cta | 0.301 | - | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 26,571 | 26,571 | 0.9856 +/- 0.0005 | 64 | multi_cta | 0.301 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.78x** (range 0.78x..0.79x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 29,591 | 29,638 | 0.9549 +/- 0.0008 | 323 | multi_cta | 0.270 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 28,736 | 28,736 | 0.9650 +/- 0.0007 | 802 | multi_cta | 0.278 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 20,936 | 21,813 | 0.9973 +/- 0.0002 | 256 | multi_cta | 0.382 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 20,879 | 20,879 | 0.9973 +/- 0.0002 | 256 | multi_cta | 0.383 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 26,544 | 26,860 | 0.9731 +/- 0.0006 | 406 | multi_cta | 0.301 | - | itopk=406,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 26,571 | 26,571 | 0.9856 +/- 0.0005 | 64 | multi_cta | 0.301 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.71x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 24,029 | 24,910 | 0.9968 +/- 0.0002 | 1024 | multi_cta | 0.333 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 24,733 | 26,215 | 0.9952 +/- 0.0003 | 3208 | multi_cta | 0.324 | noisy(13.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 20,936 | 21,071 | 0.9973 +/- 0.0002 | 256 | multi_cta | 0.382 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 20,879 | 20,879 | 0.9973 +/- 0.0002 | 256 | multi_cta | 0.383 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 25,423 | 25,534 | 0.9919 +/- 0.0003 | 645 | multi_cta | 0.315 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 23,945 | 25,371 | 0.9952 +/- 0.0003 | 128 | multi_cta | 0.334 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.87x** (range 0.87x..0.87x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 192,274 | 227,795 | 0.9544 +/- 0.0008 | 323 | multi_cta | 0.333 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 188,498 | 188,498 | 0.9654 +/- 0.0007 | 802 | multi_cta | 0.340 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 175,501 | 175,501 | 0.9452 +/- 0.0010 | 32 | single_cta | 0.365 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 167,121 | 167,121 | 0.9974 +/- 0.0002 | 256 | multi_cta | 0.383 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 171,789 | 206,939 | 0.9728 +/- 0.0006 | 406 | multi_cta | 0.373 | - | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 174,089 | 174,089 | 0.9653 +/- 0.0007 | 32 | multi_cta | 0.368 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.91x** (range 0.91x..0.92x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 192,274 | 195,118 | 0.9544 +/- 0.0008 | 323 | multi_cta | 0.333 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 188,498 | 188,498 | 0.9654 +/- 0.0007 | 802 | multi_cta | 0.340 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 168,136 | 174,825 | 0.9972 +/- 0.0002 | 256 | multi_cta | 0.381 | noisy(16.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 167,121 | 167,121 | 0.9974 +/- 0.0002 | 256 | multi_cta | 0.383 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 171,789 | 182,809 | 0.9728 +/- 0.0006 | 406 | multi_cta | 0.373 | - | itopk=406,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 174,089 | 174,089 | 0.9653 +/- 0.0007 | 32 | multi_cta | 0.368 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.87x** (range 0.74x..0.88x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 128,401 | 138,440 | 0.9968 +/- 0.0002 | 1024 | multi_cta | 0.498 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 130,806 | 156,011 | 0.9953 +/- 0.0002 | 3208 | multi_cta | 0.490 | noisy(11.4%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 168,136 | 169,151 | 0.9972 +/- 0.0002 | 256 | multi_cta | 0.381 | tie,noisy(16.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 167,121 | 167,121 | 0.9974 +/- 0.0002 | 256 | multi_cta | 0.383 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 133,410 | 137,119 | 0.9918 +/- 0.0003 | 645 | multi_cta | 0.480 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 127,349 | 150,790 | 0.9953 +/- 0.0003 | 128 | multi_cta | 0.503 | noisy(3.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.31x** (range 1.11x..1.35x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 443,126 | 443,126 | 0.9566 +/- 0.0010 | 323 | multi_cta | 1.211 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 403,091 | 403,091 | 0.9674 +/- 0.0009 | 802 | multi_cta | 1.333 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 401,285 | 401,285 | 0.9452 +/- 0.0013 | 32 | single_cta | 1.788 | noisy(52.4%) | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 416,168 | 416,168 | 0.9462 +/- 0.0012 | 32 | single_cta | 1.888 | noisy(27.2%) | itopk=32,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 372,085 | 434,388 | 0.9741 +/- 0.0008 | 406 | multi_cta | 1.532 | noisy(21.6%) | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 398,970 | 398,970 | 0.9668 +/- 0.0009 | 32 | multi_cta | 1.431 | noisy(20.9%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.91x** (range 0.68x..1.17x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.94x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 443,126 | 443,126 | 0.9566 +/- 0.0010 | 323 | multi_cta | 1.211 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 403,091 | 403,091 | 0.9674 +/- 0.0009 | 802 | multi_cta | 1.333 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 293,089 | 391,380 | 0.9972 +/- 0.0002 | 256 | multi_cta | 1.983 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 291,645 | 406,935 | 0.9974 +/- 0.0002 | 256 | multi_cta | 1.966 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 372,085 | 392,359 | 0.9741 +/- 0.0008 | 406 | multi_cta | 1.532 | noisy(21.6%) | itopk=406,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 398,970 | 398,970 | 0.9668 +/- 0.0009 | 32 | multi_cta | 1.431 | noisy(20.9%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.66x** (range 0.64x..0.67x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 216,513 | 255,636 | 0.9968 +/- 0.0003 | 1024 | multi_cta | 2.697 | tie,noisy(6.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 243,954 | 280,642 | 0.9954 +/- 0.0003 | 3208 | multi_cta | 2.323 | noisy(25.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 293,089 | 308,063 | 0.9972 +/- 0.0002 | 256 | multi_cta | 1.983 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 291,645 | 309,561 | 0.9974 +/- 0.0002 | 256 | multi_cta | 1.966 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 308,697 | 315,840 | 0.9920 +/- 0.0004 | 645 | multi_cta | 1.892 | noisy(21.0%) | itopk=645,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 254,084 | 287,417 | 0.9954 +/- 0.0003 | 128 | multi_cta | 2.291 | noisy(10.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.35x** (range 1.32x..1.44x) | - | - | - | - | - | tie | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 819,835 | 819,835 | 0.9053 +/- 0.0013 | 256 | multi_cta | 1.249 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.7752 +/- 0.0019 | 3208 | multi_cta | 1.381 | noisy(10.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,606,723 | 1,606,723 | 0.9447 +/- 0.0010 | 32 | single_cta | 0.637 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 1,610,667 | 1,610,667 | 0.9466 +/- 0.0010 | 32 | single_cta | 0.636 | - | itopk=32,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 825,144 | 825,144 | 0.9019 +/- 0.0013 | 256 | multi_cta | 1.241 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.7752 +/- 0.0019 | 128 | multi_cta | 1.396 | noisy(5.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.96x** (range 1.96x..1.96x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.96x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 631,910 | 666,909 | 0.9602 +/- 0.0008 | 323 | multi_cta | 1.620 | noisy(4.3%) | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7752 +/- 0.0019 | 3208 | multi_cta | 1.381 | noisy(10.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 865,417 | 1,351,663 | 0.9820 +/- 0.0006 | 64 | single_cta | 1.183 | - | itopk=64,sw=4,it=0,rs=2 |
| 0.95 | twohop_stones | 816,670 | 1,541,363 | 0.9859 +/- 0.0005 | 64 | single_cta | 1.254 | - | itopk=64,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 549,325 | 646,302 | 0.9761 +/- 0.0006 | 406 | multi_cta | 1.864 | noisy(3.9%) | itopk=406,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.7752 +/- 0.0019 | 128 | multi_cta | 1.396 | noisy(5.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.37x** (range 1.36x..1.42x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 252,060 | 332,841 | 0.9969 +/- 0.0002 | 1024 | multi_cta | 4.063 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7752 +/- 0.0019 | 3208 | multi_cta | 1.381 | noisy(10.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 375,567 | 610,001 | 0.9973 +/- 0.0002 | 256 | multi_cta | 2.727 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 347,461 | 645,503 | 0.9972 +/- 0.0002 | 256 | multi_cta | 2.947 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 370,172 | 396,845 | 0.9924 +/- 0.0003 | 645 | multi_cta | 2.766 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.7752 +/- 0.0019 | 128 | multi_cta | 1.396 | noisy(5.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.49x** (range 1.45x..1.49x) | - | - | - | - | - | tie | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 909,861 | 909,861 | 0.9055 +/- 0.0013 | 256 | multi_cta | 9.251 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.7752 +/- 0.0019 | 3208 | multi_cta | 9.894 | noisy(16.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,087,252 | 2,087,252 | 0.9447 +/- 0.0010 | 32 | single_cta | 4.225 | noisy(7.5%) | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 1,877,568 | 1,877,568 | 0.9466 +/- 0.0010 | 32 | single_cta | 4.655 | - | itopk=32,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 974,075 | 974,075 | 0.9021 +/- 0.0013 | 256 | multi_cta | 8.673 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.7752 +/- 0.0019 | 128 | multi_cta | 9.407 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **2.29x** (range 2.25x..2.45x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 708,911 | 813,626 | 0.9606 +/- 0.0008 | 323 | multi_cta | 11.884 | noisy(5.3%) | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7752 +/- 0.0019 | 3208 | multi_cta | 9.894 | noisy(16.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,258,872 | 2,029,368 | 0.9820 +/- 0.0006 | 64 | single_cta | 8.103 | noisy(3.7%) | itopk=64,sw=4,it=0,rs=2 |
| 0.95 | twohop_stones | 1,103,240 | 1,810,045 | 0.9859 +/- 0.0005 | 64 | single_cta | 9.111 | noisy(3.5%) | itopk=64,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 613,453 | 741,506 | 0.9764 +/- 0.0006 | 406 | multi_cta | 13.557 | noisy(6.5%) | itopk=406,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.7752 +/- 0.0019 | 128 | multi_cta | 9.407 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.78x** (range 1.69x..1.85x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 264,731 | 372,441 | 0.9969 +/- 0.0002 | 1024 | multi_cta | 31.138 | tie,noisy(9.0%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7752 +/- 0.0019 | 3208 | multi_cta | 9.894 | noisy(16.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 394,938 | 808,550 | 0.9973 +/- 0.0002 | 256 | multi_cta | 20.922 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 368,885 | 832,779 | 0.9971 +/- 0.0002 | 256 | multi_cta | 22.582 | tie,noisy(4.3%) | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 402,780 | 434,810 | 0.9924 +/- 0.0003 | 645 | multi_cta | 20.536 | noisy(4.1%) | itopk=645,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.7752 +/- 0.0019 | 128 | multi_cta | 9.407 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.49x** (range 1.33x..1.50x) | - | - | - | - | - | tie | - |
