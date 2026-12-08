# synth46M-f16p72 / c16 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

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
| 0.90 | scoreall | 1,959 | 1,959 | 0.9478 +/- 0.0020 | 65536 | multi_cta | 0.510 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.7317 +/- 0.0040 | 2048 | single_cta | 0.342 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,000 | 3,000 | 0.9402 +/- 0.0019 | 128 | multi_cta | 0.333 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,869 | 2,869 | 0.9651 +/- 0.0014 | 256 | multi_cta | 0.349 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 2,839 | 2,839 | 0.9647 +/- 0.0014 | 256 | multi_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,837 | 2,837 | 0.9653 +/- 0.0014 | 256 | single_cta | 0.353 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.53x** (range 1.53x..1.55x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,322 | 1,728 | 0.9538 +/- 0.0019 | 32768 | multi_cta | 0.757 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7317 +/- 0.0040 | 2048 | single_cta | 0.342 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,998 | 2,999 | 0.9649 +/- 0.0014 | 256 | multi_cta | 0.334 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,869 | 2,869 | 0.9651 +/- 0.0014 | 256 | multi_cta | 0.349 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 2,839 | 2,839 | 0.9647 +/- 0.0014 | 256 | multi_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 2,837 | 2,837 | 0.9653 +/- 0.0014 | 256 | single_cta | 0.353 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **2.27x** (range 2.23x..2.28x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 868 | 873 | 0.9920 +/- 0.0008 | 131072 | multi_cta | 1.152 | tie | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7317 +/- 0.0040 | 2048 | single_cta | 0.342 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,313 | 1,368 | 0.9924 +/- 0.0007 | 1024 | multi_cta | 0.762 | tie | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9882 +/- 0.0008 | 1024 | multi_cta | 0.379 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9884 +/- 0.0008 | 1024 | multi_cta | 0.398 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 1,235 | 1,347 | 0.9919 +/- 0.0007 | 2048 | single_cta | 0.810 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.51x** (range 1.51x..1.51x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 12,453 | 14,420 | 0.9083 +/- 0.0027 | 13004 | multi_cta | 5.139 | - | itopk=13004,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7431 +/- 0.0040 | 2048 | multi_cta | 1.114 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 172,970 | 172,970 | 0.9642 +/- 0.0015 | 256 | multi_cta | 0.370 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 165,162 | 165,162 | 0.9667 +/- 0.0014 | 256 | multi_cta | 0.388 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 164,230 | 164,230 | 0.9643 +/- 0.0015 | 256 | multi_cta | 0.390 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 163,607 | 163,607 | 0.9642 +/- 0.0015 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **13.89x** (range 13.83x..13.91x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 5,294 | 5,545 | 0.9532 +/- 0.0020 | 32768 | multi_cta | 12.089 | - | itopk=32768,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7431 +/- 0.0040 | 2048 | multi_cta | 1.114 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 172,970 | 172,970 | 0.9642 +/- 0.0015 | 256 | multi_cta | 0.370 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 165,162 | 165,162 | 0.9667 +/- 0.0014 | 256 | multi_cta | 0.388 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 164,230 | 164,230 | 0.9643 +/- 0.0015 | 256 | multi_cta | 0.390 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 163,607 | 163,607 | 0.9642 +/- 0.0015 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **32.67x** (range 32.62x..32.70x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,459 | 1,464 | 0.9919 +/- 0.0008 | 131072 | multi_cta | 43.860 | tie | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7431 +/- 0.0040 | 2048 | multi_cta | 1.114 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 47,314 | 57,634 | 0.9926 +/- 0.0007 | 1024 | multi_cta | 1.353 | tie | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9895 +/- 0.0008 | 1024 | multi_cta | 0.605 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9895 +/- 0.0008 | 1024 | multi_cta | 0.628 | noisy(13.8%) | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 38,285 | 50,324 | 0.9927 +/- 0.0007 | 2048 | multi_cta | 1.672 | noisy(4.1%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **32.43x** (range 32.41x..32.43x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 13,667 | 16,232 | 0.9105 +/- 0.0034 | 13004 | multi_cta | 38.007 | - | itopk=13004,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.7432 +/- 0.0050 | 2048 | multi_cta | 7.886 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 523,674 | 523,674 | 0.9408 +/- 0.0024 | 128 | multi_cta | 1.021 | noisy(4.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 495,061 | 495,061 | 0.9436 +/- 0.0024 | 128 | multi_cta | 1.068 | noisy(6.4%) | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 316,374 | 316,374 | 0.9639 +/- 0.0019 | 256 | multi_cta | 1.656 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 317,702 | 317,702 | 0.9636 +/- 0.0019 | 256 | multi_cta | 1.661 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **38.32x** (range 36.90x..39.11x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 5,888 | 6,196 | 0.9531 +/- 0.0025 | 32768 | multi_cta | 96.055 | noisy(12.4%) | itopk=32768,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7432 +/- 0.0050 | 2048 | multi_cta | 7.886 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 315,761 | 441,432 | 0.9641 +/- 0.0018 | 256 | multi_cta | 1.658 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 305,016 | 442,035 | 0.9666 +/- 0.0018 | 256 | multi_cta | 1.736 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 316,374 | 316,374 | 0.9639 +/- 0.0019 | 256 | multi_cta | 1.656 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 317,702 | 317,702 | 0.9636 +/- 0.0019 | 256 | multi_cta | 1.661 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **53.63x** (range 49.67x..56.36x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,619 | 1,625 | 0.9918 +/- 0.0010 | 131072 | multi_cta | 350.219 | tie,noisy(7.7%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7432 +/- 0.0050 | 2048 | multi_cta | 7.886 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 100,605 | 130,247 | 0.9927 +/- 0.0009 | 1024 | multi_cta | 5.152 | tie | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9895 +/- 0.0010 | 1024 | multi_cta | 3.253 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9896 +/- 0.0010 | 1024 | multi_cta | 3.306 | noisy(9.7%) | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 81,031 | 103,749 | 0.9928 +/- 0.0009 | 2048 | multi_cta | 6.424 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **62.13x** (range 61.69x..67.44x) | - | - | - | - | - | tie | - |
