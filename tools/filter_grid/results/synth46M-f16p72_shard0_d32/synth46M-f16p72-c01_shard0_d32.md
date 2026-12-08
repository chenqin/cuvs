# synth46M-f16p72 / c01 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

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
| 0.90 | scoreall | 1,821 | 1,821 | 0.9109 +/- 0.0023 | 131072 | multi_cta | 0.549 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6511 +/- 0.0041 | 2048 | single_cta | 0.357 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,944 | 2,944 | 0.9214 +/- 0.0018 | 1290 | multi_cta | 0.340 | - | itopk=1290,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 2,635 | 2,635 | 0.9073 +/- 0.0023 | 1290 | multi_cta | 0.379 | - | itopk=1290,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,699 | 2,699 | 0.9213 +/- 0.0018 | 1290 | multi_cta | 0.370 | - | itopk=1290,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **1.62x** (range 1.60x..1.62x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,041 | 1,102 | 0.9604 +/- 0.0016 | 262144 | multi_cta | 0.961 | tie | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6511 +/- 0.0041 | 2048 | single_cta | 0.357 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,844 | 2,867 | 0.9586 +/- 0.0013 | 2580 | multi_cta | 0.352 | tie | itopk=2580,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 2,477 | 2,496 | 0.9592 +/- 0.0014 | 2048 | multi_cta | 0.404 | tie | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 2,626 | 2,643 | 0.9588 +/- 0.0013 | 2580 | multi_cta | 0.381 | - | itopk=2580,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **2.73x** (range 2.66x..2.74x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 439 | 524 | 0.9948 +/- 0.0006 | 262144 | multi_cta | 2.277 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.6511 +/- 0.0041 | 2048 | single_cta | 0.357 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9884 +/- 0.0009 | 16384 | multi_cta | 0.849 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.9889 +/- 0.0008 | 8192 | multi_cta | 0.679 | - | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9873 +/- 0.0009 | 8192 | multi_cta | 0.449 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,104 | 3,104 | 0.9074 +/- 0.0024 | 131072 | multi_cta | 20.616 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6698 +/- 0.0041 | 2048 | multi_cta | 3.510 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 107,326 | 107,326 | 0.9024 +/- 0.0022 | 1290 | multi_cta | 0.596 | noisy(15.5%) | itopk=1290,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 103,416 | 104,121 | 0.9154 +/- 0.0022 | 1024 | multi_cta | 0.619 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 102,150 | 102,150 | 0.9024 +/- 0.0022 | 1290 | multi_cta | 0.627 | noisy(15.3%) | itopk=1290,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **34.57x** (range 30.87x..36.14x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,570 | 1,848 | 0.9609 +/- 0.0016 | 262144 | multi_cta | 40.753 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6698 +/- 0.0041 | 2048 | multi_cta | 3.510 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 62,524 | 64,044 | 0.9514 +/- 0.0015 | 2580 | multi_cta | 1.024 | - | itopk=2580,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 62,453 | 67,345 | 0.9547 +/- 0.0017 | 2048 | multi_cta | 1.025 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 60,811 | 61,867 | 0.9512 +/- 0.0015 | 2580 | multi_cta | 1.052 | - | itopk=2580,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **39.81x** (range 38.90x..39.84x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 598 | 747 | 0.9951 +/- 0.0006 | 262144 | multi_cta | 106.989 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.6698 +/- 0.0041 | 2048 | multi_cta | 3.510 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 16,825 | 18,195 | 0.9907 +/- 0.0007 | 8192 | multi_cta | 3.804 | - | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 16,695 | 18,348 | 0.9928 +/- 0.0006 | 8192 | multi_cta | 3.833 | tie | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 16,695 | 17,718 | 0.9905 +/- 0.0007 | 8192 | multi_cta | 3.833 | - | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | **ratio (twohop/scoreall)** | **28.13x** (range 28.12x..28.15x) | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,150 | 3,150 | 0.9072 +/- 0.0031 | 131072 | multi_cta | 163.396 | noisy(9.2%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6699 +/- 0.0052 | 2048 | multi_cta | 26.804 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 146,415 | 146,415 | 0.9024 +/- 0.0028 | 1290 | multi_cta | 3.558 | - | itopk=1290,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 145,218 | 147,733 | 0.9150 +/- 0.0028 | 1024 | multi_cta | 3.584 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 147,387 | 147,387 | 0.9025 +/- 0.0028 | 1290 | multi_cta | 3.586 | - | itopk=1290,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **46.47x** (range 42.45x..46.55x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,848 | 2,151 | 0.9575 +/- 0.0022 | 104032 | multi_cta | 329.004 | noisy(19.7%) | itopk=104032,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6699 +/- 0.0052 | 2048 | multi_cta | 26.804 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 76,658 | 78,108 | 0.9511 +/- 0.0019 | 2580 | multi_cta | 6.755 | - | itopk=2580,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 67,646 | 76,413 | 0.9545 +/- 0.0021 | 2048 | multi_cta | 7.675 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 77,395 | 78,328 | 0.9509 +/- 0.0019 | 2580 | multi_cta | 6.739 | - | itopk=2580,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **41.49x** (range 39.91x..49.68x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 610 | 880 | 0.9970 +/- 0.0005 | 262144 | multi_cta | 861.357 | noisy(9.8%) | itopk=262144,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6699 +/- 0.0052 | 2048 | multi_cta | 26.804 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 18,649 | 20,030 | 0.9906 +/- 0.0008 | 8192 | multi_cta | 27.880 | noisy(15.0%) | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 17,557 | 20,326 | 0.9927 +/- 0.0007 | 8192 | multi_cta | 29.737 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 18,660 | 20,094 | 0.9906 +/- 0.0008 | 8192 | multi_cta | 27.851 | - | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | **ratio (twohop/scoreall)** | **30.59x** (range 28.29x..36.09x) | - | - | - | - | - | - | - |
