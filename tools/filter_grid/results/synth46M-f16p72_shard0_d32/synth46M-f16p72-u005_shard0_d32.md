# synth46M-f16p72 / u005 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.005, actual=0.00501, source=`file=filters/u005/filter.u32bin`)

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
| 0.90 | scoreall | 2,982 | 2,982 | 0.9599 +/- 0.0013 | 8192 | multi_cta | 0.335 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 2,973 | 2,973 | 0.9661 +/- 0.0012 | 512 | single_cta | 0.336 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,306 | 2,306 | 0.9041 +/- 0.0018 | 16384 | multi_cta | 0.434 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | auto | 2,569 | 2,801 | 0.9873 +/- 0.0008 | 16384 | multi_cta | 0.389 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 2,989 | 3,116 | 0.9298 +/- 0.0017 | 256 | single_cta | 0.335 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.77x** (range 0.77x..0.77x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 2,982 | 2,982 | 0.9599 +/- 0.0013 | 8192 | multi_cta | 0.335 | tie | itopk=8192,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 2,973 | 2,973 | 0.9661 +/- 0.0012 | 512 | single_cta | 0.336 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,760 | 1,836 | 0.9610 +/- 0.0008 | 65536 | multi_cta | 0.568 | tie | itopk=65536,sw=1,it=0,rs=2 |
| 0.95 | auto | 2,569 | 2,668 | 0.9873 +/- 0.0008 | 16384 | multi_cta | 0.389 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | not reached | - | 0.9298 +/- 0.0017 | 256 | single_cta | 0.335 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.59x** (range 0.59x..0.59x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 1,257 | 2,048 | 0.9927 +/- 0.0006 | 8192 | multi_cta | 0.796 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 2,606 | 2,607 | 0.9936 +/- 0.0006 | 2048 | single_cta | 0.384 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9612 +/- 0.0008 | 65536 | multi_cta | 0.635 | - | itopk=65536,sw=1,it=64,rs=2 |
| 0.99 | auto | 1,199 | 2,003 | 0.9939 +/- 0.0005 | 8192 | multi_cta | 0.834 | - | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.9298 +/- 0.0017 | 256 | single_cta | 0.335 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 75,070 | 75,441 | 0.9045 +/- 0.0019 | 1290 | multi_cta | 0.853 | tie | itopk=1290,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | 57,589 | 73,074 | 0.9367 +/- 0.0016 | 256 | multi_cta | 1.111 | noisy(3.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 11,139 | 11,139 | 0.9019 +/- 0.0018 | 16384 | multi_cta | 5.746 | tie | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | auto | 72,158 | 72,158 | 0.9025 +/- 0.0019 | 4096 | multi_cta | 0.887 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 76,816 | 76,816 | 0.9049 +/- 0.0019 | 161 | multi_cta | 0.833 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.15x** (range 0.15x..0.15x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 53,536 | 56,499 | 0.9538 +/- 0.0014 | 2048 | multi_cta | 1.195 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | 40,094 | 50,472 | 0.9694 +/- 0.0012 | 512 | multi_cta | 1.596 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,827 | 3,591 | 0.9603 +/- 0.0009 | 65536 | multi_cta | 22.642 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.95 | auto | 51,712 | 53,147 | 0.9536 +/- 0.0014 | 2048 | multi_cta | 1.238 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.9367 +/- 0.0016 | 256 | multi_cta | 1.085 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.05x** (range 0.05x..0.05x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 16,488 | 20,273 | 0.9932 +/- 0.0006 | 8192 | multi_cta | 3.882 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 12,754 | 17,478 | 0.9940 +/- 0.0006 | 2048 | multi_cta | 5.018 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9604 +/- 0.0009 | 65536 | multi_cta | 28.007 | - | itopk=65536,sw=1,it=64,rs=2 |
| 0.99 | auto | 16,311 | 20,060 | 0.9933 +/- 0.0006 | 8192 | multi_cta | 3.924 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9367 +/- 0.0016 | 256 | multi_cta | 1.085 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 95,428 | 96,235 | 0.9042 +/- 0.0023 | 1290 | multi_cta | 5.444 | tie,noisy(4.8%) | itopk=1290,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | 72,891 | 91,703 | 0.9368 +/- 0.0020 | 256 | multi_cta | 7.644 | noisy(8.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 11,608 | 11,608 | 0.9019 +/- 0.0023 | 16384 | multi_cta | 45.413 | tie,noisy(8.2%) | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | auto | 92,773 | 94,569 | 0.9014 +/- 0.0024 | 4096 | multi_cta | 5.710 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 96,430 | 96,430 | 0.9036 +/- 0.0024 | 161 | multi_cta | 5.428 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.12x** (range 0.12x..0.13x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 68,230 | 70,295 | 0.9530 +/- 0.0018 | 2048 | multi_cta | 7.584 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | 48,030 | 62,795 | 0.9693 +/- 0.0015 | 512 | multi_cta | 11.626 | noisy(7.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,367 | 3,928 | 0.9603 +/- 0.0011 | 65536 | multi_cta | 180.755 | noisy(5.4%) | itopk=65536,sw=1,it=0,rs=2 |
| 0.95 | auto | 69,867 | 71,223 | 0.9531 +/- 0.0018 | 2048 | multi_cta | 7.596 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.9364 +/- 0.0020 | 256 | multi_cta | 7.171 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.05x** (range 0.05x..0.05x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 18,445 | 22,120 | 0.9932 +/- 0.0007 | 8192 | multi_cta | 28.372 | noisy(8.3%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 14,741 | 20,466 | 0.9939 +/- 0.0007 | 2048 | multi_cta | 39.042 | noisy(11.9%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9604 +/- 0.0011 | 65536 | multi_cta | 223.505 | noisy(8.4%) | itopk=65536,sw=1,it=64,rs=2 |
| 0.99 | auto | 18,707 | 22,345 | 0.9932 +/- 0.0007 | 8192 | multi_cta | 28.442 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9364 +/- 0.0020 | 256 | multi_cta | 7.171 | - | itopk=256,sw=1,it=0,rs=1 |
