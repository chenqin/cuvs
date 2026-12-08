# deep10M-f16 / c01 (`cagra_d32`, k=1024, run=`k_deep10M`)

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
| 0.90 | scoreall | not reached | - | 0.5333 +/- 0.0126 | 131072 | multi_cta | 1.337 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.4801 +/- 0.0127 | 2048 | single_cta | 0.979 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,882 | 1,882 | 0.9963 +/- 0.0001 | 8192 | multi_cta | 0.531 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,562 | 1,562 | 0.9504 +/- 0.0016 | 2048 | multi_cta | 0.640 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,773 | 1,773 | 0.9873 +/- 0.0005 | 4096 | multi_cta | 0.564 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | scoreall | not reached | - | 0.5333 +/- 0.0126 | 131072 | multi_cta | 1.337 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.4801 +/- 0.0127 | 2048 | single_cta | 0.979 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,882 | 1,882 | 0.9963 +/- 0.0001 | 8192 | multi_cta | 0.531 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,562 | 1,562 | 0.9504 +/- 0.0016 | 2048 | multi_cta | 0.640 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,773 | 1,773 | 0.9873 +/- 0.0005 | 4096 | multi_cta | 0.564 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | scoreall | not reached | - | 0.5333 +/- 0.0126 | 131072 | multi_cta | 1.337 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.4801 +/- 0.0127 | 2048 | single_cta | 0.979 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,882 | 1,882 | 0.9963 +/- 0.0001 | 8192 | multi_cta | 0.531 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,520 | 1,522 | 0.9904 +/- 0.0004 | 8192 | multi_cta | 0.658 | - | itopk=8192,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9874 +/- 0.0005 | 4096 | multi_cta | 0.579 | - | itopk=4096,sw=1,it=64,rs=2 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.5122 +/- 0.0042 | 131072 | multi_cta | 54.237 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.4581 +/- 0.0042 | 2048 | multi_cta | 38.288 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 50,812 | 50,967 | 0.9654 +/- 0.0005 | 2048 | multi_cta | 1.260 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 38,518 | 38,518 | 0.9593 +/- 0.0005 | 2048 | multi_cta | 1.662 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 50,385 | 50,385 | 0.9654 +/- 0.0005 | 2048 | multi_cta | 1.270 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | scoreall | not reached | - | 0.5122 +/- 0.0042 | 131072 | multi_cta | 54.237 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.4581 +/- 0.0042 | 2048 | multi_cta | 38.288 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 50,812 | 50,849 | 0.9654 +/- 0.0005 | 2048 | multi_cta | 1.260 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 38,518 | 38,518 | 0.9593 +/- 0.0005 | 2048 | multi_cta | 1.662 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 50,385 | 50,385 | 0.9654 +/- 0.0005 | 2048 | multi_cta | 1.270 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall | not reached | - | 0.5122 +/- 0.0042 | 131072 | multi_cta | 54.237 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.4581 +/- 0.0042 | 2048 | multi_cta | 38.288 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 18,014 | 28,416 | 0.9963 +/- 0.0001 | 8192 | multi_cta | 3.553 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 20,915 | 21,596 | 0.9904 +/- 0.0001 | 4096 | multi_cta | 3.060 | - | itopk=4096,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9897 +/- 0.0001 | 4096 | multi_cta | 2.933 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.5119 +/- 0.0053 | 131072 | multi_cta | 430.390 | noisy(18.5%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.4579 +/- 0.0054 | 2048 | multi_cta | 303.497 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 68,143 | 68,888 | 0.9654 +/- 0.0006 | 2048 | multi_cta | 7.598 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.90 | twohop_stones | 47,600 | 48,704 | 0.9595 +/- 0.0006 | 2048 | multi_cta | 10.885 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 68,530 | 68,530 | 0.9654 +/- 0.0006 | 2048 | multi_cta | 7.562 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | scoreall | not reached | - | 0.5119 +/- 0.0053 | 131072 | multi_cta | 430.390 | noisy(18.5%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.4579 +/- 0.0054 | 2048 | multi_cta | 303.497 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 68,143 | 68,318 | 0.9654 +/- 0.0006 | 2048 | multi_cta | 7.598 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 47,600 | 47,776 | 0.9595 +/- 0.0006 | 2048 | multi_cta | 10.885 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 68,530 | 68,530 | 0.9654 +/- 0.0006 | 2048 | multi_cta | 7.562 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall | not reached | - | 0.5119 +/- 0.0053 | 131072 | multi_cta | 430.390 | noisy(18.5%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.4579 +/- 0.0054 | 2048 | multi_cta | 303.497 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 20,418 | 35,393 | 0.9963 +/- 0.0001 | 8192 | multi_cta | 25.262 | noisy(16.0%) | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 24,692 | 25,083 | 0.9905 +/- 0.0002 | 4096 | multi_cta | 20.976 | - | itopk=4096,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9897 +/- 0.0002 | 4096 | multi_cta | 20.266 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
