# synth46M-f16p72 / u01 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.01, actual=0.00999, source=`file=filters/u01/filter.u32bin`)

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
| 0.90 | scoreall | 3,540 | 3,540 | 0.9369 +/- 0.0015 | 2580 | multi_cta | 0.283 | noisy(5.7%) | itopk=2580,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 3,465 | 3,465 | 0.9102 +/- 0.0018 | 128 | single_cta | 0.290 | noisy(13.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,164 | 3,164 | 0.9024 +/- 0.0022 | 645 | multi_cta | 0.316 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 3,154 | 3,154 | 0.9420 +/- 0.0017 | 256 | multi_cta | 0.317 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 3,192 | 3,202 | 0.9300 +/- 0.0016 | 2580 | multi_cta | 0.313 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,308 | 3,308 | 0.9105 +/- 0.0018 | 128 | single_cta | 0.302 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.89x** (range 0.89x..0.95x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,369 | 3,418 | 0.9553 +/- 0.0013 | 3251 | multi_cta | 0.297 | - | itopk=3251,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 3,155 | 3,183 | 0.9538 +/- 0.0014 | 256 | single_cta | 0.318 | noisy(11.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,276 | 2,501 | 0.9693 +/- 0.0011 | 2048 | multi_cta | 0.439 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 3,070 | 3,116 | 0.9611 +/- 0.0013 | 323 | multi_cta | 0.326 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,859 | 2,989 | 0.9627 +/- 0.0012 | 4096 | multi_cta | 0.350 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 2,981 | 3,007 | 0.9533 +/- 0.0014 | 256 | single_cta | 0.335 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.68x** (range 0.67x..0.68x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.91x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,285 | 2,352 | 0.9929 +/- 0.0006 | 4096 | multi_cta | 0.778 | - | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 2,884 | 2,886 | 0.9914 +/- 0.0006 | 1024 | single_cta | 0.347 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9880 +/- 0.0006 | 4096 | multi_cta | 0.554 | - | itopk=4096,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 2,892 | 2,962 | 0.9959 +/- 0.0003 | 2048 | multi_cta | 0.346 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9864 +/- 0.0008 | 8192 | multi_cta | 0.374 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 2,883 | 2,886 | 0.9913 +/- 0.0006 | 1024 | single_cta | 0.347 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **2.25x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 131,437 | 131,437 | 0.9084 +/- 0.0018 | 2048 | multi_cta | 0.487 | noisy(4.5%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 122,001 | 130,160 | 0.9184 +/- 0.0017 | 12810 | multi_cta | 0.525 | noisy(28.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 155,750 | 155,750 | 0.9014 +/- 0.0023 | 645 | multi_cta | 0.411 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 185,156 | 185,156 | 0.9398 +/- 0.0017 | 256 | multi_cta | 0.346 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 93,330 | 120,950 | 0.9348 +/- 0.0016 | 2580 | multi_cta | 0.686 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 121,881 | 121,881 | 0.9185 +/- 0.0017 | 128 | multi_cta | 0.525 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.18x** (range 1.18x..1.24x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.41x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 88,575 | 93,258 | 0.9584 +/- 0.0013 | 3251 | multi_cta | 0.723 | - | itopk=3251,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 84,097 | 90,783 | 0.9568 +/- 0.0013 | 25620 | multi_cta | 0.761 | noisy(8.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 74,056 | 74,113 | 0.9619 +/- 0.0014 | 2048 | multi_cta | 0.864 | noisy(6.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 178,432 | 181,685 | 0.9585 +/- 0.0014 | 323 | multi_cta | 0.359 | tie | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 72,274 | 83,328 | 0.9667 +/- 0.0012 | 4096 | multi_cta | 0.886 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 81,599 | 88,907 | 0.9570 +/- 0.0013 | 256 | multi_cta | 0.784 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.84x** (range 0.78x..0.84x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **2.01x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 29,788 | 38,987 | 0.9937 +/- 0.0005 | 4096 | multi_cta | 2.149 | - | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 33,131 | 36,265 | 0.9917 +/- 0.0006 | 1024 | multi_cta | 1.932 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9884 +/- 0.0006 | 4096 | multi_cta | 2.387 | - | itopk=4096,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 74,542 | 99,421 | 0.9914 +/- 0.0006 | 512 | multi_cta | 0.859 | tie | itopk=512,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9871 +/- 0.0007 | 8192 | multi_cta | 1.559 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 33,069 | 35,319 | 0.9916 +/- 0.0006 | 1024 | multi_cta | 1.935 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **2.50x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 174,033 | 174,033 | 0.9069 +/- 0.0023 | 2048 | multi_cta | 2.996 | noisy(6.0%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 167,268 | 179,168 | 0.9170 +/- 0.0022 | 12810 | multi_cta | 3.115 | noisy(11.4%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 206,428 | 206,428 | 0.9016 +/- 0.0029 | 645 | multi_cta | 2.517 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 329,682 | 518,590 | 0.9398 +/- 0.0022 | 256 | multi_cta | 1.587 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 134,924 | 172,525 | 0.9344 +/- 0.0020 | 2580 | multi_cta | 3.938 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 171,888 | 171,888 | 0.9173 +/- 0.0022 | 128 | multi_cta | 3.038 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.19x** (range 1.16x..1.26x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.89x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 106,456 | 118,783 | 0.9581 +/- 0.0016 | 3251 | multi_cta | 4.992 | noisy(4.4%) | itopk=3251,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 100,426 | 111,706 | 0.9567 +/- 0.0017 | 25620 | multi_cta | 5.213 | noisy(8.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 91,879 | 128,362 | 0.9617 +/- 0.0017 | 2048 | multi_cta | 5.659 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 238,969 | 293,398 | 0.9582 +/- 0.0018 | 323 | multi_cta | 2.188 | tie | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 93,003 | 114,432 | 0.9663 +/- 0.0015 | 4096 | multi_cta | 5.713 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 101,056 | 112,919 | 0.9566 +/- 0.0017 | 256 | multi_cta | 5.217 | noisy(5.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.86x** (range 0.83x..0.88x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **2.24x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 35,476 | 44,584 | 0.9936 +/- 0.0006 | 4096 | multi_cta | 14.684 | noisy(6.0%) | itopk=4096,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 39,959 | 43,566 | 0.9916 +/- 0.0008 | 1024 | multi_cta | 14.318 | noisy(6.3%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9883 +/- 0.0008 | 4096 | multi_cta | 15.409 | - | itopk=4096,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 114,806 | 143,743 | 0.9913 +/- 0.0008 | 512 | multi_cta | 4.520 | tie | itopk=512,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9869 +/- 0.0009 | 8192 | multi_cta | 10.917 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 37,163 | 40,157 | 0.9916 +/- 0.0008 | 1024 | multi_cta | 14.032 | noisy(16.7%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **3.24x** | - | - | - | - | - | - | - |
