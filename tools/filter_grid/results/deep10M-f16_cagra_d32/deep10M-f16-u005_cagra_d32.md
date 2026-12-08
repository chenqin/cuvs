# deep10M-f16 / u005 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.005, actual=0.00497, source=`file=filters/u005/filter.u32bin`)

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
| 0.90 | scoreall | 3,816 | 3,816 | 0.9322 +/- 0.0011 | 2580 | multi_cta | 0.262 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 3,887 | 3,887 | 0.9095 +/- 0.0012 | 32 | single_cta | 0.257 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,525 | 3,533 | 0.9019 +/- 0.0013 | 645 | multi_cta | 0.284 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | auto | 3,365 | 3,365 | 0.9362 +/- 0.0010 | 2580 | multi_cta | 0.297 | - | itopk=2580,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 3,441 | 3,441 | 0.9088 +/- 0.0012 | 32 | single_cta | 0.291 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.92x** (range 0.92x..0.93x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,643 | 3,725 | 0.9663 +/- 0.0007 | 3251 | multi_cta | 0.274 | - | itopk=3251,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,505 | 3,524 | 0.9774 +/- 0.0006 | 128 | single_cta | 0.285 | noisy(4.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,482 | 2,869 | 0.9883 +/- 0.0004 | 32768 | multi_cta | 0.403 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | auto | 3,257 | 3,316 | 0.9662 +/- 0.0007 | 3251 | multi_cta | 0.307 | - | itopk=3251,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,236 | 3,324 | 0.9934 +/- 0.0003 | 256 | single_cta | 0.309 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.68x** (range 0.68x..0.68x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,312 | 3,372 | 0.9978 +/- 0.0002 | 8192 | multi_cta | 0.302 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,220 | 3,277 | 0.9932 +/- 0.0003 | 256 | single_cta | 0.311 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9883 +/- 0.0004 | 32768 | multi_cta | 0.403 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | auto | 1,373 | 1,814 | 0.9918 +/- 0.0003 | 2048 | multi_cta | 0.728 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | 3,236 | 3,243 | 0.9934 +/- 0.0003 | 256 | single_cta | 0.309 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 102,228 | 128,373 | 0.9378 +/- 0.0010 | 2580 | multi_cta | 0.626 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 129,819 | 129,819 | 0.9204 +/- 0.0012 | 6445 | multi_cta | 0.493 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 174,339 | 174,619 | 0.9023 +/- 0.0013 | 645 | multi_cta | 0.367 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | auto | 95,074 | 120,498 | 0.9418 +/- 0.0010 | 2580 | multi_cta | 0.673 | - | itopk=2580,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 120,894 | 120,894 | 0.9206 +/- 0.0012 | 32 | multi_cta | 0.529 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.71x** (range 1.70x..1.71x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 93,179 | 98,196 | 0.9702 +/- 0.0007 | 3251 | multi_cta | 0.687 | - | itopk=3251,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 97,730 | 97,948 | 0.9502 +/- 0.0009 | 12890 | multi_cta | 0.655 | noisy(8.7%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 78,062 | 93,578 | 0.9597 +/- 0.0009 | 2048 | multi_cta | 0.820 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | auto | 88,831 | 93,281 | 0.9703 +/- 0.0007 | 3251 | multi_cta | 0.720 | noisy(11.3%) | itopk=3251,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 94,998 | 95,316 | 0.9504 +/- 0.0009 | 64 | multi_cta | 0.674 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.84x** (range 0.84x..0.85x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 52,513 | 65,011 | 0.9931 +/- 0.0003 | 2048 | multi_cta | 1.219 | noisy(12.4%) | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | 61,039 | 68,882 | 0.9942 +/- 0.0003 | 256 | multi_cta | 1.049 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9879 +/- 0.0004 | 32768 | multi_cta | 10.459 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | auto | 49,502 | 61,265 | 0.9928 +/- 0.0003 | 2048 | multi_cta | 1.293 | noisy(6.8%) | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | 60,956 | 64,249 | 0.9942 +/- 0.0003 | 256 | multi_cta | 1.050 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 137,042 | 167,829 | 0.9386 +/- 0.0013 | 2580 | multi_cta | 3.968 | noisy(10.1%) | itopk=2580,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 166,251 | 166,251 | 0.9193 +/- 0.0015 | 6445 | multi_cta | 3.214 | noisy(10.7%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 222,669 | 224,584 | 0.9024 +/- 0.0017 | 645 | multi_cta | 2.343 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | auto | 141,960 | 178,076 | 0.9420 +/- 0.0012 | 2580 | multi_cta | 4.222 | noisy(11.2%) | itopk=2580,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 167,395 | 167,395 | 0.9192 +/- 0.0015 | 32 | multi_cta | 3.445 | noisy(10.2%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.62x** (range 1.51x..1.68x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 111,408 | 125,424 | 0.9701 +/- 0.0009 | 3251 | multi_cta | 4.801 | noisy(11.1%) | itopk=3251,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 123,481 | 124,337 | 0.9506 +/- 0.0011 | 12890 | multi_cta | 4.507 | noisy(20.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 95,707 | 133,360 | 0.9562 +/- 0.0011 | 2048 | multi_cta | 5.408 | noisy(25.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | auto | 120,256 | 135,796 | 0.9701 +/- 0.0009 | 3251 | multi_cta | 4.963 | noisy(13.0%) | itopk=3251,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 135,585 | 136,062 | 0.9505 +/- 0.0011 | 64 | multi_cta | 4.437 | noisy(9.9%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.86x** (range 0.62x..0.90x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 67,697 | 80,310 | 0.9930 +/- 0.0004 | 2048 | multi_cta | 7.703 | noisy(11.1%) | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | 74,333 | 86,166 | 0.9941 +/- 0.0004 | 256 | multi_cta | 7.841 | noisy(4.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9879 +/- 0.0005 | 32768 | multi_cta | 83.297 | noisy(7.1%) | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | auto | 69,480 | 83,805 | 0.9928 +/- 0.0004 | 2048 | multi_cta | 7.944 | noisy(5.4%) | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | 77,543 | 83,085 | 0.9942 +/- 0.0004 | 256 | multi_cta | 7.435 | noisy(11.1%) | itopk=256,sw=1,it=0,rs=1 |
