# deep10M-f16 / u25 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.25, actual=0.24992, source=`seed=1010`)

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
| 0.90 | auto | 5,006 | 5,006 | 0.9008 +/- 0.0015 | 64 | single_cta | 0.200 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 4,019 | 4,019 | 0.9500 +/- 0.0010 | 81 | single_cta | 0.249 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | auto | 3,416 | 4,179 | 0.9970 +/- 0.0002 | 1024 | multi_cta | 0.293 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 4,017 | 4,019 | 0.9717 +/- 0.0007 | 128 | single_cta | 0.249 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | auto | 3,416 | 3,530 | 0.9970 +/- 0.0002 | 1024 | multi_cta | 0.293 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,709 | 3,884 | 0.9972 +/- 0.0002 | 512 | single_cta | 0.270 | - | itopk=512,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | auto | 301,003 | 301,003 | 0.9008 +/- 0.0015 | 64 | single_cta | 0.213 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 231,294 | 231,294 | 0.9496 +/- 0.0010 | 81 | multi_cta | 0.277 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | auto | 162,185 | 229,199 | 0.9971 +/- 0.0002 | 1024 | multi_cta | 0.395 | noisy(3.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 229,874 | 231,268 | 0.9715 +/- 0.0007 | 128 | multi_cta | 0.278 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | auto | 162,185 | 172,343 | 0.9971 +/- 0.0002 | 1024 | multi_cta | 0.395 | noisy(3.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 178,459 | 215,665 | 0.9973 +/- 0.0002 | 512 | multi_cta | 0.359 | - | itopk=512,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | auto | 1,189,721 | 1,189,721 | 0.9008 +/- 0.0019 | 64 | single_cta | 0.607 | noisy(47.1%) | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 833,069 | 994,844 | 0.9496 +/- 0.0013 | 81 | multi_cta | 0.659 | noisy(13.5%) | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | auto | 303,643 | 684,768 | 0.9971 +/- 0.0003 | 1024 | multi_cta | 1.987 | noisy(3.7%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 730,594 | 829,398 | 0.9610 +/- 0.0011 | 102 | multi_cta | 0.766 | noisy(3.7%) | itopk=102,sw=1,it=0,rs=1 |
| 0.99 | auto | 303,643 | 361,353 | 0.9971 +/- 0.0003 | 1024 | multi_cta | 1.987 | noisy(3.7%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 302,972 | 418,762 | 0.9973 +/- 0.0003 | 512 | multi_cta | 1.842 | - | itopk=512,sw=1,it=0,rs=1 |
