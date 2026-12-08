# synth46M-f16p72 / u25 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.25, actual=0.24990, source=`seed=1010`)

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
| 0.90 | auto | 6,192 | 6,192 | 0.9024 +/- 0.0027 | 40 | single_cta | 0.162 | - | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 3,537 | 3,537 | 0.9940 +/- 0.0006 | 512 | single_cta | 0.283 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto | 4,104 | 4,554 | 0.9678 +/- 0.0015 | 256 | multi_cta | 0.244 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,537 | 3,537 | 0.9940 +/- 0.0006 | 512 | single_cta | 0.283 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto | 3,155 | 3,375 | 0.9930 +/- 0.0006 | 1024 | multi_cta | 0.317 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,537 | 3,537 | 0.9940 +/- 0.0006 | 512 | single_cta | 0.283 | - | itopk=512,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | auto | 370,813 | 370,813 | 0.9024 +/- 0.0027 | 40 | single_cta | 0.173 | - | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 168,689 | 168,689 | 0.9938 +/- 0.0006 | 512 | multi_cta | 0.379 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto | 220,990 | 254,746 | 0.9682 +/- 0.0014 | 256 | multi_cta | 0.290 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 168,689 | 168,689 | 0.9938 +/- 0.0006 | 512 | multi_cta | 0.379 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto | 147,716 | 173,926 | 0.9929 +/- 0.0006 | 1024 | multi_cta | 0.433 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 168,689 | 168,689 | 0.9938 +/- 0.0006 | 512 | multi_cta | 0.379 | - | itopk=512,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | auto | 1,401,722 | 1,401,722 | 0.9024 +/- 0.0034 | 40 | single_cta | 0.526 | noisy(57.3%) | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 295,607 | 295,607 | 0.9939 +/- 0.0007 | 512 | multi_cta | 2.006 | noisy(11.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto | 685,869 | 776,851 | 0.9682 +/- 0.0018 | 256 | multi_cta | 0.808 | noisy(13.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 295,607 | 295,607 | 0.9939 +/- 0.0007 | 512 | multi_cta | 2.006 | noisy(11.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto | 277,334 | 340,122 | 0.9929 +/- 0.0008 | 1024 | multi_cta | 2.028 | noisy(11.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 295,607 | 295,607 | 0.9939 +/- 0.0007 | 512 | multi_cta | 2.006 | noisy(11.4%) | itopk=512,sw=1,it=0,rs=1 |
