# deep10M-f16 / u04 (`upstream_d32`, k=10, run=`upstream_spot_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.04, actual=0.03990, source=`seed=1003`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b64` (batch=64, threads=1, stage=upstream_spot)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 219,491 | 236,870 | 0.9507 +/- 0.0009 | 512 | multi_cta | 0.292 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 206,516 | 206,516 | 0.9560 +/- 0.0009 | 64 | multi_cta | 0.311 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | scoreall | 219,491 | 219,725 | 0.9507 +/- 0.0009 | 512 | multi_cta | 0.292 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 206,516 | 206,516 | 0.9560 +/- 0.0009 | 64 | multi_cta | 0.311 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | scoreall | 90,925 | 138,957 | 0.9968 +/- 0.0002 | 2048 | multi_cta | 0.704 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 73,305 | 88,340 | 0.9934 +/- 0.0003 | 256 | multi_cta | 0.970 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=upstream_spot)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 327,387 | 348,922 | 0.9509 +/- 0.0012 | 512 | multi_cta | 1.896 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 338,943 | 338,943 | 0.9249 +/- 0.0014 | 32 | multi_cta | 1.608 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | scoreall | 327,387 | 327,779 | 0.9509 +/- 0.0012 | 512 | multi_cta | 1.896 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 298,684 | 306,880 | 0.9564 +/- 0.0011 | 64 | multi_cta | 1.862 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | scoreall | 118,612 | 183,029 | 0.9966 +/- 0.0003 | 2048 | multi_cta | 5.093 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 150,460 | 180,636 | 0.9935 +/- 0.0004 | 256 | multi_cta | 3.667 | - | itopk=256,sw=1,it=0,rs=1 |
