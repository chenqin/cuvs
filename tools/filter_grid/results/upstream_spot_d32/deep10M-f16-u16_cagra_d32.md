# deep10M-f16 / u16 (`upstream_d32`, k=10, run=`upstream_spot_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.16, actual=0.15989, source=`seed=1004`)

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
| 0.90 | scoreall | 258,896 | 259,503 | 0.9018 +/- 0.0014 | 128 | multi_cta | 0.247 | - | itopk=128,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 238,267 | 238,267 | 0.9509 +/- 0.0010 | 64 | multi_cta | 0.270 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | scoreall | 258,079 | 258,176 | 0.9565 +/- 0.0009 | 256 | multi_cta | 0.248 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 238,267 | 238,267 | 0.9509 +/- 0.0010 | 64 | multi_cta | 0.270 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | scoreall | 158,629 | 182,481 | 0.9959 +/- 0.0003 | 1024 | multi_cta | 0.403 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 169,977 | 173,876 | 0.9915 +/- 0.0004 | 256 | multi_cta | 0.377 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=upstream_spot)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 709,522 | 712,941 | 0.9020 +/- 0.0018 | 128 | multi_cta | 0.837 | - | itopk=128,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 406,741 | 535,129 | 0.9507 +/- 0.0012 | 64 | multi_cta | 1.384 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | scoreall | 344,056 | 406,863 | 0.9582 +/- 0.0011 | 256 | multi_cta | 1.636 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 406,741 | 408,619 | 0.9507 +/- 0.0012 | 64 | multi_cta | 1.384 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | scoreall | 206,003 | 252,879 | 0.9959 +/- 0.0003 | 1024 | multi_cta | 2.536 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 282,394 | 292,813 | 0.9915 +/- 0.0005 | 256 | multi_cta | 1.992 | - | itopk=256,sw=1,it=0,rs=1 |
