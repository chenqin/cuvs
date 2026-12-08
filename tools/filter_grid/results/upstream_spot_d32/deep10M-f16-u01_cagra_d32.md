# deep10M-f16 / u01 (`upstream_d32`, k=10, run=`upstream_spot_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.01, actual=0.01002, source=`file=filters/u01/filter.u32bin`)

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
| 0.90 | scoreall | 91,494 | 143,074 | 0.9801 +/- 0.0005 | 2048 | multi_cta | 0.700 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 96,365 | 96,365 | 0.9575 +/- 0.0008 | 64 | multi_cta | 0.665 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | scoreall | 91,494 | 110,872 | 0.9801 +/- 0.0005 | 2048 | multi_cta | 0.700 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 96,365 | 96,365 | 0.9575 +/- 0.0008 | 64 | multi_cta | 0.665 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | scoreall | 49,081 | 64,372 | 0.9965 +/- 0.0002 | 4096 | multi_cta | 1.304 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 61,330 | 75,196 | 0.9947 +/- 0.0003 | 256 | multi_cta | 1.044 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=upstream_spot)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 118,757 | 194,726 | 0.9816 +/- 0.0006 | 2048 | multi_cta | 5.080 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 170,847 | 170,847 | 0.9226 +/- 0.0014 | 32 | multi_cta | 3.136 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | scoreall | 118,757 | 148,198 | 0.9816 +/- 0.0006 | 2048 | multi_cta | 5.080 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 143,730 | 149,720 | 0.9578 +/- 0.0010 | 64 | multi_cta | 3.684 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | scoreall | 62,831 | 84,569 | 0.9967 +/- 0.0003 | 4096 | multi_cta | 9.953 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 70,633 | 87,775 | 0.9947 +/- 0.0003 | 256 | multi_cta | 7.512 | - | itopk=256,sw=1,it=0,rs=1 |
