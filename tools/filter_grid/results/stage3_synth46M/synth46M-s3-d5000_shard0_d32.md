# synth46M-f16p72 / d5000 (`shard0_d32`, k=10, run=`stage3_synth46M`)

- **Shape / Regime**: `per_query_label` / `per_query` (nominal pass=0.02, actual=0.02000, source=`file=fsbench/d5000/filters.u32bin`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b1` (batch=1, threads=1, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,909 | 2,088 | 0.9300 +/- 0.0121 | 409600 | multi_cta | 0.524 | tie | itopk=8192,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.8530 +/- 0.0175 | 32768 | multi_cta | 0.357 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,727 | 2,748 | 0.9312 +/- 0.0104 | 512 | multi_cta | 0.367 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,413 | 2,413 | 0.9929 +/- 0.0020 | 2048 | multi_cta | 0.414 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **1.43x** (range 1.43x..1.43x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 1,346 | 1,645 | 0.9727 +/- 0.0079 | 819200 | multi_cta | 0.743 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.8530 +/- 0.0175 | 32768 | multi_cta | 0.357 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,643 | 2,407 | 0.9949 +/- 0.0017 | 2048 | multi_cta | 0.609 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,413 | 2,413 | 0.9929 +/- 0.0020 | 2048 | multi_cta | 0.414 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **1.22x** (range 1.22x..1.22x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.79x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9893 +/- 0.0050 | 1638400 | multi_cta | 1.296 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.8530 +/- 0.0175 | 32768 | multi_cta | 0.357 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,643 | 1,726 | 0.9949 +/- 0.0017 | 2048 | multi_cta | 0.609 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 2,413 | 2,413 | 0.9929 +/- 0.0020 | 2048 | multi_cta | 0.414 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.6063 +/- 0.0244 | 51200 | multi_cta | 1.490 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 31,070 | 39,938 | 0.9957 +/- 0.0014 | 2048 | multi_cta | 2.060 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 87,967 | 96,837 | 0.9735 +/- 0.0057 | 1024 | multi_cta | 0.728 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | scoreall | not reached | - | 0.6063 +/- 0.0244 | 51200 | multi_cta | 1.490 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 31,070 | 35,302 | 0.9957 +/- 0.0014 | 2048 | multi_cta | 2.060 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 87,967 | 90,804 | 0.9735 +/- 0.0057 | 1024 | multi_cta | 0.728 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | scoreall | not reached | - | 0.6063 +/- 0.0244 | 51200 | multi_cta | 1.490 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 31,070 | 31,594 | 0.9957 +/- 0.0014 | 2048 | multi_cta | 2.060 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 33,710 | 45,278 | 0.9945 +/- 0.0015 | 2048 | multi_cta | 1.899 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.6047 +/- 0.0248 | 51200 | multi_cta | 13.842 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 103,668 | 130,615 | 0.9305 +/- 0.0104 | 512 | multi_cta | 6.124 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 120,603 | 133,204 | 0.9267 +/- 0.0105 | 512 | multi_cta | 5.307 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.95 | scoreall | not reached | - | 0.6047 +/- 0.0248 | 51200 | multi_cta | 13.842 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 47,088 | 86,663 | 0.9954 +/- 0.0014 | 2048 | multi_cta | 11.245 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 113,009 | 116,811 | 0.9734 +/- 0.0055 | 1024 | multi_cta | 5.343 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | scoreall | not reached | - | 0.6047 +/- 0.0248 | 51200 | multi_cta | 13.842 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 47,088 | 51,808 | 0.9954 +/- 0.0014 | 2048 | multi_cta | 11.245 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 46,504 | 59,749 | 0.9941 +/- 0.0016 | 2048 | multi_cta | 11.597 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
