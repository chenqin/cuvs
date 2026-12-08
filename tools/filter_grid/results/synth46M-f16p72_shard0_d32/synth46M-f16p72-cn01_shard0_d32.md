# synth46M-f16p72 / cn01 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `clustered` / `near` (nominal pass=0.01, actual=0.01000, source=`file=filters/cn01/filter.u32bin`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b64` (batch=64, threads=1, stage=screen)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 239,616 | 245,189 | 0.9265 +/- 0.0013 | 256 | multi_cta | 0.267 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 148,167 | 148,167 | 0.9902 +/- 0.0004 | 64 | multi_cta | 0.433 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 194,396 | 195,039 | 0.9289 +/- 0.0017 | 256 | multi_cta | 0.329 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 158,452 | 159,368 | 0.9232 +/- 0.0017 | 161 | multi_cta | 0.404 | - | itopk=161,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 178,899 | 179,218 | 0.9121 +/- 0.0019 | 161 | multi_cta | 0.358 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 178,175 | 178,826 | 0.9283 +/- 0.0017 | 256 | multi_cta | 0.359 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.81x** (range 0.81x..0.81x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 225,372 | 230,159 | 0.9619 +/- 0.0009 | 512 | multi_cta | 0.284 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 148,167 | 148,167 | 0.9902 +/- 0.0004 | 64 | multi_cta | 0.433 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 162,874 | 174,742 | 0.9606 +/- 0.0013 | 512 | multi_cta | 0.393 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 154,368 | 155,231 | 0.9531 +/- 0.0014 | 323 | multi_cta | 0.415 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 149,012 | 152,703 | 0.9666 +/- 0.0011 | 512 | multi_cta | 0.430 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 150,878 | 159,934 | 0.9608 +/- 0.0013 | 512 | multi_cta | 0.424 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.72x** (range 0.72x..0.72x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 105,917 | 113,027 | 0.9937 +/- 0.0003 | 2048 | multi_cta | 0.604 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 148,167 | 148,167 | 0.9902 +/- 0.0004 | 64 | multi_cta | 0.433 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | twohop | 64,643 | 64,730 | 0.9905 +/- 0.0006 | 1024 | multi_cta | 0.990 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 103,786 | 104,664 | 0.9918 +/- 0.0005 | 1024 | multi_cta | 0.617 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 99,321 | 99,973 | 0.9917 +/- 0.0005 | 1024 | multi_cta | 0.644 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 57,728 | 63,798 | 0.9920 +/- 0.0007 | 2048 | multi_cta | 1.109 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.61x** (range 0.61x..0.61x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.98x** | - | - | - | - | - | - | - |
