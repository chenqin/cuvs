# synth46M-f16p72 / m04 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `mixed` / `dataset` (nominal pass=0.04, actual=0.04003, source=`file=filters/m04/filter.u32bin`)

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
| 0.90 | scoreall | 173,496 | 177,099 | 0.9491 +/- 0.0015 | 1290 | multi_cta | 0.369 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 155,604 | 161,075 | 0.9592 +/- 0.0014 | 256 | multi_cta | 0.412 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 173,880 | 174,672 | 0.9203 +/- 0.0021 | 256 | multi_cta | 0.368 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 166,905 | 168,894 | 0.9345 +/- 0.0019 | 256 | multi_cta | 0.383 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 162,099 | 162,758 | 0.9238 +/- 0.0021 | 256 | multi_cta | 0.395 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 162,588 | 163,088 | 0.9211 +/- 0.0021 | 256 | multi_cta | 0.394 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.00x** (range 1.00x..1.00x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 171,119 | 173,201 | 0.9562 +/- 0.0014 | 1290 | multi_cta | 0.374 | - | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 155,604 | 156,452 | 0.9592 +/- 0.0014 | 256 | multi_cta | 0.412 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 147,404 | 154,573 | 0.9600 +/- 0.0015 | 512 | multi_cta | 0.434 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 161,497 | 162,039 | 0.9518 +/- 0.0016 | 323 | multi_cta | 0.396 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 153,802 | 153,934 | 0.9506 +/- 0.0016 | 323 | multi_cta | 0.416 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 139,697 | 145,484 | 0.9598 +/- 0.0015 | 512 | multi_cta | 0.458 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.86x** (range 0.86x..0.86x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.94x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 72,777 | 74,787 | 0.9906 +/- 0.0007 | 4096 | multi_cta | 0.879 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 58,025 | 68,685 | 0.9933 +/- 0.0006 | 1024 | multi_cta | 1.107 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 50,145 | 52,897 | 0.9914 +/- 0.0006 | 2048 | multi_cta | 1.276 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 67,479 | 94,641 | 0.9956 +/- 0.0004 | 2048 | multi_cta | 0.948 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 65,923 | 92,059 | 0.9955 +/- 0.0004 | 2048 | multi_cta | 0.971 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 48,007 | 50,523 | 0.9909 +/- 0.0006 | 2048 | multi_cta | 1.333 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.69x** (range 0.69x..0.69x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.93x** | - | - | - | - | - | - | - |
