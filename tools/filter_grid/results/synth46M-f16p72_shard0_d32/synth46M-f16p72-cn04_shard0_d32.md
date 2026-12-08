# synth46M-f16p72 / cn04 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `clustered` / `near` (nominal pass=0.04, actual=0.04000, source=`file=filters/cn04/filter.u32bin`)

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
| 0.90 | scoreall | 363,969 | 378,261 | 0.9057 +/- 0.0018 | 51 | single_cta | 0.176 | - | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 201,630 | 201,630 | 0.9777 +/- 0.0007 | 64 | multi_cta | 0.319 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 170,208 | 176,190 | 0.9606 +/- 0.0011 | 256 | multi_cta | 0.376 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 164,376 | 171,382 | 0.9591 +/- 0.0012 | 256 | multi_cta | 0.389 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 161,915 | 167,325 | 0.9597 +/- 0.0012 | 256 | multi_cta | 0.395 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 161,562 | 161,562 | 0.9592 +/- 0.0012 | 256 | multi_cta | 0.396 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.47x** (range 0.47x..0.47x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 233,782 | 246,930 | 0.9550 +/- 0.0010 | 256 | multi_cta | 0.274 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 201,630 | 201,630 | 0.9777 +/- 0.0007 | 64 | multi_cta | 0.319 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 170,208 | 171,253 | 0.9606 +/- 0.0011 | 256 | multi_cta | 0.376 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 164,376 | 165,454 | 0.9591 +/- 0.0012 | 256 | multi_cta | 0.389 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 161,915 | 162,792 | 0.9597 +/- 0.0012 | 256 | multi_cta | 0.395 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 161,562 | 161,562 | 0.9592 +/- 0.0012 | 256 | multi_cta | 0.396 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.73x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 83,440 | 90,179 | 0.9959 +/- 0.0002 | 2048 | multi_cta | 0.767 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 143,692 | 156,856 | 0.9936 +/- 0.0003 | 256 | multi_cta | 0.446 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 54,715 | 68,183 | 0.9953 +/- 0.0004 | 1024 | multi_cta | 1.170 | tie | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 103,469 | 110,011 | 0.9917 +/- 0.0005 | 1024 | multi_cta | 0.619 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 100,340 | 106,158 | 0.9917 +/- 0.0006 | 1024 | multi_cta | 0.638 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | 45,735 | 54,993 | 0.9912 +/- 0.0006 | 1024 | multi_cta | 1.399 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.66x** (range 0.66x..0.66x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.24x** | - | - | - | - | - | - | - |
