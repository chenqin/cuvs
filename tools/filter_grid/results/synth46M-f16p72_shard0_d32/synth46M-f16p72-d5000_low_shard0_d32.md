# synth46M-f16p72 / d5000_low (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `label` / `dataset` (nominal pass=nan, actual=0.00000, source=`file=filters/d5000_low/filter.u32bin`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b1` (batch=1, threads=1, stage=timing)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.136 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | single_cta | 0.380 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.140 | tie | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.117 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.173 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.352 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.136 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | single_cta | 0.380 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.140 | tie | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.117 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.173 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.352 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.99 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.136 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | single_cta | 0.380 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.140 | tie | itopk=32,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.117 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.173 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.352 | - | itopk=32,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=timing)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.151 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | multi_cta | 2.421 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.133 | tie | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.122 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.321 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | multi_cta | 1.959 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.151 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | multi_cta | 2.421 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.133 | tie | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.122 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.321 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | multi_cta | 1.959 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.99 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.151 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | multi_cta | 2.421 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.133 | tie | itopk=32,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.122 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.321 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | multi_cta | 1.959 | - | itopk=32,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=timing)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.315 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | multi_cta | 18.109 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | not reached | - | 0.0000 +/- 0.0000 | 64 | multi_cta | 0.371 | tie | itopk=64,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 1.147 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.452 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | multi_cta | 14.259 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.315 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | multi_cta | 18.109 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | not reached | - | 0.0000 +/- 0.0000 | 64 | multi_cta | 0.371 | tie | itopk=64,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 1.147 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.452 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | multi_cta | 14.259 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.99 | scoreall | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.315 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.0000 +/- 0.0000 | 128 | multi_cta | 18.109 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.0000 +/- 0.0000 | 64 | multi_cta | 0.371 | tie | itopk=64,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 1.147 | tie | itopk=32,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.0000 +/- 0.0000 | 32 | single_cta | 0.452 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.0000 +/- 0.0000 | 32 | multi_cta | 14.259 | - | itopk=32,sw=1,it=0,rs=1 |
