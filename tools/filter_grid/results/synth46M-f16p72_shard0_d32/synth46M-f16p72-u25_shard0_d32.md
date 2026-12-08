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

## Batch config: `b64` (batch=64, threads=1, stage=screen)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | auto | 338,900 | 339,273 | 0.9024 +/- 0.0027 | 40 | single_cta | 0.189 | - | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 208,728 | 208,728 | 0.9550 +/- 0.0018 | 81 | multi_cta | 0.307 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | auto | 214,508 | 214,996 | 0.9682 +/- 0.0014 | 256 | multi_cta | 0.298 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 208,728 | 208,728 | 0.9550 +/- 0.0018 | 81 | multi_cta | 0.307 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.99 | auto | 145,104 | 170,558 | 0.9930 +/- 0.0006 | 1024 | multi_cta | 0.441 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 165,337 | 169,847 | 0.9938 +/- 0.0005 | 512 | multi_cta | 0.387 | - | itopk=512,sw=1,it=0,rs=1 |
