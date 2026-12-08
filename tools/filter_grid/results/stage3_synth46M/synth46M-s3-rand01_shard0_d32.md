# synth46M-f16p72 / rand01 (`shard0_d32`, k=10, run=`stage3_synth46M`)

- **Shape / Regime**: `per_query_uniform` / `per_query` (nominal pass=0.001, actual=0.00100, source=`file=fsbench/rand01/filters.u32bin`)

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
| 0.90 | scoreall | 2,977 | 3,154 | 0.9340 +/- 0.0092 | 512000 | multi_cta | 0.336 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 2,814 | 2,832 | 0.9508 +/- 0.0083 | 32768 | multi_cta | 0.355 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | twohop | not reached | - | 0.7289 +/- 0.0101 | 32768 | multi_cta | 0.364 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | not reached | - | 0.7289 +/- 0.0101 | 32768 | multi_cta | 0.339 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.95 | scoreall | 2,719 | 2,874 | 0.9742 +/- 0.0061 | 1024000 | multi_cta | 0.368 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 2,814 | 2,815 | 0.9508 +/- 0.0083 | 32768 | multi_cta | 0.355 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | twohop | not reached | - | 0.7289 +/- 0.0101 | 32768 | multi_cta | 0.364 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | not reached | - | 0.7289 +/- 0.0101 | 32768 | multi_cta | 0.339 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.99 | scoreall | 1,700 | 2,240 | 0.9961 +/- 0.0018 | 4096000 | multi_cta | 0.588 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9508 +/- 0.0083 | 32768 | multi_cta | 0.355 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.7289 +/- 0.0101 | 32768 | multi_cta | 0.364 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.7289 +/- 0.0101 | 32768 | multi_cta | 0.339 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 18,739 | 19,618 | 0.9066 +/- 0.0107 | 256000 | multi_cta | 3.415 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | not reached | - | 0.7262 +/- 0.0104 | 32768 | multi_cta | 11.343 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | not reached | - | 0.7262 +/- 0.0104 | 32768 | multi_cta | 11.760 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.95 | scoreall | 9,812 | 13,670 | 0.9746 +/- 0.0062 | 1024000 | multi_cta | 6.522 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | not reached | - | 0.7262 +/- 0.0104 | 32768 | multi_cta | 11.343 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | not reached | - | 0.7262 +/- 0.0104 | 32768 | multi_cta | 11.760 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.99 | scoreall | not reached | - | 0.9746 +/- 0.0062 | 1024000 | multi_cta | 6.522 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.7262 +/- 0.0104 | 32768 | multi_cta | 11.343 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.7262 +/- 0.0104 | 32768 | multi_cta | 11.760 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 27,632 | 28,064 | 0.9048 +/- 0.0108 | 256000 | multi_cta | 22.198 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | not reached | - | 0.7262 +/- 0.0102 | 32768 | multi_cta | 91.571 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | not reached | - | 0.7262 +/- 0.0102 | 32768 | multi_cta | 95.288 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.95 | scoreall | 10,345 | 14,783 | 0.9747 +/- 0.0060 | 1024000 | multi_cta | 52.254 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | not reached | - | 0.7262 +/- 0.0102 | 32768 | multi_cta | 91.571 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | not reached | - | 0.7262 +/- 0.0102 | 32768 | multi_cta | 95.288 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.99 | scoreall | not reached | - | 0.9747 +/- 0.0060 | 1024000 | multi_cta | 52.254 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.7262 +/- 0.0102 | 32768 | multi_cta | 91.571 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.7262 +/- 0.0102 | 32768 | multi_cta | 95.288 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
