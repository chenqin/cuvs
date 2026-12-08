# deep10M-f16 / u01 (`cagra_d32`, k=10240, run=`k_deep10M`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.01, actual=0.01002, source=`file=filters/u01/filter.u32bin`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b1` (batch=1, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 2,507 | 2,507 | 0.9613 +/- 0.0005 | 10240 | multi_cta | 0.399 | - | itopk=10240,sw=1,it=360,rs=2 |
| 0.90 | twohop_stones | 1,812 | 1,812 | 0.9826 +/- 0.0002 | 32768 | multi_cta | 0.552 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 2,507 | 2,507 | 0.9613 +/- 0.0005 | 10240 | multi_cta | 0.399 | - | itopk=10240,sw=1,it=360,rs=2 |
| 0.95 | twohop_stones | 1,812 | 1,812 | 0.9826 +/- 0.0002 | 32768 | multi_cta | 0.552 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | not reached | - | 0.9882 +/- 0.0002 | 16384 | multi_cta | 0.704 | - | itopk=16384,sw=1,it=160,rs=1 |
| 0.99 | twohop_stones | 571 | 1,026 | 0.9919 +/- 0.0001 | 16384 | multi_cta | 1.752 | - | itopk=16384,sw=1,it=360,rs=1,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 14,540 | 14,540 | 0.9546 +/- 0.0002 | 10240 | multi_cta | 4.402 | - | itopk=10240,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 4,252 | 6,426 | 0.9656 +/- 0.0001 | 16384 | multi_cta | 15.052 | - | itopk=16384,sw=1,it=64,rs=1,sg=4 |
| 0.95 | twohop | 14,540 | 14,540 | 0.9546 +/- 0.0002 | 10240 | multi_cta | 4.402 | - | itopk=10240,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 4,252 | 4,769 | 0.9656 +/- 0.0001 | 16384 | multi_cta | 15.052 | - | itopk=16384,sw=1,it=64,rs=1,sg=4 |
| 0.99 | twohop | not reached | - | 0.9881 +/- 0.0001 | 16384 | multi_cta | 7.347 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 2,645 | 2,990 | 0.9919 +/- 0.0000 | 16384 | multi_cta | 24.192 | - | itopk=16384,sw=1,it=160,rs=1,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 16,641 | 16,641 | 0.9596 +/- 0.0002 | 10240 | multi_cta | 36.557 | noisy(12.8%) | itopk=10240,sw=1,it=360,rs=2 |
| 0.90 | twohop_stones | 5,276 | 6,801 | 0.9506 +/- 0.0001 | 10240 | multi_cta | 113.978 | noisy(15.8%) | itopk=10240,sw=1,it=360,rs=1,sg=4 |
| 0.95 | twohop | 16,641 | 16,641 | 0.9596 +/- 0.0002 | 10240 | multi_cta | 36.557 | noisy(12.8%) | itopk=10240,sw=1,it=360,rs=2 |
| 0.95 | twohop_stones | 5,276 | 5,294 | 0.9506 +/- 0.0001 | 10240 | multi_cta | 113.978 | noisy(15.8%) | itopk=10240,sw=1,it=360,rs=1,sg=4 |
| 0.99 | twohop | not reached | - | 0.9881 +/- 0.0001 | 16384 | multi_cta | 55.523 | noisy(15.6%) | itopk=16384,sw=1,it=160,rs=1 |
| 0.99 | twohop_stones | 3,415 | 3,618 | 0.9919 +/- 0.0001 | 16384 | multi_cta | 186.261 | - | itopk=16384,sw=1,it=360,rs=1,sg=4 |
