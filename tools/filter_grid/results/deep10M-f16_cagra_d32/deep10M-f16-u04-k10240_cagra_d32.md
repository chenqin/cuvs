# deep10M-f16 / u04 (`cagra_d32`, k=10240, run=`k_deep10M`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.04, actual=0.04000, source=`seed=1003`)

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
| 0.90 | twohop | 2,222 | 2,222 | 0.9576 +/- 0.0005 | 10240 | multi_cta | 0.450 | - | itopk=10240,sw=1,it=64,rs=2 |
| 0.90 | twohop_stones | 1,788 | 1,982 | 0.9959 +/- 0.0001 | 32768 | multi_cta | 0.559 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 2,222 | 2,222 | 0.9576 +/- 0.0005 | 10240 | multi_cta | 0.450 | - | itopk=10240,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 1,788 | 1,881 | 0.9959 +/- 0.0001 | 32768 | multi_cta | 0.559 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | 1,336 | 1,362 | 0.9911 +/- 0.0002 | 16384 | multi_cta | 0.748 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,788 | 1,800 | 0.9959 +/- 0.0001 | 32768 | multi_cta | 0.559 | - | itopk=32768,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 16,310 | 16,310 | 0.9563 +/- 0.0002 | 10240 | multi_cta | 3.924 | - | itopk=10240,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 7,940 | 10,264 | 0.9577 +/- 0.0002 | 16384 | multi_cta | 8.061 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 16,310 | 16,310 | 0.9563 +/- 0.0002 | 10240 | multi_cta | 3.924 | - | itopk=10240,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 7,940 | 8,251 | 0.9577 +/- 0.0002 | 16384 | multi_cta | 8.061 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | 9,923 | 9,946 | 0.9903 +/- 0.0001 | 16384 | multi_cta | 6.450 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 4,849 | 4,940 | 0.9922 +/- 0.0001 | 16384 | multi_cta | 13.199 | - | itopk=16384,sw=1,it=64,rs=1,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 21,071 | 21,071 | 0.9554 +/- 0.0002 | 10240 | multi_cta | 29.760 | noisy(17.8%) | itopk=10240,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 10,352 | 12,319 | 0.9578 +/- 0.0002 | 16384 | multi_cta | 61.448 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 21,071 | 21,071 | 0.9554 +/- 0.0002 | 10240 | multi_cta | 29.760 | noisy(17.8%) | itopk=10240,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 10,352 | 10,616 | 0.9578 +/- 0.0002 | 16384 | multi_cta | 61.448 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | 12,847 | 12,898 | 0.9904 +/- 0.0001 | 16384 | multi_cta | 48.015 | noisy(15.9%) | itopk=16384,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 6,213 | 6,349 | 0.9922 +/- 0.0001 | 16384 | multi_cta | 101.585 | noisy(3.0%) | itopk=16384,sw=1,it=64,rs=1,sg=4 |
