# deep10M-f16 / u16 (`cagra_d32`, k=10240, run=`k_deep10M`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.16, actual=0.16005, source=`seed=1004`)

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
| 0.90 | twohop | 1,907 | 1,907 | 0.9680 +/- 0.0008 | 10240 | multi_cta | 0.524 | - | itopk=10240,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 1,925 | 1,925 | 0.9666 +/- 0.0008 | 10240 | multi_cta | 0.519 | - | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 1,907 | 1,907 | 0.9680 +/- 0.0008 | 10240 | multi_cta | 0.524 | - | itopk=10240,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 1,925 | 1,925 | 0.9666 +/- 0.0008 | 10240 | multi_cta | 0.519 | - | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | 1,222 | 1,361 | 0.9984 +/- 0.0001 | 16384 | multi_cta | 0.818 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,216 | 1,280 | 0.9981 +/- 0.0001 | 16384 | multi_cta | 0.822 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 13,097 | 13,097 | 0.9728 +/- 0.0002 | 10240 | multi_cta | 4.887 | - | itopk=10240,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 11,604 | 11,604 | 0.9708 +/- 0.0002 | 10240 | multi_cta | 5.515 | - | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 13,097 | 13,097 | 0.9728 +/- 0.0002 | 10240 | multi_cta | 4.887 | - | itopk=10240,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 11,604 | 11,604 | 0.9708 +/- 0.0002 | 10240 | multi_cta | 5.515 | - | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | 8,071 | 8,418 | 0.9982 +/- 0.0001 | 16384 | multi_cta | 7.930 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 7,126 | 7,441 | 0.9981 +/- 0.0001 | 16384 | multi_cta | 8.981 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 16,630 | 16,630 | 0.9734 +/- 0.0002 | 10240 | multi_cta | 37.290 | noisy(4.4%) | itopk=10240,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 12,396 | 12,396 | 0.9707 +/- 0.0003 | 10240 | multi_cta | 41.485 | noisy(19.9%) | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 16,630 | 16,630 | 0.9734 +/- 0.0002 | 10240 | multi_cta | 37.290 | noisy(4.4%) | itopk=10240,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 12,396 | 12,396 | 0.9707 +/- 0.0003 | 10240 | multi_cta | 41.485 | noisy(19.9%) | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | 10,475 | 11,240 | 0.9982 +/- 0.0001 | 16384 | multi_cta | 60.012 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 9,034 | 9,741 | 0.9983 +/- 0.0001 | 16384 | multi_cta | 70.337 | noisy(7.3%) | itopk=16384,sw=1,it=64,rs=1,sg=4 |
