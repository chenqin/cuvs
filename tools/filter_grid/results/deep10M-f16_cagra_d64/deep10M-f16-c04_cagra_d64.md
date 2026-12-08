# deep10M-f16 / c04 (`cagra_d64`, k=10, run=`deep10M_core_d64`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.04, actual=0.04000, source=`file=filters/c04/filter.u32bin`)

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
| 0.90 | scoreall | 10,531 | 11,990 | 0.9134 +/- 0.0024 | 26008 | multi_cta | 6.077 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.8007 +/- 0.0035 | 2048 | multi_cta | 2.673 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 154,674 | 155,071 | 0.9301 +/- 0.0020 | 256 | multi_cta | 0.414 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 152,603 | 154,153 | 0.9303 +/- 0.0020 | 256 | multi_cta | 0.419 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 146,999 | 148,529 | 0.9300 +/- 0.0020 | 256 | multi_cta | 0.435 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 146,283 | 146,283 | 0.9301 +/- 0.0020 | 256 | multi_cta | 0.438 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **14.69x** (range 14.69x..14.69x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 6,861 | 6,977 | 0.9514 +/- 0.0019 | 41285 | multi_cta | 9.328 | - | itopk=41285,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.8007 +/- 0.0035 | 2048 | multi_cta | 2.673 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 114,873 | 137,892 | 0.9630 +/- 0.0013 | 512 | multi_cta | 0.557 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 144,499 | 147,188 | 0.9576 +/- 0.0014 | 323 | multi_cta | 0.443 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 136,576 | 138,938 | 0.9572 +/- 0.0014 | 323 | multi_cta | 0.469 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 109,927 | 124,270 | 0.9629 +/- 0.0013 | 512 | multi_cta | 0.582 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **16.74x** (range 16.74x..16.74x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **21.06x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,193 | 2,696 | 0.9952 +/- 0.0006 | 131072 | multi_cta | 29.179 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.8007 +/- 0.0035 | 2048 | multi_cta | 2.673 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 36,020 | 39,986 | 0.9919 +/- 0.0004 | 2048 | multi_cta | 1.777 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 41,153 | 45,132 | 0.9922 +/- 0.0004 | 2048 | multi_cta | 1.555 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 40,704 | 49,979 | 0.9921 +/- 0.0004 | 2048 | multi_cta | 1.572 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 20,142 | 34,770 | 0.9948 +/- 0.0004 | 4096 | multi_cta | 3.178 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **16.42x** (range 16.42x..16.42x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **18.76x** | - | - | - | - | - | - | - |
