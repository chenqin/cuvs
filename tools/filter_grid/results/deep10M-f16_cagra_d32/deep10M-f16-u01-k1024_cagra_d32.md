# deep10M-f16 / u01 (`cagra_d32`, k=1024, run=`k_deep10M`)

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
| 0.90 | scoreall | not reached | - | 0.8155 +/- 0.0010 | 32768 | multi_cta | 0.822 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | 1,128 | 1,128 | 0.9989 +/- 0.0001 | 1024 | single_cta | 0.887 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,279 | 2,279 | 0.9884 +/- 0.0004 | 4096 | multi_cta | 0.439 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,490 | 1,490 | 0.9578 +/- 0.0007 | 2048 | multi_cta | 0.671 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | not reached | - | 0.8151 +/- 0.0009 | 32768 | multi_cta | 0.851 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall | not reached | - | 0.8155 +/- 0.0010 | 32768 | multi_cta | 0.822 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | 1,128 | 1,128 | 0.9989 +/- 0.0001 | 1024 | single_cta | 0.887 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,279 | 2,279 | 0.9884 +/- 0.0004 | 4096 | multi_cta | 0.439 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,490 | 1,490 | 0.9578 +/- 0.0007 | 2048 | multi_cta | 0.671 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | not reached | - | 0.8151 +/- 0.0009 | 32768 | multi_cta | 0.851 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall | not reached | - | 0.8155 +/- 0.0010 | 32768 | multi_cta | 0.822 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | 1,128 | 1,128 | 0.9989 +/- 0.0001 | 1024 | single_cta | 0.887 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9884 +/- 0.0004 | 4096 | multi_cta | 0.439 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,487 | 1,487 | 0.9920 +/- 0.0002 | 4096 | multi_cta | 0.672 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.8151 +/- 0.0009 | 32768 | multi_cta | 0.851 | - | itopk=32768,sw=1,it=64,rs=2 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.8063 +/- 0.0003 | 32768 | multi_cta | 14.282 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | 1,857 | 1,857 | 0.9988 +/- 0.0001 | 102166 | multi_cta | 34.468 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 54,521 | 72,525 | 0.9654 +/- 0.0003 | 2048 | multi_cta | 1.174 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 36,247 | 48,630 | 0.9553 +/- 0.0003 | 2048 | multi_cta | 1.766 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | not reached | - | 0.8062 +/- 0.0003 | 32768 | multi_cta | 14.310 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall | not reached | - | 0.8063 +/- 0.0003 | 32768 | multi_cta | 14.282 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | 1,857 | 1,857 | 0.9988 +/- 0.0001 | 102166 | multi_cta | 34.468 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 54,521 | 58,758 | 0.9654 +/- 0.0003 | 2048 | multi_cta | 1.174 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 36,247 | 37,441 | 0.9553 +/- 0.0003 | 2048 | multi_cta | 1.766 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | not reached | - | 0.8062 +/- 0.0003 | 32768 | multi_cta | 14.310 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall | not reached | - | 0.8063 +/- 0.0003 | 32768 | multi_cta | 14.282 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | 1,857 | 1,857 | 0.9988 +/- 0.0001 | 102166 | multi_cta | 34.468 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9886 +/- 0.0001 | 4096 | multi_cta | 1.944 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 18,939 | 19,604 | 0.9912 +/- 0.0001 | 4096 | multi_cta | 3.379 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.8062 +/- 0.0003 | 32768 | multi_cta | 14.310 | - | itopk=32768,sw=1,it=64,rs=2 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.8053 +/- 0.0003 | 32768 | multi_cta | 111.127 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | 2,212 | 2,212 | 0.9988 +/- 0.0001 | 102166 | multi_cta | 275.001 | noisy(7.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 70,858 | 132,068 | 0.9645 +/- 0.0004 | 2048 | multi_cta | 7.276 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 40,355 | 63,440 | 0.9554 +/- 0.0003 | 2048 | multi_cta | 12.774 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | not reached | - | 0.8051 +/- 0.0003 | 32768 | multi_cta | 111.626 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall | not reached | - | 0.8053 +/- 0.0003 | 32768 | multi_cta | 111.127 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | 2,212 | 2,212 | 0.9988 +/- 0.0001 | 102166 | multi_cta | 275.001 | noisy(7.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 70,858 | 84,653 | 0.9645 +/- 0.0004 | 2048 | multi_cta | 7.276 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 40,355 | 42,612 | 0.9554 +/- 0.0003 | 2048 | multi_cta | 12.774 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | not reached | - | 0.8051 +/- 0.0003 | 32768 | multi_cta | 111.626 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall | not reached | - | 0.8053 +/- 0.0003 | 32768 | multi_cta | 111.127 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | 2,212 | 2,212 | 0.9988 +/- 0.0001 | 102166 | multi_cta | 275.001 | noisy(7.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9885 +/- 0.0002 | 4096 | multi_cta | 14.319 | - | itopk=4096,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 20,492 | 21,250 | 0.9912 +/- 0.0001 | 4096 | multi_cta | 25.234 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.8051 +/- 0.0003 | 32768 | multi_cta | 111.626 | - | itopk=32768,sw=1,it=64,rs=2 |
