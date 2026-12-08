# deep10M-f16 / u16 (`cagra_d32`, k=1024, run=`k_deep10M`)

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
| 0.90 | scoreall | 1,612 | 1,612 | 0.9734 +/- 0.0008 | 4096 | multi_cta | 0.620 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 1,594 | 1,594 | 0.9953 +/- 0.0002 | 1024 | single_cta | 0.629 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,595 | 1,595 | 0.9966 +/- 0.0002 | 2048 | multi_cta | 0.627 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,613 | 1,613 | 0.9966 +/- 0.0002 | 2048 | multi_cta | 0.620 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,565 | 1,565 | 0.9734 +/- 0.0008 | 4096 | multi_cta | 0.639 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.99x** (range 0.99x..0.99x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.00x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,612 | 1,612 | 0.9734 +/- 0.0008 | 4096 | multi_cta | 0.620 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 1,594 | 1,594 | 0.9953 +/- 0.0002 | 1024 | single_cta | 0.629 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,595 | 1,595 | 0.9966 +/- 0.0002 | 2048 | multi_cta | 0.627 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,613 | 1,613 | 0.9966 +/- 0.0002 | 2048 | multi_cta | 0.620 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,565 | 1,565 | 0.9734 +/- 0.0008 | 4096 | multi_cta | 0.639 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.99x** (range 0.99x..0.99x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.00x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,550 | 1,571 | 0.9980 +/- 0.0001 | 8192 | multi_cta | 0.645 | tie | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 1,594 | 1,594 | 0.9953 +/- 0.0002 | 1024 | single_cta | 0.629 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,595 | 1,595 | 0.9966 +/- 0.0002 | 2048 | multi_cta | 0.627 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,613 | 1,613 | 0.9966 +/- 0.0002 | 2048 | multi_cta | 0.620 | tie | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 1,506 | 1,525 | 0.9980 +/- 0.0001 | 8192 | multi_cta | 0.664 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.03x** (range 1.03x..1.03x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.04x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 35,195 | 41,640 | 0.9773 +/- 0.0002 | 4096 | multi_cta | 1.818 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 24,656 | 24,656 | 0.9961 +/- 0.0001 | 6398 | multi_cta | 2.596 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 63,243 | 63,243 | 0.9575 +/- 0.0002 | 1024 | multi_cta | 1.012 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 60,134 | 60,134 | 0.9566 +/- 0.0002 | 1024 | multi_cta | 1.064 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 34,854 | 41,120 | 0.9773 +/- 0.0002 | 4096 | multi_cta | 1.836 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.80x** (range 1.79x..1.80x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 35,195 | 37,471 | 0.9773 +/- 0.0002 | 4096 | multi_cta | 1.818 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 24,656 | 24,656 | 0.9961 +/- 0.0001 | 6398 | multi_cta | 2.596 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 63,243 | 63,243 | 0.9575 +/- 0.0002 | 1024 | multi_cta | 1.012 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 60,134 | 60,134 | 0.9566 +/- 0.0002 | 1024 | multi_cta | 1.064 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 34,854 | 37,069 | 0.9773 +/- 0.0002 | 4096 | multi_cta | 1.836 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.80x** (range 1.79x..1.80x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 19,416 | 26,970 | 0.9984 +/- 0.0000 | 8192 | multi_cta | 3.296 | tie | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 24,656 | 24,656 | 0.9961 +/- 0.0001 | 6398 | multi_cta | 2.596 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 48,132 | 50,768 | 0.9969 +/- 0.0001 | 2048 | multi_cta | 1.330 | tie,noisy(11.0%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 42,351 | 44,671 | 0.9969 +/- 0.0001 | 2048 | multi_cta | 1.511 | tie | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 19,300 | 26,723 | 0.9985 +/- 0.0000 | 8192 | multi_cta | 3.316 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **2.48x** (range 2.25x..2.51x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 41,398 | 51,086 | 0.9772 +/- 0.0003 | 4096 | multi_cta | 12.469 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 29,287 | 29,287 | 0.9961 +/- 0.0001 | 6398 | multi_cta | 18.712 | noisy(9.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 119,948 | 119,948 | 0.9572 +/- 0.0003 | 1024 | multi_cta | 4.332 | - | itopk=1024,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 117,748 | 117,748 | 0.9565 +/- 0.0003 | 1024 | multi_cta | 4.399 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 42,766 | 52,145 | 0.9772 +/- 0.0003 | 4096 | multi_cta | 12.453 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **2.90x** (range 2.87x..2.91x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 41,398 | 44,814 | 0.9772 +/- 0.0003 | 4096 | multi_cta | 12.469 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 29,287 | 29,287 | 0.9961 +/- 0.0001 | 6398 | multi_cta | 18.712 | noisy(9.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 119,948 | 119,948 | 0.9572 +/- 0.0003 | 1024 | multi_cta | 4.332 | - | itopk=1024,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 117,748 | 117,748 | 0.9565 +/- 0.0003 | 1024 | multi_cta | 4.399 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 42,766 | 46,071 | 0.9772 +/- 0.0003 | 4096 | multi_cta | 12.453 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **2.90x** (range 2.87x..2.91x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 22,795 | 31,929 | 0.9985 +/- 0.0000 | 8192 | multi_cta | 24.597 | tie,noisy(6.8%) | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 29,287 | 29,287 | 0.9961 +/- 0.0001 | 6398 | multi_cta | 18.712 | noisy(9.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 65,570 | 74,923 | 0.9969 +/- 0.0001 | 2048 | multi_cta | 7.915 | tie | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 57,779 | 67,966 | 0.9969 +/- 0.0001 | 2048 | multi_cta | 8.956 | tie | itopk=2048,sw=1,it=64,rs=1,sg=4 |
| 0.99 | auto | 23,235 | 32,432 | 0.9984 +/- 0.0000 | 8192 | multi_cta | 24.395 | noisy(6.1%) | itopk=8192,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **2.88x** (range 2.86x..3.09x) | - | - | - | - | - | tie | - |
