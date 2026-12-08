# deep10M-f16 / u04 (`cagra_d32`, k=1024, run=`k_deep10M`)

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
| 0.90 | scoreall | 1,509 | 1,509 | 0.9855 +/- 0.0009 | 16384 | multi_cta | 0.663 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 1,511 | 1,511 | 0.9966 +/- 0.0006 | 1024 | single_cta | 0.663 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,110 | 2,110 | 0.9236 +/- 0.0014 | 1024 | multi_cta | 0.474 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.90 | twohop_stones | 1,540 | 1,541 | 0.9005 +/- 0.0011 | 1024 | multi_cta | 0.649 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,454 | 1,454 | 0.9842 +/- 0.0010 | 16384 | multi_cta | 0.688 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.40x** (range 1.40x..1.40x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,509 | 1,509 | 0.9855 +/- 0.0009 | 16384 | multi_cta | 0.663 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 1,511 | 1,511 | 0.9966 +/- 0.0006 | 1024 | single_cta | 0.663 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,093 | 2,104 | 0.9956 +/- 0.0002 | 4096 | multi_cta | 0.478 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,518 | 1,527 | 0.9854 +/- 0.0005 | 2048 | multi_cta | 0.659 | tie | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 1,454 | 1,454 | 0.9842 +/- 0.0010 | 16384 | multi_cta | 0.688 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.39x** (range 1.39x..1.39x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,261 | 1,309 | 0.9911 +/- 0.0008 | 16384 | multi_cta | 0.793 | - | itopk=16384,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 1,511 | 1,511 | 0.9966 +/- 0.0006 | 1024 | single_cta | 0.663 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,093 | 2,094 | 0.9956 +/- 0.0002 | 4096 | multi_cta | 0.478 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,507 | 1,512 | 0.9970 +/- 0.0002 | 4096 | multi_cta | 0.664 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 1,223 | 1,270 | 0.9911 +/- 0.0008 | 16384 | multi_cta | 0.818 | - | itopk=16384,sw=1,it=64,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.66x** (range 1.66x..1.66x) | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 10,350 | 13,121 | 0.9861 +/- 0.0003 | 16384 | multi_cta | 6.184 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 7,023 | 7,023 | 0.9970 +/- 0.0002 | 25598 | multi_cta | 9.113 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 73,764 | 73,764 | 0.9236 +/- 0.0005 | 1024 | multi_cta | 0.868 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 67,828 | 67,828 | 0.9068 +/- 0.0004 | 1024 | multi_cta | 0.944 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 10,248 | 13,014 | 0.9861 +/- 0.0003 | 16384 | multi_cta | 6.246 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **7.13x** (range 7.12x..7.14x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 10,350 | 11,511 | 0.9861 +/- 0.0003 | 16384 | multi_cta | 6.184 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 7,023 | 7,023 | 0.9970 +/- 0.0002 | 25598 | multi_cta | 9.113 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 55,233 | 61,708 | 0.9819 +/- 0.0002 | 2048 | multi_cta | 1.159 | noisy(4.3%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 40,161 | 52,800 | 0.9855 +/- 0.0002 | 2048 | multi_cta | 1.594 | tie | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 10,248 | 11,407 | 0.9861 +/- 0.0003 | 16384 | multi_cta | 6.246 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **5.34x** (range 5.22x..5.45x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 8,656 | 9,373 | 0.9921 +/- 0.0003 | 16384 | multi_cta | 7.394 | - | itopk=16384,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 7,023 | 7,023 | 0.9970 +/- 0.0002 | 25598 | multi_cta | 9.113 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 34,764 | 41,747 | 0.9959 +/- 0.0001 | 4096 | multi_cta | 1.841 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 34,505 | 34,665 | 0.9903 +/- 0.0001 | 2048 | multi_cta | 1.855 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | 8,561 | 9,470 | 0.9931 +/- 0.0002 | 16384 | multi_cta | 7.476 | - | itopk=16384,sw=1,it=64,rs=2 |
| 0.99 | **ratio (twohop/scoreall)** | **4.02x** (range 3.99x..4.04x) | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 10,933 | 14,271 | 0.9861 +/- 0.0004 | 16384 | multi_cta | 46.880 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 8,426 | 8,426 | 0.9970 +/- 0.0002 | 25598 | multi_cta | 72.203 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 148,654 | 148,654 | 0.9227 +/- 0.0006 | 1024 | multi_cta | 3.483 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 96,393 | 96,393 | 0.9064 +/- 0.0005 | 1024 | multi_cta | 5.356 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 11,139 | 14,453 | 0.9861 +/- 0.0004 | 16384 | multi_cta | 47.168 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **13.60x** (range 13.60x..13.60x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 10,933 | 12,332 | 0.9861 +/- 0.0004 | 16384 | multi_cta | 46.880 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 8,426 | 8,426 | 0.9970 +/- 0.0002 | 25598 | multi_cta | 72.203 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 82,143 | 117,902 | 0.9818 +/- 0.0003 | 2048 | multi_cta | 6.361 | - | itopk=2048,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 45,724 | 71,513 | 0.9855 +/- 0.0002 | 2048 | multi_cta | 11.298 | tie | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 11,139 | 12,527 | 0.9861 +/- 0.0004 | 16384 | multi_cta | 47.168 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **7.51x** (range 7.51x..7.51x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 9,134 | 9,893 | 0.9921 +/- 0.0003 | 16384 | multi_cta | 56.114 | - | itopk=16384,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 8,426 | 8,426 | 0.9970 +/- 0.0002 | 25598 | multi_cta | 72.203 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 42,702 | 58,896 | 0.9959 +/- 0.0001 | 4096 | multi_cta | 12.198 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 39,184 | 39,546 | 0.9903 +/- 0.0002 | 2048 | multi_cta | 13.200 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | 9,283 | 10,084 | 0.9921 +/- 0.0003 | 16384 | multi_cta | 56.364 | - | itopk=16384,sw=1,it=64,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **4.67x** (range 4.67x..4.67x) | - | - | - | - | - | - | - |
