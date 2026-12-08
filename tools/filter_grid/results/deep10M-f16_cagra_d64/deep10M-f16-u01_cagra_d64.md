# deep10M-f16 / u01 (`cagra_d64`, k=10, run=`deep10M_core_d64`)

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
| 0.90 | scoreall | 3,846 | 3,846 | 0.9605 +/- 0.0008 | 1625 | multi_cta | 0.260 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 3,652 | 3,652 | 0.9333 +/- 0.0010 | 32 | single_cta | 0.274 | noisy(9.8%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,556 | 3,556 | 0.9016 +/- 0.0015 | 161 | multi_cta | 0.281 | - | itopk=161,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 3,261 | 3,261 | 0.9774 +/- 0.0006 | 256 | multi_cta | 0.307 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 3,189 | 3,230 | 0.9725 +/- 0.0006 | 1625 | multi_cta | 0.314 | noisy(8.6%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,604 | 3,604 | 0.9187 +/- 0.0011 | 32 | single_cta | 0.277 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.92x** (range 0.92x..0.92x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,846 | 3,846 | 0.9605 +/- 0.0008 | 1625 | multi_cta | 0.260 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,527 | 3,586 | 0.9650 +/- 0.0007 | 64 | single_cta | 0.283 | noisy(11.8%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,496 | 3,511 | 0.9660 +/- 0.0008 | 512 | multi_cta | 0.286 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 3,261 | 3,261 | 0.9774 +/- 0.0006 | 256 | multi_cta | 0.307 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 3,189 | 3,202 | 0.9725 +/- 0.0006 | 1625 | multi_cta | 0.314 | noisy(8.6%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,290 | 3,475 | 0.9947 +/- 0.0003 | 256 | single_cta | 0.304 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.91x** (range 0.91x..0.91x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,474 | 3,476 | 0.9964 +/- 0.0002 | 4096 | multi_cta | 0.288 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,522 | 3,522 | 0.9917 +/- 0.0003 | 128 | single_cta | 0.284 | noisy(23.4%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,646 | 2,709 | 0.9919 +/- 0.0004 | 256 | multi_cta | 0.378 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 3,016 | 3,066 | 0.9954 +/- 0.0002 | 512 | multi_cta | 0.332 | tie,noisy(5.9%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 3,157 | 3,166 | 0.9965 +/- 0.0002 | 4096 | multi_cta | 0.317 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,290 | 3,310 | 0.9947 +/- 0.0003 | 256 | single_cta | 0.304 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.76x** (range 0.76x..0.76x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.87x** | - | - | - | - | - | - | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 25,957 | 25,957 | 0.9030 +/- 0.0037 | 1024 | multi_cta | 0.316 | noisy(17.6%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 26,673 | 26,673 | 0.9474 +/- 0.0026 | 32 | single_cta | 0.305 | noisy(68.8%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 19,132 | 19,132 | 0.9919 +/- 0.0010 | 256 | multi_cta | 0.421 | noisy(18.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 21,947 | 21,947 | 0.9865 +/- 0.0012 | 256 | multi_cta | 0.367 | noisy(17.2%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 19,970 | 19,995 | 0.9022 +/- 0.0037 | 1024 | multi_cta | 0.569 | noisy(65.7%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 15,345 | 15,345 | 0.9777 +/- 0.0016 | 64 | single_cta | 0.826 | noisy(79.6%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.74x** (range 0.61x..0.88x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.85x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 16,688 | 17,612 | 0.9552 +/- 0.0024 | 1290 | multi_cta | 0.792 | noisy(75.5%) | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 16,079 | 25,748 | 0.9773 +/- 0.0016 | 64 | single_cta | 0.824 | noisy(75.7%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 19,132 | 19,132 | 0.9919 +/- 0.0010 | 256 | multi_cta | 0.421 | noisy(18.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 21,947 | 21,947 | 0.9865 +/- 0.0012 | 256 | multi_cta | 0.367 | noisy(17.2%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 15,127 | 17,024 | 0.9808 +/- 0.0015 | 1625 | multi_cta | 0.835 | noisy(68.3%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 15,345 | 15,345 | 0.9777 +/- 0.0016 | 64 | single_cta | 0.826 | noisy(79.6%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.15x** (range 0.60x..1.53x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.32x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 14,754 | 14,991 | 0.9927 +/- 0.0009 | 2048 | multi_cta | 0.898 | tie,noisy(68.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 8,675 | 10,566 | 0.9943 +/- 0.0007 | 128 | single_cta | 1.310 | noisy(113.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 19,132 | 19,132 | 0.9919 +/- 0.0010 | 256 | multi_cta | 0.421 | tie,noisy(18.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 17,911 | 20,531 | 0.9966 +/- 0.0006 | 512 | multi_cta | 0.670 | noisy(46.5%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 10,679 | 12,644 | 0.9973 +/- 0.0005 | 2580 | multi_cta | 1.147 | noisy(51.7%) | itopk=2580,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 11,206 | 12,290 | 0.9944 +/- 0.0008 | 128 | single_cta | 1.092 | noisy(57.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.30x** (range 0.74x..1.78x) | - | - | - | - | - | tie | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 26,279 | 26,279 | 0.9503 +/- 0.0009 | 1290 | multi_cta | 0.304 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 26,347 | 26,347 | 0.9413 +/- 0.0010 | 3193 | multi_cta | 0.304 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 19,793 | 21,896 | 0.9920 +/- 0.0003 | 256 | multi_cta | 0.404 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 23,066 | 23,066 | 0.9867 +/- 0.0004 | 256 | multi_cta | 0.347 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 22,686 | 23,312 | 0.9785 +/- 0.0006 | 1625 | multi_cta | 0.353 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 22,976 | 22,976 | 0.9939 +/- 0.0003 | 128 | multi_cta | 0.348 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.75x** (range 0.75x..0.75x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.88x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 26,279 | 26,279 | 0.9503 +/- 0.0009 | 1290 | multi_cta | 0.304 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 24,975 | 25,992 | 0.9748 +/- 0.0006 | 6385 | multi_cta | 0.320 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 19,793 | 20,753 | 0.9920 +/- 0.0003 | 256 | multi_cta | 0.404 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 23,066 | 23,066 | 0.9867 +/- 0.0004 | 256 | multi_cta | 0.347 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 22,686 | 22,913 | 0.9785 +/- 0.0006 | 1625 | multi_cta | 0.353 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 22,976 | 22,976 | 0.9939 +/- 0.0003 | 128 | multi_cta | 0.348 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.75x** (range 0.75x..0.75x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.88x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 22,722 | 23,005 | 0.9919 +/- 0.0003 | 2048 | multi_cta | 0.352 | tie | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 23,617 | 23,899 | 0.9940 +/- 0.0003 | 12771 | multi_cta | 0.340 | noisy(12.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 19,793 | 19,838 | 0.9920 +/- 0.0003 | 256 | multi_cta | 0.404 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 22,727 | 22,952 | 0.9965 +/- 0.0002 | 512 | multi_cta | 0.352 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 20,391 | 21,279 | 0.9973 +/- 0.0002 | 2580 | multi_cta | 0.392 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 22,976 | 22,976 | 0.9939 +/- 0.0003 | 128 | multi_cta | 0.348 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.87x** (range 0.87x..0.87x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.00x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 132,129 | 132,129 | 0.9589 +/- 0.0008 | 1290 | multi_cta | 0.484 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 133,387 | 133,387 | 0.9507 +/- 0.0009 | 3193 | multi_cta | 0.480 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 156,565 | 163,879 | 0.9921 +/- 0.0003 | 256 | multi_cta | 0.409 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 180,507 | 180,507 | 0.9867 +/- 0.0004 | 256 | multi_cta | 0.355 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 122,413 | 122,710 | 0.9018 +/- 0.0013 | 1024 | multi_cta | 0.523 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 114,677 | 114,677 | 0.9804 +/- 0.0005 | 64 | multi_cta | 0.558 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.18x** (range 1.18x..1.19x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.37x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 132,129 | 132,129 | 0.9589 +/- 0.0008 | 1290 | multi_cta | 0.484 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 133,387 | 133,387 | 0.9507 +/- 0.0009 | 3193 | multi_cta | 0.480 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 156,565 | 159,907 | 0.9921 +/- 0.0003 | 256 | multi_cta | 0.409 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 180,507 | 180,507 | 0.9867 +/- 0.0004 | 256 | multi_cta | 0.355 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 111,671 | 116,094 | 0.9837 +/- 0.0005 | 1625 | multi_cta | 0.573 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 114,677 | 114,677 | 0.9804 +/- 0.0005 | 64 | multi_cta | 0.558 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.18x** (range 1.18x..1.19x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.37x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 96,447 | 104,445 | 0.9942 +/- 0.0003 | 2048 | multi_cta | 0.664 | tie,noisy(12.3%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 89,606 | 101,092 | 0.9955 +/- 0.0002 | 12771 | multi_cta | 0.715 | noisy(8.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 156,565 | 156,729 | 0.9921 +/- 0.0003 | 256 | multi_cta | 0.409 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 138,491 | 166,369 | 0.9965 +/- 0.0002 | 512 | multi_cta | 0.462 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 70,200 | 92,952 | 0.9976 +/- 0.0002 | 2580 | multi_cta | 0.912 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 90,665 | 99,464 | 0.9956 +/- 0.0002 | 128 | multi_cta | 0.706 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.62x** (range 1.62x..1.84x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 208,277 | 208,277 | 0.9038 +/- 0.0016 | 1024 | multi_cta | 2.545 | noisy(5.8%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 177,105 | 177,105 | 0.9503 +/- 0.0012 | 3193 | multi_cta | 2.950 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 318,626 | 395,459 | 0.9866 +/- 0.0006 | 128 | multi_cta | 1.649 | - | itopk=128,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 501,270 | 522,653 | 0.9599 +/- 0.0010 | 128 | multi_cta | 1.083 | noisy(10.2%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 207,723 | 209,581 | 0.9044 +/- 0.0016 | 1024 | multi_cta | 2.539 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 151,053 | 151,053 | 0.9801 +/- 0.0007 | 64 | multi_cta | 3.474 | noisy(4.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.53x** (range 1.44x..1.57x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **2.41x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 165,456 | 172,053 | 0.9584 +/- 0.0010 | 1290 | multi_cta | 3.218 | noisy(9.0%) | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 177,105 | 177,105 | 0.9503 +/- 0.0012 | 3193 | multi_cta | 2.950 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 318,626 | 351,095 | 0.9866 +/- 0.0006 | 128 | multi_cta | 1.649 | - | itopk=128,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 501,270 | 504,792 | 0.9599 +/- 0.0010 | 128 | multi_cta | 1.083 | tie,noisy(10.2%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 146,063 | 172,031 | 0.9832 +/- 0.0006 | 1625 | multi_cta | 3.596 | noisy(3.9%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 151,053 | 151,053 | 0.9801 +/- 0.0007 | 64 | multi_cta | 3.474 | noisy(4.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.93x** (range 1.75x..1.97x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **3.03x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 121,849 | 128,989 | 0.9941 +/- 0.0003 | 2048 | multi_cta | 4.271 | tie | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 116,499 | 127,879 | 0.9955 +/- 0.0003 | 12771 | multi_cta | 4.782 | noisy(16.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 262,198 | 282,774 | 0.9920 +/- 0.0004 | 256 | multi_cta | 1.994 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 213,807 | 275,750 | 0.9965 +/- 0.0003 | 512 | multi_cta | 2.424 | tie,noisy(5.7%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 93,599 | 121,263 | 0.9976 +/- 0.0002 | 2580 | multi_cta | 6.011 | noisy(12.2%) | itopk=2580,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 114,759 | 127,612 | 0.9954 +/- 0.0003 | 128 | multi_cta | 4.510 | noisy(9.3%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **2.15x** (range 2.13x..2.22x) | - | - | - | - | - | tie | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 253,089 | 253,089 | 0.9078 +/- 0.0013 | 1024 | multi_cta | 4.046 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.2545 +/- 0.0016 | 12771 | multi_cta | 1.440 | noisy(9.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 888,886 | 1,181,956 | 0.9497 +/- 0.0010 | 51 | single_cta | 1.152 | - | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 923,175 | 1,311,146 | 0.9452 +/- 0.0009 | 64 | single_cta | 1.109 | - | itopk=64,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 246,748 | 255,080 | 0.9076 +/- 0.0013 | 1024 | multi_cta | 4.150 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.2545 +/- 0.0016 | 128 | multi_cta | 1.397 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **3.51x** (range 3.50x..3.52x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **3.65x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 204,838 | 214,486 | 0.9606 +/- 0.0008 | 1290 | multi_cta | 4.999 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.2545 +/- 0.0016 | 12771 | multi_cta | 1.440 | noisy(9.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 348,958 | 884,571 | 0.9864 +/- 0.0005 | 128 | multi_cta | 2.934 | - | itopk=128,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 684,356 | 840,239 | 0.9590 +/- 0.0008 | 128 | multi_cta | 1.496 | tie | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 164,487 | 201,091 | 0.9840 +/- 0.0005 | 1625 | multi_cta | 6.225 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.2545 +/- 0.0016 | 128 | multi_cta | 1.397 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.70x** (range 1.66x..1.73x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **3.34x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 131,445 | 144,393 | 0.9942 +/- 0.0003 | 2048 | multi_cta | 7.790 | tie | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.2545 +/- 0.0016 | 12771 | multi_cta | 1.440 | noisy(9.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 310,640 | 324,409 | 0.9920 +/- 0.0003 | 256 | multi_cta | 3.296 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 202,734 | 313,172 | 0.9965 +/- 0.0002 | 512 | multi_cta | 5.051 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 106,446 | 139,075 | 0.9978 +/- 0.0002 | 2580 | multi_cta | 9.620 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.2545 +/- 0.0016 | 128 | multi_cta | 1.397 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **2.36x** (range 2.36x..2.36x) | - | - | - | - | - | tie | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 263,019 | 263,019 | 0.9080 +/- 0.0013 | 1024 | multi_cta | 31.457 | noisy(9.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.2545 +/- 0.0016 | 12771 | multi_cta | 10.818 | noisy(23.1%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,121,742 | 1,583,589 | 0.9497 +/- 0.0010 | 51 | single_cta | 8.894 | noisy(7.0%) | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 1,135,592 | 1,618,119 | 0.9452 +/- 0.0009 | 64 | single_cta | 8.785 | noisy(4.9%) | itopk=64,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 263,514 | 274,511 | 0.9082 +/- 0.0013 | 1024 | multi_cta | 31.137 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.2545 +/- 0.0016 | 128 | multi_cta | 10.402 | noisy(10.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **4.26x** (range 3.83x..4.51x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **4.32x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 211,485 | 221,926 | 0.9607 +/- 0.0008 | 1290 | multi_cta | 39.216 | noisy(8.0%) | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.2545 +/- 0.0016 | 12771 | multi_cta | 10.818 | noisy(23.1%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 438,839 | 1,116,279 | 0.9863 +/- 0.0005 | 128 | multi_cta | 18.921 | - | itopk=128,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 721,509 | 992,847 | 0.9591 +/- 0.0008 | 128 | multi_cta | 11.579 | tie | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 187,721 | 221,637 | 0.9839 +/- 0.0005 | 1625 | multi_cta | 48.713 | noisy(7.3%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.2545 +/- 0.0016 | 128 | multi_cta | 10.402 | noisy(10.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **2.08x** (range 1.92x..2.11x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **3.41x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 147,495 | 155,508 | 0.9942 +/- 0.0003 | 2048 | multi_cta | 61.692 | tie,noisy(20.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.2545 +/- 0.0016 | 12771 | multi_cta | 10.818 | noisy(23.1%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 324,814 | 365,706 | 0.9921 +/- 0.0003 | 256 | multi_cta | 25.653 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 208,292 | 324,646 | 0.9966 +/- 0.0002 | 512 | multi_cta | 39.587 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 119,224 | 157,617 | 0.9978 +/- 0.0002 | 2580 | multi_cta | 76.019 | noisy(7.6%) | itopk=2580,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.2545 +/- 0.0016 | 128 | multi_cta | 10.402 | noisy(10.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **2.20x** (range 1.97x..2.43x) | - | - | - | - | - | tie | - |
