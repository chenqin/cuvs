# synth46M-f16p72 / c04 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.04, actual=0.04000, source=`file=filters/c04/filter.u32bin`)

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
| 0.90 | scoreall | 1,766 | 1,766 | 0.9584 +/- 0.0016 | 131072 | multi_cta | 0.566 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6739 +/- 0.0041 | 2048 | single_cta | 0.310 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,861 | 2,861 | 0.9079 +/- 0.0023 | 512 | multi_cta | 0.350 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,763 | 2,763 | 0.9073 +/- 0.0023 | 512 | multi_cta | 0.362 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,701 | 2,701 | 0.9081 +/- 0.0023 | 512 | multi_cta | 0.370 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,484 | 2,484 | 0.9458 +/- 0.0018 | 1290 | single_cta | 0.403 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.62x** (range 1.61x..1.62x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,766 | 1,766 | 0.9584 +/- 0.0016 | 131072 | multi_cta | 0.566 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6739 +/- 0.0041 | 2048 | single_cta | 0.310 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,324 | 2,468 | 0.9539 +/- 0.0017 | 1625 | multi_cta | 0.430 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,696 | 2,718 | 0.9531 +/- 0.0016 | 1024 | multi_cta | 0.371 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 2,553 | 2,555 | 0.9529 +/- 0.0016 | 1024 | multi_cta | 0.392 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 1,159 | 2,329 | 0.9820 +/- 0.0010 | 4096 | single_cta | 0.863 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.32x** (range 1.31x..1.32x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.53x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 791 | 796 | 0.9923 +/- 0.0007 | 131072 | multi_cta | 1.264 | tie | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6739 +/- 0.0041 | 2048 | single_cta | 0.310 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9897 +/- 0.0008 | 4096 | multi_cta | 0.725 | tie | itopk=4096,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9897 +/- 0.0008 | 4096 | multi_cta | 0.684 | tie | itopk=4096,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9870 +/- 0.0008 | 4096 | multi_cta | 0.838 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.9820 +/- 0.0010 | 4096 | single_cta | 0.863 | - | itopk=4096,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 6,202 | 6,491 | 0.9028 +/- 0.0027 | 26008 | multi_cta | 10.319 | tie | itopk=26008,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6910 +/- 0.0041 | 51200 | multi_cta | 1.803 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 148,231 | 148,231 | 0.9013 +/- 0.0025 | 512 | multi_cta | 0.432 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 148,929 | 148,929 | 0.9023 +/- 0.0025 | 512 | multi_cta | 0.430 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 141,820 | 141,820 | 0.9026 +/- 0.0025 | 512 | multi_cta | 0.451 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto_stock | 92,463 | 92,463 | 0.9529 +/- 0.0017 | 1290 | multi_cta | 0.692 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **23.90x** (range 23.89x..24.00x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **24.01x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,065 | 3,417 | 0.9565 +/- 0.0016 | 131072 | multi_cta | 20.881 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6910 +/- 0.0041 | 51200 | multi_cta | 1.803 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 96,068 | 99,739 | 0.9524 +/- 0.0018 | 1290 | multi_cta | 0.666 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 103,208 | 103,596 | 0.9567 +/- 0.0016 | 1024 | multi_cta | 0.620 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 99,716 | 100,090 | 0.9568 +/- 0.0016 | 1024 | multi_cta | 0.642 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 92,463 | 92,463 | 0.9529 +/- 0.0017 | 1290 | multi_cta | 0.692 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **31.34x** (range 31.33x..31.39x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **33.67x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,234 | 1,241 | 0.9921 +/- 0.0007 | 131072 | multi_cta | 51.861 | tie | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6910 +/- 0.0041 | 51200 | multi_cta | 1.803 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 31,034 | 35,659 | 0.9926 +/- 0.0006 | 4096 | multi_cta | 2.062 | tie | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 34,798 | 38,947 | 0.9922 +/- 0.0006 | 4096 | multi_cta | 1.839 | tie | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 34,721 | 38,808 | 0.9922 +/- 0.0006 | 4096 | multi_cta | 1.843 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9865 +/- 0.0009 | 4096 | multi_cta | 2.074 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **25.15x** (range 25.04x..25.41x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **28.20x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 6,546 | 6,841 | 0.9026 +/- 0.0034 | 26008 | multi_cta | 79.867 | tie,noisy(8.2%) | itopk=26008,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6911 +/- 0.0052 | 51200 | multi_cta | 13.210 | noisy(4.2%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 253,721 | 253,721 | 0.9023 +/- 0.0031 | 512 | multi_cta | 2.073 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 252,397 | 252,397 | 0.9190 +/- 0.0027 | 512 | multi_cta | 2.078 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 256,510 | 256,510 | 0.9023 +/- 0.0031 | 512 | multi_cta | 2.060 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto_stock | 126,287 | 126,287 | 0.9526 +/- 0.0022 | 1290 | multi_cta | 4.160 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **38.76x** (range 35.94x..39.16x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 3,616 | 3,897 | 0.9563 +/- 0.0021 | 131072 | multi_cta | 166.497 | noisy(6.7%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6911 +/- 0.0052 | 51200 | multi_cta | 13.210 | noisy(4.2%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 126,354 | 131,033 | 0.9526 +/- 0.0022 | 1290 | multi_cta | 4.128 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 155,233 | 156,009 | 0.9564 +/- 0.0020 | 1024 | multi_cta | 3.367 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 154,559 | 154,894 | 0.9564 +/- 0.0020 | 1024 | multi_cta | 3.400 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 126,287 | 126,287 | 0.9526 +/- 0.0022 | 1290 | multi_cta | 4.160 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **34.95x** (range 34.47x..37.23x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **42.93x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,370 | 1,378 | 0.9920 +/- 0.0008 | 131072 | multi_cta | 414.134 | tie,noisy(7.0%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6911 +/- 0.0052 | 51200 | multi_cta | 13.210 | noisy(4.2%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 40,590 | 46,636 | 0.9926 +/- 0.0007 | 4096 | multi_cta | 12.789 | tie,noisy(7.7%) | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 38,546 | 45,803 | 0.9922 +/- 0.0007 | 4096 | multi_cta | 13.455 | tie | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 41,510 | 49,753 | 0.9926 +/- 0.0007 | 4096 | multi_cta | 12.700 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.9865 +/- 0.0011 | 4096 | multi_cta | 12.489 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **29.64x** (range 25.82x..29.91x) | - | - | - | - | - | tie | - |
