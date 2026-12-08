# deep10M-f16 / c01 (`cagra_d64`, k=10, run=`deep10M_core_d64`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.01, actual=0.01000, source=`file=filters/c01/filter.u32bin`)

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
| 0.90 | scoreall | 1,389 | 1,389 | 0.9098 +/- 0.0023 | 131072 | multi_cta | 0.720 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5567 +/- 0.0044 | 2048 | single_cta | 0.375 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,842 | 1,842 | 0.9363 +/- 0.0017 | 1024 | multi_cta | 0.543 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 2,419 | 2,499 | 0.9221 +/- 0.0018 | 1024 | multi_cta | 0.413 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 2,261 | 2,332 | 0.9220 +/- 0.0018 | 1024 | multi_cta | 0.442 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **1.33x** (range 1.32x..1.33x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.74x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 970 | 995 | 0.9528 +/- 0.0017 | 208064 | multi_cta | 1.031 | - | itopk=208064,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5567 +/- 0.0044 | 2048 | single_cta | 0.375 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,745 | 1,785 | 0.9596 +/- 0.0013 | 2048 | multi_cta | 0.573 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,401 | 2,224 | 0.9510 +/- 0.0014 | 1024 | multi_cta | 0.714 | tie | itopk=1024,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 1,661 | 2,170 | 0.9595 +/- 0.0013 | 2048 | multi_cta | 0.602 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **1.80x** (range 1.80x..1.80x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 310 | 443 | 0.9989 +/- 0.0002 | 262144 | multi_cta | 3.227 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5567 +/- 0.0044 | 2048 | single_cta | 0.375 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9886 +/- 0.0004 | 32768 | multi_cta | 0.750 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.9871 +/- 0.0004 | 8192 | multi_cta | 0.789 | - | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9871 +/- 0.0004 | 8192 | multi_cta | 0.817 | - | itopk=8192,sw=1,it=64,rs=2,sg=4 |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,153 | 2,153 | 0.9050 +/- 0.0068 | 131072 | multi_cta | 4.168 | noisy(5.8%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5534 +/- 0.0124 | 2048 | single_cta | 1.271 | noisy(31.7%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 14,758 | 14,758 | 0.9365 +/- 0.0049 | 1024 | multi_cta | 0.561 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 19,527 | 19,883 | 0.9220 +/- 0.0050 | 1024 | multi_cta | 0.413 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 18,138 | 18,377 | 0.9222 +/- 0.0050 | 1024 | multi_cta | 0.446 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **6.85x** (range 6.68x..7.17x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **9.07x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,444 | 1,471 | 0.9518 +/- 0.0048 | 208064 | multi_cta | 6.684 | noisy(5.2%) | itopk=208064,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5534 +/- 0.0124 | 2048 | single_cta | 1.271 | noisy(31.7%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 13,416 | 13,979 | 0.9598 +/- 0.0036 | 2048 | multi_cta | 0.601 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 11,277 | 16,980 | 0.9513 +/- 0.0038 | 1024 | multi_cta | 0.713 | tie | itopk=1024,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 12,682 | 15,975 | 0.9597 +/- 0.0036 | 2048 | multi_cta | 0.639 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **9.29x** (range 9.26x..9.79x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 408 | 584 | 0.9987 +/- 0.0006 | 262144 | multi_cta | 22.325 | noisy(8.8%) | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5534 +/- 0.0124 | 2048 | single_cta | 1.271 | noisy(31.7%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9886 +/- 0.0011 | 32768 | multi_cta | 3.056 | noisy(28.3%) | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.9872 +/- 0.0013 | 8192 | multi_cta | 1.321 | noisy(83.5%) | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9871 +/- 0.0013 | 8192 | multi_cta | 1.360 | noisy(82.0%) | itopk=8192,sw=1,it=64,rs=2,sg=4 |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,031 | 2,031 | 0.9011 +/- 0.0025 | 131072 | multi_cta | 3.939 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5588 +/- 0.0044 | 204800 | multi_cta | 0.890 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 11,709 | 11,709 | 0.9460 +/- 0.0017 | 2048 | multi_cta | 0.683 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 19,149 | 19,492 | 0.9118 +/- 0.0020 | 813 | multi_cta | 0.418 | - | itopk=813,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 17,901 | 18,212 | 0.9118 +/- 0.0020 | 813 | multi_cta | 0.447 | - | itopk=813,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **5.77x** (range 5.75x..5.78x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **9.43x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,356 | 1,371 | 0.9511 +/- 0.0017 | 208064 | multi_cta | 5.899 | - | itopk=208064,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5588 +/- 0.0044 | 204800 | multi_cta | 0.890 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,795 | 9,243 | 0.9917 +/- 0.0003 | 16384 | multi_cta | 2.862 | - | itopk=16384,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 17,993 | 18,002 | 0.9513 +/- 0.0014 | 2048 | multi_cta | 0.445 | tie | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 16,888 | 16,896 | 0.9513 +/- 0.0014 | 2048 | multi_cta | 0.474 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **2.06x** (range 2.06x..2.06x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **13.27x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 389 | 573 | 0.9987 +/- 0.0002 | 262144 | multi_cta | 20.540 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5588 +/- 0.0044 | 204800 | multi_cta | 0.890 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,795 | 3,057 | 0.9917 +/- 0.0003 | 16384 | multi_cta | 2.862 | - | itopk=16384,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9875 +/- 0.0005 | 8192 | multi_cta | 1.730 | - | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9874 +/- 0.0005 | 8192 | multi_cta | 1.761 | - | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **7.18x** (range 7.17x..7.18x) | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,144 | 2,193 | 0.9018 +/- 0.0024 | 131072 | multi_cta | 29.851 | - | itopk=131072,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.5582 +/- 0.0044 | 204800 | multi_cta | 5.004 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 55,526 | 55,526 | 0.9180 +/- 0.0022 | 1024 | multi_cta | 1.153 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 102,592 | 111,575 | 0.9130 +/- 0.0020 | 813 | multi_cta | 0.624 | - | itopk=813,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 98,003 | 106,086 | 0.9129 +/- 0.0020 | 813 | multi_cta | 0.653 | - | itopk=813,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **25.90x** (range 25.77x..25.90x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **47.85x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,432 | 1,453 | 0.9515 +/- 0.0017 | 208064 | multi_cta | 44.691 | - | itopk=208064,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5582 +/- 0.0044 | 204800 | multi_cta | 5.004 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 35,308 | 40,306 | 0.9605 +/- 0.0013 | 2048 | multi_cta | 1.813 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 43,061 | 52,559 | 0.9610 +/- 0.0011 | 2048 | multi_cta | 1.486 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 42,769 | 51,533 | 0.9608 +/- 0.0011 | 2048 | multi_cta | 1.496 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **24.66x** (range 24.64x..24.70x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **30.07x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 404 | 604 | 0.9987 +/- 0.0002 | 262144 | multi_cta | 158.373 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5582 +/- 0.0044 | 204800 | multi_cta | 5.004 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,784 | 2,960 | 0.9900 +/- 0.0004 | 32768 | multi_cta | 22.985 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.9886 +/- 0.0004 | 8192 | multi_cta | 8.882 | - | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9887 +/- 0.0004 | 8192 | multi_cta | 8.915 | - | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **6.89x** (range 6.89x..6.89x) | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,520 | 2,584 | 0.9020 +/- 0.0031 | 131072 | multi_cta | 237.128 | noisy(7.2%) | itopk=131072,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.5575 +/- 0.0055 | 204800 | multi_cta | 39.105 | noisy(9.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 90,984 | 90,984 | 0.9180 +/- 0.0027 | 1024 | multi_cta | 5.712 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 116,202 | 134,680 | 0.9128 +/- 0.0026 | 813 | multi_cta | 4.471 | - | itopk=813,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 117,352 | 134,670 | 0.9126 +/- 0.0026 | 813 | multi_cta | 4.446 | - | itopk=813,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **36.11x** (range 35.54x..38.44x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **46.12x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,740 | 1,763 | 0.9515 +/- 0.0021 | 208064 | multi_cta | 356.573 | noisy(3.7%) | itopk=208064,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5575 +/- 0.0055 | 204800 | multi_cta | 39.105 | noisy(9.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 41,100 | 46,904 | 0.9605 +/- 0.0016 | 2048 | multi_cta | 12.664 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 50,746 | 64,047 | 0.9589 +/- 0.0016 | 1290 | multi_cta | 10.195 | - | itopk=1290,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 47,278 | 64,048 | 0.9609 +/- 0.0014 | 2048 | multi_cta | 11.063 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **23.63x** (range 23.13x..24.39x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **29.17x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 495 | 743 | 0.9988 +/- 0.0002 | 262144 | multi_cta | 1265.308 | noisy(3.8%) | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5575 +/- 0.0055 | 204800 | multi_cta | 39.105 | noisy(9.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 3,455 | 3,695 | 0.9900 +/- 0.0005 | 32768 | multi_cta | 182.279 | noisy(10.9%) | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.9887 +/- 0.0005 | 8192 | multi_cta | 65.885 | noisy(18.8%) | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9886 +/- 0.0005 | 8192 | multi_cta | 65.985 | noisy(17.4%) | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **6.97x** (range 6.23x..7.22x) | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,737 | 3,104 | 0.9221 +/- 0.0022 | 165140 | multi_cta | 374.094 | tie | itopk=165140,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 87,026 | 87,026 | 0.9234 +/- 0.0021 | 2048 | multi_cta | 11.767 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 113,114 | 142,448 | 0.9173 +/- 0.0019 | 1290 | multi_cta | 9.053 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 113,679 | 141,277 | 0.9174 +/- 0.0019 | 1290 | multi_cta | 9.008 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **31.79x** (range 31.79x..31.79x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **41.32x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,681 | 2,082 | 0.9669 +/- 0.0014 | 262144 | multi_cta | 608.991 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 46,313 | 57,882 | 0.9606 +/- 0.0013 | 4096 | multi_cta | 22.110 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 46,599 | 66,871 | 0.9659 +/- 0.0011 | 2048 | multi_cta | 21.975 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 46,535 | 67,081 | 0.9665 +/- 0.0011 | 2048 | multi_cta | 22.005 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **27.54x** (range 27.54x..27.54x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **27.71x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 612 | 861 | 0.9980 +/- 0.0002 | 262144 | multi_cta | 1673.451 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9894 +/- 0.0004 | 32768 | multi_cta | 207.606 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 9,475 | 9,762 | 0.9901 +/- 0.0004 | 16384 | multi_cta | 108.077 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 9,472 | 9,760 | 0.9901 +/- 0.0004 | 16384 | multi_cta | 108.103 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **15.48x** | - | - | - | - | - | - | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,737 | 3,104 | 0.9221 +/- 0.0022 | 165140 | multi_cta | 374.094 | tie | itopk=165140,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 87,026 | 87,026 | 0.9234 +/- 0.0021 | 2048 | multi_cta | 11.767 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 113,114 | 142,448 | 0.9173 +/- 0.0019 | 1290 | multi_cta | 9.053 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 113,679 | 141,277 | 0.9174 +/- 0.0019 | 1290 | multi_cta | 9.008 | - | itopk=1290,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **31.79x** (range 31.79x..31.79x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **41.32x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,681 | 2,082 | 0.9669 +/- 0.0014 | 262144 | multi_cta | 608.991 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 46,313 | 57,882 | 0.9606 +/- 0.0013 | 4096 | multi_cta | 22.110 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 46,599 | 66,871 | 0.9659 +/- 0.0011 | 2048 | multi_cta | 21.975 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 46,535 | 67,081 | 0.9665 +/- 0.0011 | 2048 | multi_cta | 22.005 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **27.54x** (range 27.54x..27.54x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **27.71x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 612 | 861 | 0.9980 +/- 0.0002 | 262144 | multi_cta | 1673.451 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.5391 +/- 0.0045 | 204800 | multi_cta | 50.113 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9894 +/- 0.0004 | 32768 | multi_cta | 207.606 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 9,475 | 9,762 | 0.9901 +/- 0.0004 | 16384 | multi_cta | 108.077 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 9,472 | 9,760 | 0.9901 +/- 0.0004 | 16384 | multi_cta | 108.103 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop_stones/scoreall)** | **15.48x** | - | - | - | - | - | - | - |
