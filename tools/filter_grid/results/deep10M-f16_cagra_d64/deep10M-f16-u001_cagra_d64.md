# deep10M-f16 / u001 (`cagra_d64`, k=10, run=`deep10M_core_d64`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.001, actual=0.00102, source=`file=filters/u001/filter.u32bin`)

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
| 0.90 | scoreall | 17,840 | 17,840 | 0.9030 +/- 0.0031 | 10321 | multi_cta | 0.452 | noisy(114.2%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 14,910 | 14,910 | 0.9087 +/- 0.0030 | 32 | single_cta | 0.465 | noisy(124.9%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 14,269 | 14,269 | 0.9090 +/- 0.0027 | 8192 | multi_cta | 0.638 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | auto | 7,966 | 7,966 | 0.9393 +/- 0.0031 | 5161 | multi_cta | 1.471 | noisy(51.6%) | itopk=5161,sw=1,it=64,rs=2 |
| 0.90 | auto_stock | 10,612 | 10,612 | 0.9558 +/- 0.0026 | 128 | single_cta | 1.034 | noisy(62.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.80x** (range 0.80x..4.59x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 14,253 | 14,681 | 0.9563 +/- 0.0021 | 13004 | multi_cta | 0.549 | noisy(111.4%) | itopk=13004,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 12,605 | 13,056 | 0.9600 +/- 0.0020 | 128 | single_cta | 0.600 | noisy(113.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 11,085 | 11,260 | 0.9663 +/- 0.0017 | 13004 | multi_cta | 0.859 | - | itopk=13004,sw=1,it=0,rs=2 |
| 0.95 | auto | 7,511 | 7,599 | 0.9526 +/- 0.0022 | 13004 | multi_cta | 0.571 | noisy(142.3%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 10,612 | 10,612 | 0.9558 +/- 0.0026 | 128 | single_cta | 1.034 | noisy(62.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.78x** (range 0.75x..3.80x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 5,912 | 6,073 | 0.9902 +/- 0.0012 | 8192 | multi_cta | 1.610 | noisy(12.2%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 7,883 | 9,944 | 0.9961 +/- 0.0008 | 512 | single_cta | 1.131 | noisy(94.0%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 9,378 | 9,620 | 0.9980 +/- 0.0004 | 32768 | multi_cta | 1.069 | noisy(16.6%) | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 5,081 | 5,090 | 0.9901 +/- 0.0012 | 8192 | multi_cta | 2.486 | noisy(87.5%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9831 +/- 0.0016 | 256 | single_cta | 1.179 | noisy(68.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.59x** (range 1.37x..1.83x) | - | - | - | - | - | - | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 10,171 | 10,171 | 0.9027 +/- 0.0030 | 10321 | multi_cta | 0.454 | noisy(136.1%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 9,691 | 9,691 | 0.9083 +/- 0.0029 | 32 | single_cta | 0.500 | noisy(144.8%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 15,403 | 15,403 | 0.9078 +/- 0.0033 | 645 | multi_cta | 0.521 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.90 | auto | 7,754 | 7,754 | 0.9021 +/- 0.0030 | 10321 | multi_cta | 0.826 | noisy(97.3%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 8,806 | 8,806 | 0.9418 +/- 0.0030 | 64 | single_cta | 0.928 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.51x** (range 0.86x..4.36x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 8,071 | 8,223 | 0.9534 +/- 0.0020 | 13004 | multi_cta | 0.656 | noisy(115.3%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 6,867 | 7,272 | 0.9593 +/- 0.0019 | 128 | single_cta | 0.600 | noisy(134.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 14,211 | 14,425 | 0.9593 +/- 0.0020 | 1290 | multi_cta | 0.566 | - | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | auto | 7,511 | 7,524 | 0.9527 +/- 0.0021 | 13004 | multi_cta | 1.027 | noisy(80.9%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 5,135 | 6,358 | 0.9541 +/- 0.0018 | 128 | single_cta | 0.911 | noisy(84.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.76x** (range 1.12x..4.20x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,767 | 3,793 | 0.9904 +/- 0.0008 | 8192 | multi_cta | 1.028 | tie,noisy(129.8%) | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | 6,554 | 6,606 | 0.9962 +/- 0.0006 | 512 | single_cta | 1.265 | noisy(88.7%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 8,839 | 8,875 | 0.9902 +/- 0.0009 | 4096 | multi_cta | 0.908 | tie | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | auto | 2,051 | 2,057 | 0.9906 +/- 0.0008 | 8192 | multi_cta | 2.334 | noisy(77.3%) | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.9828 +/- 0.0011 | 256 | single_cta | 1.001 | noisy(62.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **2.35x** (range 1.42x..6.69x) | - | - | - | - | - | tie | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 22,556 | 22,556 | 0.9119 +/- 0.0013 | 10321 | multi_cta | 0.355 | tie,noisy(29.7%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 20,207 | 20,207 | 0.9170 +/- 0.0013 | 31524 | multi_cta | 0.396 | noisy(37.1%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 17,937 | 17,937 | 0.9110 +/- 0.0010 | 8192 | multi_cta | 0.447 | tie,noisy(7.4%) | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | auto | 20,265 | 20,265 | 0.9118 +/- 0.0013 | 10321 | multi_cta | 0.395 | noisy(27.4%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 20,074 | 20,074 | 0.9176 +/- 0.0012 | 32 | multi_cta | 0.399 | noisy(27.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.80x** (range 0.77x..1.13x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 20,773 | 21,071 | 0.9593 +/- 0.0009 | 13004 | multi_cta | 0.385 | noisy(31.7%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 18,521 | 19,360 | 0.9650 +/- 0.0008 | 128 | multi_cta | 0.432 | noisy(30.4%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 15,340 | 16,102 | 0.9662 +/- 0.0006 | 13004 | multi_cta | 0.522 | - | itopk=13004,sw=1,it=0,rs=2 |
| 0.95 | auto | 18,415 | 18,781 | 0.9594 +/- 0.0009 | 13004 | multi_cta | 0.434 | noisy(29.9%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 18,181 | 18,631 | 0.9601 +/- 0.0009 | 128 | multi_cta | 0.440 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.74x** (range 0.74x..1.04x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 11,916 | 12,727 | 0.9910 +/- 0.0004 | 16384 | multi_cta | 0.671 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 11,046 | 14,806 | 0.9966 +/- 0.0003 | 512 | multi_cta | 0.724 | noisy(31.2%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 10,100 | 10,994 | 0.9976 +/- 0.0002 | 32768 | multi_cta | 0.792 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 11,206 | 11,379 | 0.9908 +/- 0.0004 | 16384 | multi_cta | 0.714 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9854 +/- 0.0006 | 256 | multi_cta | 0.515 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.85x** (range 0.84x..0.85x) | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 40,042 | 40,042 | 0.9133 +/- 0.0015 | 10321 | multi_cta | 12.520 | noisy(45.4%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 39,849 | 39,849 | 0.9191 +/- 0.0015 | 31524 | multi_cta | 12.837 | noisy(66.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 87,473 | 87,473 | 0.9032 +/- 0.0012 | 512 | multi_cta | 0.732 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto | 41,626 | 41,626 | 0.9138 +/- 0.0015 | 10321 | multi_cta | 12.610 | noisy(62.1%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 40,302 | 40,302 | 0.9190 +/- 0.0015 | 32 | multi_cta | 12.869 | noisy(54.8%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **2.18x** (range 2.12x..3.48x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 32,711 | 34,451 | 0.9605 +/- 0.0010 | 13004 | multi_cta | 15.943 | tie,noisy(60.9%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 30,699 | 34,344 | 0.9663 +/- 0.0010 | 128 | multi_cta | 17.302 | noisy(55.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 46,792 | 50,975 | 0.9604 +/- 0.0007 | 1290 | multi_cta | 1.368 | tie | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | auto | 32,460 | 34,519 | 0.9605 +/- 0.0010 | 13004 | multi_cta | 16.012 | noisy(58.5%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 33,525 | 35,331 | 0.9613 +/- 0.0011 | 128 | multi_cta | 16.999 | noisy(13.3%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.43x** (range 1.21x..2.32x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 19,645 | 20,559 | 0.9909 +/- 0.0005 | 8192 | multi_cta | 29.225 | noisy(15.8%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 17,286 | 24,053 | 0.9967 +/- 0.0003 | 512 | multi_cta | 31.026 | noisy(52.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 13,121 | 13,189 | 0.9976 +/- 0.0002 | 32768 | multi_cta | 46.418 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 19,516 | 19,904 | 0.9909 +/- 0.0005 | 8192 | multi_cta | 29.497 | noisy(14.1%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9858 +/- 0.0007 | 256 | multi_cta | 21.163 | noisy(12.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.67x** (range 0.62x..0.73x) | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 40,042 | 40,042 | 0.9133 +/- 0.0016 | 10321 | multi_cta | 12.864 | noisy(21.7%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 39,849 | 39,849 | 0.9189 +/- 0.0016 | 31524 | multi_cta | 14.167 | noisy(59.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 118,108 | 118,108 | 0.9035 +/- 0.0015 | 512 | multi_cta | 4.426 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto | 41,626 | 41,626 | 0.9136 +/- 0.0016 | 10321 | multi_cta | 12.925 | noisy(42.8%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 40,302 | 40,302 | 0.9189 +/- 0.0016 | 32 | multi_cta | 13.801 | noisy(36.1%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **2.95x** (range 2.86x..3.58x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 32,711 | 34,403 | 0.9602 +/- 0.0011 | 13004 | multi_cta | 16.387 | tie,noisy(41.1%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 30,699 | 34,325 | 0.9662 +/- 0.0010 | 128 | multi_cta | 17.351 | noisy(38.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 50,574 | 63,794 | 0.9604 +/- 0.0009 | 1290 | multi_cta | 10.265 | tie | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | auto | 32,460 | 34,473 | 0.9603 +/- 0.0011 | 13004 | multi_cta | 16.576 | noisy(38.2%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 33,525 | 35,327 | 0.9613 +/- 0.0011 | 128 | multi_cta | 16.999 | noisy(13.3%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.55x** (range 1.30x..1.98x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 20,437 | 21,259 | 0.9909 +/- 0.0005 | 16384 | multi_cta | 30.995 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 17,286 | 24,160 | 0.9967 +/- 0.0003 | 512 | multi_cta | 31.713 | noisy(36.0%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 13,121 | 13,189 | 0.9976 +/- 0.0002 | 32768 | multi_cta | 46.418 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 20,082 | 20,438 | 0.9909 +/- 0.0005 | 16384 | multi_cta | 30.907 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9858 +/- 0.0007 | 256 | multi_cta | 21.163 | noisy(12.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.64x** (range 0.64x..0.64x) | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 52,273 | 52,273 | 0.9143 +/- 0.0013 | 10321 | multi_cta | 194.389 | noisy(55.8%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 11,935 | 36,249 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 83,103 | 83,103 | 0.9032 +/- 0.0012 | 512 | multi_cta | 12.322 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto | 42,485 | 42,485 | 0.9143 +/- 0.0013 | 10321 | multi_cta | 192.825 | noisy(39.6%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.59x** (range 1.59x..3.00x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 40,920 | 43,527 | 0.9607 +/- 0.0009 | 13004 | multi_cta | 248.631 | tie,noisy(55.2%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 11,935 | 23,884 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 33,110 | 41,245 | 0.9603 +/- 0.0007 | 1290 | multi_cta | 30.927 | tie | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | auto | 33,086 | 35,272 | 0.9608 +/- 0.0009 | 13004 | multi_cta | 247.604 | noisy(38.4%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.81x** (range 0.81x..1.52x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 23,018 | 24,372 | 0.9910 +/- 0.0004 | 8192 | multi_cta | 441.944 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 11,935 | 13,993 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 13,692 | 13,694 | 0.9972 +/- 0.0002 | 32768 | multi_cta | 739.490 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 18,695 | 19,215 | 0.9911 +/- 0.0004 | 8192 | multi_cta | 440.311 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.59x** (range 0.59x..0.59x) | - | - | - | - | - | - | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 52,273 | 52,273 | 0.9142 +/- 0.0013 | 10321 | multi_cta | 194.389 | noisy(55.6%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 11,935 | 36,249 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 85,557 | 85,773 | 0.9032 +/- 0.0012 | 512 | multi_cta | 96.273 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto | 42,485 | 42,485 | 0.9142 +/- 0.0013 | 10321 | multi_cta | 192.825 | noisy(39.1%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.64x** (range 1.64x..3.08x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 40,920 | 43,533 | 0.9608 +/- 0.0009 | 13004 | multi_cta | 248.631 | tie,noisy(54.9%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 11,935 | 23,884 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 33,869 | 42,195 | 0.9603 +/- 0.0007 | 1290 | multi_cta | 244.728 | tie | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | auto | 33,086 | 35,265 | 0.9608 +/- 0.0009 | 13004 | multi_cta | 247.604 | noisy(38.2%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.83x** (range 0.83x..1.54x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 23,018 | 24,361 | 0.9910 +/- 0.0004 | 8192 | multi_cta | 441.944 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 11,935 | 13,993 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 13,692 | 13,694 | 0.9972 +/- 0.0002 | 32768 | multi_cta | 739.490 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 18,695 | 19,215 | 0.9911 +/- 0.0004 | 8192 | multi_cta | 440.311 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.59x** (range 0.59x..0.59x) | - | - | - | - | - | - | - |
