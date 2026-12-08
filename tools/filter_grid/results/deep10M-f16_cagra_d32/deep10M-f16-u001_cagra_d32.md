# deep10M-f16 / u001 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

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
| 0.90 | scoreall | 3,511 | 3,518 | 0.9027 +/- 0.0022 | 10321 | multi_cta | 0.285 | noisy(171.4%) | itopk=10321,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 3,497 | 3,497 | 0.9023 +/- 0.0022 | 32 | single_cta | 0.316 | noisy(185.2%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 5,899 | 5,899 | 0.9821 +/- 0.0007 | 32768 | multi_cta | 0.170 | noisy(42.8%) | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | auto | 2,980 | 3,094 | 0.9474 +/- 0.0016 | 13004 | multi_cta | 0.336 | noisy(101.0%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,089 | 3,089 | 0.9014 +/- 0.0022 | 32 | single_cta | 0.327 | noisy(101.3%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.68x** (range 0.34x..2.52x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,362 | 3,369 | 0.9512 +/- 0.0015 | 13004 | multi_cta | 0.298 | noisy(159.3%) | itopk=13004,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 3,164 | 3,298 | 0.9823 +/- 0.0010 | 256 | single_cta | 0.317 | noisy(142.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 5,899 | 5,899 | 0.9821 +/- 0.0007 | 32768 | multi_cta | 0.170 | noisy(42.8%) | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | auto | 1,260 | 2,874 | 0.9898 +/- 0.0007 | 8192 | multi_cta | 0.795 | noisy(89.3%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.95 | auto_stock | 3,075 | 3,081 | 0.9825 +/- 0.0010 | 256 | single_cta | 0.329 | noisy(70.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.75x** (range 0.40x..2.63x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,322 | 1,324 | 0.9903 +/- 0.0007 | 8192 | multi_cta | 0.762 | noisy(166.2%) | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | 2,938 | 3,024 | 0.9947 +/- 0.0006 | 512 | single_cta | 0.341 | noisy(111.6%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 4,764 | 5,335 | 0.9980 +/- 0.0002 | 32768 | multi_cta | 0.210 | noisy(63.7%) | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 1,258 | 1,260 | 0.9906 +/- 0.0006 | 8192 | multi_cta | 0.795 | noisy(88.8%) | itopk=8192,sw=1,it=64,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.9825 +/- 0.0010 | 256 | single_cta | 0.329 | noisy(70.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **3.60x** (range 0.77x..6.56x) | - | - | - | - | - | - | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 17,536 | 17,751 | 0.9043 +/- 0.0038 | 10321 | multi_cta | 0.464 | - | itopk=10321,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 16,268 | 16,268 | 0.9037 +/- 0.0038 | 32 | single_cta | 0.500 | noisy(17.4%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 14,295 | 14,295 | 0.9090 +/- 0.0027 | 8192 | multi_cta | 0.706 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | auto | 7,511 | 7,744 | 0.9485 +/- 0.0028 | 13004 | multi_cta | 1.450 | noisy(68.2%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 7,759 | 7,759 | 0.9040 +/- 0.0038 | 32 | single_cta | 1.416 | noisy(82.7%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.82x** (range 0.81x..0.82x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 14,784 | 14,945 | 0.9528 +/- 0.0027 | 13004 | multi_cta | 0.549 | noisy(3.6%) | itopk=13004,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 13,515 | 13,853 | 0.9565 +/- 0.0026 | 128 | single_cta | 0.600 | noisy(6.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 11,078 | 11,992 | 0.9663 +/- 0.0017 | 13004 | multi_cta | 0.988 | - | itopk=13004,sw=1,it=0,rs=2 |
| 0.95 | auto | 2,858 | 7,342 | 0.9901 +/- 0.0012 | 8192 | multi_cta | 3.860 | noisy(102.5%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.95 | auto_stock | 7,311 | 7,359 | 0.9555 +/- 0.0026 | 128 | single_cta | 1.485 | noisy(69.4%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.75x** (range 0.75x..0.78x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 6,273 | 6,394 | 0.9902 +/- 0.0012 | 8192 | multi_cta | 1.290 | noisy(12.0%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 8,150 | 9,597 | 0.9948 +/- 0.0011 | 512 | single_cta | 1.265 | noisy(3.3%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 8,601 | 8,720 | 0.9980 +/- 0.0004 | 32768 | multi_cta | 1.222 | noisy(17.0%) | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 2,858 | 2,871 | 0.9901 +/- 0.0012 | 8192 | multi_cta | 3.860 | noisy(102.5%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9830 +/- 0.0016 | 256 | single_cta | 1.676 | noisy(77.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.37x** (range 1.37x..1.83x) | - | - | - | - | - | - | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 22,559 | 22,559 | 0.9039 +/- 0.0014 | 10321 | multi_cta | 0.355 | - | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 21,154 | 21,154 | 0.9089 +/- 0.0013 | 31524 | multi_cta | 0.379 | noisy(11.4%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 18,597 | 18,597 | 0.9110 +/- 0.0010 | 8192 | multi_cta | 0.430 | noisy(7.3%) | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | auto | 20,307 | 20,307 | 0.9031 +/- 0.0014 | 10321 | multi_cta | 0.394 | - | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 20,074 | 20,074 | 0.9095 +/- 0.0013 | 32 | multi_cta | 0.399 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.82x** (range 0.77x..0.82x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 20,779 | 20,888 | 0.9535 +/- 0.0010 | 13004 | multi_cta | 0.385 | - | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 18,537 | 19,044 | 0.9596 +/- 0.0009 | 128 | multi_cta | 0.432 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 15,364 | 16,313 | 0.9662 +/- 0.0006 | 13004 | multi_cta | 0.521 | - | itopk=13004,sw=1,it=0,rs=2 |
| 0.95 | auto | 18,856 | 18,957 | 0.9535 +/- 0.0009 | 13004 | multi_cta | 0.424 | - | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 18,189 | 18,565 | 0.9601 +/- 0.0009 | 128 | multi_cta | 0.440 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.74x** (range 0.74x..0.74x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 8,636 | 8,990 | 0.9904 +/- 0.0004 | 8192 | multi_cta | 0.926 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 11,050 | 13,711 | 0.9953 +/- 0.0004 | 512 | multi_cta | 0.724 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 10,143 | 10,992 | 0.9976 +/- 0.0002 | 32768 | multi_cta | 0.789 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 8,285 | 8,338 | 0.9902 +/- 0.0004 | 8192 | multi_cta | 0.966 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9854 +/- 0.0006 | 256 | multi_cta | 0.517 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.17x** (range 1.16x..1.17x) | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 40,042 | 40,042 | 0.9066 +/- 0.0016 | 10321 | multi_cta | 12.520 | noisy(9.2%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 39,849 | 39,849 | 0.9122 +/- 0.0015 | 31524 | multi_cta | 12.837 | noisy(30.8%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,438 | 22,438 | 0.9116 +/- 0.0011 | 8192 | multi_cta | 22.608 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | auto | 41,626 | 41,626 | 0.9066 +/- 0.0016 | 10321 | multi_cta | 12.610 | noisy(27.4%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 40,302 | 40,302 | 0.9120 +/- 0.0015 | 32 | multi_cta | 12.869 | noisy(20.5%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.56x** (range 0.54x..0.60x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 32,711 | 33,480 | 0.9548 +/- 0.0011 | 13004 | multi_cta | 15.943 | noisy(26.0%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 30,699 | 33,096 | 0.9612 +/- 0.0010 | 128 | multi_cta | 17.302 | noisy(20.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 17,479 | 18,182 | 0.9647 +/- 0.0007 | 13004 | multi_cta | 32.008 | noisy(22.0%) | itopk=13004,sw=1,it=64,rs=2 |
| 0.95 | auto | 32,460 | 33,390 | 0.9549 +/- 0.0011 | 13004 | multi_cta | 16.012 | noisy(27.8%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 31,293 | 33,328 | 0.9611 +/- 0.0010 | 128 | multi_cta | 16.677 | noisy(30.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.53x** (range 0.40x..0.65x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 18,094 | 18,842 | 0.9909 +/- 0.0005 | 8192 | multi_cta | 28.671 | noisy(26.0%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 17,286 | 21,996 | 0.9954 +/- 0.0004 | 512 | multi_cta | 31.026 | noisy(17.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 13,117 | 14,123 | 0.9976 +/- 0.0002 | 32768 | multi_cta | 46.416 | noisy(21.2%) | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 18,136 | 18,503 | 0.9909 +/- 0.0005 | 8192 | multi_cta | 28.603 | noisy(25.6%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9858 +/- 0.0007 | 256 | multi_cta | 20.852 | noisy(19.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.72x** (range 0.50x..0.80x) | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 41,251 | 41,251 | 0.9062 +/- 0.0017 | 10321 | multi_cta | 12.520 | - | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 40,325 | 40,325 | 0.9121 +/- 0.0016 | 31524 | multi_cta | 12.900 | noisy(20.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,684 | 22,684 | 0.9116 +/- 0.0012 | 8192 | multi_cta | 22.608 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | auto | 41,626 | 41,626 | 0.9067 +/- 0.0017 | 10321 | multi_cta | 12.610 | noisy(14.4%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 40,302 | 40,302 | 0.9119 +/- 0.0017 | 32 | multi_cta | 12.869 | noisy(9.2%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.55x** (range 0.54x..0.57x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 32,711 | 33,501 | 0.9549 +/- 0.0012 | 13004 | multi_cta | 15.943 | noisy(17.6%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 30,699 | 33,115 | 0.9613 +/- 0.0011 | 128 | multi_cta | 17.302 | noisy(13.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 17,479 | 18,182 | 0.9647 +/- 0.0008 | 13004 | multi_cta | 32.008 | noisy(11.2%) | itopk=13004,sw=1,it=64,rs=2 |
| 0.95 | auto | 32,460 | 33,394 | 0.9549 +/- 0.0012 | 13004 | multi_cta | 16.012 | noisy(14.6%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 31,293 | 33,344 | 0.9612 +/- 0.0011 | 128 | multi_cta | 16.677 | noisy(13.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.53x** (range 0.45x..0.60x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 18,094 | 18,843 | 0.9909 +/- 0.0005 | 8192 | multi_cta | 28.671 | noisy(16.2%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 17,286 | 21,945 | 0.9954 +/- 0.0005 | 512 | multi_cta | 31.026 | noisy(9.1%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 13,117 | 14,123 | 0.9976 +/- 0.0002 | 32768 | multi_cta | 46.420 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 18,136 | 18,488 | 0.9909 +/- 0.0005 | 8192 | multi_cta | 28.603 | noisy(14.5%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9858 +/- 0.0007 | 256 | multi_cta | 20.852 | noisy(13.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.72x** (range 0.62x..0.73x) | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 52,273 | 52,273 | 0.9069 +/- 0.0013 | 10321 | multi_cta | 194.389 | tie,noisy(20.8%) | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 11,935 | 36,244 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | noisy(11.9%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,413 | 22,413 | 0.9095 +/- 0.0010 | 8192 | multi_cta | 365.516 | tie | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | auto | 42,485 | 42,485 | 0.9076 +/- 0.0013 | 10321 | multi_cta | 192.825 | - | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | noisy(21.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.43x** (range 0.43x..0.53x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 40,920 | 42,170 | 0.9552 +/- 0.0009 | 13004 | multi_cta | 248.631 | noisy(20.8%) | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 11,935 | 23,880 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | noisy(11.9%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 17,626 | 18,197 | 0.9658 +/- 0.0006 | 13004 | multi_cta | 515.572 | noisy(10.2%) | itopk=13004,sw=1,it=64,rs=2 |
| 0.95 | auto | 33,086 | 34,152 | 0.9554 +/- 0.0009 | 13004 | multi_cta | 247.604 | - | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | noisy(21.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.43x** (range 0.39x..0.54x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 23,018 | 23,907 | 0.9910 +/- 0.0004 | 8192 | multi_cta | 441.944 | noisy(21.0%) | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 11,935 | 13,989 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | noisy(11.9%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 13,692 | 13,694 | 0.9972 +/- 0.0002 | 32768 | multi_cta | 739.490 | noisy(20.4%) | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 18,695 | 19,132 | 0.9911 +/- 0.0004 | 8192 | multi_cta | 440.311 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | noisy(21.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.59x** (range 0.48x..0.74x) | - | - | - | - | - | - | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 52,273 | 52,273 | 0.9070 +/- 0.0013 | 10321 | multi_cta | 194.389 | tie | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 11,935 | 36,246 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,413 | 22,413 | 0.9095 +/- 0.0010 | 8192 | multi_cta | 365.516 | tie | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | auto | 42,485 | 42,485 | 0.9071 +/- 0.0013 | 10321 | multi_cta | 192.825 | - | itopk=10321,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.43x** (range 0.43x..0.43x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 40,920 | 42,164 | 0.9552 +/- 0.0009 | 13004 | multi_cta | 248.631 | - | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 11,935 | 23,883 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 17,626 | 18,197 | 0.9658 +/- 0.0006 | 13004 | multi_cta | 515.572 | - | itopk=13004,sw=1,it=64,rs=2 |
| 0.95 | auto | 33,086 | 34,137 | 0.9554 +/- 0.0009 | 13004 | multi_cta | 247.604 | - | itopk=13004,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.43x** (range 0.43x..0.43x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 23,018 | 23,863 | 0.9910 +/- 0.0004 | 8192 | multi_cta | 441.944 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | 11,935 | 13,992 | 0.9983 +/- 0.0002 | 1024 | multi_cta | 774.282 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 13,692 | 13,694 | 0.9972 +/- 0.0002 | 32768 | multi_cta | 739.490 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | auto | 18,695 | 19,136 | 0.9911 +/- 0.0004 | 8192 | multi_cta | 440.311 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.0519 +/- 0.0008 | 256 | multi_cta | 18.252 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.59x** (range 0.59x..0.59x) | - | - | - | - | - | - | - |
