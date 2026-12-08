# deep10M-f16 / u50 (`cagra_d64`, k=10, run=`deep10M_core_d64`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.5, actual=0.50034, source=`seed=1005`)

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
| 0.90 | scoreall | 41,041 | 41,041 | 0.9259 +/- 0.0037 | 64 | single_cta | 0.197 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 29,025 | 29,025 | 0.9882 +/- 0.0013 | 256 | single_cta | 0.280 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 21,797 | 21,797 | 0.9823 +/- 0.0017 | 256 | multi_cta | 0.372 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 20,583 | 20,583 | 0.9824 +/- 0.0016 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 20,599 | 20,599 | 0.9813 +/- 0.0017 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 20,442 | 20,442 | 0.9817 +/- 0.0017 | 256 | single_cta | 0.398 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.53x** (range 0.53x..0.53x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 30,051 | 32,379 | 0.9652 +/- 0.0024 | 161 | multi_cta | 0.269 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 29,025 | 29,025 | 0.9882 +/- 0.0013 | 256 | single_cta | 0.280 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 21,797 | 21,797 | 0.9823 +/- 0.0017 | 256 | multi_cta | 0.372 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 20,583 | 20,583 | 0.9824 +/- 0.0016 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 20,599 | 20,599 | 0.9813 +/- 0.0017 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 20,442 | 20,442 | 0.9817 +/- 0.0017 | 256 | single_cta | 0.398 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.73x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 29,450 | 29,507 | 0.9926 +/- 0.0010 | 512 | multi_cta | 0.277 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 27,314 | 28,647 | 0.9964 +/- 0.0007 | 512 | single_cta | 0.298 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 21,412 | 21,549 | 0.9943 +/- 0.0009 | 512 | multi_cta | 0.379 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 20,220 | 20,352 | 0.9944 +/- 0.0009 | 512 | multi_cta | 0.402 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 12,704 | 14,551 | 0.9941 +/- 0.0009 | 512 | multi_cta | 1.017 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 12,771 | 15,237 | 0.9939 +/- 0.0009 | 512 | single_cta | 1.015 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.73x) | - | - | - | - | - | tie | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 49,020 | 49,020 | 0.9281 +/- 0.0035 | 32 | single_cta | 0.165 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 29,025 | 29,025 | 0.9882 +/- 0.0013 | 256 | single_cta | 0.280 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 21,797 | 21,797 | 0.9823 +/- 0.0017 | 256 | multi_cta | 0.372 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 20,583 | 20,583 | 0.9824 +/- 0.0016 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 20,599 | 20,599 | 0.9813 +/- 0.0017 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 20,442 | 20,442 | 0.9817 +/- 0.0017 | 256 | single_cta | 0.398 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.44x** (range 0.44x..0.45x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 41,133 | 42,150 | 0.9583 +/- 0.0026 | 51 | single_cta | 0.197 | noisy(4.0%) | itopk=51,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 29,025 | 29,025 | 0.9882 +/- 0.0013 | 256 | single_cta | 0.280 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 21,797 | 21,797 | 0.9823 +/- 0.0017 | 256 | multi_cta | 0.372 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 20,583 | 20,583 | 0.9824 +/- 0.0016 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 20,599 | 20,599 | 0.9813 +/- 0.0017 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 20,442 | 20,442 | 0.9817 +/- 0.0017 | 256 | single_cta | 0.398 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.53x** (range 0.52x..0.54x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 29,450 | 29,507 | 0.9926 +/- 0.0010 | 512 | multi_cta | 0.277 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 27,314 | 28,647 | 0.9964 +/- 0.0007 | 512 | single_cta | 0.298 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 21,412 | 21,549 | 0.9943 +/- 0.0009 | 512 | multi_cta | 0.379 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 20,220 | 20,352 | 0.9944 +/- 0.0009 | 512 | multi_cta | 0.402 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 18,369 | 18,442 | 0.9903 +/- 0.0012 | 128 | multi_cta | 0.438 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 18,281 | 18,395 | 0.9905 +/- 0.0012 | 128 | single_cta | 0.442 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.73x) | - | - | - | - | - | tie | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 53,558 | 53,558 | 0.9281 +/- 0.0012 | 32 | single_cta | 0.149 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 31,044 | 31,044 | 0.9856 +/- 0.0005 | 256 | multi_cta | 0.258 | noisy(20.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,591 | 22,591 | 0.9822 +/- 0.0006 | 256 | multi_cta | 0.354 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 21,616 | 21,616 | 0.9814 +/- 0.0006 | 256 | multi_cta | 0.370 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 21,585 | 21,585 | 0.9812 +/- 0.0006 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 21,575 | 21,575 | 0.9812 +/- 0.0006 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.42x** (range 0.42x..0.42x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 45,532 | 47,617 | 0.9583 +/- 0.0009 | 51 | single_cta | 0.176 | - | itopk=51,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 31,044 | 31,044 | 0.9856 +/- 0.0005 | 256 | multi_cta | 0.258 | noisy(20.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 22,591 | 22,591 | 0.9822 +/- 0.0006 | 256 | multi_cta | 0.354 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 21,616 | 21,616 | 0.9814 +/- 0.0006 | 256 | multi_cta | 0.370 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 21,585 | 21,585 | 0.9812 +/- 0.0006 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 21,575 | 21,575 | 0.9812 +/- 0.0006 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.50x** (range 0.50x..0.50x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 30,799 | 30,978 | 0.9926 +/- 0.0004 | 512 | multi_cta | 0.260 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 27,424 | 30,137 | 0.9962 +/- 0.0002 | 1023 | multi_cta | 0.292 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 21,778 | 22,048 | 0.9939 +/- 0.0003 | 512 | multi_cta | 0.367 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 20,810 | 21,079 | 0.9943 +/- 0.0003 | 512 | multi_cta | 0.384 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 20,615 | 20,893 | 0.9938 +/- 0.0003 | 512 | multi_cta | 0.388 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 20,672 | 20,948 | 0.9939 +/- 0.0003 | 512 | multi_cta | 0.387 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.71x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,322,400 | 1,322,400 | 0.9259 +/- 0.0016 | 64 | single_cta | 0.406 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 519,821 | 1,070,371 | 0.9884 +/- 0.0006 | 512 | multi_cta | 1.037 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 309,110 | 309,110 | 0.9819 +/- 0.0008 | 256 | multi_cta | 1.700 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 294,702 | 294,702 | 0.9819 +/- 0.0007 | 256 | multi_cta | 1.798 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 320,899 | 320,899 | 0.9812 +/- 0.0008 | 256 | multi_cta | 1.696 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 263,512 | 263,512 | 0.9959 +/- 0.0003 | 512 | multi_cta | 2.396 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.23x** (range 0.23x..0.23x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 869,860 | 1,029,872 | 0.9655 +/- 0.0011 | 161 | multi_cta | 0.609 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 519,821 | 758,984 | 0.9884 +/- 0.0006 | 512 | multi_cta | 1.037 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 309,110 | 309,110 | 0.9819 +/- 0.0008 | 256 | multi_cta | 1.700 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 294,702 | 294,702 | 0.9819 +/- 0.0007 | 256 | multi_cta | 1.798 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 320,899 | 320,899 | 0.9812 +/- 0.0008 | 256 | multi_cta | 1.696 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 263,512 | 263,512 | 0.9959 +/- 0.0003 | 512 | multi_cta | 2.396 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.36x** (range 0.36x..0.36x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 430,021 | 470,235 | 0.9925 +/- 0.0004 | 512 | multi_cta | 1.233 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 384,822 | 492,359 | 0.9963 +/- 0.0003 | 1023 | multi_cta | 1.384 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 240,888 | 269,468 | 0.9958 +/- 0.0003 | 512 | multi_cta | 2.182 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 246,657 | 266,773 | 0.9958 +/- 0.0003 | 512 | multi_cta | 2.210 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 256,366 | 280,681 | 0.9957 +/- 0.0003 | 512 | multi_cta | 2.443 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 263,512 | 263,512 | 0.9959 +/- 0.0003 | 512 | multi_cta | 2.396 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.56x** (range 0.56x..0.56x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.57x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,322,400 | 1,322,400 | 0.9259 +/- 0.0016 | 64 | single_cta | 0.406 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 691,334 | 1,063,292 | 0.9558 +/- 0.0012 | 64 | multi_cta | 0.987 | noisy(89.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 583,863 | 583,863 | 0.9467 +/- 0.0013 | 32 | multi_cta | 0.918 | - | itopk=32,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 564,211 | 564,211 | 0.9471 +/- 0.0013 | 32 | multi_cta | 0.942 | noisy(4.7%) | itopk=32,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 537,154 | 537,154 | 0.9469 +/- 0.0013 | 32 | multi_cta | 1.310 | noisy(33.0%) | itopk=32,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 442,419 | 442,419 | 0.9904 +/- 0.0005 | 128 | multi_cta | 1.198 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.44x** (range 0.44x..0.45x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 869,860 | 1,029,872 | 0.9655 +/- 0.0011 | 161 | multi_cta | 0.609 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 691,334 | 729,850 | 0.9558 +/- 0.0012 | 64 | multi_cta | 0.987 | noisy(89.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 428,599 | 572,236 | 0.9904 +/- 0.0005 | 128 | multi_cta | 1.425 | noisy(9.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 440,140 | 556,029 | 0.9905 +/- 0.0005 | 128 | multi_cta | 1.221 | noisy(4.7%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 447,896 | 530,746 | 0.9904 +/- 0.0005 | 128 | multi_cta | 1.209 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 442,419 | 442,419 | 0.9904 +/- 0.0005 | 128 | multi_cta | 1.198 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.49x** (range 0.47x..0.52x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.51x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 430,021 | 435,189 | 0.9925 +/- 0.0004 | 512 | multi_cta | 1.233 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 384,822 | 492,359 | 0.9963 +/- 0.0003 | 1023 | multi_cta | 1.384 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 428,599 | 429,939 | 0.9904 +/- 0.0005 | 128 | multi_cta | 1.425 | tie,noisy(9.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 440,140 | 441,473 | 0.9905 +/- 0.0005 | 128 | multi_cta | 1.221 | tie,noisy(4.7%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 447,896 | 448,757 | 0.9904 +/- 0.0005 | 128 | multi_cta | 1.209 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 442,419 | 442,419 | 0.9904 +/- 0.0005 | 128 | multi_cta | 1.198 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.00x** (range 0.95x..1.04x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.02x** | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,701,569 | 3,701,569 | 0.9259 +/- 0.0013 | 64 | single_cta | 2.552 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 1,489,022 | 2,517,581 | 0.9497 +/- 0.0010 | 64 | multi_cta | 0.764 | noisy(74.1%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,199,625 | 1,199,625 | 0.9545 +/- 0.0010 | 32 | multi_cta | 0.854 | - | itopk=32,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,204,113 | 1,204,113 | 0.9545 +/- 0.0010 | 32 | multi_cta | 0.850 | - | itopk=32,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,164,494 | 1,164,494 | 0.9543 +/- 0.0010 | 32 | multi_cta | 0.879 | - | itopk=32,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 636,325 | 636,325 | 0.9887 +/- 0.0005 | 256 | multi_cta | 13.139 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.32x** (range 0.32x..0.32x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.33x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 2,113,814 | 2,150,138 | 0.9583 +/- 0.0009 | 51 | single_cta | 0.484 | - | itopk=51,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 766,399 | 1,483,242 | 0.9859 +/- 0.0005 | 256 | multi_cta | 1.369 | noisy(68.4%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,199,625 | 1,199,625 | 0.9545 +/- 0.0010 | 32 | multi_cta | 0.854 | - | itopk=32,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,204,113 | 1,204,113 | 0.9545 +/- 0.0010 | 32 | multi_cta | 0.850 | - | itopk=32,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,164,494 | 1,164,494 | 0.9543 +/- 0.0010 | 32 | multi_cta | 0.879 | - | itopk=32,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 636,325 | 636,325 | 0.9887 +/- 0.0005 | 256 | multi_cta | 13.139 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.57x** (range 0.57x..0.57x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.57x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 812,997 | 1,039,094 | 0.9942 +/- 0.0003 | 256 | multi_cta | 1.260 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 234,950 | 543,567 | 0.9967 +/- 0.0003 | 1023 | multi_cta | 35.516 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 645,283 | 680,401 | 0.9924 +/- 0.0004 | 128 | multi_cta | 1.588 | tie,noisy(4.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 615,679 | 652,009 | 0.9923 +/- 0.0004 | 128 | multi_cta | 1.664 | tie,noisy(4.7%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 651,938 | 657,466 | 0.9923 +/- 0.0004 | 128 | multi_cta | 1.571 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 635,962 | 636,197 | 0.9923 +/- 0.0004 | 128 | multi_cta | 1.611 | noisy(5.1%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.79x** (range 0.77x..0.81x) | - | - | - | - | - | tie | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,701,569 | 3,701,569 | 0.9259 +/- 0.0013 | 64 | single_cta | 2.552 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 1,844,663 | 2,741,756 | 0.9497 +/- 0.0010 | 64 | multi_cta | 4.728 | noisy(50.7%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,735,590 | 1,735,590 | 0.9546 +/- 0.0010 | 32 | multi_cta | 4.921 | noisy(3.8%) | itopk=32,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,697,066 | 1,697,066 | 0.9545 +/- 0.0010 | 32 | multi_cta | 4.956 | - | itopk=32,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,755,127 | 1,755,127 | 0.9545 +/- 0.0010 | 32 | multi_cta | 5.074 | noisy(5.8%) | itopk=32,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 704,086 | 704,086 | 0.9923 +/- 0.0004 | 128 | multi_cta | 11.888 | noisy(5.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.47x** (range 0.46x..0.48x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 2,595,609 | 2,719,459 | 0.9583 +/- 0.0009 | 51 | single_cta | 3.493 | - | itopk=51,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 954,561 | 1,837,544 | 0.9859 +/- 0.0005 | 256 | multi_cta | 9.102 | noisy(34.3%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,735,590 | 1,735,590 | 0.9546 +/- 0.0010 | 32 | multi_cta | 4.921 | noisy(3.8%) | itopk=32,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,697,066 | 1,697,066 | 0.9545 +/- 0.0010 | 32 | multi_cta | 4.956 | - | itopk=32,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,755,127 | 1,755,127 | 0.9545 +/- 0.0010 | 32 | multi_cta | 5.074 | noisy(5.8%) | itopk=32,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 704,086 | 704,086 | 0.9923 +/- 0.0004 | 128 | multi_cta | 11.888 | noisy(5.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.67x** (range 0.65x..0.69x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 936,781 | 1,041,357 | 0.9943 +/- 0.0003 | 256 | multi_cta | 8.933 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 234,950 | 543,567 | 0.9967 +/- 0.0003 | 1023 | multi_cta | 35.516 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 691,773 | 735,974 | 0.9924 +/- 0.0004 | 128 | multi_cta | 12.095 | tie,noisy(5.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 657,369 | 700,635 | 0.9923 +/- 0.0004 | 128 | multi_cta | 12.707 | tie,noisy(5.9%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 723,906 | 764,046 | 0.9923 +/- 0.0004 | 128 | multi_cta | 11.660 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 704,086 | 704,086 | 0.9923 +/- 0.0004 | 128 | multi_cta | 11.888 | noisy(5.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.74x** (range 0.71x..0.77x) | - | - | - | - | - | tie | - |
