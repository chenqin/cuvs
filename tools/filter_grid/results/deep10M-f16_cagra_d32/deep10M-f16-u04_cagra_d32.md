# deep10M-f16 / u04 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.04, actual=0.03990, source=`seed=1003`)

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
| 0.90 | scoreall | 4,338 | 4,338 | 0.9520 +/- 0.0014 | 512 | multi_cta | 0.231 | noisy(198.7%) | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,312 | 4,312 | 0.9247 +/- 0.0018 | 32 | single_cta | 0.262 | noisy(217.4%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,412 | 3,412 | 0.9779 +/- 0.0010 | 256 | multi_cta | 0.293 | noisy(200.5%) | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 3,424 | 3,424 | 0.9863 +/- 0.0008 | 256 | multi_cta | 0.292 | noisy(186.2%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 3,905 | 3,992 | 0.9351 +/- 0.0017 | 406 | multi_cta | 0.258 | noisy(165.6%) | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,914 | 3,914 | 0.9565 +/- 0.0014 | 64 | single_cta | 0.257 | noisy(165.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.79x** (range 0.11x..5.54x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.79x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,338 | 4,338 | 0.9520 +/- 0.0014 | 512 | multi_cta | 0.231 | noisy(198.7%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 4,297 | 4,300 | 0.9565 +/- 0.0014 | 64 | single_cta | 0.263 | noisy(215.8%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,412 | 3,412 | 0.9779 +/- 0.0010 | 256 | multi_cta | 0.293 | noisy(200.5%) | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 3,424 | 3,424 | 0.9863 +/- 0.0008 | 256 | multi_cta | 0.292 | noisy(186.2%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,798 | 3,861 | 0.9708 +/- 0.0011 | 645 | multi_cta | 0.264 | noisy(165.6%) | itopk=645,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,914 | 3,914 | 0.9565 +/- 0.0014 | 64 | single_cta | 0.257 | noisy(165.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.79x** (range 0.11x..5.54x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.79x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,604 | 3,743 | 0.9969 +/- 0.0003 | 2048 | multi_cta | 0.278 | noisy(183.6%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 3,879 | 3,921 | 0.9937 +/- 0.0005 | 256 | single_cta | 0.287 | noisy(200.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 3,335 | 3,349 | 0.9928 +/- 0.0006 | 512 | multi_cta | 0.300 | noisy(187.6%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 3,346 | 3,382 | 0.9957 +/- 0.0004 | 512 | multi_cta | 0.299 | tie,noisy(160.9%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9865 +/- 0.0007 | 1024 | multi_cta | 0.286 | noisy(127.6%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,561 | 3,597 | 0.9938 +/- 0.0005 | 256 | single_cta | 0.283 | noisy(102.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.93x** (range 0.16x..5.56x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.93x** | - | - | - | - | - | - | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 29,598 | 29,598 | 0.9177 +/- 0.0034 | 323 | multi_cta | 0.275 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 25,660 | 25,660 | 0.9269 +/- 0.0032 | 32 | single_cta | 0.317 | noisy(25.3%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 24,032 | 24,032 | 0.9778 +/- 0.0018 | 256 | multi_cta | 0.336 | noisy(17.3%) | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 23,740 | 23,740 | 0.9957 +/- 0.0007 | 512 | multi_cta | 0.342 | noisy(42.6%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 26,437 | 26,937 | 0.9368 +/- 0.0029 | 406 | multi_cta | 0.309 | noisy(36.2%) | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 26,760 | 26,760 | 0.9572 +/- 0.0024 | 64 | single_cta | 0.307 | noisy(35.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.81x** (range 0.68x..0.82x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 29,559 | 29,562 | 0.9529 +/- 0.0025 | 512 | multi_cta | 0.278 | noisy(40.3%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 25,567 | 25,589 | 0.9572 +/- 0.0024 | 64 | single_cta | 0.329 | noisy(32.1%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 24,032 | 24,032 | 0.9778 +/- 0.0018 | 256 | multi_cta | 0.336 | noisy(17.3%) | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 23,740 | 23,740 | 0.9957 +/- 0.0007 | 512 | multi_cta | 0.342 | noisy(42.6%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 25,657 | 26,137 | 0.9712 +/- 0.0019 | 645 | multi_cta | 0.319 | noisy(35.4%) | itopk=645,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 26,760 | 26,760 | 0.9572 +/- 0.0024 | 64 | single_cta | 0.307 | noisy(35.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.81x** (range 0.68x..1.26x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 20,653 | 22,015 | 0.9969 +/- 0.0006 | 2048 | multi_cta | 0.562 | noisy(60.4%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 21,820 | 22,203 | 0.9937 +/- 0.0008 | 256 | single_cta | 0.527 | noisy(68.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 20,022 | 20,800 | 0.9929 +/- 0.0010 | 512 | multi_cta | 0.587 | noisy(19.8%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 23,740 | 23,740 | 0.9957 +/- 0.0007 | 512 | multi_cta | 0.342 | tie,noisy(42.6%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9867 +/- 0.0013 | 1024 | multi_cta | 0.337 | noisy(66.7%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 24,025 | 24,304 | 0.9937 +/- 0.0008 | 256 | single_cta | 0.336 | noisy(79.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.97x** (range 0.88x..2.09x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.15x** | - | - | - | - | - | - | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 31,731 | 31,731 | 0.9512 +/- 0.0009 | 512 | multi_cta | 0.252 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 30,229 | 30,229 | 0.9563 +/- 0.0009 | 1604 | multi_cta | 0.265 | noisy(17.4%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 25,364 | 25,364 | 0.9781 +/- 0.0006 | 256 | multi_cta | 0.315 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 25,496 | 25,496 | 0.9863 +/- 0.0005 | 256 | multi_cta | 0.314 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 28,888 | 29,307 | 0.9339 +/- 0.0011 | 406 | multi_cta | 0.277 | - | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 29,057 | 29,057 | 0.9563 +/- 0.0009 | 64 | multi_cta | 0.275 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.80x** (range 0.80x..0.80x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.80x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 31,731 | 31,731 | 0.9512 +/- 0.0009 | 512 | multi_cta | 0.252 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 30,229 | 30,229 | 0.9563 +/- 0.0009 | 1604 | multi_cta | 0.265 | noisy(17.4%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 25,364 | 25,364 | 0.9781 +/- 0.0006 | 256 | multi_cta | 0.315 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 25,496 | 25,496 | 0.9863 +/- 0.0005 | 256 | multi_cta | 0.314 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 28,059 | 28,521 | 0.9703 +/- 0.0007 | 645 | multi_cta | 0.285 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 29,057 | 29,057 | 0.9563 +/- 0.0009 | 64 | multi_cta | 0.275 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.80x** (range 0.80x..0.80x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.80x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 26,021 | 26,934 | 0.9968 +/- 0.0002 | 2048 | multi_cta | 0.307 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 26,755 | 27,106 | 0.9938 +/- 0.0003 | 6416 | multi_cta | 0.300 | noisy(9.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 25,014 | 25,086 | 0.9931 +/- 0.0003 | 512 | multi_cta | 0.320 | noisy(12.0%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 25,066 | 25,229 | 0.9957 +/- 0.0003 | 512 | multi_cta | 0.319 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9864 +/- 0.0005 | 1024 | multi_cta | 0.315 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 25,741 | 26,075 | 0.9938 +/- 0.0003 | 256 | multi_cta | 0.311 | noisy(3.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.96x** (range 0.85x..0.96x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.96x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 241,821 | 241,821 | 0.9142 +/- 0.0012 | 323 | multi_cta | 0.265 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 228,701 | 228,701 | 0.9239 +/- 0.0011 | 802 | multi_cta | 0.281 | noisy(12.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 198,937 | 198,937 | 0.9775 +/- 0.0007 | 256 | multi_cta | 0.322 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 198,042 | 198,042 | 0.9859 +/- 0.0005 | 256 | multi_cta | 0.323 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 216,213 | 220,902 | 0.9339 +/- 0.0011 | 406 | multi_cta | 0.296 | - | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 217,931 | 217,931 | 0.9239 +/- 0.0011 | 32 | multi_cta | 0.294 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.82x** (range 0.82x..0.83x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 240,061 | 240,085 | 0.9505 +/- 0.0009 | 512 | multi_cta | 0.267 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 223,870 | 224,804 | 0.9562 +/- 0.0009 | 1604 | multi_cta | 0.287 | noisy(19.9%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 198,937 | 198,937 | 0.9775 +/- 0.0007 | 256 | multi_cta | 0.322 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 198,042 | 198,042 | 0.9859 +/- 0.0005 | 256 | multi_cta | 0.323 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 182,265 | 201,152 | 0.9702 +/- 0.0007 | 645 | multi_cta | 0.351 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 214,288 | 214,984 | 0.9562 +/- 0.0009 | 64 | multi_cta | 0.299 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.83x** (range 0.82x..0.83x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 129,422 | 159,945 | 0.9966 +/- 0.0002 | 2048 | multi_cta | 0.495 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 166,588 | 167,251 | 0.9935 +/- 0.0003 | 6416 | multi_cta | 0.385 | noisy(9.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 185,662 | 188,098 | 0.9928 +/- 0.0003 | 512 | multi_cta | 0.345 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 185,579 | 192,559 | 0.9959 +/- 0.0002 | 512 | multi_cta | 0.345 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9864 +/- 0.0005 | 1024 | multi_cta | 0.390 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 161,325 | 166,365 | 0.9936 +/- 0.0003 | 256 | multi_cta | 0.397 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.43x** (range 1.43x..1.44x) | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 565,845 | 565,845 | 0.9153 +/- 0.0015 | 323 | multi_cta | 0.936 | noisy(5.1%) | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 519,684 | 519,684 | 0.9250 +/- 0.0014 | 802 | multi_cta | 1.037 | noisy(8.3%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 541,386 | 768,972 | 0.9443 +/- 0.0014 | 102 | multi_cta | 0.982 | noisy(7.0%) | itopk=102,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 357,530 | 578,872 | 0.9498 +/- 0.0013 | 64 | single_cta | 2.260 | noisy(49.4%) | itopk=64,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 502,728 | 582,068 | 0.9344 +/- 0.0013 | 406 | multi_cta | 1.181 | noisy(19.9%) | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 540,713 | 540,713 | 0.9249 +/- 0.0014 | 32 | multi_cta | 1.016 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.96x** (range 0.94x..1.06x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 436,479 | 440,186 | 0.9510 +/- 0.0012 | 512 | multi_cta | 1.225 | noisy(8.0%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 410,360 | 433,193 | 0.9566 +/- 0.0011 | 1604 | multi_cta | 1.391 | noisy(37.0%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 438,278 | 514,870 | 0.9665 +/- 0.0010 | 161 | multi_cta | 1.210 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 354,573 | 357,517 | 0.9858 +/- 0.0006 | 256 | multi_cta | 1.514 | noisy(5.7%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 441,597 | 476,312 | 0.9705 +/- 0.0009 | 645 | multi_cta | 1.231 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 413,955 | 440,375 | 0.9566 +/- 0.0011 | 64 | multi_cta | 1.317 | noisy(3.6%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.00x** (range 1.00x..1.10x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 166,316 | 253,126 | 0.9966 +/- 0.0003 | 2048 | multi_cta | 3.119 | noisy(6.1%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 228,745 | 265,219 | 0.9935 +/- 0.0004 | 6416 | multi_cta | 2.454 | noisy(7.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 316,631 | 323,388 | 0.9929 +/- 0.0004 | 512 | multi_cta | 1.713 | noisy(6.3%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 310,613 | 335,984 | 0.9958 +/- 0.0003 | 512 | multi_cta | 1.709 | tie,noisy(3.9%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9864 +/- 0.0006 | 1024 | multi_cta | 1.831 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 230,935 | 248,286 | 0.9935 +/- 0.0004 | 256 | multi_cta | 2.424 | noisy(8.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.90x** (range 1.83x..2.07x) | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 946,855 | 946,855 | 0.9186 +/- 0.0012 | 323 | multi_cta | 1.081 | noisy(6.2%) | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 451,623 | 563,691 | 0.9369 +/- 0.0011 | 6416 | multi_cta | 2.267 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,353,198 | 1,670,825 | 0.9430 +/- 0.0011 | 102 | multi_cta | 0.757 | - | itopk=102,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,271,161 | 1,905,683 | 0.9496 +/- 0.0010 | 64 | single_cta | 0.806 | - | itopk=64,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 828,050 | 1,002,098 | 0.9367 +/- 0.0010 | 406 | multi_cta | 1.237 | noisy(5.5%) | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 449,412 | 563,903 | 0.9369 +/- 0.0011 | 256 | multi_cta | 2.279 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.43x** (range 1.43x..1.52x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 735,681 | 762,063 | 0.9528 +/- 0.0009 | 512 | multi_cta | 1.392 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.9369 +/- 0.0011 | 6416 | multi_cta | 2.267 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 981,755 | 1,242,151 | 0.9664 +/- 0.0008 | 161 | multi_cta | 1.043 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 701,182 | 1,265,653 | 0.9867 +/- 0.0005 | 256 | multi_cta | 1.460 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 564,623 | 724,302 | 0.9704 +/- 0.0007 | 645 | multi_cta | 1.814 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 183,148 | 368,044 | 0.9798 +/- 0.0006 | 512 | multi_cta | 5.591 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.33x** (range 1.32x..1.34x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 259,393 | 320,804 | 0.9937 +/- 0.0003 | 512 | multi_cta | 3.948 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.9369 +/- 0.0011 | 6416 | multi_cta | 2.267 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 444,247 | 500,253 | 0.9928 +/- 0.0003 | 512 | multi_cta | 2.305 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 388,446 | 586,071 | 0.9957 +/- 0.0003 | 512 | multi_cta | 2.636 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9867 +/- 0.0005 | 1024 | multi_cta | 2.747 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9798 +/- 0.0006 | 512 | multi_cta | 5.591 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.71x** (range 1.71x..1.71x) | - | - | - | - | - | tie | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,089,260 | 1,105,933 | 0.9186 +/- 0.0012 | 323 | multi_cta | 7.745 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 591,934 | 731,652 | 0.9369 +/- 0.0011 | 6416 | multi_cta | 15.410 | noisy(8.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,512,506 | 2,131,321 | 0.9429 +/- 0.0011 | 102 | multi_cta | 5.630 | - | itopk=102,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,654,879 | 2,572,884 | 0.9496 +/- 0.0010 | 64 | single_cta | 5.923 | noisy(10.9%) | itopk=64,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 925,333 | 1,167,393 | 0.9368 +/- 0.0010 | 406 | multi_cta | 8.989 | noisy(7.7%) | itopk=406,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 610,982 | 759,889 | 0.9369 +/- 0.0011 | 256 | multi_cta | 15.842 | noisy(9.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.39x** (range 1.36x..1.41x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.52x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 816,628 | 863,964 | 0.9527 +/- 0.0009 | 512 | multi_cta | 10.306 | noisy(17.2%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.9369 +/- 0.0011 | 6416 | multi_cta | 15.410 | noisy(8.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,075,849 | 1,379,689 | 0.9663 +/- 0.0008 | 161 | multi_cta | 7.813 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 749,205 | 1,646,153 | 0.9868 +/- 0.0005 | 256 | multi_cta | 11.069 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 617,783 | 805,041 | 0.9705 +/- 0.0007 | 645 | multi_cta | 13.404 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 224,180 | 492,779 | 0.9798 +/- 0.0006 | 512 | multi_cta | 37.224 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.32x** (range 1.11x..1.33x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 276,762 | 340,816 | 0.9937 +/- 0.0003 | 512 | multi_cta | 29.898 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.9369 +/- 0.0011 | 6416 | multi_cta | 15.410 | noisy(8.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 466,784 | 527,495 | 0.9928 +/- 0.0003 | 512 | multi_cta | 17.741 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 405,822 | 626,217 | 0.9957 +/- 0.0003 | 512 | multi_cta | 20.258 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9867 +/- 0.0005 | 1024 | multi_cta | 20.956 | noisy(11.6%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9798 +/- 0.0006 | 512 | multi_cta | 37.224 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.69x** (range 1.68x..1.71x) | - | - | - | - | - | tie | - |
