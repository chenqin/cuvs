# deep10M-f16 / u16 (`cagra_d64`, k=10, run=`deep10M_core_d64`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.16, actual=0.15989, source=`seed=1004`)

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
| 0.90 | scoreall | 33,607 | 33,607 | 0.9044 +/- 0.0040 | 81 | single_cta | 0.243 | - | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 28,452 | 28,452 | 0.9914 +/- 0.0010 | 256 | single_cta | 0.289 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,486 | 22,486 | 0.9932 +/- 0.0010 | 256 | multi_cta | 0.361 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 13,104 | 13,104 | 0.9813 +/- 0.0017 | 128 | multi_cta | 1.007 | - | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 13,867 | 13,867 | 0.9577 +/- 0.0026 | 256 | multi_cta | 0.877 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 6,822 | 18,371 | 0.9975 +/- 0.0006 | 512 | single_cta | 1.469 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.67x** (range 0.67x..0.67x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 30,641 | 30,903 | 0.9567 +/- 0.0026 | 256 | multi_cta | 0.263 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 28,452 | 28,452 | 0.9914 +/- 0.0010 | 256 | single_cta | 0.289 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 22,486 | 22,486 | 0.9932 +/- 0.0010 | 256 | multi_cta | 0.361 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 13,104 | 13,104 | 0.9813 +/- 0.0017 | 128 | multi_cta | 1.007 | - | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 13,867 | 13,867 | 0.9577 +/- 0.0026 | 256 | multi_cta | 0.877 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 6,822 | 12,451 | 0.9975 +/- 0.0006 | 512 | single_cta | 1.469 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.73x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 26,385 | 27,017 | 0.9958 +/- 0.0007 | 1024 | multi_cta | 0.313 | tie | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 28,452 | 28,452 | 0.9914 +/- 0.0010 | 256 | single_cta | 0.289 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 22,486 | 22,486 | 0.9932 +/- 0.0010 | 256 | multi_cta | 0.361 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 2,620 | 7,328 | 0.9971 +/- 0.0004 | 256 | multi_cta | 0.386 | tie,noisy(199.9%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9851 +/- 0.0014 | 512 | multi_cta | 0.934 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | 6,822 | 7,715 | 0.9975 +/- 0.0006 | 512 | single_cta | 1.469 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.85x** (range 0.85x..0.85x) | - | - | - | - | - | tie | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 42,225 | 42,262 | 0.9003 +/- 0.0038 | 40 | single_cta | 0.195 | - | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 28,741 | 28,741 | 0.9603 +/- 0.0024 | 32 | single_cta | 0.281 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,074 | 22,074 | 0.9323 +/- 0.0028 | 32 | single_cta | 0.364 | noisy(69.7%) | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 21,747 | 21,747 | 0.9315 +/- 0.0028 | 32 | single_cta | 0.370 | - | itopk=32,sw=2,it=0,rs=1,sg=4 |
| 0.90 | auto | 20,714 | 20,714 | 0.9315 +/- 0.0028 | 32 | single_cta | 0.389 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | auto_stock | 18,222 | 18,222 | 0.9991 +/- 0.0003 | 256 | single_cta | 0.444 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.52x** (range 0.23x..0.53x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 28,853 | 32,994 | 0.9867 +/- 0.0013 | 256 | multi_cta | 0.281 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 28,741 | 28,741 | 0.9603 +/- 0.0024 | 32 | single_cta | 0.281 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 21,877 | 21,943 | 0.9590 +/- 0.0022 | 32 | single_cta | 0.369 | noisy(89.4%) | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | twohop_stones | 21,676 | 21,696 | 0.9603 +/- 0.0022 | 32 | single_cta | 0.372 | noisy(45.3%) | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 20,708 | 20,710 | 0.9606 +/- 0.0022 | 32 | single_cta | 0.389 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | auto_stock | 18,222 | 18,222 | 0.9991 +/- 0.0003 | 256 | single_cta | 0.444 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.76x** (range 0.24x..0.77x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 28,121 | 28,604 | 0.9963 +/- 0.0006 | 512 | multi_cta | 0.292 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 22,688 | 24,813 | 0.9938 +/- 0.0009 | 128 | single_cta | 0.359 | noisy(53.3%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 19,349 | 19,912 | 0.9991 +/- 0.0003 | 256 | multi_cta | 0.419 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 18,755 | 19,440 | 0.9991 +/- 0.0003 | 256 | multi_cta | 0.431 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 18,534 | 19,047 | 0.9991 +/- 0.0003 | 256 | multi_cta | 0.437 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 18,222 | 18,222 | 0.9991 +/- 0.0003 | 256 | single_cta | 0.444 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.69x** (range 0.69x..0.69x) | - | - | - | - | - | tie | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 45,098 | 45,145 | 0.9003 +/- 0.0014 | 40 | single_cta | 0.177 | - | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 30,831 | 30,831 | 0.9604 +/- 0.0008 | 200 | multi_cta | 0.259 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 21,706 | 21,706 | 0.9325 +/- 0.0010 | 32 | single_cta | 0.369 | - | itopk=32,sw=2,it=0,rs=2 |
| 0.90 | twohop_stones | 21,414 | 21,414 | 0.9324 +/- 0.0010 | 32 | single_cta | 0.374 | - | itopk=32,sw=2,it=0,rs=2,sg=4 |
| 0.90 | auto | 20,621 | 20,621 | 0.9318 +/- 0.0010 | 32 | single_cta | 0.388 | - | itopk=32,sw=2,it=0,rs=2 |
| 0.90 | auto_stock | 18,529 | 18,529 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.432 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.48x** (range 0.48x..0.48x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 30,821 | 34,095 | 0.9605 +/- 0.0008 | 128 | multi_cta | 0.260 | tie | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 30,831 | 30,831 | 0.9604 +/- 0.0008 | 200 | multi_cta | 0.259 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 21,415 | 21,527 | 0.9610 +/- 0.0008 | 32 | single_cta | 0.374 | tie | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | twohop_stones | 21,127 | 21,215 | 0.9611 +/- 0.0008 | 32 | single_cta | 0.379 | tie | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 20,357 | 20,439 | 0.9613 +/- 0.0008 | 32 | single_cta | 0.393 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | auto_stock | 18,529 | 18,529 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.432 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.69x** (range 0.69x..0.70x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 28,590 | 29,458 | 0.9963 +/- 0.0002 | 512 | multi_cta | 0.280 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 26,541 | 28,036 | 0.9939 +/- 0.0003 | 801 | multi_cta | 0.303 | noisy(14.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 19,451 | 19,923 | 0.9992 +/- 0.0001 | 256 | multi_cta | 0.411 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 18,903 | 19,438 | 0.9992 +/- 0.0001 | 256 | multi_cta | 0.423 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 18,524 | 18,967 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.432 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 18,529 | 18,529 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.432 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.68x** (range 0.68x..0.68x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 346,752 | 347,601 | 0.9188 +/- 0.0012 | 51 | single_cta | 0.185 | - | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 238,940 | 238,940 | 0.9603 +/- 0.0008 | 200 | multi_cta | 0.268 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 161,721 | 161,721 | 0.9311 +/- 0.0010 | 32 | single_cta | 0.396 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 159,735 | 159,735 | 0.9309 +/- 0.0010 | 32 | single_cta | 0.401 | - | itopk=32,sw=2,it=0,rs=1,sg=4 |
| 0.90 | auto | 154,142 | 154,142 | 0.9311 +/- 0.0010 | 32 | single_cta | 0.415 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | auto_stock | 147,813 | 147,813 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.433 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.47x** (range 0.47x..0.47x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 239,429 | 264,229 | 0.9604 +/- 0.0008 | 128 | multi_cta | 0.267 | tie | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 238,940 | 238,940 | 0.9603 +/- 0.0008 | 200 | multi_cta | 0.268 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 157,346 | 158,093 | 0.9601 +/- 0.0008 | 32 | single_cta | 0.407 | tie,noisy(4.2%) | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | twohop_stones | 155,388 | 156,734 | 0.9615 +/- 0.0008 | 32 | single_cta | 0.412 | tie | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 149,928 | 151,243 | 0.9603 +/- 0.0008 | 32 | single_cta | 0.427 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | auto_stock | 147,813 | 147,813 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.433 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.66x** (range 0.63x..0.66x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 184,357 | 214,698 | 0.9963 +/- 0.0002 | 512 | multi_cta | 0.347 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 173,808 | 196,204 | 0.9940 +/- 0.0003 | 801 | multi_cta | 0.370 | noisy(17.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 155,224 | 155,729 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.412 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 151,843 | 152,702 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.421 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 147,680 | 148,185 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.433 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 147,813 | 147,813 | 0.9991 +/- 0.0001 | 256 | multi_cta | 0.433 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.84x** (range 0.84x..0.84x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 833,942 | 838,084 | 0.9003 +/- 0.0017 | 40 | single_cta | 0.663 | noisy(10.3%) | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 685,460 | 685,460 | 0.9605 +/- 0.0011 | 200 | multi_cta | 0.771 | noisy(9.7%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 701,786 | 701,786 | 0.9320 +/- 0.0013 | 32 | single_cta | 0.971 | noisy(63.1%) | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 696,795 | 696,795 | 0.9318 +/- 0.0013 | 32 | single_cta | 1.032 | noisy(44.8%) | itopk=32,sw=2,it=0,rs=2,sg=4 |
| 0.90 | auto | 725,928 | 725,928 | 0.9321 +/- 0.0013 | 32 | single_cta | 0.967 | noisy(17.8%) | itopk=32,sw=2,it=0,rs=2 |
| 0.90 | auto_stock | 267,728 | 267,728 | 0.9991 +/- 0.0001 | 256 | multi_cta | 1.988 | noisy(7.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.84x** (range 0.40x..0.92x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 701,066 | 724,006 | 0.9604 +/- 0.0011 | 128 | multi_cta | 0.771 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 685,460 | 685,460 | 0.9605 +/- 0.0011 | 200 | multi_cta | 0.771 | noisy(9.7%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 572,693 | 641,953 | 0.9779 +/- 0.0008 | 32 | multi_cta | 0.942 | noisy(4.2%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 516,832 | 625,990 | 0.9781 +/- 0.0008 | 32 | multi_cta | 1.029 | noisy(3.9%) | itopk=32,sw=1,it=64,rs=1,sg=4 |
| 0.95 | auto | 536,940 | 652,289 | 0.9780 +/- 0.0008 | 32 | multi_cta | 1.007 | noisy(10.4%) | itopk=32,sw=1,it=64,rs=1 |
| 0.95 | auto_stock | 267,728 | 267,728 | 0.9991 +/- 0.0001 | 256 | multi_cta | 1.988 | noisy(7.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.82x** (range 0.79x..0.84x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 328,489 | 396,244 | 0.9963 +/- 0.0003 | 512 | multi_cta | 1.614 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 360,534 | 405,489 | 0.9941 +/- 0.0004 | 801 | multi_cta | 1.565 | noisy(29.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 438,635 | 488,252 | 0.9971 +/- 0.0003 | 128 | multi_cta | 1.214 | tie | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 259,237 | 370,930 | 0.9991 +/- 0.0001 | 256 | multi_cta | 2.041 | tie | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 268,392 | 384,301 | 0.9991 +/- 0.0001 | 256 | multi_cta | 2.084 | noisy(10.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 267,728 | 267,728 | 0.9991 +/- 0.0001 | 256 | multi_cta | 1.988 | noisy(7.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.34x** (range 1.30x..1.36x) | - | - | - | - | - | tie | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,166,686 | 2,176,181 | 0.9003 +/- 0.0014 | 40 | single_cta | 0.473 | noisy(8.9%) | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 1,483,896 | 1,696,281 | 0.9326 +/- 0.0011 | 400 | multi_cta | 0.690 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,236,423 | 1,236,423 | 0.9618 +/- 0.0007 | 32 | single_cta | 0.828 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 1,237,739 | 1,237,739 | 0.9619 +/- 0.0007 | 32 | single_cta | 0.827 | - | itopk=32,sw=2,it=0,rs=1,sg=4 |
| 0.90 | auto | 1,206,382 | 1,206,382 | 0.9616 +/- 0.0007 | 32 | single_cta | 0.849 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | auto_stock | 318,434 | 318,434 | 0.9991 +/- 0.0001 | 256 | multi_cta | 3.216 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.57x** (range 0.57x..0.62x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.57x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,346,968 | 1,541,239 | 0.9620 +/- 0.0008 | 128 | multi_cta | 0.760 | tie | itopk=128,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 718,646 | 1,200,273 | 0.9795 +/- 0.0006 | 801 | multi_cta | 1.428 | noisy(9.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,236,423 | 1,236,423 | 0.9618 +/- 0.0007 | 32 | single_cta | 0.828 | tie | itopk=32,sw=2,it=0,rs=1 |
| 0.95 | twohop_stones | 1,237,739 | 1,237,739 | 0.9619 +/- 0.0007 | 32 | single_cta | 0.827 | tie | itopk=32,sw=2,it=0,rs=1,sg=4 |
| 0.95 | auto | 1,206,382 | 1,206,382 | 0.9616 +/- 0.0007 | 32 | single_cta | 0.849 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.95 | auto_stock | 318,434 | 318,434 | 0.9991 +/- 0.0001 | 256 | multi_cta | 3.216 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.92x** (range 0.92x..0.92x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.92x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 482,016 | 700,585 | 0.9962 +/- 0.0002 | 512 | multi_cta | 2.124 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9795 +/- 0.0006 | 801 | multi_cta | 1.428 | noisy(9.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 573,830 | 784,522 | 0.9971 +/- 0.0002 | 128 | multi_cta | 1.785 | tie | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 301,019 | 586,530 | 0.9992 +/- 0.0001 | 256 | multi_cta | 3.402 | tie | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 318,555 | 586,889 | 0.9991 +/- 0.0001 | 256 | multi_cta | 3.215 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 318,434 | 318,434 | 0.9991 +/- 0.0001 | 256 | multi_cta | 3.216 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.19x** (range 1.19x..1.19x) | - | - | - | - | - | tie | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,696,828 | 2,713,069 | 0.9003 +/- 0.0014 | 40 | single_cta | 3.254 | noisy(12.2%) | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 1,943,164 | 2,181,275 | 0.9326 +/- 0.0011 | 400 | multi_cta | 4.904 | noisy(8.1%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,810,565 | 1,810,565 | 0.9620 +/- 0.0007 | 32 | single_cta | 5.416 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 1,739,524 | 1,739,524 | 0.9619 +/- 0.0007 | 32 | single_cta | 5.319 | noisy(10.0%) | itopk=32,sw=2,it=0,rs=1,sg=4 |
| 0.90 | auto | 1,753,619 | 1,753,619 | 0.9619 +/- 0.0007 | 32 | single_cta | 5.201 | noisy(6.3%) | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | auto_stock | 340,991 | 340,991 | 0.9991 +/- 0.0001 | 256 | multi_cta | 24.563 | noisy(4.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.67x** (range 0.60x..0.68x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,597,274 | 1,906,566 | 0.9621 +/- 0.0008 | 128 | multi_cta | 5.324 | tie | itopk=128,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 929,416 | 1,567,441 | 0.9795 +/- 0.0006 | 801 | multi_cta | 10.526 | noisy(20.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,810,565 | 1,810,565 | 0.9620 +/- 0.0007 | 32 | single_cta | 5.416 | tie | itopk=32,sw=2,it=0,rs=1 |
| 0.95 | twohop_stones | 1,739,524 | 1,739,524 | 0.9619 +/- 0.0007 | 32 | single_cta | 5.319 | tie,noisy(10.0%) | itopk=32,sw=2,it=0,rs=1,sg=4 |
| 0.95 | auto | 1,753,619 | 1,753,619 | 0.9619 +/- 0.0007 | 32 | single_cta | 5.201 | noisy(6.3%) | itopk=32,sw=2,it=0,rs=1 |
| 0.95 | auto_stock | 340,991 | 340,991 | 0.9991 +/- 0.0001 | 256 | multi_cta | 24.563 | noisy(4.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.13x** (range 1.12x..1.14x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 523,824 | 797,559 | 0.9963 +/- 0.0002 | 512 | multi_cta | 15.775 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9795 +/- 0.0006 | 801 | multi_cta | 10.526 | noisy(20.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop | 607,798 | 987,022 | 0.9972 +/- 0.0002 | 128 | multi_cta | 13.685 | tie | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 316,495 | 868,682 | 0.9991 +/- 0.0001 | 256 | multi_cta | 26.156 | tie,noisy(6.0%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 344,952 | 905,191 | 0.9991 +/- 0.0001 | 256 | multi_cta | 24.302 | noisy(5.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 340,991 | 340,991 | 0.9991 +/- 0.0001 | 256 | multi_cta | 24.563 | noisy(4.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.16x** (range 1.13x..1.16x) | - | - | - | - | - | tie | - |
