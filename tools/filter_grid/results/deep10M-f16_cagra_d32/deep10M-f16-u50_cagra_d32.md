# deep10M-f16 / u50 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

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
| 0.90 | scoreall | 6,777 | 6,777 | 0.9007 +/- 0.0024 | 51 | single_cta | 0.148 | noisy(199.3%) | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 4,457 | 4,457 | 0.9653 +/- 0.0014 | 128 | single_cta | 0.225 | noisy(197.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,075 | 3,075 | 0.9812 +/- 0.0010 | 256 | multi_cta | 0.326 | noisy(201.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,925 | 2,925 | 0.9811 +/- 0.0010 | 256 | multi_cta | 0.342 | noisy(200.7%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,903 | 2,903 | 0.9813 +/- 0.0010 | 256 | multi_cta | 0.345 | noisy(201.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,903 | 2,903 | 0.9814 +/- 0.0010 | 256 | single_cta | 0.346 | noisy(200.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.45x** (range 0.07x..3.25x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,481 | 4,501 | 0.9768 +/- 0.0011 | 256 | multi_cta | 0.224 | noisy(197.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 4,457 | 4,457 | 0.9653 +/- 0.0014 | 128 | single_cta | 0.225 | noisy(197.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,075 | 3,075 | 0.9812 +/- 0.0010 | 256 | multi_cta | 0.326 | noisy(201.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,925 | 2,925 | 0.9811 +/- 0.0010 | 256 | multi_cta | 0.342 | noisy(200.7%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,903 | 2,903 | 0.9813 +/- 0.0010 | 256 | multi_cta | 0.345 | noisy(201.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 2,903 | 2,903 | 0.9814 +/- 0.0010 | 256 | single_cta | 0.346 | noisy(200.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.69x** (range 0.10x..4.92x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 4,220 | 4,263 | 0.9926 +/- 0.0006 | 512 | multi_cta | 0.237 | tie,noisy(199.8%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,907 | 4,151 | 0.9963 +/- 0.0004 | 512 | single_cta | 0.257 | noisy(200.1%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,923 | 2,969 | 0.9942 +/- 0.0005 | 512 | multi_cta | 0.342 | tie,noisy(203.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 2,788 | 2,828 | 0.9941 +/- 0.0005 | 512 | multi_cta | 0.359 | tie,noisy(202.7%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,772 | 2,814 | 0.9941 +/- 0.0005 | 512 | multi_cta | 0.361 | noisy(163.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 2,765 | 2,809 | 0.9940 +/- 0.0005 | 512 | single_cta | 0.362 | noisy(164.1%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.69x** (range 0.10x..5.08x) | - | - | - | - | - | tie | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 47,021 | 47,021 | 0.9007 +/- 0.0043 | 51 | single_cta | 0.173 | - | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 30,071 | 30,071 | 0.9654 +/- 0.0024 | 128 | single_cta | 0.269 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,006 | 22,006 | 0.9816 +/- 0.0017 | 256 | multi_cta | 0.367 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 20,646 | 20,646 | 0.9812 +/- 0.0017 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 20,599 | 20,599 | 0.9815 +/- 0.0017 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 20,442 | 20,442 | 0.9818 +/- 0.0017 | 256 | single_cta | 0.398 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.47x** (range 0.46x..0.47x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 30,394 | 32,711 | 0.9767 +/- 0.0019 | 256 | multi_cta | 0.267 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 30,071 | 30,071 | 0.9654 +/- 0.0024 | 128 | single_cta | 0.269 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 22,006 | 22,006 | 0.9816 +/- 0.0017 | 256 | multi_cta | 0.367 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 20,646 | 20,646 | 0.9812 +/- 0.0017 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 20,599 | 20,599 | 0.9815 +/- 0.0017 | 256 | multi_cta | 0.391 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 20,442 | 20,442 | 0.9818 +/- 0.0017 | 256 | single_cta | 0.398 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.72x** (range 0.72x..0.74x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 29,450 | 29,605 | 0.9926 +/- 0.0010 | 512 | multi_cta | 0.277 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 27,314 | 28,645 | 0.9964 +/- 0.0007 | 512 | single_cta | 0.298 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 21,412 | 21,549 | 0.9943 +/- 0.0009 | 512 | multi_cta | 0.379 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 20,220 | 20,349 | 0.9943 +/- 0.0009 | 512 | multi_cta | 0.402 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 12,704 | 14,493 | 0.9942 +/- 0.0009 | 512 | multi_cta | 1.017 | noisy(48.6%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 12,771 | 15,305 | 0.9941 +/- 0.0009 | 512 | single_cta | 1.015 | noisy(47.7%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.73x** (range 0.72x..0.74x) | - | - | - | - | - | tie | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 51,954 | 51,954 | 0.9007 +/- 0.0015 | 51 | single_cta | 0.154 | - | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 32,615 | 32,615 | 0.9657 +/- 0.0008 | 256 | multi_cta | 0.245 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,709 | 22,709 | 0.9813 +/- 0.0006 | 256 | multi_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 21,616 | 21,616 | 0.9813 +/- 0.0006 | 256 | multi_cta | 0.370 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 21,585 | 21,585 | 0.9812 +/- 0.0006 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 21,575 | 21,575 | 0.9811 +/- 0.0006 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.44x** (range 0.44x..0.44x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 32,651 | 33,742 | 0.9656 +/- 0.0008 | 161 | multi_cta | 0.245 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 32,615 | 32,615 | 0.9657 +/- 0.0008 | 256 | multi_cta | 0.245 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 22,709 | 22,709 | 0.9813 +/- 0.0006 | 256 | multi_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 21,616 | 21,616 | 0.9813 +/- 0.0006 | 256 | multi_cta | 0.370 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 21,585 | 21,585 | 0.9812 +/- 0.0006 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 21,575 | 21,575 | 0.9811 +/- 0.0006 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.70x** (range 0.69x..0.70x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 30,799 | 31,075 | 0.9926 +/- 0.0004 | 512 | multi_cta | 0.260 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 27,424 | 30,148 | 0.9963 +/- 0.0002 | 1023 | multi_cta | 0.292 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 21,778 | 22,045 | 0.9939 +/- 0.0003 | 512 | multi_cta | 0.367 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 20,810 | 21,068 | 0.9941 +/- 0.0003 | 512 | multi_cta | 0.384 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 20,615 | 20,888 | 0.9938 +/- 0.0003 | 512 | multi_cta | 0.388 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 20,672 | 20,947 | 0.9939 +/- 0.0003 | 512 | multi_cta | 0.387 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.71x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 399,885 | 399,885 | 0.9007 +/- 0.0017 | 51 | single_cta | 0.160 | noisy(143.5%) | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 249,552 | 249,552 | 0.9656 +/- 0.0009 | 256 | multi_cta | 0.257 | noisy(134.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 177,774 | 177,774 | 0.9812 +/- 0.0007 | 256 | multi_cta | 0.360 | noisy(59.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 169,623 | 169,623 | 0.9810 +/- 0.0007 | 256 | multi_cta | 0.378 | noisy(60.3%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 168,653 | 168,653 | 0.9810 +/- 0.0007 | 256 | multi_cta | 0.380 | noisy(69.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 168,524 | 168,524 | 0.9814 +/- 0.0007 | 256 | multi_cta | 0.381 | noisy(22.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.44x** (range 0.12x..0.78x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 250,775 | 259,889 | 0.9770 +/- 0.0007 | 256 | multi_cta | 0.256 | noisy(115.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 249,552 | 249,552 | 0.9656 +/- 0.0009 | 256 | multi_cta | 0.257 | noisy(134.7%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 177,774 | 177,774 | 0.9812 +/- 0.0007 | 256 | multi_cta | 0.360 | noisy(59.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 169,623 | 169,623 | 0.9810 +/- 0.0007 | 256 | multi_cta | 0.378 | noisy(60.3%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 168,653 | 168,653 | 0.9810 +/- 0.0007 | 256 | multi_cta | 0.380 | noisy(69.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 168,524 | 168,524 | 0.9814 +/- 0.0007 | 256 | multi_cta | 0.381 | noisy(22.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.71x** (range 0.25x..1.24x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 233,938 | 236,619 | 0.9925 +/- 0.0004 | 512 | multi_cta | 0.274 | noisy(65.7%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 186,800 | 227,517 | 0.9963 +/- 0.0003 | 1023 | multi_cta | 0.343 | noisy(78.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 145,742 | 158,615 | 0.9958 +/- 0.0003 | 512 | multi_cta | 0.442 | noisy(54.3%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 146,204 | 155,666 | 0.9958 +/- 0.0003 | 512 | multi_cta | 0.438 | noisy(55.9%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 139,461 | 151,011 | 0.9958 +/- 0.0003 | 512 | multi_cta | 0.462 | noisy(66.1%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 139,138 | 150,939 | 0.9958 +/- 0.0003 | 512 | multi_cta | 0.460 | noisy(68.9%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.62x** (range 0.34x..1.03x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.62x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,499,874 | 1,499,874 | 0.9007 +/- 0.0019 | 51 | single_cta | 0.363 | noisy(48.2%) | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 862,960 | 1,043,450 | 0.9228 +/- 0.0016 | 128 | multi_cta | 0.700 | noisy(68.6%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 455,429 | 455,429 | 0.9342 +/- 0.0016 | 40 | multi_cta | 1.149 | noisy(3.7%) | itopk=40,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 424,773 | 424,773 | 0.9347 +/- 0.0016 | 51 | multi_cta | 1.307 | noisy(3.2%) | itopk=51,sw=1,it=64,rs=2,sg=4 |
| 0.90 | auto | 329,152 | 329,152 | 0.9347 +/- 0.0016 | 64 | multi_cta | 2.358 | noisy(26.0%) | itopk=64,sw=1,it=64,rs=2 |
| 0.90 | auto_stock | 263,512 | 263,512 | 0.9958 +/- 0.0003 | 512 | multi_cta | 2.396 | noisy(5.8%) | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.30x** (range 0.29x..0.52x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 869,860 | 1,029,838 | 0.9655 +/- 0.0011 | 161 | multi_cta | 0.609 | noisy(11.9%) | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 858,453 | 860,084 | 0.9654 +/- 0.0011 | 256 | multi_cta | 0.648 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 310,100 | 406,649 | 0.9813 +/- 0.0008 | 256 | multi_cta | 1.689 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 297,434 | 382,809 | 0.9812 +/- 0.0008 | 256 | multi_cta | 1.762 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 320,899 | 326,434 | 0.9812 +/- 0.0008 | 256 | multi_cta | 1.696 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 263,512 | 263,512 | 0.9958 +/- 0.0003 | 512 | multi_cta | 2.396 | noisy(5.8%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.36x** (range 0.36x..0.41x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 430,021 | 476,001 | 0.9925 +/- 0.0004 | 512 | multi_cta | 1.233 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 384,822 | 492,914 | 0.9963 +/- 0.0003 | 1023 | multi_cta | 1.384 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 240,888 | 269,374 | 0.9958 +/- 0.0003 | 512 | multi_cta | 2.182 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 246,657 | 266,609 | 0.9958 +/- 0.0003 | 512 | multi_cta | 2.210 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 256,366 | 280,793 | 0.9957 +/- 0.0003 | 512 | multi_cta | 2.443 | noisy(5.1%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 263,512 | 263,512 | 0.9958 +/- 0.0003 | 512 | multi_cta | 2.396 | noisy(5.8%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.56x** (range 0.55x..0.57x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.57x** | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,388,978 | 3,388,978 | 0.9007 +/- 0.0015 | 51 | single_cta | 0.304 | noisy(23.2%) | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 1,931,779 | 2,171,111 | 0.9144 +/- 0.0014 | 128 | multi_cta | 0.653 | noisy(49.4%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 760,442 | 760,442 | 0.9545 +/- 0.0010 | 40 | multi_cta | 1.356 | noisy(68.8%) | itopk=40,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 746,073 | 746,073 | 0.9545 +/- 0.0010 | 51 | multi_cta | 1.377 | noisy(67.1%) | itopk=51,sw=1,it=64,rs=2,sg=4 |
| 0.90 | auto | 742,332 | 742,332 | 0.9550 +/- 0.0010 | 64 | multi_cta | 1.383 | noisy(68.4%) | itopk=64,sw=1,it=64,rs=2 |
| 0.90 | auto_stock | 578,791 | 578,791 | 0.9886 +/- 0.0005 | 256 | multi_cta | 1.769 | noisy(9.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.22x** (range 0.18x..0.42x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,453,131 | 2,062,906 | 0.9656 +/- 0.0008 | 161 | multi_cta | 0.714 | noisy(14.6%) | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 1,018,394 | 1,315,206 | 0.9671 +/- 0.0008 | 256 | multi_cta | 1.006 | noisy(22.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 760,442 | 760,442 | 0.9545 +/- 0.0010 | 40 | multi_cta | 1.356 | noisy(68.8%) | itopk=40,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 746,073 | 746,073 | 0.9545 +/- 0.0010 | 51 | multi_cta | 1.377 | noisy(67.1%) | itopk=51,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 742,332 | 742,332 | 0.9550 +/- 0.0010 | 64 | multi_cta | 1.383 | noisy(68.4%) | itopk=64,sw=1,it=64,rs=2 |
| 0.95 | auto_stock | 578,791 | 578,791 | 0.9886 +/- 0.0005 | 256 | multi_cta | 1.769 | noisy(9.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.52x** (range 0.46x..1.00x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 726,852 | 857,028 | 0.9928 +/- 0.0003 | 512 | multi_cta | 1.411 | noisy(9.1%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 193,042 | 443,704 | 0.9967 +/- 0.0003 | 1023 | multi_cta | 5.322 | noisy(20.6%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 314,363 | 543,024 | 0.9965 +/- 0.0002 | 512 | multi_cta | 3.263 | noisy(5.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 284,617 | 497,733 | 0.9965 +/- 0.0002 | 512 | multi_cta | 3.598 | noisy(5.0%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 313,464 | 522,129 | 0.9966 +/- 0.0002 | 512 | multi_cta | 3.268 | noisy(19.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 313,403 | 533,492 | 0.9966 +/- 0.0002 | 512 | multi_cta | 3.275 | noisy(22.7%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.43x** (range 0.40x..0.46x) | - | - | - | - | - | - | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,859,208 | 3,859,208 | 0.9007 +/- 0.0015 | 51 | single_cta | 2.469 | noisy(92.8%) | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 2,190,185 | 2,531,839 | 0.9144 +/- 0.0014 | 128 | multi_cta | 4.262 | noisy(39.7%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,407,468 | 1,407,468 | 0.9546 +/- 0.0010 | 40 | multi_cta | 6.025 | - | itopk=40,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 1,382,172 | 1,382,172 | 0.9544 +/- 0.0010 | 51 | multi_cta | 6.128 | - | itopk=51,sw=1,it=64,rs=2,sg=4 |
| 0.90 | auto | 1,378,574 | 1,378,574 | 0.9546 +/- 0.0010 | 64 | multi_cta | 6.710 | noisy(39.6%) | itopk=64,sw=1,it=64,rs=2 |
| 0.90 | auto_stock | 636,325 | 636,325 | 0.9887 +/- 0.0005 | 256 | multi_cta | 13.108 | noisy(3.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.36x** (range 0.33x..1.09x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,707,210 | 2,566,242 | 0.9655 +/- 0.0008 | 161 | multi_cta | 5.093 | noisy(3.3%) | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 1,281,603 | 1,576,855 | 0.9671 +/- 0.0008 | 256 | multi_cta | 7.502 | noisy(8.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,407,468 | 1,407,468 | 0.9546 +/- 0.0010 | 40 | multi_cta | 6.025 | - | itopk=40,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 1,382,172 | 1,382,172 | 0.9544 +/- 0.0010 | 51 | multi_cta | 6.128 | - | itopk=51,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 1,378,574 | 1,378,574 | 0.9546 +/- 0.0010 | 64 | multi_cta | 6.710 | noisy(39.6%) | itopk=64,sw=1,it=64,rs=2 |
| 0.95 | auto_stock | 636,325 | 636,325 | 0.9887 +/- 0.0005 | 256 | multi_cta | 13.108 | noisy(3.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.82x** (range 0.82x..0.86x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 803,977 | 1,036,699 | 0.9928 +/- 0.0003 | 512 | multi_cta | 10.736 | noisy(13.9%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 235,333 | 543,606 | 0.9967 +/- 0.0003 | 1023 | multi_cta | 35.459 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 331,286 | 585,723 | 0.9965 +/- 0.0002 | 512 | multi_cta | 24.985 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 299,103 | 514,850 | 0.9966 +/- 0.0002 | 512 | multi_cta | 27.755 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 334,755 | 604,896 | 0.9966 +/- 0.0002 | 512 | multi_cta | 24.803 | noisy(12.6%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 336,508 | 586,865 | 0.9966 +/- 0.0002 | 512 | multi_cta | 24.674 | noisy(15.0%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.41x** (range 0.36x..0.42x) | - | - | - | - | - | - | - |
