# deep10M-f16 / c04 (`cagra_d64`, k=10, run=`deep10M_core_d64`)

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
| 0.90 | scoreall | 2,553 | 2,595 | 0.9097 +/- 0.0025 | 26008 | multi_cta | 0.392 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7916 +/- 0.0036 | 2048 | single_cta | 0.361 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,819 | 2,819 | 0.9296 +/- 0.0020 | 256 | multi_cta | 0.355 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,745 | 2,745 | 0.9293 +/- 0.0020 | 256 | multi_cta | 0.364 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,647 | 2,647 | 0.9301 +/- 0.0020 | 256 | multi_cta | 0.378 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,642 | 2,642 | 0.9299 +/- 0.0020 | 256 | single_cta | 0.378 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.10x** (range 1.10x..1.10x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 2,183 | 2,194 | 0.9511 +/- 0.0018 | 41285 | multi_cta | 0.458 | - | itopk=41285,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7916 +/- 0.0036 | 2048 | single_cta | 0.361 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,621 | 2,769 | 0.9663 +/- 0.0012 | 512 | multi_cta | 0.382 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,574 | 2,693 | 0.9627 +/- 0.0012 | 323 | multi_cta | 0.388 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 2,438 | 2,520 | 0.9627 +/- 0.0012 | 323 | multi_cta | 0.410 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 1,662 | 2,330 | 0.9929 +/- 0.0004 | 2048 | single_cta | 0.602 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.20x** (range 1.20x..1.20x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,383 | 1,475 | 0.9951 +/- 0.0005 | 131072 | multi_cta | 0.723 | tie | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7916 +/- 0.0036 | 2048 | single_cta | 0.361 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,743 | 1,871 | 0.9925 +/- 0.0005 | 2048 | multi_cta | 0.574 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 2,275 | 2,304 | 0.9929 +/- 0.0004 | 2048 | multi_cta | 0.440 | tie | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,163 | 2,190 | 0.9929 +/- 0.0004 | 2048 | multi_cta | 0.462 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | 1,662 | 1,706 | 0.9929 +/- 0.0004 | 2048 | single_cta | 0.602 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.26x** (range 1.26x..1.26x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.64x** | - | - | - | - | - | - | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 6,494 | 7,189 | 0.9104 +/- 0.0070 | 26008 | multi_cta | 1.257 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7924 +/- 0.0102 | 2048 | single_cta | 0.869 | noisy(7.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 19,995 | 19,995 | 0.9467 +/- 0.0045 | 256 | multi_cta | 0.403 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 19,432 | 19,432 | 0.9298 +/- 0.0056 | 256 | multi_cta | 0.416 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 18,759 | 18,759 | 0.9301 +/- 0.0056 | 256 | multi_cta | 0.431 | noisy(16.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 18,817 | 18,817 | 0.9299 +/- 0.0056 | 256 | single_cta | 0.429 | noisy(15.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **3.08x** (range 3.06x..3.11x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 5,703 | 5,713 | 0.9506 +/- 0.0052 | 41285 | multi_cta | 1.431 | - | itopk=41285,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7924 +/- 0.0102 | 2048 | single_cta | 0.869 | noisy(7.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 19,677 | 19,959 | 0.9756 +/- 0.0026 | 512 | multi_cta | 0.414 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 18,979 | 19,268 | 0.9629 +/- 0.0035 | 323 | multi_cta | 0.428 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 17,754 | 18,147 | 0.9628 +/- 0.0035 | 323 | multi_cta | 0.460 | noisy(17.2%) | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 12,081 | 16,670 | 0.9931 +/- 0.0012 | 2048 | single_cta | 0.673 | noisy(100.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **3.45x** (range 3.39x..3.50x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,055 | 2,490 | 0.9952 +/- 0.0015 | 131072 | multi_cta | 3.983 | tie,noisy(5.3%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7924 +/- 0.0102 | 2048 | single_cta | 0.869 | noisy(7.6%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 12,722 | 13,776 | 0.9926 +/- 0.0013 | 2048 | multi_cta | 0.636 | tie,noisy(16.9%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 15,889 | 16,242 | 0.9930 +/- 0.0012 | 2048 | multi_cta | 0.508 | tie,noisy(12.3%) | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 15,725 | 15,957 | 0.9930 +/- 0.0012 | 2048 | multi_cta | 0.512 | noisy(84.4%) | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | 12,081 | 12,407 | 0.9931 +/- 0.0012 | 2048 | single_cta | 0.673 | noisy(100.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **6.19x** (range 4.96x..6.22x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **7.73x** | - | - | - | - | - | - | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 8,020 | 8,522 | 0.9135 +/- 0.0024 | 26008 | multi_cta | 0.998 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.8008 +/- 0.0035 | 2048 | multi_cta | 0.531 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 20,011 | 20,011 | 0.9315 +/- 0.0019 | 256 | multi_cta | 0.400 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 19,848 | 19,848 | 0.9167 +/- 0.0021 | 161 | multi_cta | 0.403 | - | itopk=161,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 18,950 | 18,950 | 0.9313 +/- 0.0019 | 256 | multi_cta | 0.422 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 18,889 | 18,889 | 0.9314 +/- 0.0019 | 256 | multi_cta | 0.424 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **2.50x** (range 2.49x..2.50x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 5,577 | 5,640 | 0.9511 +/- 0.0018 | 41285 | multi_cta | 1.435 | - | itopk=41285,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.8008 +/- 0.0035 | 2048 | multi_cta | 0.531 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 19,273 | 19,644 | 0.9624 +/- 0.0014 | 512 | multi_cta | 0.415 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 19,001 | 19,146 | 0.9549 +/- 0.0015 | 323 | multi_cta | 0.421 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 18,117 | 18,288 | 0.9548 +/- 0.0015 | 323 | multi_cta | 0.442 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 10,116 | 16,033 | 0.9886 +/- 0.0007 | 2048 | multi_cta | 0.791 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **3.46x** (range 3.45x..3.46x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,031 | 2,320 | 0.9952 +/- 0.0006 | 131072 | multi_cta | 3.939 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.8008 +/- 0.0035 | 2048 | multi_cta | 0.531 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 10,614 | 11,217 | 0.9916 +/- 0.0005 | 2048 | multi_cta | 0.754 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 17,846 | 17,960 | 0.9921 +/- 0.0005 | 2048 | multi_cta | 0.448 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 16,944 | 17,006 | 0.9921 +/- 0.0005 | 2048 | multi_cta | 0.472 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9886 +/- 0.0007 | 2048 | multi_cta | 0.791 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **5.23x** (range 5.20x..5.24x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **8.79x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 10,555 | 12,041 | 0.9139 +/- 0.0024 | 26008 | multi_cta | 6.063 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.8004 +/- 0.0036 | 2048 | multi_cta | 2.660 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 158,689 | 158,689 | 0.9301 +/- 0.0020 | 256 | multi_cta | 0.403 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 155,705 | 155,705 | 0.9303 +/- 0.0019 | 256 | multi_cta | 0.411 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 148,739 | 148,739 | 0.9299 +/- 0.0020 | 256 | multi_cta | 0.430 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 149,265 | 149,265 | 0.9301 +/- 0.0020 | 256 | multi_cta | 0.429 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **15.03x** (range 15.01x..15.10x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 6,877 | 7,029 | 0.9519 +/- 0.0018 | 41285 | multi_cta | 9.306 | - | itopk=41285,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.8004 +/- 0.0036 | 2048 | multi_cta | 2.660 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 115,963 | 139,967 | 0.9631 +/- 0.0013 | 512 | multi_cta | 0.552 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 147,053 | 150,320 | 0.9574 +/- 0.0014 | 323 | multi_cta | 0.435 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 138,745 | 141,405 | 0.9573 +/- 0.0014 | 323 | multi_cta | 0.461 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 35,762 | 111,452 | 0.9897 +/- 0.0006 | 2048 | multi_cta | 1.790 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **16.86x** (range 16.79x..16.90x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **21.38x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,199 | 2,695 | 0.9953 +/- 0.0006 | 131072 | multi_cta | 29.110 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.8004 +/- 0.0036 | 2048 | multi_cta | 2.660 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 35,845 | 36,254 | 0.9919 +/- 0.0005 | 2048 | multi_cta | 1.785 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 41,753 | 42,004 | 0.9901 +/- 0.0006 | 2048 | multi_cta | 1.533 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 41,521 | 41,740 | 0.9901 +/- 0.0006 | 2048 | multi_cta | 1.541 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9897 +/- 0.0006 | 2048 | multi_cta | 1.790 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **16.30x** (range 16.29x..16.43x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **18.99x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 10,796 | 12,340 | 0.9137 +/- 0.0031 | 26008 | multi_cta | 47.519 | noisy(17.7%) | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.8004 +/- 0.0045 | 2048 | multi_cta | 19.771 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 274,639 | 274,639 | 0.9406 +/- 0.0022 | 256 | multi_cta | 1.935 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 337,643 | 337,643 | 0.9165 +/- 0.0027 | 161 | multi_cta | 1.580 | tie | itopk=161,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 280,045 | 280,045 | 0.9303 +/- 0.0025 | 256 | multi_cta | 1.913 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 281,547 | 281,547 | 0.9302 +/- 0.0025 | 256 | multi_cta | 1.916 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **25.44x** (range 21.39x..25.56x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **31.28x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 8,210 | 8,406 | 0.9520 +/- 0.0023 | 41285 | multi_cta | 73.651 | noisy(19.6%) | itopk=41285,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.8004 +/- 0.0045 | 2048 | multi_cta | 19.771 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 185,309 | 236,969 | 0.9629 +/- 0.0017 | 512 | multi_cta | 2.828 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 193,690 | 226,400 | 0.9574 +/- 0.0018 | 323 | multi_cta | 2.697 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 198,038 | 220,299 | 0.9573 +/- 0.0018 | 323 | multi_cta | 2.689 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 48,105 | 203,994 | 0.9898 +/- 0.0008 | 2048 | multi_cta | 10.823 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **22.57x** (range 21.53x..26.87x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **23.59x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,720 | 3,279 | 0.9953 +/- 0.0007 | 131072 | multi_cta | 232.186 | noisy(3.9%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.8004 +/- 0.0045 | 2048 | multi_cta | 19.771 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 46,806 | 47,940 | 0.9919 +/- 0.0006 | 2048 | multi_cta | 11.210 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 46,686 | 47,946 | 0.9901 +/- 0.0007 | 2048 | multi_cta | 11.195 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 47,403 | 47,796 | 0.9901 +/- 0.0007 | 2048 | multi_cta | 11.035 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9898 +/- 0.0008 | 2048 | multi_cta | 10.823 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **17.21x** (range 17.10x..18.13x) | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 11,021 | 12,674 | 0.9140 +/- 0.0024 | 26008 | multi_cta | 92.917 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.8015 +/- 0.0035 | 2048 | multi_cta | 37.715 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 351,105 | 351,105 | 0.9432 +/- 0.0017 | 256 | multi_cta | 2.917 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 459,912 | 459,912 | 0.9163 +/- 0.0022 | 161 | multi_cta | 2.227 | tie | itopk=161,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 396,687 | 396,687 | 0.9037 +/- 0.0022 | 128 | single_cta | 2.581 | - | itopk=128,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 355,328 | 355,328 | 0.9339 +/- 0.0019 | 256 | multi_cta | 2.882 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **31.86x** (range 31.83x..31.90x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **41.73x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 7,070 | 7,201 | 0.9515 +/- 0.0018 | 41285 | multi_cta | 144.830 | - | itopk=41285,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.8015 +/- 0.0035 | 2048 | multi_cta | 37.715 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 194,032 | 208,896 | 0.9618 +/- 0.0014 | 512 | multi_cta | 5.277 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 237,915 | 283,475 | 0.9567 +/- 0.0014 | 323 | multi_cta | 4.304 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 236,433 | 271,064 | 0.9565 +/- 0.0014 | 323 | multi_cta | 4.331 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 47,410 | 267,756 | 0.9905 +/- 0.0006 | 2048 | multi_cta | 21.599 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **27.44x** (range 27.43x..27.45x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **33.65x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,222 | 2,765 | 0.9954 +/- 0.0006 | 131072 | multi_cta | 460.849 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.8015 +/- 0.0035 | 2048 | multi_cta | 37.715 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 47,483 | 50,300 | 0.9904 +/- 0.0006 | 2048 | multi_cta | 21.566 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 47,003 | 51,217 | 0.9910 +/- 0.0005 | 2048 | multi_cta | 21.786 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 46,950 | 52,802 | 0.9910 +/- 0.0005 | 2048 | multi_cta | 21.810 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | 47,410 | 50,122 | 0.9905 +/- 0.0006 | 2048 | multi_cta | 21.599 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **21.37x** (range 21.30x..21.37x) | - | - | - | - | - | - | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 11,044 | 12,714 | 0.9139 +/- 0.0024 | 26008 | multi_cta | 741.765 | - | itopk=26008,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.8012 +/- 0.0035 | 2048 | multi_cta | 300.278 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 380,789 | 380,789 | 0.9341 +/- 0.0019 | 256 | multi_cta | 21.774 | noisy(3.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 551,548 | 551,548 | 0.9037 +/- 0.0022 | 128 | single_cta | 15.519 | noisy(6.6%) | itopk=128,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 550,525 | 550,525 | 0.9036 +/- 0.0022 | 128 | single_cta | 15.342 | noisy(6.9%) | itopk=128,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 394,935 | 394,935 | 0.9340 +/- 0.0019 | 256 | multi_cta | 21.152 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **34.48x** (range 34.13x..35.35x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **49.94x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 7,115 | 7,251 | 0.9516 +/- 0.0018 | 41285 | multi_cta | 1156.931 | noisy(21.4%) | itopk=41285,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.8012 +/- 0.0035 | 2048 | multi_cta | 300.278 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 204,071 | 254,617 | 0.9618 +/- 0.0014 | 512 | multi_cta | 40.528 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 256,314 | 304,992 | 0.9566 +/- 0.0014 | 323 | multi_cta | 32.219 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 257,826 | 298,361 | 0.9566 +/- 0.0014 | 323 | multi_cta | 32.213 | - | itopk=323,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 49,785 | 297,373 | 0.9905 +/- 0.0006 | 2048 | multi_cta | 169.757 | noisy(6.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **28.68x** (range 23.32x..29.21x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **36.02x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 2,265 | 2,787 | 0.9953 +/- 0.0006 | 131072 | multi_cta | 3685.033 | noisy(10.9%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.8012 +/- 0.0035 | 2048 | multi_cta | 300.278 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 49,670 | 53,392 | 0.9905 +/- 0.0006 | 2048 | multi_cta | 169.884 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 47,924 | 52,813 | 0.9910 +/- 0.0005 | 2048 | multi_cta | 172.629 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 48,027 | 54,015 | 0.9910 +/- 0.0005 | 2048 | multi_cta | 172.647 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | 49,785 | 52,740 | 0.9905 +/- 0.0006 | 2048 | multi_cta | 169.757 | noisy(6.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **21.93x** (range 19.68x..22.31x) | - | - | - | - | - | - | - |
