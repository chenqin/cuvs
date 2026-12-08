# deep10M-f16 / u01 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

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
| 0.90 | scoreall | 3,988 | 3,988 | 0.9273 +/- 0.0011 | 1290 | multi_cta | 0.251 | tie | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,013 | 4,013 | 0.9177 +/- 0.0011 | 32 | single_cta | 0.249 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,598 | 3,598 | 0.9263 +/- 0.0013 | 256 | multi_cta | 0.278 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 3,291 | 3,291 | 0.9773 +/- 0.0006 | 256 | multi_cta | 0.304 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 3,466 | 3,475 | 0.9604 +/- 0.0008 | 1625 | multi_cta | 0.288 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,604 | 3,604 | 0.9181 +/- 0.0011 | 32 | single_cta | 0.277 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.90x** (range 0.90x..0.91x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 3,843 | 3,886 | 0.9605 +/- 0.0008 | 1625 | multi_cta | 0.260 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,920 | 3,967 | 0.9828 +/- 0.0005 | 128 | single_cta | 0.255 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,496 | 3,537 | 0.9660 +/- 0.0008 | 512 | multi_cta | 0.286 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 3,291 | 3,291 | 0.9773 +/- 0.0006 | 256 | multi_cta | 0.304 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,466 | 3,468 | 0.9604 +/- 0.0008 | 1625 | multi_cta | 0.288 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,489 | 3,505 | 0.9553 +/- 0.0008 | 64 | single_cta | 0.287 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.91x** (range 0.91x..0.91x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,471 | 3,536 | 0.9963 +/- 0.0002 | 4096 | multi_cta | 0.288 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,454 | 3,636 | 0.9946 +/- 0.0003 | 256 | single_cta | 0.290 | noisy(11.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,550 | 2,559 | 0.9936 +/- 0.0004 | 2048 | multi_cta | 0.392 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 3,195 | 3,207 | 0.9930 +/- 0.0003 | 512 | multi_cta | 0.313 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 3,157 | 3,411 | 0.9964 +/- 0.0002 | 4096 | multi_cta | 0.317 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,289 | 3,312 | 0.9947 +/- 0.0003 | 256 | single_cta | 0.304 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.74x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.92x** | - | - | - | - | - | - | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 27,757 | 27,757 | 0.9313 +/- 0.0023 | 1290 | multi_cta | 0.292 | noisy(119.9%) | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 27,789 | 27,789 | 0.9227 +/- 0.0024 | 32 | single_cta | 0.284 | noisy(121.2%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 25,666 | 25,666 | 0.9661 +/- 0.0018 | 512 | multi_cta | 0.313 | noisy(121.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 22,960 | 22,960 | 0.9772 +/- 0.0013 | 256 | multi_cta | 0.350 | noisy(120.2%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 16,123 | 21,891 | 0.9616 +/- 0.0017 | 1625 | multi_cta | 0.349 | noisy(138.6%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 17,064 | 17,064 | 0.9218 +/- 0.0025 | 32 | single_cta | 0.332 | noisy(138.5%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.92x** (range 0.13x..6.44x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 25,747 | 26,408 | 0.9621 +/- 0.0017 | 1625 | multi_cta | 0.313 | noisy(118.9%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 24,713 | 26,398 | 0.9831 +/- 0.0011 | 128 | single_cta | 0.324 | noisy(118.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 25,666 | 25,666 | 0.9661 +/- 0.0018 | 512 | multi_cta | 0.313 | noisy(121.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 22,960 | 22,960 | 0.9772 +/- 0.0013 | 256 | multi_cta | 0.350 | noisy(120.2%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 16,123 | 17,210 | 0.9616 +/- 0.0017 | 1625 | multi_cta | 0.349 | noisy(138.6%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 16,334 | 16,473 | 0.9566 +/- 0.0018 | 64 | single_cta | 0.345 | noisy(138.6%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.00x** (range 0.14x..6.68x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 19,594 | 20,680 | 0.9964 +/- 0.0005 | 4096 | multi_cta | 0.409 | tie,noisy(114.6%) | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 20,418 | 22,173 | 0.9947 +/- 0.0006 | 256 | single_cta | 0.375 | noisy(122.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 18,030 | 18,982 | 0.9935 +/- 0.0008 | 2048 | multi_cta | 0.445 | tie,noisy(120.6%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 22,807 | 22,813 | 0.9929 +/- 0.0007 | 512 | multi_cta | 0.352 | noisy(120.8%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 7,805 | 8,690 | 0.9964 +/- 0.0005 | 4096 | multi_cta | 0.378 | noisy(169.0%) | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 10,950 | 11,612 | 0.9947 +/- 0.0006 | 256 | single_cta | 0.365 | noisy(155.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.92x** (range 0.13x..5.21x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.16x** | - | - | - | - | - | - | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 29,283 | 29,283 | 0.9270 +/- 0.0011 | 1290 | multi_cta | 0.273 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 29,278 | 29,278 | 0.9170 +/- 0.0012 | 3193 | multi_cta | 0.273 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 26,745 | 26,745 | 0.9657 +/- 0.0008 | 512 | multi_cta | 0.299 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 24,489 | 24,489 | 0.9772 +/- 0.0006 | 256 | multi_cta | 0.327 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 25,550 | 25,550 | 0.9892 +/- 0.0004 | 2580 | multi_cta | 0.313 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 26,478 | 26,478 | 0.9173 +/- 0.0012 | 32 | multi_cta | 0.302 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.91x** (range 0.91x..0.91x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 27,875 | 28,259 | 0.9599 +/- 0.0008 | 1625 | multi_cta | 0.287 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 28,999 | 29,139 | 0.9831 +/- 0.0005 | 12771 | multi_cta | 0.276 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 26,745 | 26,745 | 0.9657 +/- 0.0008 | 512 | multi_cta | 0.299 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 24,489 | 24,489 | 0.9772 +/- 0.0006 | 256 | multi_cta | 0.327 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 25,550 | 25,550 | 0.9892 +/- 0.0004 | 2580 | multi_cta | 0.313 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 25,758 | 25,855 | 0.9551 +/- 0.0008 | 64 | multi_cta | 0.311 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.96x** (range 0.96x..0.96x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 25,192 | 25,637 | 0.9962 +/- 0.0002 | 4096 | multi_cta | 0.318 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 25,117 | 26,719 | 0.9948 +/- 0.0003 | 25541 | multi_cta | 0.319 | noisy(12.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 17,529 | 18,838 | 0.9939 +/- 0.0004 | 2048 | multi_cta | 0.456 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 24,155 | 24,184 | 0.9929 +/- 0.0003 | 512 | multi_cta | 0.331 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 23,060 | 25,268 | 0.9962 +/- 0.0002 | 4096 | multi_cta | 0.347 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 24,084 | 24,284 | 0.9947 +/- 0.0003 | 256 | multi_cta | 0.332 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.70x** (range 0.69x..0.70x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.96x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 183,109 | 183,109 | 0.9323 +/- 0.0010 | 1290 | multi_cta | 0.350 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 185,759 | 185,759 | 0.9229 +/- 0.0011 | 3193 | multi_cta | 0.345 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 207,941 | 207,941 | 0.9264 +/- 0.0013 | 256 | multi_cta | 0.308 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 191,863 | 191,863 | 0.9771 +/- 0.0006 | 256 | multi_cta | 0.334 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 156,749 | 161,680 | 0.9647 +/- 0.0007 | 1625 | multi_cta | 0.408 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 170,944 | 170,944 | 0.9234 +/- 0.0011 | 32 | multi_cta | 0.374 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.14x** (range 1.13x..1.16x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 169,134 | 174,579 | 0.9649 +/- 0.0007 | 1625 | multi_cta | 0.378 | tie | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 164,504 | 169,794 | 0.9590 +/- 0.0008 | 6385 | multi_cta | 0.390 | noisy(15.8%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 178,385 | 190,632 | 0.9667 +/- 0.0008 | 512 | multi_cta | 0.359 | tie,noisy(5.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 191,863 | 191,863 | 0.9771 +/- 0.0006 | 256 | multi_cta | 0.334 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 156,749 | 157,870 | 0.9647 +/- 0.0007 | 1625 | multi_cta | 0.408 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 158,508 | 161,631 | 0.9589 +/- 0.0008 | 64 | multi_cta | 0.404 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.05x** (range 1.00x..1.06x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.13x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 79,184 | 98,190 | 0.9966 +/- 0.0002 | 4096 | multi_cta | 0.808 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 88,093 | 113,403 | 0.9950 +/- 0.0003 | 25541 | multi_cta | 0.727 | noisy(19.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 73,705 | 89,794 | 0.9937 +/- 0.0004 | 2048 | multi_cta | 0.868 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 173,067 | 176,205 | 0.9927 +/- 0.0003 | 512 | multi_cta | 0.370 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 76,305 | 97,463 | 0.9965 +/- 0.0002 | 4096 | multi_cta | 0.839 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 86,312 | 96,104 | 0.9949 +/- 0.0003 | 256 | multi_cta | 0.741 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.93x** (range 0.93x..0.96x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **2.19x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 256,572 | 284,148 | 0.9330 +/- 0.0013 | 1290 | multi_cta | 2.144 | noisy(6.4%) | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 261,727 | 261,727 | 0.9240 +/- 0.0014 | 3193 | multi_cta | 2.034 | noisy(6.2%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 457,203 | 457,203 | 0.9015 +/- 0.0019 | 161 | multi_cta | 1.163 | noisy(5.6%) | itopk=161,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 527,616 | 564,195 | 0.9420 +/- 0.0013 | 102 | multi_cta | 1.008 | noisy(62.9%) | itopk=102,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 214,032 | 277,621 | 0.9644 +/- 0.0009 | 1625 | multi_cta | 2.470 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 273,423 | 273,423 | 0.9240 +/- 0.0014 | 32 | multi_cta | 1.937 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.78x** (range 1.73x..1.94x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **2.06x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 212,034 | 228,409 | 0.9643 +/- 0.0009 | 1625 | multi_cta | 2.502 | tie,noisy(12.2%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 215,959 | 227,637 | 0.9589 +/- 0.0010 | 6385 | multi_cta | 2.473 | noisy(26.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 288,735 | 325,546 | 0.9667 +/- 0.0010 | 512 | multi_cta | 1.820 | tie,noisy(4.6%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 340,573 | 484,855 | 0.9770 +/- 0.0008 | 256 | multi_cta | 1.553 | noisy(3.9%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 214,032 | 228,273 | 0.9644 +/- 0.0009 | 1625 | multi_cta | 2.470 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 218,906 | 232,858 | 0.9589 +/- 0.0010 | 64 | multi_cta | 2.393 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.36x** (range 1.23x..1.45x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.61x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 94,484 | 110,909 | 0.9965 +/- 0.0003 | 4096 | multi_cta | 5.516 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 104,360 | 141,677 | 0.9949 +/- 0.0003 | 25541 | multi_cta | 5.188 | noisy(13.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 133,219 | 151,562 | 0.9918 +/- 0.0005 | 1024 | multi_cta | 3.910 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 286,330 | 294,368 | 0.9927 +/- 0.0004 | 512 | multi_cta | 1.826 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 95,242 | 134,576 | 0.9965 +/- 0.0003 | 4096 | multi_cta | 5.515 | noisy(3.8%) | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 103,749 | 119,179 | 0.9948 +/- 0.0003 | 256 | multi_cta | 5.071 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.41x** (range 1.36x..1.43x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **3.03x** | - | - | - | - | - | - | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 312,571 | 352,946 | 0.9363 +/- 0.0010 | 1290 | multi_cta | 3.276 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.4878 +/- 0.0021 | 25541 | multi_cta | 2.274 | noisy(5.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 887,531 | 887,531 | 0.9024 +/- 0.0015 | 161 | multi_cta | 1.154 | - | itopk=161,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,097,513 | 1,376,002 | 0.9418 +/- 0.0010 | 102 | multi_cta | 0.933 | - | itopk=102,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 248,764 | 343,752 | 0.9654 +/- 0.0007 | 1625 | multi_cta | 4.116 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.4878 +/- 0.0021 | 256 | multi_cta | 2.289 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **2.84x** (range 2.82x..2.91x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **3.51x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 250,537 | 283,051 | 0.9655 +/- 0.0007 | 1625 | multi_cta | 4.087 | tie | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.4878 +/- 0.0021 | 25541 | multi_cta | 2.274 | noisy(5.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 382,285 | 495,550 | 0.9661 +/- 0.0008 | 512 | multi_cta | 2.679 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 618,553 | 987,587 | 0.9776 +/- 0.0006 | 256 | multi_cta | 1.655 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 248,764 | 271,172 | 0.9654 +/- 0.0007 | 1625 | multi_cta | 4.116 | - | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.4878 +/- 0.0021 | 256 | multi_cta | 2.289 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.53x** (range 1.53x..1.53x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **2.47x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 100,662 | 137,068 | 0.9965 +/- 0.0002 | 4096 | multi_cta | 10.173 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.4878 +/- 0.0021 | 25541 | multi_cta | 2.274 | noisy(5.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 132,416 | 146,107 | 0.9915 +/- 0.0004 | 1024 | multi_cta | 7.733 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 330,720 | 345,666 | 0.9926 +/- 0.0003 | 512 | multi_cta | 3.096 | noisy(3.4%) | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 162,916 | 163,040 | 0.9900 +/- 0.0004 | 2580 | multi_cta | 6.285 | - | itopk=2580,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.4878 +/- 0.0021 | 256 | multi_cta | 2.289 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.32x** (range 1.31x..1.32x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **3.29x** | - | - | - | - | - | - | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 326,528 | 373,757 | 0.9365 +/- 0.0010 | 1290 | multi_cta | 25.424 | noisy(6.1%) | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.4878 +/- 0.0021 | 25541 | multi_cta | 16.226 | noisy(18.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 932,616 | 932,616 | 0.9023 +/- 0.0015 | 161 | multi_cta | 8.911 | noisy(5.2%) | itopk=161,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,169,189 | 1,760,473 | 0.9419 +/- 0.0010 | 102 | multi_cta | 7.197 | - | itopk=102,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 260,974 | 364,377 | 0.9654 +/- 0.0007 | 1625 | multi_cta | 31.994 | noisy(16.7%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.4878 +/- 0.0021 | 256 | multi_cta | 15.810 | noisy(4.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **2.86x** (range 2.69x..3.01x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **3.58x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 260,473 | 295,861 | 0.9655 +/- 0.0007 | 1625 | multi_cta | 31.889 | tie,noisy(19.1%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.4878 +/- 0.0021 | 25541 | multi_cta | 16.226 | noisy(18.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 391,406 | 422,593 | 0.9662 +/- 0.0008 | 512 | multi_cta | 21.141 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 652,480 | 1,051,540 | 0.9776 +/- 0.0006 | 256 | multi_cta | 12.929 | noisy(3.6%) | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 260,974 | 285,300 | 0.9654 +/- 0.0007 | 1625 | multi_cta | 31.994 | noisy(16.7%) | itopk=1625,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.4878 +/- 0.0021 | 256 | multi_cta | 15.810 | noisy(4.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.50x** (range 1.25x..1.52x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **2.50x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 111,587 | 143,016 | 0.9965 +/- 0.0002 | 4096 | multi_cta | 81.373 | noisy(19.5%) | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.4878 +/- 0.0021 | 25541 | multi_cta | 16.226 | noisy(18.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 138,625 | 151,732 | 0.9915 +/- 0.0004 | 1024 | multi_cta | 60.339 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 350,110 | 409,712 | 0.9926 +/- 0.0003 | 512 | multi_cta | 23.655 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 112,186 | 181,041 | 0.9965 +/- 0.0002 | 4096 | multi_cta | 80.917 | noisy(21.2%) | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.4878 +/- 0.0021 | 256 | multi_cta | 15.810 | noisy(4.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.24x** (range 1.12x..1.39x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **3.14x** | - | - | - | - | - | - | - |
