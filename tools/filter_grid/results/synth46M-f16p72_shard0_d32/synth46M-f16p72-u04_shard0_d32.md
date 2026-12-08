# synth46M-f16p72 / u04 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.04, actual=0.04002, source=`seed=1003`)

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
| 0.90 | scoreall | 4,006 | 4,050 | 0.9083 +/- 0.0018 | 512 | multi_cta | 0.250 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 3,763 | 3,763 | 0.9514 +/- 0.0014 | 128 | single_cta | 0.266 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,296 | 3,296 | 0.9382 +/- 0.0020 | 256 | multi_cta | 0.303 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,295 | 3,295 | 0.9652 +/- 0.0015 | 256 | multi_cta | 0.304 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 3,634 | 3,666 | 0.9309 +/- 0.0017 | 645 | multi_cta | 0.275 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,735 | 3,735 | 0.9080 +/- 0.0019 | 64 | single_cta | 0.268 | noisy(3.1%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.82x** (range 0.81x..0.83x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,586 | 3,777 | 0.9603 +/- 0.0013 | 1024 | multi_cta | 0.279 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,763 | 3,763 | 0.9514 +/- 0.0014 | 128 | single_cta | 0.266 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,198 | 3,249 | 0.9603 +/- 0.0015 | 323 | multi_cta | 0.313 | tie | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 3,295 | 3,295 | 0.9652 +/- 0.0015 | 256 | multi_cta | 0.304 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,952 | 3,427 | 0.9939 +/- 0.0005 | 4096 | multi_cta | 0.339 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,502 | 3,508 | 0.9511 +/- 0.0014 | 128 | single_cta | 0.286 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.89x** (range 0.89x..0.89x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.92x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,157 | 3,235 | 0.9938 +/- 0.0005 | 4096 | multi_cta | 0.317 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,352 | 3,428 | 0.9958 +/- 0.0004 | 1024 | single_cta | 0.298 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,232 | 2,289 | 0.9947 +/- 0.0004 | 2048 | multi_cta | 0.448 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 3,177 | 3,189 | 0.9930 +/- 0.0006 | 1024 | multi_cta | 0.315 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,952 | 2,994 | 0.9939 +/- 0.0005 | 4096 | multi_cta | 0.339 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,118 | 3,258 | 0.9958 +/- 0.0004 | 1024 | single_cta | 0.321 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.71x** (range 0.70x..0.71x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.01x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 223,485 | 226,904 | 0.9091 +/- 0.0018 | 512 | multi_cta | 0.286 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 210,368 | 210,368 | 0.9059 +/- 0.0019 | 1599 | multi_cta | 0.305 | noisy(20.9%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 194,418 | 194,418 | 0.9391 +/- 0.0020 | 256 | multi_cta | 0.329 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 192,290 | 192,290 | 0.9649 +/- 0.0015 | 256 | multi_cta | 0.333 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 171,566 | 189,498 | 0.9307 +/- 0.0016 | 645 | multi_cta | 0.373 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 202,885 | 202,885 | 0.9054 +/- 0.0019 | 64 | multi_cta | 0.315 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.87x** (range 0.85x..0.87x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 164,779 | 175,369 | 0.9614 +/- 0.0013 | 1024 | multi_cta | 0.388 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 174,818 | 175,782 | 0.9512 +/- 0.0014 | 3198 | multi_cta | 0.366 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 187,606 | 190,411 | 0.9610 +/- 0.0015 | 323 | multi_cta | 0.341 | tie | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 192,290 | 192,290 | 0.9649 +/- 0.0015 | 256 | multi_cta | 0.333 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 72,990 | 141,747 | 0.9945 +/- 0.0004 | 4096 | multi_cta | 0.877 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 162,086 | 162,998 | 0.9510 +/- 0.0014 | 128 | multi_cta | 0.395 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.14x** (range 1.13x..1.14x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.17x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 75,535 | 107,514 | 0.9944 +/- 0.0004 | 4096 | multi_cta | 0.847 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 62,029 | 93,202 | 0.9957 +/- 0.0004 | 25585 | multi_cta | 1.032 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 70,399 | 84,736 | 0.9954 +/- 0.0003 | 2048 | multi_cta | 0.909 | tie,noisy(11.9%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 136,802 | 144,750 | 0.9936 +/- 0.0005 | 1024 | multi_cta | 0.468 | tie,noisy(4.3%) | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 72,990 | 79,911 | 0.9945 +/- 0.0004 | 4096 | multi_cta | 0.877 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 60,231 | 91,939 | 0.9958 +/- 0.0004 | 1024 | multi_cta | 1.063 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.93x** (range 0.85x..0.95x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.81x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 441,698 | 441,698 | 0.9007 +/- 0.0024 | 512 | multi_cta | 1.337 | noisy(6.3%) | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 395,168 | 410,301 | 0.9073 +/- 0.0024 | 1599 | multi_cta | 1.432 | noisy(31.8%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 349,724 | 349,724 | 0.9391 +/- 0.0025 | 256 | multi_cta | 1.508 | noisy(4.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 344,030 | 504,371 | 0.9649 +/- 0.0019 | 256 | multi_cta | 1.546 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 434,462 | 467,291 | 0.9331 +/- 0.0021 | 645 | multi_cta | 1.228 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 398,294 | 398,294 | 0.9076 +/- 0.0024 | 64 | multi_cta | 1.342 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.79x** (range 0.78x..0.87x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 288,243 | 349,541 | 0.9619 +/- 0.0016 | 1024 | multi_cta | 1.827 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 347,230 | 349,539 | 0.9522 +/- 0.0018 | 3198 | multi_cta | 1.748 | noisy(8.3%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 246,557 | 319,684 | 0.9610 +/- 0.0019 | 323 | multi_cta | 2.112 | tie,noisy(3.1%) | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 344,030 | 380,926 | 0.9649 +/- 0.0019 | 256 | multi_cta | 1.546 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 91,894 | 340,016 | 0.9944 +/- 0.0005 | 4096 | multi_cta | 5.686 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 357,421 | 359,481 | 0.9523 +/- 0.0018 | 128 | multi_cta | 1.492 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.86x** (range 0.85x..0.90x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.19x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 91,744 | 138,349 | 0.9944 +/- 0.0005 | 4096 | multi_cta | 5.679 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 74,960 | 121,424 | 0.9958 +/- 0.0005 | 25585 | multi_cta | 7.054 | noisy(14.0%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 104,194 | 167,179 | 0.9954 +/- 0.0004 | 2048 | multi_cta | 4.973 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 199,843 | 221,001 | 0.9937 +/- 0.0007 | 1024 | multi_cta | 2.620 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 91,894 | 116,310 | 0.9944 +/- 0.0005 | 4096 | multi_cta | 5.686 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 74,455 | 118,218 | 0.9958 +/- 0.0005 | 1024 | multi_cta | 7.042 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.14x** (range 1.10x..1.14x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **2.18x** | - | - | - | - | - | - | - |
