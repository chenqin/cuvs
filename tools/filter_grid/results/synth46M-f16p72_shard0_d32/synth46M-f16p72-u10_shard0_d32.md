# synth46M-f16p72 / u10 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.1, actual=0.10009, source=`seed=1009`)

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
| 0.90 | scoreall | 4,343 | 4,359 | 0.9021 +/- 0.0024 | 81 | single_cta | 0.230 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 4,228 | 4,360 | 0.9362 +/- 0.0017 | 64 | single_cta | 0.237 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,120 | 3,120 | 0.9752 +/- 0.0013 | 256 | multi_cta | 0.321 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,185 | 3,185 | 0.9790 +/- 0.0012 | 256 | multi_cta | 0.314 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 4,029 | 4,033 | 0.9021 +/- 0.0024 | 81 | single_cta | 0.248 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 3,256 | 3,256 | 0.9921 +/- 0.0006 | 512 | single_cta | 0.307 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.72x** (range 0.72x..0.72x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.73x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,030 | 4,066 | 0.9562 +/- 0.0014 | 323 | multi_cta | 0.248 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 3,673 | 3,972 | 0.9662 +/- 0.0013 | 128 | single_cta | 0.274 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,120 | 3,120 | 0.9752 +/- 0.0013 | 256 | multi_cta | 0.321 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 3,185 | 3,185 | 0.9790 +/- 0.0012 | 256 | multi_cta | 0.314 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,757 | 3,834 | 0.9688 +/- 0.0012 | 512 | multi_cta | 0.266 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,256 | 3,256 | 0.9921 +/- 0.0006 | 512 | single_cta | 0.307 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.77x** (range 0.77x..0.77x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.79x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,299 | 3,402 | 0.9944 +/- 0.0004 | 2048 | multi_cta | 0.303 | tie | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,295 | 3,382 | 0.9921 +/- 0.0006 | 512 | single_cta | 0.305 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,646 | 1,949 | 0.9938 +/- 0.0006 | 512 | multi_cta | 0.607 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 2,917 | 2,959 | 0.9920 +/- 0.0007 | 512 | multi_cta | 0.343 | tie | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 3,103 | 3,188 | 0.9943 +/- 0.0005 | 2048 | multi_cta | 0.322 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,256 | 3,256 | 0.9921 +/- 0.0006 | 512 | single_cta | 0.307 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.50x** (range 0.50x..0.50x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.88x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 251,044 | 251,044 | 0.9021 +/- 0.0024 | 81 | single_cta | 0.255 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 236,969 | 237,286 | 0.9367 +/- 0.0017 | 639 | multi_cta | 0.270 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 177,583 | 177,583 | 0.9760 +/- 0.0013 | 256 | multi_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 174,986 | 174,986 | 0.9796 +/- 0.0012 | 256 | multi_cta | 0.366 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 233,436 | 233,436 | 0.9021 +/- 0.0024 | 81 | single_cta | 0.274 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 146,228 | 146,228 | 0.9919 +/- 0.0006 | 512 | multi_cta | 0.438 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.71x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 181,511 | 187,834 | 0.9645 +/- 0.0013 | 406 | multi_cta | 0.353 | - | itopk=406,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 199,753 | 220,654 | 0.9670 +/- 0.0013 | 1279 | multi_cta | 0.324 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 177,583 | 177,583 | 0.9760 +/- 0.0013 | 256 | multi_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 174,986 | 174,986 | 0.9796 +/- 0.0012 | 256 | multi_cta | 0.366 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 208,150 | 213,346 | 0.9681 +/- 0.0012 | 512 | multi_cta | 0.307 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 146,228 | 146,228 | 0.9919 +/- 0.0006 | 512 | multi_cta | 0.438 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.98x** (range 0.98x..0.98x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 127,284 | 148,892 | 0.9951 +/- 0.0004 | 2048 | multi_cta | 0.503 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 148,976 | 153,015 | 0.9919 +/- 0.0006 | 5115 | multi_cta | 0.430 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 74,100 | 94,385 | 0.9934 +/- 0.0006 | 512 | multi_cta | 0.864 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 162,017 | 163,112 | 0.9910 +/- 0.0008 | 512 | multi_cta | 0.395 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 124,333 | 141,840 | 0.9942 +/- 0.0004 | 2048 | multi_cta | 0.515 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 146,228 | 146,228 | 0.9919 +/- 0.0006 | 512 | multi_cta | 0.438 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.58x** (range 0.58x..0.58x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.27x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,029,098 | 1,029,098 | 0.9021 +/- 0.0030 | 81 | single_cta | 0.519 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 666,247 | 777,141 | 0.9374 +/- 0.0022 | 639 | multi_cta | 0.790 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 538,332 | 799,409 | 0.9519 +/- 0.0024 | 128 | multi_cta | 0.998 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 532,081 | 921,242 | 0.9589 +/- 0.0022 | 128 | multi_cta | 0.992 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 1,087,603 | 1,087,603 | 0.9021 +/- 0.0030 | 81 | single_cta | 0.498 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 196,666 | 196,666 | 0.9918 +/- 0.0007 | 512 | multi_cta | 2.673 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.52x** (range 0.52x..0.52x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 550,597 | 647,960 | 0.9562 +/- 0.0018 | 323 | multi_cta | 0.962 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 378,702 | 544,337 | 0.9671 +/- 0.0016 | 1279 | multi_cta | 1.437 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 538,332 | 547,695 | 0.9519 +/- 0.0024 | 128 | multi_cta | 0.998 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 532,081 | 591,090 | 0.9589 +/- 0.0022 | 128 | multi_cta | 0.992 | tie | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 422,994 | 697,581 | 0.9715 +/- 0.0014 | 512 | multi_cta | 1.288 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 196,666 | 196,666 | 0.9918 +/- 0.0007 | 512 | multi_cta | 2.673 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.98x** (range 0.98x..0.98x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 170,203 | 244,986 | 0.9950 +/- 0.0005 | 2048 | multi_cta | 3.051 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 191,869 | 219,019 | 0.9918 +/- 0.0007 | 5115 | multi_cta | 2.715 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 174,198 | 205,150 | 0.9935 +/- 0.0008 | 512 | multi_cta | 3.018 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 275,350 | 279,477 | 0.9910 +/- 0.0010 | 512 | multi_cta | 1.896 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 179,203 | 227,222 | 0.9942 +/- 0.0006 | 2048 | multi_cta | 2.980 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 196,666 | 196,666 | 0.9918 +/- 0.0007 | 512 | multi_cta | 2.673 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.02x** (range 1.02x..1.02x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.62x** | - | - | - | - | - | - | - |
