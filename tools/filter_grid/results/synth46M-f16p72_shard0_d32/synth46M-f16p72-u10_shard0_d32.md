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
| 0.90 | scoreall | 4,343 | 4,360 | 0.9021 +/- 0.0024 | 81 | single_cta | 0.230 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 4,228 | 4,362 | 0.9362 +/- 0.0017 | 64 | single_cta | 0.236 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,206 | 3,206 | 0.9751 +/- 0.0013 | 256 | multi_cta | 0.312 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,185 | 3,185 | 0.9791 +/- 0.0012 | 256 | multi_cta | 0.314 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 4,025 | 4,031 | 0.9021 +/- 0.0024 | 81 | single_cta | 0.248 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 3,256 | 3,256 | 0.9920 +/- 0.0006 | 512 | single_cta | 0.307 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.74x** (range 0.72x..0.74x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,030 | 4,067 | 0.9564 +/- 0.0014 | 323 | multi_cta | 0.248 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 3,686 | 3,979 | 0.9661 +/- 0.0013 | 128 | single_cta | 0.272 | noisy(14.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,206 | 3,206 | 0.9751 +/- 0.0013 | 256 | multi_cta | 0.312 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 3,185 | 3,185 | 0.9791 +/- 0.0012 | 256 | multi_cta | 0.314 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,761 | 3,835 | 0.9687 +/- 0.0012 | 512 | multi_cta | 0.266 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,256 | 3,256 | 0.9920 +/- 0.0006 | 512 | single_cta | 0.307 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.80x** (range 0.77x..0.80x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,305 | 3,402 | 0.9944 +/- 0.0004 | 2048 | multi_cta | 0.303 | tie | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,297 | 3,385 | 0.9920 +/- 0.0006 | 512 | single_cta | 0.304 | noisy(12.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,645 | 1,963 | 0.9938 +/- 0.0006 | 512 | multi_cta | 0.608 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 2,917 | 2,958 | 0.9920 +/- 0.0007 | 512 | multi_cta | 0.343 | tie | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 3,103 | 3,190 | 0.9944 +/- 0.0005 | 2048 | multi_cta | 0.322 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,256 | 3,256 | 0.9920 +/- 0.0006 | 512 | single_cta | 0.307 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.50x** (range 0.50x..0.50x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.88x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 251,102 | 251,102 | 0.9021 +/- 0.0024 | 81 | single_cta | 0.255 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 236,969 | 238,016 | 0.9365 +/- 0.0017 | 639 | multi_cta | 0.270 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 177,326 | 177,326 | 0.9758 +/- 0.0013 | 256 | multi_cta | 0.361 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 174,988 | 174,988 | 0.9795 +/- 0.0012 | 256 | multi_cta | 0.366 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 232,894 | 232,894 | 0.9021 +/- 0.0024 | 81 | single_cta | 0.275 | - | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 145,509 | 145,509 | 0.9919 +/- 0.0006 | 512 | multi_cta | 0.440 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.71x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 226,207 | 228,132 | 0.9559 +/- 0.0015 | 323 | multi_cta | 0.283 | noisy(39.6%) | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 206,613 | 223,578 | 0.9670 +/- 0.0013 | 1279 | multi_cta | 0.311 | noisy(20.3%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 177,326 | 177,326 | 0.9758 +/- 0.0013 | 256 | multi_cta | 0.361 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 174,988 | 174,988 | 0.9795 +/- 0.0012 | 256 | multi_cta | 0.366 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 208,100 | 213,092 | 0.9681 +/- 0.0012 | 512 | multi_cta | 0.308 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 145,509 | 145,509 | 0.9919 +/- 0.0006 | 512 | multi_cta | 0.440 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.78x** (range 0.78x..1.21x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 129,619 | 148,793 | 0.9943 +/- 0.0004 | 2048 | multi_cta | 0.494 | tie,noisy(3.5%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 148,976 | 152,978 | 0.9918 +/- 0.0006 | 5115 | multi_cta | 0.430 | noisy(14.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 74,211 | 94,491 | 0.9935 +/- 0.0006 | 512 | multi_cta | 0.862 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 162,022 | 163,176 | 0.9910 +/- 0.0008 | 512 | multi_cta | 0.395 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 120,176 | 140,463 | 0.9942 +/- 0.0004 | 2048 | multi_cta | 0.533 | noisy(3.7%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 145,509 | 145,509 | 0.9919 +/- 0.0006 | 512 | multi_cta | 0.440 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.57x** (range 0.57x..0.59x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.25x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,088,937 | 1,088,937 | 0.9021 +/- 0.0030 | 81 | single_cta | 0.497 | noisy(8.3%) | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 647,820 | 776,851 | 0.9371 +/- 0.0022 | 639 | multi_cta | 0.816 | noisy(12.4%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 456,050 | 456,050 | 0.9517 +/- 0.0024 | 128 | multi_cta | 1.466 | noisy(63.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 530,569 | 921,103 | 0.9590 +/- 0.0022 | 128 | multi_cta | 0.994 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 1,027,505 | 1,027,505 | 0.9021 +/- 0.0030 | 81 | single_cta | 0.604 | noisy(14.4%) | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 196,666 | 196,666 | 0.9918 +/- 0.0007 | 512 | multi_cta | 2.673 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.42x** (range 0.24x..0.52x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.49x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 550,597 | 648,040 | 0.9562 +/- 0.0018 | 323 | multi_cta | 0.962 | - | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 429,771 | 554,387 | 0.9672 +/- 0.0016 | 1279 | multi_cta | 1.380 | noisy(34.4%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 456,050 | 456,050 | 0.9517 +/- 0.0024 | 128 | multi_cta | 1.466 | noisy(63.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 530,569 | 589,875 | 0.9590 +/- 0.0022 | 128 | multi_cta | 0.994 | tie | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 422,994 | 691,479 | 0.9714 +/- 0.0014 | 512 | multi_cta | 1.277 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 196,666 | 196,666 | 0.9918 +/- 0.0007 | 512 | multi_cta | 2.673 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.83x** (range 0.49x..0.98x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.96x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 172,449 | 241,328 | 0.9942 +/- 0.0005 | 2048 | multi_cta | 3.005 | tie,noisy(4.1%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 191,869 | 219,030 | 0.9918 +/- 0.0007 | 5115 | multi_cta | 2.846 | noisy(16.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 173,333 | 204,573 | 0.9935 +/- 0.0008 | 512 | multi_cta | 3.008 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 275,350 | 279,531 | 0.9910 +/- 0.0010 | 512 | multi_cta | 1.912 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 165,828 | 240,169 | 0.9942 +/- 0.0006 | 2048 | multi_cta | 3.126 | noisy(8.2%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 196,666 | 196,666 | 0.9918 +/- 0.0007 | 512 | multi_cta | 2.673 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.01x** (range 1.00x..1.05x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.60x** | - | - | - | - | - | - | - |
