# synth46M-f16p72 / u50 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.5, actual=0.50018, source=`seed=1005`)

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
| 0.90 | scoreall | 7,219 | 7,314 | 0.9062 +/- 0.0028 | 40 | single_cta | 0.139 | - | itopk=40,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,172 | 4,172 | 0.9660 +/- 0.0017 | 128 | single_cta | 0.240 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,944 | 2,944 | 0.9737 +/- 0.0015 | 256 | multi_cta | 0.340 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,810 | 2,810 | 0.9748 +/- 0.0014 | 256 | multi_cta | 0.356 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,791 | 2,791 | 0.9738 +/- 0.0014 | 256 | multi_cta | 0.358 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,780 | 2,780 | 0.9740 +/- 0.0014 | 256 | single_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.41x** (range 0.41x..0.41x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,172 | 4,189 | 0.9660 +/- 0.0017 | 161 | multi_cta | 0.240 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 4,172 | 4,172 | 0.9660 +/- 0.0017 | 128 | single_cta | 0.240 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,944 | 2,944 | 0.9737 +/- 0.0015 | 256 | multi_cta | 0.340 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,810 | 2,810 | 0.9748 +/- 0.0014 | 256 | multi_cta | 0.356 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,791 | 2,791 | 0.9738 +/- 0.0014 | 256 | multi_cta | 0.358 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 2,780 | 2,780 | 0.9740 +/- 0.0014 | 256 | single_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.71x** (range 0.70x..0.71x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,055 | 3,895 | 0.9950 +/- 0.0006 | 1024 | multi_cta | 0.327 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,650 | 3,732 | 0.9931 +/- 0.0007 | 512 | single_cta | 0.274 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9882 +/- 0.0009 | 512 | multi_cta | 0.364 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9887 +/- 0.0009 | 512 | multi_cta | 0.380 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9871 +/- 0.0010 | 512 | multi_cta | 0.381 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.9867 +/- 0.0010 | 512 | single_cta | 0.382 | - | itopk=512,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 424,326 | 424,326 | 0.9062 +/- 0.0028 | 40 | single_cta | 0.151 | noisy(54.1%) | itopk=40,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 236,212 | 236,212 | 0.9650 +/- 0.0017 | 256 | multi_cta | 0.271 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 170,498 | 170,498 | 0.9735 +/- 0.0015 | 256 | multi_cta | 0.375 | noisy(19.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 163,220 | 163,220 | 0.9748 +/- 0.0014 | 256 | multi_cta | 0.392 | noisy(3.3%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 162,061 | 162,061 | 0.9735 +/- 0.0015 | 256 | multi_cta | 0.395 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 161,514 | 161,514 | 0.9730 +/- 0.0015 | 256 | multi_cta | 0.396 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.40x** (range 0.33x..0.74x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 237,181 | 317,664 | 0.9761 +/- 0.0014 | 256 | multi_cta | 0.270 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 236,212 | 236,212 | 0.9650 +/- 0.0017 | 256 | multi_cta | 0.271 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 170,498 | 170,498 | 0.9735 +/- 0.0015 | 256 | multi_cta | 0.375 | tie,noisy(19.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 163,220 | 163,220 | 0.9748 +/- 0.0014 | 256 | multi_cta | 0.392 | tie,noisy(3.3%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 162,061 | 162,061 | 0.9735 +/- 0.0015 | 256 | multi_cta | 0.395 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 161,514 | 161,514 | 0.9730 +/- 0.0015 | 256 | multi_cta | 0.396 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.72x** (range 0.58x..0.72x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 214,810 | 216,393 | 0.9907 +/- 0.0008 | 512 | multi_cta | 0.298 | tie | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 172,197 | 181,711 | 0.9916 +/- 0.0008 | 1024 | multi_cta | 0.372 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 140,646 | 141,998 | 0.9908 +/- 0.0008 | 512 | multi_cta | 0.455 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 140,769 | 142,573 | 0.9912 +/- 0.0008 | 512 | multi_cta | 0.455 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 134,729 | 135,603 | 0.9905 +/- 0.0008 | 512 | multi_cta | 0.475 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 134,327 | 136,110 | 0.9912 +/- 0.0008 | 512 | multi_cta | 0.476 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.65x** (range 0.65x..0.66x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.66x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,491,694 | 1,491,694 | 0.9179 +/- 0.0033 | 40 | single_cta | 0.371 | noisy(12.5%) | itopk=40,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 1,071,995 | 1,071,995 | 0.9399 +/- 0.0028 | 128 | multi_cta | 0.509 | noisy(20.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 419,371 | 419,371 | 0.9363 +/- 0.0030 | 64 | multi_cta | 1.257 | noisy(31.8%) | itopk=64,sw=1,it=64,rs=2 |
| 0.90 | twohop_stones | 477,819 | 477,819 | 0.9488 +/- 0.0026 | 128 | multi_cta | 1.111 | noisy(9.8%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 506,699 | 506,699 | 0.9465 +/- 0.0027 | 128 | multi_cta | 1.085 | noisy(10.6%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 313,298 | 313,298 | 0.9735 +/- 0.0018 | 256 | multi_cta | 1.842 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.28x** (range 0.20x..0.31x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.32x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 829,931 | 1,018,077 | 0.9650 +/- 0.0021 | 161 | multi_cta | 0.661 | tie,noisy(10.0%) | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 847,466 | 981,451 | 0.9650 +/- 0.0021 | 256 | multi_cta | 0.656 | noisy(11.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 385,195 | 404,100 | 0.9669 +/- 0.0021 | 161 | multi_cta | 1.548 | tie | itopk=161,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 300,639 | 469,696 | 0.9744 +/- 0.0018 | 256 | multi_cta | 1.815 | noisy(5.7%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 480,570 | 484,149 | 0.9506 +/- 0.0026 | 128 | multi_cta | 1.276 | noisy(13.1%) | itopk=128,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 313,298 | 313,298 | 0.9735 +/- 0.0018 | 256 | multi_cta | 1.842 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.46x** (range 0.46x..0.51x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 398,673 | 405,847 | 0.9908 +/- 0.0010 | 512 | multi_cta | 1.406 | tie,noisy(29.3%) | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 369,905 | 395,746 | 0.9916 +/- 0.0010 | 1024 | multi_cta | 1.714 | noisy(23.6%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 235,879 | 238,844 | 0.9908 +/- 0.0010 | 512 | multi_cta | 2.247 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 234,237 | 238,618 | 0.9911 +/- 0.0010 | 512 | multi_cta | 2.251 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 244,044 | 246,257 | 0.9906 +/- 0.0010 | 512 | multi_cta | 2.388 | noisy(9.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 243,591 | 246,869 | 0.9908 +/- 0.0010 | 512 | multi_cta | 2.341 | noisy(4.6%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.59x** (range 0.56x..0.77x) | - | - | - | - | - | tie | - |
