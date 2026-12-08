# synth46M-f16p72 / m04 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `mixed` / `dataset` (nominal pass=0.04, actual=0.04003, source=`file=filters/m04/filter.u32bin`)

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
| 0.90 | scoreall | 3,718 | 3,769 | 0.9463 +/- 0.0015 | 1290 | multi_cta | 0.269 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 3,511 | 3,735 | 0.9824 +/- 0.0009 | 512 | single_cta | 0.285 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,128 | 3,128 | 0.9168 +/- 0.0022 | 256 | multi_cta | 0.320 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,018 | 3,018 | 0.9300 +/- 0.0019 | 256 | multi_cta | 0.331 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,940 | 2,940 | 0.9169 +/- 0.0021 | 256 | multi_cta | 0.340 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,939 | 2,939 | 0.9158 +/- 0.0022 | 256 | single_cta | 0.340 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.84x** (range 0.84x..0.84x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,675 | 3,696 | 0.9536 +/- 0.0014 | 1290 | multi_cta | 0.272 | tie | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 3,511 | 3,599 | 0.9824 +/- 0.0009 | 512 | single_cta | 0.285 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,998 | 3,019 | 0.9559 +/- 0.0015 | 512 | multi_cta | 0.334 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,924 | 2,927 | 0.9504 +/- 0.0016 | 323 | multi_cta | 0.342 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,758 | 2,766 | 0.9514 +/- 0.0016 | 323 | multi_cta | 0.363 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 1,411 | 2,226 | 0.9890 +/- 0.0007 | 2048 | single_cta | 0.709 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.82x** (range 0.82x..0.82x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 3,086 | 3,107 | 0.9919 +/- 0.0006 | 4096 | multi_cta | 0.324 | tie | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 3,164 | 3,256 | 0.9927 +/- 0.0006 | 1024 | single_cta | 0.317 | noisy(11.9%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9895 +/- 0.0006 | 2048 | multi_cta | 0.672 | tie | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9871 +/- 0.0007 | 1024 | multi_cta | 0.356 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9869 +/- 0.0007 | 1024 | multi_cta | 0.377 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9890 +/- 0.0007 | 2048 | single_cta | 0.709 | - | itopk=2048,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 176,084 | 176,084 | 0.9492 +/- 0.0015 | 1290 | multi_cta | 0.363 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 158,108 | 171,295 | 0.9588 +/- 0.0014 | 6395 | multi_cta | 0.406 | noisy(15.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 177,741 | 177,741 | 0.9189 +/- 0.0021 | 256 | multi_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 171,304 | 171,304 | 0.9341 +/- 0.0019 | 256 | multi_cta | 0.374 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 167,203 | 167,203 | 0.9193 +/- 0.0021 | 256 | multi_cta | 0.383 | noisy(6.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 167,224 | 167,224 | 0.9203 +/- 0.0021 | 256 | multi_cta | 0.383 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.01x** (range 1.00x..1.01x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 172,607 | 175,696 | 0.9567 +/- 0.0014 | 1290 | multi_cta | 0.371 | - | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 158,108 | 160,087 | 0.9588 +/- 0.0014 | 6395 | multi_cta | 0.406 | noisy(15.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 150,528 | 157,969 | 0.9606 +/- 0.0015 | 512 | multi_cta | 0.425 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 165,596 | 166,208 | 0.9518 +/- 0.0016 | 323 | multi_cta | 0.386 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 156,601 | 157,013 | 0.9512 +/- 0.0016 | 323 | multi_cta | 0.409 | noisy(4.0%) | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 47,487 | 116,769 | 0.9907 +/- 0.0006 | 2048 | multi_cta | 1.348 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.87x** (range 0.87x..0.87x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.96x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 73,665 | 75,087 | 0.9905 +/- 0.0007 | 4096 | multi_cta | 0.869 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 60,277 | 71,794 | 0.9933 +/- 0.0006 | 25582 | multi_cta | 1.062 | noisy(7.7%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 49,261 | 49,420 | 0.9901 +/- 0.0007 | 1024 | multi_cta | 1.299 | tie | itopk=1024,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | not reached | - | 0.9885 +/- 0.0007 | 1024 | multi_cta | 0.617 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9885 +/- 0.0007 | 1024 | multi_cta | 0.639 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 47,487 | 48,728 | 0.9907 +/- 0.0006 | 2048 | multi_cta | 1.348 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.67x** (range 0.67x..0.67x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 230,691 | 340,782 | 0.9493 +/- 0.0019 | 1290 | multi_cta | 2.398 | noisy(3.7%) | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 346,247 | 346,247 | 0.9013 +/- 0.0025 | 3198 | multi_cta | 1.537 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 328,670 | 328,670 | 0.9200 +/- 0.0026 | 256 | multi_cta | 1.624 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 319,967 | 399,006 | 0.9338 +/- 0.0023 | 256 | multi_cta | 1.657 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 332,132 | 332,132 | 0.9198 +/- 0.0026 | 256 | multi_cta | 1.607 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 329,716 | 396,055 | 0.9192 +/- 0.0027 | 256 | multi_cta | 1.611 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.42x** (range 1.37x..1.44x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 229,479 | 230,568 | 0.9562 +/- 0.0017 | 1290 | multi_cta | 2.382 | noisy(7.1%) | itopk=1290,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 212,837 | 232,420 | 0.9584 +/- 0.0018 | 6395 | multi_cta | 2.600 | noisy(22.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 268,110 | 285,095 | 0.9603 +/- 0.0018 | 512 | multi_cta | 1.940 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 231,380 | 250,925 | 0.9514 +/- 0.0020 | 323 | multi_cta | 2.249 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 232,038 | 246,899 | 0.9515 +/- 0.0020 | 323 | multi_cta | 2.263 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 86,750 | 225,178 | 0.9908 +/- 0.0008 | 2048 | multi_cta | 6.109 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.17x** (range 1.08x..1.19x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 91,508 | 95,304 | 0.9905 +/- 0.0009 | 4096 | multi_cta | 5.693 | tie | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 74,340 | 89,548 | 0.9933 +/- 0.0007 | 25582 | multi_cta | 7.260 | noisy(15.8%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 83,688 | 108,264 | 0.9913 +/- 0.0007 | 2048 | multi_cta | 6.185 | tie,noisy(4.8%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9884 +/- 0.0009 | 1024 | multi_cta | 3.184 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9886 +/- 0.0009 | 1024 | multi_cta | 3.210 | noisy(7.3%) | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 86,750 | 89,520 | 0.9908 +/- 0.0008 | 2048 | multi_cta | 6.109 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.91x** (range 0.90x..0.95x) | - | - | - | - | - | tie | - |
