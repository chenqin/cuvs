# deep10M-f16 / u16 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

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
| 0.90 | scoreall | 4,564 | 4,564 | 0.9044 +/- 0.0023 | 81 | single_cta | 0.219 | noisy(203.9%) | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,434 | 4,485 | 0.9504 +/- 0.0016 | 64 | single_cta | 0.226 | noisy(197.0%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,167 | 3,359 | 0.9931 +/- 0.0005 | 256 | multi_cta | 0.316 | noisy(202.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,051 | 3,249 | 0.9932 +/- 0.0005 | 256 | multi_cta | 0.328 | noisy(187.0%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 4,234 | 4,234 | 0.9044 +/- 0.0023 | 81 | single_cta | 0.236 | noisy(103.2%) | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 3,780 | 4,131 | 0.9914 +/- 0.0006 | 256 | single_cta | 0.265 | noisy(132.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.69x** (range 0.09x..5.00x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,528 | 4,532 | 0.9567 +/- 0.0015 | 256 | multi_cta | 0.221 | noisy(197.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 4,434 | 4,434 | 0.9504 +/- 0.0016 | 64 | single_cta | 0.226 | noisy(197.0%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,167 | 3,256 | 0.9931 +/- 0.0005 | 256 | multi_cta | 0.316 | noisy(202.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 3,051 | 3,143 | 0.9932 +/- 0.0005 | 256 | multi_cta | 0.328 | noisy(187.0%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 4,180 | 4,183 | 0.9567 +/- 0.0015 | 256 | multi_cta | 0.240 | noisy(132.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,780 | 3,939 | 0.9914 +/- 0.0006 | 256 | single_cta | 0.265 | noisy(132.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.70x** (range 0.10x..5.04x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,743 | 4,020 | 0.9959 +/- 0.0004 | 1024 | multi_cta | 0.267 | tie,noisy(200.4%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 4,078 | 4,097 | 0.9914 +/- 0.0006 | 256 | single_cta | 0.245 | noisy(199.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 3,167 | 3,173 | 0.9931 +/- 0.0005 | 256 | multi_cta | 0.316 | tie,noisy(202.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 3,051 | 3,058 | 0.9932 +/- 0.0005 | 256 | multi_cta | 0.328 | tie,noisy(187.0%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9850 +/- 0.0008 | 512 | multi_cta | 0.253 | noisy(131.1%) | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | 3,780 | 3,785 | 0.9914 +/- 0.0006 | 256 | single_cta | 0.265 | noisy(132.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.85x** (range 0.12x..6.10x) | - | - | - | - | - | tie | - |

## Batch config: `b1x8` (batch=1, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 33,607 | 33,607 | 0.9044 +/- 0.0040 | 81 | single_cta | 0.243 | - | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 29,868 | 30,319 | 0.9505 +/- 0.0028 | 64 | single_cta | 0.271 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 22,818 | 24,343 | 0.9933 +/- 0.0010 | 256 | multi_cta | 0.355 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 18,189 | 18,189 | 0.9932 +/- 0.0009 | 256 | multi_cta | 0.658 | noisy(18.4%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 14,042 | 14,042 | 0.9567 +/- 0.0026 | 256 | multi_cta | 0.865 | noisy(74.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 12,776 | 18,506 | 0.9914 +/- 0.0010 | 256 | single_cta | 0.957 | noisy(76.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.68x** (range 0.68x..0.68x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 30,641 | 30,908 | 0.9568 +/- 0.0026 | 256 | multi_cta | 0.263 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 29,868 | 29,872 | 0.9505 +/- 0.0028 | 64 | single_cta | 0.271 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 22,818 | 23,525 | 0.9933 +/- 0.0010 | 256 | multi_cta | 0.355 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 18,189 | 18,189 | 0.9932 +/- 0.0009 | 256 | multi_cta | 0.658 | noisy(18.4%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 14,042 | 14,042 | 0.9567 +/- 0.0026 | 256 | multi_cta | 0.865 | noisy(74.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 12,776 | 15,370 | 0.9914 +/- 0.0010 | 256 | single_cta | 0.957 | noisy(76.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.74x** (range 0.74x..0.76x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 26,385 | 27,923 | 0.9958 +/- 0.0007 | 1024 | multi_cta | 0.313 | tie | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 28,452 | 28,498 | 0.9913 +/- 0.0010 | 256 | single_cta | 0.289 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 22,818 | 22,871 | 0.9933 +/- 0.0010 | 256 | multi_cta | 0.355 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 18,189 | 18,189 | 0.9932 +/- 0.0009 | 256 | multi_cta | 0.658 | tie,noisy(18.4%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9850 +/- 0.0014 | 512 | multi_cta | 0.934 | noisy(76.0%) | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | 12,776 | 12,861 | 0.9914 +/- 0.0010 | 256 | single_cta | 0.957 | noisy(76.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.86x** (range 0.86x..0.87x) | - | - | - | - | - | tie | - |

## Batch config: `b8` (batch=8, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 34,571 | 34,571 | 0.9044 +/- 0.0014 | 81 | single_cta | 0.231 | - | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 31,739 | 32,662 | 0.9501 +/- 0.0010 | 400 | multi_cta | 0.252 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 23,316 | 23,778 | 0.9933 +/- 0.0003 | 256 | multi_cta | 0.343 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 22,489 | 23,031 | 0.9933 +/- 0.0003 | 256 | multi_cta | 0.356 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 32,104 | 32,104 | 0.9044 +/- 0.0014 | 81 | single_cta | 0.249 | - | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 27,745 | 30,275 | 0.9913 +/- 0.0004 | 256 | multi_cta | 0.288 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.67x** (range 0.67x..0.68x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 32,671 | 32,818 | 0.9563 +/- 0.0009 | 256 | multi_cta | 0.245 | noisy(8.2%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 31,739 | 31,741 | 0.9501 +/- 0.0010 | 400 | multi_cta | 0.252 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 23,316 | 23,530 | 0.9933 +/- 0.0003 | 256 | multi_cta | 0.343 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 22,489 | 22,740 | 0.9933 +/- 0.0003 | 256 | multi_cta | 0.356 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 30,437 | 30,610 | 0.9563 +/- 0.0009 | 256 | multi_cta | 0.263 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 27,745 | 28,890 | 0.9913 +/- 0.0004 | 256 | multi_cta | 0.288 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.77x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 26,889 | 29,242 | 0.9957 +/- 0.0003 | 1024 | multi_cta | 0.298 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 29,749 | 29,814 | 0.9913 +/- 0.0004 | 1601 | multi_cta | 0.269 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 23,316 | 23,332 | 0.9933 +/- 0.0003 | 256 | multi_cta | 0.343 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 22,489 | 22,508 | 0.9933 +/- 0.0003 | 256 | multi_cta | 0.356 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9852 +/- 0.0005 | 512 | multi_cta | 0.276 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | 27,745 | 27,781 | 0.9913 +/- 0.0004 | 256 | multi_cta | 0.288 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.87x** (range 0.87x..0.87x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 264,447 | 264,447 | 0.9044 +/- 0.0014 | 81 | single_cta | 0.242 | - | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 246,729 | 250,758 | 0.9509 +/- 0.0010 | 400 | multi_cta | 0.259 | noisy(30.3%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 184,761 | 184,761 | 0.9931 +/- 0.0003 | 256 | multi_cta | 0.346 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 178,820 | 178,820 | 0.9931 +/- 0.0003 | 256 | multi_cta | 0.358 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 245,437 | 245,437 | 0.9044 +/- 0.0014 | 81 | single_cta | 0.261 | - | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 182,437 | 232,050 | 0.9915 +/- 0.0004 | 256 | multi_cta | 0.351 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.70x** (range 0.69x..0.70x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 252,475 | 253,657 | 0.9562 +/- 0.0009 | 256 | multi_cta | 0.253 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 246,729 | 246,803 | 0.9509 +/- 0.0010 | 400 | multi_cta | 0.259 | noisy(30.3%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 184,761 | 184,761 | 0.9931 +/- 0.0003 | 256 | multi_cta | 0.346 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 178,820 | 178,820 | 0.9931 +/- 0.0003 | 256 | multi_cta | 0.358 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 234,073 | 235,209 | 0.9561 +/- 0.0009 | 256 | multi_cta | 0.273 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 182,437 | 204,933 | 0.9915 +/- 0.0004 | 256 | multi_cta | 0.351 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.73x** (range 0.72x..0.73x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 173,009 | 206,498 | 0.9959 +/- 0.0002 | 1024 | multi_cta | 0.370 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 193,112 | 195,527 | 0.9914 +/- 0.0004 | 1601 | multi_cta | 0.331 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 184,761 | 184,761 | 0.9931 +/- 0.0003 | 256 | multi_cta | 0.346 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 178,820 | 178,820 | 0.9931 +/- 0.0003 | 256 | multi_cta | 0.358 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9851 +/- 0.0005 | 512 | multi_cta | 0.292 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | 182,437 | 183,239 | 0.9915 +/- 0.0004 | 256 | multi_cta | 0.351 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.07x** (range 1.05x..1.08x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,061,039 | 1,061,039 | 0.9044 +/- 0.0018 | 81 | single_cta | 0.520 | noisy(34.2%) | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 771,954 | 1,013,647 | 0.9507 +/- 0.0012 | 400 | multi_cta | 0.694 | noisy(6.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 537,483 | 537,483 | 0.9810 +/- 0.0008 | 128 | multi_cta | 1.008 | - | itopk=128,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 511,104 | 820,170 | 0.9810 +/- 0.0008 | 128 | multi_cta | 1.058 | - | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,103,270 | 1,103,270 | 0.9059 +/- 0.0018 | 81 | single_cta | 0.504 | noisy(57.8%) | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 416,135 | 903,113 | 0.9914 +/- 0.0005 | 256 | multi_cta | 1.250 | noisy(23.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.51x** (range 0.48x..0.72x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 731,454 | 782,607 | 0.9563 +/- 0.0012 | 256 | multi_cta | 0.751 | noisy(5.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 771,954 | 775,347 | 0.9507 +/- 0.0012 | 400 | multi_cta | 0.694 | noisy(6.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 537,483 | 537,483 | 0.9810 +/- 0.0008 | 128 | multi_cta | 1.008 | - | itopk=128,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 511,104 | 629,466 | 0.9810 +/- 0.0008 | 128 | multi_cta | 1.058 | - | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 711,946 | 763,584 | 0.9563 +/- 0.0012 | 256 | multi_cta | 0.778 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 416,135 | 636,744 | 0.9914 +/- 0.0005 | 256 | multi_cta | 1.250 | noisy(23.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.73x** (range 0.71x..0.78x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 295,424 | 368,939 | 0.9959 +/- 0.0003 | 1024 | multi_cta | 1.796 | tie,noisy(6.3%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 417,639 | 420,888 | 0.9915 +/- 0.0005 | 1601 | multi_cta | 1.278 | noisy(10.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 326,211 | 383,162 | 0.9933 +/- 0.0004 | 256 | multi_cta | 1.627 | tie,noisy(15.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 317,732 | 370,019 | 0.9933 +/- 0.0004 | 256 | multi_cta | 1.671 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9852 +/- 0.0006 | 512 | multi_cta | 1.253 | noisy(4.6%) | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | 416,135 | 423,649 | 0.9914 +/- 0.0005 | 256 | multi_cta | 1.250 | noisy(23.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.10x** (range 0.90x..1.13x) | - | - | - | - | - | tie | - |

## Batch config: `b1024` (batch=1024, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,323,988 | 2,323,988 | 0.9044 +/- 0.0014 | 81 | single_cta | 0.441 | - | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 940,386 | 1,458,158 | 0.9407 +/- 0.0011 | 801 | multi_cta | 1.093 | noisy(12.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,004,357 | 2,004,357 | 0.9085 +/- 0.0014 | 32 | single_cta | 0.511 | - | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 1,946,722 | 1,946,722 | 0.9095 +/- 0.0014 | 32 | single_cta | 0.526 | - | itopk=32,sw=2,it=0,rs=2,sg=4 |
| 0.90 | auto | 2,225,253 | 2,225,253 | 0.9044 +/- 0.0014 | 81 | single_cta | 0.460 | - | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 455,735 | 1,191,927 | 0.9787 +/- 0.0006 | 256 | multi_cta | 2.247 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.86x** (range 0.86x..0.86x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,272,572 | 1,510,525 | 0.9560 +/- 0.0009 | 256 | multi_cta | 0.805 | noisy(8.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 459,770 | 823,049 | 0.9787 +/- 0.0006 | 1601 | multi_cta | 2.227 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,156,930 | 1,539,233 | 0.9841 +/- 0.0006 | 128 | multi_cta | 0.885 | noisy(8.2%) | itopk=128,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,055,836 | 1,462,986 | 0.9841 +/- 0.0006 | 128 | multi_cta | 0.970 | noisy(7.4%) | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,230,567 | 1,464,056 | 0.9560 +/- 0.0009 | 256 | multi_cta | 0.832 | noisy(8.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 455,735 | 724,143 | 0.9787 +/- 0.0006 | 256 | multi_cta | 2.247 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.91x** (range 0.84x..0.99x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 373,071 | 564,926 | 0.9960 +/- 0.0002 | 1024 | multi_cta | 2.745 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 186,478 | 249,682 | 0.9934 +/- 0.0003 | 3202 | multi_cta | 5.491 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 667,993 | 876,842 | 0.9944 +/- 0.0003 | 256 | multi_cta | 1.533 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 602,909 | 800,100 | 0.9946 +/- 0.0003 | 256 | multi_cta | 1.698 | tie | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9853 +/- 0.0005 | 512 | multi_cta | 1.451 | noisy(4.7%) | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | 188,393 | 250,221 | 0.9934 +/- 0.0003 | 512 | multi_cta | 5.435 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.79x** (range 1.79x..1.79x) | - | - | - | - | - | tie | - |

## Batch config: `b1024x8` (batch=1024, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 3,041,677 | 3,041,677 | 0.9044 +/- 0.0014 | 81 | single_cta | 3.129 | noisy(10.1%) | itopk=81,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 1,215,517 | 1,915,238 | 0.9407 +/- 0.0011 | 801 | multi_cta | 7.820 | noisy(31.2%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,652,486 | 2,652,486 | 0.9088 +/- 0.0014 | 32 | single_cta | 3.361 | noisy(5.6%) | itopk=32,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 2,585,793 | 2,585,793 | 0.9093 +/- 0.0014 | 32 | single_cta | 3.354 | noisy(4.6%) | itopk=32,sw=2,it=0,rs=2,sg=4 |
| 0.90 | auto | 3,065,810 | 3,065,810 | 0.9059 +/- 0.0014 | 81 | single_cta | 3.059 | noisy(6.6%) | itopk=81,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 562,684 | 1,610,629 | 0.9787 +/- 0.0006 | 256 | multi_cta | 14.947 | noisy(18.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.87x** (range 0.80x..0.94x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,445,822 | 2,008,151 | 0.9574 +/- 0.0009 | 256 | multi_cta | 5.834 | noisy(5.8%) | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 648,951 | 1,077,196 | 0.9787 +/- 0.0006 | 1601 | multi_cta | 15.996 | noisy(14.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,287,284 | 1,904,501 | 0.9840 +/- 0.0006 | 128 | multi_cta | 6.699 | noisy(10.9%) | itopk=128,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,143,963 | 1,801,712 | 0.9841 +/- 0.0006 | 128 | multi_cta | 7.353 | noisy(8.9%) | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,507,483 | 1,901,275 | 0.9561 +/- 0.0009 | 256 | multi_cta | 5.726 | noisy(14.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 562,684 | 944,753 | 0.9787 +/- 0.0006 | 256 | multi_cta | 14.947 | noisy(18.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.89x** (range 0.79x..0.93x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 396,013 | 616,777 | 0.9960 +/- 0.0002 | 1024 | multi_cta | 20.911 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 226,951 | 324,547 | 0.9934 +/- 0.0003 | 3202 | multi_cta | 36.771 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 717,128 | 960,480 | 0.9945 +/- 0.0003 | 256 | multi_cta | 11.737 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 639,646 | 860,391 | 0.9946 +/- 0.0003 | 256 | multi_cta | 12.979 | tie | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9854 +/- 0.0005 | 512 | multi_cta | 10.561 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | 230,525 | 307,343 | 0.9934 +/- 0.0003 | 512 | multi_cta | 36.264 | noisy(4.0%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.81x** (range 1.74x..1.84x) | - | - | - | - | - | tie | - |
