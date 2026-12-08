# deep10M-f16 / u10 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.1, actual=0.10015, source=`seed=1009`)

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
| 0.90 | scoreall | 4,417 | 4,417 | 0.9414 +/- 0.0011 | 256 | multi_cta | 0.226 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 4,363 | 4,363 | 0.9142 +/- 0.0013 | 32 | single_cta | 0.229 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,331 | 3,331 | 0.9187 +/- 0.0014 | 32 | single_cta | 0.300 | noisy(3.1%) | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 3,152 | 3,152 | 0.9938 +/- 0.0003 | 256 | multi_cta | 0.317 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 3,913 | 3,913 | 0.9791 +/- 0.0006 | 512 | multi_cta | 0.256 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 4,038 | 4,038 | 0.9498 +/- 0.0010 | 64 | single_cta | 0.248 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.75x** (range 0.73x..0.76x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,259 | 4,354 | 0.9629 +/- 0.0008 | 323 | multi_cta | 0.235 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 4,131 | 4,233 | 0.9780 +/- 0.0006 | 128 | single_cta | 0.242 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,155 | 3,257 | 0.9932 +/- 0.0003 | 256 | multi_cta | 0.317 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 3,152 | 3,152 | 0.9938 +/- 0.0003 | 256 | multi_cta | 0.317 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,913 | 3,913 | 0.9791 +/- 0.0006 | 512 | multi_cta | 0.256 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 3,948 | 4,036 | 0.9630 +/- 0.0008 | 81 | single_cta | 0.253 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.74x** (range 0.74x..0.74x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,751 | 3,878 | 0.9940 +/- 0.0003 | 1024 | multi_cta | 0.267 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,656 | 3,730 | 0.9922 +/- 0.0004 | 256 | single_cta | 0.275 | noisy(13.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 3,155 | 3,163 | 0.9932 +/- 0.0003 | 256 | multi_cta | 0.317 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 3,152 | 3,152 | 0.9938 +/- 0.0003 | 256 | multi_cta | 0.317 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 3,506 | 3,617 | 0.9941 +/- 0.0003 | 1024 | multi_cta | 0.285 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,616 | 3,645 | 0.9922 +/- 0.0004 | 256 | single_cta | 0.277 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.84x** (range 0.84x..0.84x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 249,767 | 249,767 | 0.9423 +/- 0.0010 | 256 | multi_cta | 0.256 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 250,093 | 250,093 | 0.9142 +/- 0.0013 | 320 | multi_cta | 0.256 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 184,303 | 184,303 | 0.9789 +/- 0.0007 | 128 | multi_cta | 0.347 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 183,955 | 183,955 | 0.9941 +/- 0.0003 | 256 | multi_cta | 0.348 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 217,816 | 217,816 | 0.9795 +/- 0.0006 | 512 | multi_cta | 0.294 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 232,006 | 232,006 | 0.9142 +/- 0.0013 | 32 | multi_cta | 0.276 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.74x** (range 0.74x..0.74x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 242,716 | 247,210 | 0.9635 +/- 0.0008 | 323 | multi_cta | 0.264 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 231,334 | 234,380 | 0.9780 +/- 0.0006 | 1278 | multi_cta | 0.277 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 184,303 | 184,303 | 0.9789 +/- 0.0007 | 128 | multi_cta | 0.347 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 183,955 | 183,955 | 0.9941 +/- 0.0003 | 256 | multi_cta | 0.348 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 217,816 | 217,816 | 0.9795 +/- 0.0006 | 512 | multi_cta | 0.294 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 224,634 | 231,378 | 0.9635 +/- 0.0008 | 81 | multi_cta | 0.285 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.76x** (range 0.76x..0.76x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 175,308 | 191,984 | 0.9942 +/- 0.0003 | 1024 | multi_cta | 0.365 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 174,258 | 183,394 | 0.9923 +/- 0.0003 | 2556 | multi_cta | 0.368 | noisy(17.8%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 184,258 | 184,268 | 0.9930 +/- 0.0004 | 256 | multi_cta | 0.347 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 183,955 | 183,955 | 0.9941 +/- 0.0003 | 256 | multi_cta | 0.348 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 165,993 | 180,714 | 0.9942 +/- 0.0003 | 1024 | multi_cta | 0.386 | noisy(5.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 172,592 | 177,937 | 0.9923 +/- 0.0003 | 256 | multi_cta | 0.371 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.05x** (range 1.05x..1.06x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 887,727 | 887,727 | 0.9145 +/- 0.0016 | 161 | multi_cta | 0.611 | noisy(14.1%) | itopk=161,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 880,549 | 880,549 | 0.9145 +/- 0.0016 | 320 | multi_cta | 0.603 | noisy(12.7%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 658,371 | 658,371 | 0.9184 +/- 0.0017 | 32 | single_cta | 1.236 | noisy(90.8%) | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 648,591 | 648,591 | 0.9433 +/- 0.0014 | 32 | single_cta | 1.078 | noisy(36.1%) | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 438,369 | 665,244 | 0.9795 +/- 0.0008 | 512 | multi_cta | 1.263 | noisy(3.7%) | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 821,853 | 821,853 | 0.9145 +/- 0.0016 | 32 | multi_cta | 0.659 | noisy(11.4%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.74x** (range 0.32x..1.05x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 582,804 | 666,869 | 0.9637 +/- 0.0010 | 323 | multi_cta | 0.933 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 451,887 | 603,124 | 0.9781 +/- 0.0008 | 1278 | multi_cta | 1.429 | noisy(5.3%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 504,022 | 577,785 | 0.9789 +/- 0.0008 | 128 | multi_cta | 1.333 | noisy(9.5%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 328,607 | 606,490 | 0.9940 +/- 0.0004 | 256 | multi_cta | 1.610 | noisy(7.1%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 438,369 | 522,521 | 0.9795 +/- 0.0008 | 512 | multi_cta | 1.263 | noisy(3.7%) | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 579,684 | 656,372 | 0.9637 +/- 0.0010 | 81 | multi_cta | 0.918 | - | itopk=81,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.86x** (range 0.85x..0.95x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 298,883 | 336,630 | 0.9941 +/- 0.0004 | 1024 | multi_cta | 1.770 | tie,noisy(4.4%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 338,677 | 357,130 | 0.9923 +/- 0.0004 | 2556 | multi_cta | 1.872 | noisy(19.4%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 335,245 | 371,153 | 0.9930 +/- 0.0004 | 256 | multi_cta | 1.887 | tie,noisy(5.4%) | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 328,607 | 353,966 | 0.9940 +/- 0.0004 | 256 | multi_cta | 1.610 | tie,noisy(7.1%) | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 297,209 | 337,024 | 0.9941 +/- 0.0004 | 1024 | multi_cta | 1.842 | noisy(5.2%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 356,877 | 373,332 | 0.9923 +/- 0.0004 | 256 | multi_cta | 1.520 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.12x** (range 1.09x..1.20x) | - | - | - | - | - | tie | - |
