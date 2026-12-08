# deep10M-f16 / m04 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `mixed` / `dataset` (nominal pass=0.04, actual=0.04001, source=`file=filters/m04/filter.u32bin`)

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
| 0.90 | scoreall | 4,133 | 4,212 | 0.9313 +/- 0.0011 | 645 | multi_cta | 0.242 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 3,726 | 4,220 | 0.9967 +/- 0.0002 | 512 | single_cta | 0.268 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,412 | 3,412 | 0.9353 +/- 0.0012 | 256 | multi_cta | 0.293 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,345 | 3,345 | 0.9691 +/- 0.0008 | 256 | multi_cta | 0.299 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 3,188 | 3,188 | 0.9351 +/- 0.0012 | 256 | multi_cta | 0.314 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,185 | 3,185 | 0.9355 +/- 0.0012 | 256 | single_cta | 0.314 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.83x** (range 0.82x..0.83x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,977 | 4,015 | 0.9574 +/- 0.0008 | 813 | multi_cta | 0.251 | tie | itopk=813,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,726 | 3,964 | 0.9967 +/- 0.0002 | 512 | single_cta | 0.268 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,312 | 3,347 | 0.9592 +/- 0.0009 | 323 | multi_cta | 0.302 | tie | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 3,345 | 3,345 | 0.9691 +/- 0.0008 | 256 | multi_cta | 0.299 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 3,127 | 3,161 | 0.9690 +/- 0.0008 | 256 | multi_cta | 0.320 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 1,987 | 2,866 | 0.9901 +/- 0.0004 | 1024 | single_cta | 0.503 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.83x** (range 0.83x..0.83x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.84x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,590 | 3,621 | 0.9936 +/- 0.0003 | 2048 | multi_cta | 0.279 | tie | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,726 | 3,760 | 0.9967 +/- 0.0002 | 512 | single_cta | 0.268 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,121 | 2,161 | 0.9908 +/- 0.0004 | 1024 | multi_cta | 0.471 | tie | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 3,097 | 3,202 | 0.9966 +/- 0.0002 | 1024 | multi_cta | 0.323 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,909 | 2,961 | 0.9965 +/- 0.0002 | 1024 | multi_cta | 0.344 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | 1,987 | 1,988 | 0.9901 +/- 0.0004 | 1024 | single_cta | 0.503 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.59x** (range 0.59x..0.59x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.86x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 193,448 | 220,326 | 0.9316 +/- 0.0011 | 645 | multi_cta | 0.331 | - | itopk=645,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 156,978 | 228,616 | 0.9885 +/- 0.0004 | 6399 | multi_cta | 0.410 | noisy(14.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 185,311 | 185,311 | 0.9357 +/- 0.0012 | 256 | multi_cta | 0.345 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 178,043 | 178,043 | 0.9698 +/- 0.0008 | 256 | multi_cta | 0.359 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 174,543 | 174,543 | 0.9354 +/- 0.0012 | 256 | multi_cta | 0.367 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 174,061 | 174,061 | 0.9355 +/- 0.0012 | 256 | multi_cta | 0.368 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.96x** (range 0.95x..0.96x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 176,997 | 181,648 | 0.9577 +/- 0.0008 | 813 | multi_cta | 0.362 | tie | itopk=813,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 156,978 | 188,159 | 0.9885 +/- 0.0004 | 6399 | multi_cta | 0.410 | noisy(14.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 177,660 | 180,896 | 0.9604 +/- 0.0009 | 323 | multi_cta | 0.360 | tie | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 178,043 | 178,043 | 0.9698 +/- 0.0008 | 256 | multi_cta | 0.359 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 168,164 | 170,499 | 0.9584 +/- 0.0009 | 323 | multi_cta | 0.381 | - | itopk=323,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 64,555 | 144,990 | 0.9900 +/- 0.0004 | 1024 | multi_cta | 0.991 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.00x** (range 1.00x..1.01x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.01x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 116,094 | 120,124 | 0.9940 +/- 0.0003 | 2048 | multi_cta | 0.551 | noisy(3.2%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 98,987 | 146,545 | 0.9967 +/- 0.0002 | 12798 | multi_cta | 0.647 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 67,040 | 70,435 | 0.9909 +/- 0.0004 | 1024 | multi_cta | 0.955 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 113,405 | 152,237 | 0.9964 +/- 0.0003 | 1024 | multi_cta | 0.564 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 108,820 | 122,839 | 0.9964 +/- 0.0003 | 1024 | multi_cta | 0.588 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | 64,555 | 64,655 | 0.9900 +/- 0.0004 | 1024 | multi_cta | 0.991 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.58x** (range 0.57x..0.60x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.98x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 441,950 | 441,950 | 0.9345 +/- 0.0013 | 645 | multi_cta | 1.218 | tie | itopk=645,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 212,603 | 409,094 | 0.9885 +/- 0.0005 | 6399 | multi_cta | 2.732 | noisy(17.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 353,263 | 480,851 | 0.9358 +/- 0.0015 | 256 | multi_cta | 1.519 | tie,noisy(4.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 552,207 | 623,914 | 0.9236 +/- 0.0016 | 128 | multi_cta | 0.970 | noisy(3.7%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 393,595 | 645,785 | 0.9492 +/- 0.0013 | 128 | single_cta | 1.328 | noisy(4.5%) | itopk=128,sw=2,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 354,595 | 354,595 | 0.9358 +/- 0.0015 | 256 | multi_cta | 1.484 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.80x** (range 0.79x..0.84x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.25x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 363,606 | 391,298 | 0.9593 +/- 0.0010 | 813 | multi_cta | 1.456 | tie | itopk=813,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 212,603 | 298,106 | 0.9885 +/- 0.0005 | 6399 | multi_cta | 2.732 | noisy(17.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 259,462 | 306,248 | 0.9606 +/- 0.0011 | 323 | multi_cta | 2.038 | tie,noisy(5.2%) | itopk=323,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 343,651 | 433,318 | 0.9699 +/- 0.0010 | 256 | multi_cta | 1.547 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 345,088 | 391,713 | 0.9699 +/- 0.0010 | 256 | multi_cta | 1.544 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 186,412 | 310,445 | 0.9900 +/- 0.0005 | 1024 | multi_cta | 2.827 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.71x** (range 0.70x..0.76x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.95x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 177,248 | 200,289 | 0.9940 +/- 0.0004 | 2048 | multi_cta | 2.966 | noisy(8.5%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 126,446 | 196,964 | 0.9967 +/- 0.0003 | 12798 | multi_cta | 4.221 | noisy(4.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 187,041 | 190,273 | 0.9909 +/- 0.0005 | 1024 | multi_cta | 2.771 | noisy(3.8%) | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 196,228 | 285,260 | 0.9963 +/- 0.0003 | 1024 | multi_cta | 2.650 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 198,151 | 233,297 | 0.9963 +/- 0.0003 | 1024 | multi_cta | 2.660 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | 186,412 | 186,477 | 0.9900 +/- 0.0005 | 1024 | multi_cta | 2.827 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.06x** (range 1.02x..1.16x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.11x** | - | - | - | - | - | - | - |
