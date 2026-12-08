# deep10M-f16 / cn04 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `clustered` / `near` (nominal pass=0.04, actual=0.04000, source=`file=filters/cn04/filter.u32bin`)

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
| 0.90 | scoreall | 8,214 | 8,214 | 0.9698 +/- 0.0010 | 32 | single_cta | 0.122 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,196 | 4,196 | 0.9993 +/- 0.0002 | 32 | single_cta | 0.238 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 4,385 | 4,385 | 0.9536 +/- 0.0009 | 32 | single_cta | 0.228 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 4,286 | 4,286 | 0.9538 +/- 0.0009 | 32 | single_cta | 0.233 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 4,013 | 4,013 | 0.9508 +/- 0.0011 | 32 | single_cta | 0.249 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 3,103 | 3,103 | 0.9987 +/- 0.0003 | 256 | single_cta | 0.322 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.53x** (range 0.53x..0.54x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 8,214 | 8,214 | 0.9698 +/- 0.0010 | 32 | single_cta | 0.122 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 4,196 | 4,196 | 0.9993 +/- 0.0002 | 32 | single_cta | 0.238 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 4,385 | 4,385 | 0.9536 +/- 0.0009 | 32 | single_cta | 0.228 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | twohop_stones | 4,286 | 4,286 | 0.9538 +/- 0.0009 | 32 | single_cta | 0.233 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 4,013 | 4,013 | 0.9508 +/- 0.0011 | 32 | single_cta | 0.249 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | auto_stock | 3,103 | 3,103 | 0.9987 +/- 0.0003 | 256 | single_cta | 0.322 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.53x** (range 0.53x..0.54x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 4,459 | 5,473 | 0.9982 +/- 0.0002 | 256 | multi_cta | 0.224 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 4,196 | 4,196 | 0.9993 +/- 0.0002 | 32 | single_cta | 0.238 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.99 | twohop | 3,320 | 3,524 | 0.9986 +/- 0.0003 | 256 | multi_cta | 0.301 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 3,199 | 3,416 | 0.9990 +/- 0.0003 | 256 | multi_cta | 0.313 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 3,104 | 3,265 | 0.9987 +/- 0.0003 | 256 | multi_cta | 0.322 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,103 | 3,103 | 0.9987 +/- 0.0003 | 256 | single_cta | 0.322 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.74x** (range 0.74x..0.74x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 464,242 | 464,242 | 0.9698 +/- 0.0010 | 32 | single_cta | 0.138 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 236,017 | 236,017 | 0.9994 +/- 0.0001 | 800 | multi_cta | 0.271 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 196,307 | 196,307 | 0.9296 +/- 0.0012 | 32 | single_cta | 0.326 | - | itopk=32,sw=2,it=0,rs=2 |
| 0.90 | twohop_stones | 192,830 | 192,830 | 0.9295 +/- 0.0012 | 32 | single_cta | 0.332 | - | itopk=32,sw=2,it=0,rs=2,sg=4 |
| 0.90 | auto | 184,689 | 184,689 | 0.9288 +/- 0.0012 | 32 | single_cta | 0.347 | - | itopk=32,sw=2,it=0,rs=2 |
| 0.90 | auto_stock | 173,270 | 173,270 | 0.9988 +/- 0.0003 | 256 | multi_cta | 0.369 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.42x** (range 0.42x..0.43x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 464,242 | 464,242 | 0.9698 +/- 0.0010 | 32 | single_cta | 0.138 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 236,017 | 236,017 | 0.9994 +/- 0.0001 | 800 | multi_cta | 0.271 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 192,660 | 193,271 | 0.9541 +/- 0.0009 | 32 | single_cta | 0.332 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | twohop_stones | 188,575 | 189,237 | 0.9538 +/- 0.0010 | 32 | single_cta | 0.339 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 178,037 | 178,556 | 0.9535 +/- 0.0010 | 32 | single_cta | 0.359 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 173,270 | 173,270 | 0.9988 +/- 0.0003 | 256 | multi_cta | 0.369 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.41x** (range 0.41x..0.43x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 252,449 | 291,672 | 0.9927 +/- 0.0005 | 128 | multi_cta | 0.254 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 236,017 | 236,017 | 0.9994 +/- 0.0001 | 800 | multi_cta | 0.271 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.99 | twohop | 184,429 | 186,043 | 0.9988 +/- 0.0003 | 256 | multi_cta | 0.347 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 178,017 | 180,085 | 0.9988 +/- 0.0003 | 256 | multi_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 173,423 | 174,075 | 0.9988 +/- 0.0003 | 256 | multi_cta | 0.369 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 173,270 | 173,270 | 0.9988 +/- 0.0003 | 256 | multi_cta | 0.369 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.73x) | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,766,595 | 1,766,595 | 0.9698 +/- 0.0012 | 32 | single_cta | 0.319 | noisy(14.8%) | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 526,795 | 526,795 | 0.9994 +/- 0.0001 | 800 | multi_cta | 1.008 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 735,346 | 735,346 | 0.9545 +/- 0.0012 | 32 | single_cta | 1.098 | noisy(68.4%) | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 1,046,188 | 1,046,188 | 0.9257 +/- 0.0017 | 32 | single_cta | 0.532 | noisy(4.3%) | itopk=32,sw=2,it=0,rs=1,sg=4 |
| 0.90 | auto | 1,027,323 | 1,027,323 | 0.9292 +/- 0.0015 | 32 | single_cta | 0.546 | noisy(3.9%) | itopk=32,sw=2,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 339,719 | 339,719 | 0.9987 +/- 0.0004 | 256 | multi_cta | 1.558 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.42x** (range 0.23x..0.56x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.59x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,766,595 | 1,766,595 | 0.9698 +/- 0.0012 | 32 | single_cta | 0.319 | noisy(14.8%) | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 526,795 | 526,795 | 0.9994 +/- 0.0001 | 800 | multi_cta | 1.008 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 735,346 | 735,346 | 0.9545 +/- 0.0012 | 32 | single_cta | 1.098 | noisy(68.4%) | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | twohop_stones | 988,485 | 991,932 | 0.9545 +/- 0.0012 | 32 | single_cta | 0.544 | noisy(4.0%) | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 935,508 | 950,921 | 0.9544 +/- 0.0012 | 32 | single_cta | 0.588 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | 339,719 | 339,719 | 0.9987 +/- 0.0004 | 256 | multi_cta | 1.558 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.42x** (range 0.23x..0.56x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.56x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,070,645 | 1,193,804 | 0.9925 +/- 0.0006 | 128 | multi_cta | 0.520 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 526,795 | 526,795 | 0.9994 +/- 0.0001 | 800 | multi_cta | 1.008 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.99 | twohop | 550,648 | 576,556 | 0.9958 +/- 0.0007 | 128 | multi_cta | 0.958 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 532,511 | 548,880 | 0.9961 +/- 0.0006 | 128 | multi_cta | 1.010 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 339,922 | 457,025 | 0.9987 +/- 0.0004 | 256 | multi_cta | 1.560 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 339,719 | 339,719 | 0.9987 +/- 0.0004 | 256 | multi_cta | 1.558 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.51x** (range 0.50x..0.52x) | - | - | - | - | - | - | - |
