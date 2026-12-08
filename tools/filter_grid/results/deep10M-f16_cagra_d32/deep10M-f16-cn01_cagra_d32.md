# deep10M-f16 / cn01 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `clustered` / `near` (nominal pass=0.01, actual=0.01000, source=`file=filters/cn01/filter.u32bin`)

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
| 0.90 | scoreall | 9,071 | 9,071 | 0.9902 +/- 0.0006 | 32 | single_cta | 0.110 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 3,272 | 3,272 | 0.9996 +/- 0.0002 | 64 | single_cta | 0.307 | noisy(12.0%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 6,226 | 6,226 | 0.9658 +/- 0.0015 | 32 | single_cta | 0.161 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | twohop_stones | 4,886 | 4,886 | 0.9624 +/- 0.0015 | 32 | single_cta | 0.205 | - | itopk=32,sw=4,it=0,rs=1,sg=4 |
| 0.90 | auto | 5,279 | 5,279 | 0.9658 +/- 0.0015 | 32 | single_cta | 0.189 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.69x** (range 0.68x..0.69x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 9,071 | 9,071 | 0.9902 +/- 0.0006 | 32 | single_cta | 0.110 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,272 | 3,272 | 0.9996 +/- 0.0002 | 64 | single_cta | 0.307 | noisy(12.0%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 6,226 | 6,226 | 0.9658 +/- 0.0015 | 32 | single_cta | 0.161 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | twohop_stones | 4,886 | 4,886 | 0.9624 +/- 0.0015 | 32 | single_cta | 0.205 | - | itopk=32,sw=4,it=0,rs=1,sg=4 |
| 0.95 | auto | 5,279 | 5,279 | 0.9658 +/- 0.0015 | 32 | single_cta | 0.189 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.69x** (range 0.68x..0.69x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 9,071 | 9,071 | 0.9902 +/- 0.0006 | 32 | single_cta | 0.110 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,272 | 3,272 | 0.9996 +/- 0.0002 | 64 | single_cta | 0.307 | noisy(12.0%) | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | twohop | 4,313 | 4,568 | 0.9924 +/- 0.0009 | 256 | multi_cta | 0.232 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 3,618 | 4,016 | 0.9978 +/- 0.0005 | 256 | multi_cta | 0.276 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 3,830 | 4,033 | 0.9924 +/- 0.0009 | 256 | multi_cta | 0.261 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.48x** (range 0.47x..0.48x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 488,212 | 488,212 | 0.9902 +/- 0.0006 | 32 | single_cta | 0.131 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | scoreall_stock | 139,350 | 139,350 | 0.9996 +/- 0.0002 | 6400 | multi_cta | 0.461 | noisy(13.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 289,787 | 289,787 | 0.9777 +/- 0.0010 | 32 | single_cta | 0.221 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 215,379 | 215,379 | 0.9775 +/- 0.0009 | 32 | single_cta | 0.297 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto | 256,729 | 256,729 | 0.9775 +/- 0.0010 | 32 | single_cta | 0.249 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **0.59x** (range 0.59x..0.60x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 488,212 | 488,212 | 0.9902 +/- 0.0006 | 32 | single_cta | 0.131 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.95 | scoreall_stock | 139,350 | 139,350 | 0.9996 +/- 0.0002 | 6400 | multi_cta | 0.461 | noisy(13.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 289,787 | 289,787 | 0.9777 +/- 0.0010 | 32 | single_cta | 0.221 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | twohop_stones | 215,379 | 215,379 | 0.9775 +/- 0.0009 | 32 | single_cta | 0.297 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.95 | auto | 256,729 | 256,729 | 0.9775 +/- 0.0010 | 32 | single_cta | 0.249 | - | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **0.59x** (range 0.59x..0.60x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 488,212 | 488,212 | 0.9902 +/- 0.0006 | 32 | single_cta | 0.131 | tie | itopk=32,sw=4,it=0,rs=1 |
| 0.99 | scoreall_stock | 139,350 | 139,350 | 0.9996 +/- 0.0002 | 6400 | multi_cta | 0.461 | noisy(13.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | twohop | 219,279 | 224,520 | 0.9910 +/- 0.0010 | 256 | multi_cta | 0.292 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 182,094 | 191,858 | 0.9952 +/- 0.0007 | 128 | multi_cta | 0.351 | - | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 203,533 | 207,558 | 0.9910 +/- 0.0010 | 128 | multi_cta | 0.314 | - | itopk=128,sw=1,it=0,rs=2 |
| 0.99 | **ratio (twohop/scoreall)** | **0.45x** (range 0.45x..0.45x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,807,034 | 1,807,034 | 0.9902 +/- 0.0008 | 32 | single_cta | 0.313 | noisy(12.1%) | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 206,187 | 206,187 | 0.9996 +/- 0.0002 | 6400 | multi_cta | 2.757 | noisy(20.3%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 765,613 | 765,613 | 0.9774 +/- 0.0012 | 32 | single_cta | 0.988 | noisy(105.7%) | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 1,053,334 | 1,053,334 | 0.9705 +/- 0.0016 | 32 | single_cta | 0.516 | noisy(8.1%) | itopk=32,sw=4,it=0,rs=1,sg=4 |
| 0.90 | auto | 1,260,257 | 1,260,257 | 0.9776 +/- 0.0012 | 32 | single_cta | 0.431 | noisy(6.4%) | itopk=32,sw=4,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **0.42x** (range 0.19x..0.69x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.58x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,807,034 | 1,807,034 | 0.9902 +/- 0.0008 | 32 | single_cta | 0.313 | noisy(12.1%) | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | scoreall_stock | 206,187 | 206,187 | 0.9996 +/- 0.0002 | 6400 | multi_cta | 2.757 | noisy(20.3%) | itopk=64,sw=1,it=0,rs=1 |
| 0.95 | twohop | 765,613 | 765,613 | 0.9774 +/- 0.0012 | 32 | single_cta | 0.988 | noisy(105.7%) | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | twohop_stones | 1,053,334 | 1,053,334 | 0.9705 +/- 0.0016 | 32 | single_cta | 0.516 | noisy(8.1%) | itopk=32,sw=4,it=0,rs=1,sg=4 |
| 0.95 | auto | 1,260,257 | 1,260,257 | 0.9776 +/- 0.0012 | 32 | single_cta | 0.431 | noisy(6.4%) | itopk=32,sw=4,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **0.42x** (range 0.19x..0.69x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **0.58x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,807,034 | 1,807,034 | 0.9902 +/- 0.0008 | 32 | single_cta | 0.313 | tie,noisy(12.1%) | itopk=32,sw=4,it=0,rs=2 |
| 0.99 | scoreall_stock | 206,187 | 206,187 | 0.9996 +/- 0.0002 | 6400 | multi_cta | 2.757 | noisy(20.3%) | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | twohop | 441,415 | 465,434 | 0.9910 +/- 0.0012 | 256 | multi_cta | 1.191 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 587,364 | 721,961 | 0.9952 +/- 0.0009 | 128 | multi_cta | 0.902 | noisy(4.7%) | itopk=128,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 667,260 | 710,713 | 0.9910 +/- 0.0012 | 128 | multi_cta | 0.801 | noisy(3.4%) | itopk=128,sw=1,it=0,rs=2 |
| 0.99 | **ratio (twohop/scoreall)** | **0.24x** (range 0.23x..0.26x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.33x** | - | - | - | - | - | - | - |
