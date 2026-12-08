# synth46M-f16p72 / cn04 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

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
| 0.90 | scoreall | 6,431 | 6,679 | 0.9057 +/- 0.0018 | 51 | single_cta | 0.155 | - | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 4,035 | 4,035 | 0.9697 +/- 0.0008 | 32 | single_cta | 0.248 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,012 | 3,012 | 0.9593 +/- 0.0012 | 256 | multi_cta | 0.332 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,888 | 2,888 | 0.9591 +/- 0.0012 | 256 | multi_cta | 0.346 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,833 | 2,833 | 0.9594 +/- 0.0012 | 256 | multi_cta | 0.353 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,841 | 2,841 | 0.9594 +/- 0.0012 | 256 | single_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.47x** (range 0.47x..0.47x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,266 | 4,454 | 0.9548 +/- 0.0011 | 256 | multi_cta | 0.234 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 4,035 | 4,035 | 0.9697 +/- 0.0008 | 32 | single_cta | 0.248 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,012 | 3,012 | 0.9593 +/- 0.0012 | 256 | multi_cta | 0.332 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,888 | 2,888 | 0.9591 +/- 0.0012 | 256 | multi_cta | 0.346 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,833 | 2,833 | 0.9594 +/- 0.0012 | 256 | multi_cta | 0.353 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 2,841 | 2,841 | 0.9594 +/- 0.0012 | 256 | single_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.71x** (range 0.70x..0.71x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9895 +/- 0.0004 | 1024 | multi_cta | 0.346 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 3,339 | 3,482 | 0.9933 +/- 0.0003 | 256 | single_cta | 0.301 | noisy(12.9%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,398 | 1,524 | 0.9948 +/- 0.0003 | 1024 | multi_cta | 0.715 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 2,674 | 2,683 | 0.9910 +/- 0.0004 | 1024 | multi_cta | 0.374 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 2,532 | 2,542 | 0.9911 +/- 0.0004 | 1024 | multi_cta | 0.395 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9594 +/- 0.0012 | 256 | single_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 379,961 | 394,759 | 0.9057 +/- 0.0018 | 51 | single_cta | 0.168 | - | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 226,627 | 226,627 | 0.9691 +/- 0.0008 | 800 | multi_cta | 0.282 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 174,766 | 174,766 | 0.9596 +/- 0.0012 | 256 | multi_cta | 0.366 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 167,674 | 167,674 | 0.9591 +/- 0.0012 | 256 | multi_cta | 0.382 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 165,139 | 165,139 | 0.9592 +/- 0.0012 | 256 | multi_cta | 0.388 | noisy(17.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 165,068 | 165,068 | 0.9593 +/- 0.0012 | 256 | multi_cta | 0.388 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.46x** (range 0.45x..0.46x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 241,952 | 254,164 | 0.9550 +/- 0.0010 | 256 | multi_cta | 0.265 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 226,627 | 226,627 | 0.9691 +/- 0.0008 | 800 | multi_cta | 0.282 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 174,766 | 174,766 | 0.9596 +/- 0.0012 | 256 | multi_cta | 0.366 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 167,674 | 167,674 | 0.9591 +/- 0.0012 | 256 | multi_cta | 0.382 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 165,139 | 165,139 | 0.9592 +/- 0.0012 | 256 | multi_cta | 0.388 | noisy(17.0%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 165,068 | 165,068 | 0.9593 +/- 0.0012 | 256 | multi_cta | 0.388 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.72x** (range 0.71x..0.72x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9897 +/- 0.0004 | 1024 | multi_cta | 0.701 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 146,375 | 162,602 | 0.9936 +/- 0.0003 | 6400 | multi_cta | 0.438 | noisy(14.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 54,926 | 68,841 | 0.9954 +/- 0.0004 | 1024 | multi_cta | 1.165 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 104,648 | 107,980 | 0.9917 +/- 0.0006 | 1024 | multi_cta | 0.612 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 101,139 | 104,568 | 0.9917 +/- 0.0005 | 1024 | multi_cta | 0.633 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9593 +/- 0.0012 | 256 | multi_cta | 0.388 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,339,385 | 1,439,370 | 0.9057 +/- 0.0023 | 51 | single_cta | 0.417 | noisy(33.1%) | itopk=51,sw=4,it=0,rs=2 |
| 0.90 | scoreall_stock | 507,098 | 507,098 | 0.9694 +/- 0.0010 | 800 | multi_cta | 1.037 | noisy(3.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 315,616 | 315,616 | 0.9592 +/- 0.0015 | 256 | multi_cta | 1.800 | noisy(7.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 505,246 | 505,246 | 0.9330 +/- 0.0020 | 128 | multi_cta | 1.041 | noisy(3.2%) | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 344,918 | 344,918 | 0.9009 +/- 0.0020 | 128 | single_cta | 1.529 | - | itopk=128,sw=4,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 316,189 | 316,189 | 0.9593 +/- 0.0015 | 256 | multi_cta | 1.670 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.24x** (range 0.21x..0.32x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.38x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 716,739 | 811,227 | 0.9550 +/- 0.0013 | 256 | multi_cta | 0.756 | noisy(3.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 507,098 | 507,098 | 0.9694 +/- 0.0010 | 800 | multi_cta | 1.037 | noisy(3.0%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 315,616 | 315,616 | 0.9592 +/- 0.0015 | 256 | multi_cta | 1.800 | noisy(7.7%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 302,886 | 375,285 | 0.9594 +/- 0.0015 | 256 | multi_cta | 1.736 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 312,387 | 317,534 | 0.9592 +/- 0.0015 | 256 | multi_cta | 1.678 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 316,189 | 316,189 | 0.9593 +/- 0.0015 | 256 | multi_cta | 1.670 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.44x** (range 0.41x..0.46x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9896 +/- 0.0005 | 1024 | multi_cta | 2.052 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 205,255 | 236,523 | 0.9936 +/- 0.0004 | 6400 | multi_cta | 2.880 | noisy(24.5%) | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop | 110,119 | 147,656 | 0.9941 +/- 0.0006 | 1024 | multi_cta | 4.690 | - | itopk=1024,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 157,255 | 163,801 | 0.9915 +/- 0.0007 | 1024 | multi_cta | 3.309 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 159,786 | 165,546 | 0.9915 +/- 0.0007 | 1024 | multi_cta | 3.363 | noisy(11.7%) | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9593 +/- 0.0015 | 256 | multi_cta | 1.670 | - | itopk=256,sw=1,it=0,rs=1 |
