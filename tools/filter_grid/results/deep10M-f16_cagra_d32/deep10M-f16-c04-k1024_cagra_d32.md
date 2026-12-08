# deep10M-f16 / c04 (`cagra_d32`, k=1024, run=`k_deep10M`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.04, actual=0.04000, source=`file=filters/c04/filter.u32bin`)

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
| 0.90 | scoreall | 906 | 980 | 0.9501 +/- 0.0048 | 131072 | multi_cta | 1.104 | - | itopk=131072,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.6710 +/- 0.0119 | 2048 | single_cta | 0.669 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,582 | 1,582 | 0.9977 +/- 0.0001 | 8192 | multi_cta | 0.632 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,572 | 1,572 | 0.9934 +/- 0.0005 | 4096 | multi_cta | 0.636 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,523 | 1,523 | 0.9933 +/- 0.0005 | 4096 | multi_cta | 0.657 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **1.75x** (range 1.75x..1.75x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 906 | 906 | 0.9501 +/- 0.0048 | 131072 | multi_cta | 1.104 | - | itopk=131072,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.6710 +/- 0.0119 | 2048 | single_cta | 0.669 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,582 | 1,582 | 0.9977 +/- 0.0001 | 8192 | multi_cta | 0.632 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,572 | 1,572 | 0.9934 +/- 0.0005 | 4096 | multi_cta | 0.636 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,523 | 1,523 | 0.9933 +/- 0.0005 | 4096 | multi_cta | 0.657 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **1.75x** (range 1.75x..1.75x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9643 +/- 0.0039 | 131072 | multi_cta | 1.306 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6710 +/- 0.0119 | 2048 | single_cta | 0.669 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,582 | 1,582 | 0.9977 +/- 0.0001 | 8192 | multi_cta | 0.632 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,572 | 1,572 | 0.9934 +/- 0.0005 | 4096 | multi_cta | 0.636 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 1,523 | 1,523 | 0.9933 +/- 0.0005 | 4096 | multi_cta | 0.657 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,418 | 1,899 | 0.9454 +/- 0.0017 | 131072 | multi_cta | 45.147 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6714 +/- 0.0040 | 51200 | multi_cta | 10.972 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 45,861 | 49,904 | 0.9647 +/- 0.0008 | 2048 | multi_cta | 1.396 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 43,175 | 49,155 | 0.9652 +/- 0.0007 | 2048 | multi_cta | 1.482 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 45,428 | 49,581 | 0.9647 +/- 0.0008 | 2048 | multi_cta | 1.409 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **32.35x** (range 32.10x..32.60x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,192 | 1,348 | 0.9608 +/- 0.0014 | 131072 | multi_cta | 53.710 | - | itopk=131072,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6714 +/- 0.0040 | 51200 | multi_cta | 10.972 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 45,861 | 46,777 | 0.9647 +/- 0.0008 | 2048 | multi_cta | 1.396 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 43,175 | 44,571 | 0.9652 +/- 0.0007 | 2048 | multi_cta | 1.482 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 45,428 | 46,370 | 0.9647 +/- 0.0008 | 2048 | multi_cta | 1.409 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **38.49x** (range 38.19x..38.78x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9611 +/- 0.0014 | 131072 | multi_cta | 54.056 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6714 +/- 0.0040 | 51200 | multi_cta | 10.972 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 27,777 | 29,513 | 0.9934 +/- 0.0002 | 4096 | multi_cta | 2.304 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 25,356 | 27,265 | 0.9937 +/- 0.0002 | 4096 | multi_cta | 2.524 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 27,531 | 29,392 | 0.9934 +/- 0.0002 | 4096 | multi_cta | 2.325 | - | itopk=4096,sw=1,it=0,rs=2 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,755 | 2,279 | 0.9452 +/- 0.0021 | 131072 | multi_cta | 359.701 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6709 +/- 0.0050 | 51200 | multi_cta | 85.770 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 65,813 | 97,862 | 0.9649 +/- 0.0010 | 2048 | multi_cta | 7.836 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.90 | twohop_stones | 59,040 | 89,086 | 0.9456 +/- 0.0014 | 2048 | multi_cta | 8.805 | tie | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 66,687 | 97,386 | 0.9647 +/- 0.0010 | 2048 | multi_cta | 7.798 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **37.50x** (range 37.50x..37.50x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,479 | 1,668 | 0.9607 +/- 0.0017 | 131072 | multi_cta | 427.207 | - | itopk=131072,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6709 +/- 0.0050 | 51200 | multi_cta | 85.770 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 65,813 | 73,156 | 0.9649 +/- 0.0010 | 2048 | multi_cta | 7.836 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 58,853 | 59,000 | 0.9659 +/- 0.0009 | 2048 | multi_cta | 8.809 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 66,687 | 73,651 | 0.9647 +/- 0.0010 | 2048 | multi_cta | 7.798 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **44.50x** (range 44.50x..44.50x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9611 +/- 0.0017 | 131072 | multi_cta | 430.027 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6709 +/- 0.0050 | 51200 | multi_cta | 85.770 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 34,267 | 34,295 | 0.9934 +/- 0.0003 | 4096 | multi_cta | 15.046 | - | itopk=4096,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 30,471 | 30,584 | 0.9936 +/- 0.0002 | 4096 | multi_cta | 17.020 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 34,871 | 37,784 | 0.9934 +/- 0.0003 | 4096 | multi_cta | 15.108 | - | itopk=4096,sw=1,it=0,rs=2 |
