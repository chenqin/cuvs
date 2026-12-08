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
| 0.90 | scoreall_stock | not reached | - | 0.6715 +/- 0.0040 | 51200 | multi_cta | 10.972 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 45,509 | 49,746 | 0.9646 +/- 0.0008 | 2048 | multi_cta | 1.406 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 42,904 | 49,043 | 0.9652 +/- 0.0007 | 2048 | multi_cta | 1.492 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 45,382 | 49,548 | 0.9647 +/- 0.0008 | 2048 | multi_cta | 1.410 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **32.10x** (range 32.10x..32.60x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,192 | 1,348 | 0.9608 +/- 0.0014 | 131072 | multi_cta | 53.711 | - | itopk=131072,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6715 +/- 0.0040 | 51200 | multi_cta | 10.972 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 45,509 | 46,468 | 0.9646 +/- 0.0008 | 2048 | multi_cta | 1.406 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 42,904 | 44,339 | 0.9652 +/- 0.0007 | 2048 | multi_cta | 1.492 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 45,382 | 46,326 | 0.9647 +/- 0.0008 | 2048 | multi_cta | 1.410 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **38.19x** (range 38.18x..38.78x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9611 +/- 0.0014 | 131072 | multi_cta | 54.056 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6715 +/- 0.0040 | 51200 | multi_cta | 10.972 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 27,780 | 29,512 | 0.9934 +/- 0.0002 | 4096 | multi_cta | 2.304 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 25,365 | 27,278 | 0.9937 +/- 0.0002 | 4096 | multi_cta | 2.523 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 27,520 | 29,384 | 0.9934 +/- 0.0002 | 4096 | multi_cta | 2.326 | - | itopk=4096,sw=1,it=0,rs=2 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,753 | 2,278 | 0.9452 +/- 0.0021 | 131072 | multi_cta | 359.661 | noisy(4.4%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.6710 +/- 0.0050 | 51200 | multi_cta | 85.770 | noisy(18.1%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 65,944 | 97,702 | 0.9649 +/- 0.0010 | 2048 | multi_cta | 7.836 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.90 | twohop_stones | 59,040 | 88,885 | 0.9456 +/- 0.0014 | 2048 | multi_cta | 8.805 | tie | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 66,687 | 97,222 | 0.9647 +/- 0.0010 | 2048 | multi_cta | 7.818 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **37.62x** (range 37.50x..39.67x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,474 | 1,666 | 0.9607 +/- 0.0017 | 131072 | multi_cta | 427.240 | noisy(5.8%) | itopk=131072,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.6710 +/- 0.0050 | 51200 | multi_cta | 85.770 | noisy(18.1%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 65,944 | 73,225 | 0.9649 +/- 0.0010 | 2048 | multi_cta | 7.836 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 58,728 | 58,972 | 0.9659 +/- 0.0009 | 2048 | multi_cta | 8.817 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 66,687 | 73,612 | 0.9647 +/- 0.0010 | 2048 | multi_cta | 7.818 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **44.73x** (range 44.50x..47.74x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9611 +/- 0.0017 | 131072 | multi_cta | 430.032 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6710 +/- 0.0050 | 51200 | multi_cta | 85.770 | noisy(18.1%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 34,384 | 38,159 | 0.9934 +/- 0.0003 | 4096 | multi_cta | 15.032 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 30,257 | 30,331 | 0.9936 +/- 0.0002 | 4096 | multi_cta | 17.039 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 34,871 | 37,759 | 0.9934 +/- 0.0003 | 4096 | multi_cta | 15.101 | - | itopk=4096,sw=1,it=0,rs=2 |
