# deep10M-f16 / c001 (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.001, actual=0.00100, source=`file=filters/c001/filter.u32bin`)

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
| 0.90 | scoreall | 552 | 607 | 0.9371 +/- 0.0020 | 208064 | multi_cta | 1.812 | - | itopk=208064,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5692 +/- 0.0044 | 2048 | single_cta | 0.423 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,995 | 2,995 | 0.9132 +/- 0.0014 | 645 | multi_cta | 0.334 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 3,052 | 3,052 | 0.9176 +/- 0.0014 | 1290 | multi_cta | 0.328 | - | itopk=1290,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,828 | 2,828 | 0.9132 +/- 0.0014 | 645 | multi_cta | 0.354 | - | itopk=645,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 2,576 | 2,576 | 0.9175 +/- 0.0014 | 1290 | single_cta | 0.388 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **5.43x** (range 5.42x..5.43x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **5.53x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 447 | 504 | 0.9657 +/- 0.0014 | 262144 | multi_cta | 2.238 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5692 +/- 0.0044 | 2048 | single_cta | 0.423 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,727 | 2,799 | 0.9948 +/- 0.0002 | 16384 | multi_cta | 0.367 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,889 | 2,983 | 0.9948 +/- 0.0002 | 16384 | multi_cta | 0.346 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,537 | 2,697 | 0.9947 +/- 0.0002 | 8192 | multi_cta | 0.394 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | not reached | - | 0.9175 +/- 0.0014 | 1290 | single_cta | 0.388 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **6.10x** (range 6.09x..6.10x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **6.46x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9663 +/- 0.0014 | 262144 | multi_cta | 2.253 | - | itopk=262144,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.5692 +/- 0.0044 | 2048 | single_cta | 0.423 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,727 | 2,735 | 0.9948 +/- 0.0002 | 16384 | multi_cta | 0.367 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 2,889 | 2,899 | 0.9948 +/- 0.0002 | 16384 | multi_cta | 0.346 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,537 | 2,554 | 0.9947 +/- 0.0002 | 8192 | multi_cta | 0.394 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9175 +/- 0.0014 | 1290 | single_cta | 0.388 | - | itopk=1290,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 788 | 988 | 0.9351 +/- 0.0020 | 208064 | multi_cta | 81.200 | - | itopk=208064,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5546 +/- 0.0045 | 2048 | multi_cta | 10.966 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 146,430 | 146,430 | 0.9007 +/- 0.0018 | 645 | multi_cta | 0.437 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 112,951 | 112,951 | 0.9214 +/- 0.0015 | 1024 | multi_cta | 0.567 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 143,993 | 143,993 | 0.9007 +/- 0.0018 | 645 | multi_cta | 0.444 | noisy(7.9%) | itopk=645,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | not reached | - | 0.8985 +/- 0.0019 | 1290 | multi_cta | 0.613 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **185.78x** (range 185.27x..185.99x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 606 | 697 | 0.9648 +/- 0.0014 | 262144 | multi_cta | 105.589 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5546 +/- 0.0045 | 2048 | multi_cta | 10.966 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 63,346 | 67,886 | 0.9525 +/- 0.0010 | 2048 | multi_cta | 1.010 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 63,986 | 67,881 | 0.9525 +/- 0.0010 | 2048 | multi_cta | 1.000 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 62,805 | 66,233 | 0.9525 +/- 0.0010 | 2048 | multi_cta | 1.019 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto_stock | not reached | - | 0.8985 +/- 0.0019 | 1290 | multi_cta | 0.613 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **104.51x** (range 104.23x..106.19x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **105.57x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9650 +/- 0.0014 | 262144 | multi_cta | 106.341 | - | itopk=262144,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.5546 +/- 0.0045 | 2048 | multi_cta | 10.966 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 22,385 | 22,679 | 0.9904 +/- 0.0003 | 8192 | multi_cta | 2.859 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 19,785 | 20,054 | 0.9904 +/- 0.0003 | 8192 | multi_cta | 3.235 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 22,096 | 22,156 | 0.9904 +/- 0.0003 | 8192 | multi_cta | 2.897 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.8985 +/- 0.0019 | 1290 | multi_cta | 0.613 | - | itopk=1290,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 794 | 995 | 0.9351 +/- 0.0025 | 208064 | multi_cta | 648.516 | noisy(17.2%) | itopk=208064,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.5542 +/- 0.0057 | 2048 | multi_cta | 86.078 | noisy(5.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 185,208 | 185,208 | 0.9007 +/- 0.0023 | 645 | multi_cta | 2.845 | - | itopk=645,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 147,794 | 147,794 | 0.9016 +/- 0.0023 | 645 | multi_cta | 3.529 | - | itopk=645,sw=1,it=64,rs=2,sg=4 |
| 0.90 | auto | 194,945 | 194,945 | 0.9007 +/- 0.0023 | 645 | multi_cta | 2.696 | - | itopk=645,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | not reached | - | 0.8985 +/- 0.0024 | 1290 | multi_cta | 4.011 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **233.30x** (range 193.79x..234.16x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 672 | 732 | 0.9646 +/- 0.0018 | 262144 | multi_cta | 844.359 | noisy(15.2%) | itopk=262144,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.5542 +/- 0.0057 | 2048 | multi_cta | 86.078 | noisy(5.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 76,481 | 82,179 | 0.9525 +/- 0.0013 | 2048 | multi_cta | 6.834 | noisy(15.7%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 68,477 | 74,503 | 0.9525 +/- 0.0013 | 2048 | multi_cta | 7.632 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 78,127 | 83,750 | 0.9525 +/- 0.0013 | 2048 | multi_cta | 6.663 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | not reached | - | 0.8985 +/- 0.0024 | 1290 | multi_cta | 4.011 | - | itopk=1290,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **113.86x** (range 94.24x..128.97x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9650 +/- 0.0018 | 262144 | multi_cta | 849.877 | noisy(15.3%) | itopk=262144,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.5542 +/- 0.0057 | 2048 | multi_cta | 86.078 | noisy(5.8%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 24,342 | 24,772 | 0.9904 +/- 0.0004 | 8192 | multi_cta | 21.293 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 21,238 | 21,591 | 0.9904 +/- 0.0004 | 8192 | multi_cta | 24.655 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 24,301 | 24,368 | 0.9904 +/- 0.0004 | 8192 | multi_cta | 21.272 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.8985 +/- 0.0024 | 1290 | multi_cta | 4.011 | - | itopk=1290,sw=1,it=0,rs=1 |
