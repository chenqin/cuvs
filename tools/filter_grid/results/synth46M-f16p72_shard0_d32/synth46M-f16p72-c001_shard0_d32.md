# synth46M-f16p72 / c001 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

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
| 0.90 | scoreall | 1,060 | 1,228 | 0.9145 +/- 0.0024 | 262144 | multi_cta | 0.943 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7648 +/- 0.0036 | 2048 | single_cta | 0.426 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,192 | 3,192 | 0.9214 +/- 0.0016 | 512 | multi_cta | 0.313 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 3,275 | 3,275 | 0.9414 +/- 0.0015 | 813 | multi_cta | 0.305 | - | itopk=813,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,852 | 2,852 | 0.9214 +/- 0.0016 | 512 | multi_cta | 0.351 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **3.01x** (range 3.00x..3.01x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **3.09x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 443 | 511 | 0.9586 +/- 0.0019 | 262144 | multi_cta | 2.259 | tie | itopk=262144,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7648 +/- 0.0036 | 2048 | single_cta | 0.426 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,992 | 2,418 | 0.9601 +/- 0.0013 | 1024 | multi_cta | 0.502 | tie | itopk=1024,sw=1,it=64,rs=1 |
| 0.95 | twohop_stones | 2,948 | 3,197 | 0.9776 +/- 0.0009 | 2048 | multi_cta | 0.339 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,691 | 2,729 | 0.9614 +/- 0.0011 | 1024 | multi_cta | 0.372 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **4.50x** (range 4.41x..4.51x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **6.66x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9600 +/- 0.0019 | 262144 | multi_cta | 2.277 | - | itopk=262144,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7648 +/- 0.0036 | 2048 | single_cta | 0.426 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,917 | 1,919 | 0.9907 +/- 0.0006 | 4096 | multi_cta | 0.522 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 2,677 | 2,693 | 0.9908 +/- 0.0006 | 4096 | multi_cta | 0.373 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 2,438 | 2,445 | 0.9908 +/- 0.0006 | 4096 | multi_cta | 0.410 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,586 | 1,885 | 0.9132 +/- 0.0025 | 262144 | multi_cta | 40.352 | - | itopk=262144,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7670 +/- 0.0036 | 2048 | multi_cta | 11.318 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 154,087 | 154,087 | 0.9011 +/- 0.0020 | 512 | multi_cta | 0.415 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 155,727 | 155,727 | 0.9012 +/- 0.0020 | 512 | multi_cta | 0.411 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 142,146 | 142,146 | 0.9013 +/- 0.0020 | 512 | multi_cta | 0.450 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **97.15x** (range 96.89x..97.35x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **98.19x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 598 | 719 | 0.9585 +/- 0.0019 | 262144 | multi_cta | 107.000 | - | itopk=262144,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7670 +/- 0.0036 | 2048 | multi_cta | 11.318 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 80,973 | 84,462 | 0.9535 +/- 0.0014 | 1024 | multi_cta | 0.790 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 64,281 | 80,741 | 0.9596 +/- 0.0013 | 1024 | multi_cta | 0.996 | tie | itopk=1024,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 101,804 | 104,261 | 0.9533 +/- 0.0014 | 1024 | multi_cta | 0.629 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **135.38x** (range 135.28x..135.60x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9600 +/- 0.0019 | 262144 | multi_cta | 107.793 | - | itopk=262144,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7670 +/- 0.0036 | 2048 | multi_cta | 11.318 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 31,719 | 34,940 | 0.9935 +/- 0.0005 | 4096 | multi_cta | 2.018 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 31,502 | 35,801 | 0.9935 +/- 0.0005 | 4096 | multi_cta | 2.032 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 31,397 | 35,366 | 0.9935 +/- 0.0005 | 4096 | multi_cta | 2.038 | - | itopk=4096,sw=1,it=0,rs=2 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,758 | 2,150 | 0.9133 +/- 0.0031 | 262144 | multi_cta | 322.334 | noisy(15.9%) | itopk=262144,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7664 +/- 0.0046 | 2048 | multi_cta | 88.877 | noisy(5.2%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 232,232 | 232,232 | 0.9013 +/- 0.0025 | 512 | multi_cta | 2.238 | noisy(22.2%) | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 241,463 | 241,463 | 0.9013 +/- 0.0025 | 512 | multi_cta | 2.176 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 241,320 | 241,320 | 0.9013 +/- 0.0025 | 512 | multi_cta | 2.191 | noisy(3.6%) | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **132.08x** (range 99.47x..146.94x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **137.33x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 663 | 815 | 0.9584 +/- 0.0024 | 262144 | multi_cta | 855.052 | noisy(5.8%) | itopk=262144,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7664 +/- 0.0046 | 2048 | multi_cta | 88.877 | noisy(5.2%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 141,641 | 143,472 | 0.9534 +/- 0.0017 | 1024 | multi_cta | 3.662 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 108,163 | 110,338 | 0.9596 +/- 0.0017 | 1024 | multi_cta | 4.821 | tie | itopk=1024,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 141,700 | 148,174 | 0.9534 +/- 0.0017 | 1024 | multi_cta | 3.722 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **213.77x** (range 200.44x..215.54x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9600 +/- 0.0024 | 262144 | multi_cta | 861.370 | noisy(6.2%) | itopk=262144,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7664 +/- 0.0046 | 2048 | multi_cta | 88.877 | noisy(5.2%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 35,955 | 43,750 | 0.9935 +/- 0.0006 | 4096 | multi_cta | 14.516 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 32,858 | 37,883 | 0.9935 +/- 0.0006 | 4096 | multi_cta | 15.915 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 36,298 | 45,275 | 0.9935 +/- 0.0006 | 4096 | multi_cta | 14.269 | - | itopk=4096,sw=1,it=0,rs=2 |
