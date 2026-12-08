# synth46M-f16p72 / c04 (`shard0_d32`, k=1024, run=`k_synth46M`)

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
| 0.90 | scoreall | 889 | 902 | 0.9052 +/- 0.0073 | 131072 | multi_cta | 1.125 | - | itopk=131072,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.6993 +/- 0.0118 | 2048 | single_cta | 0.684 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,580 | 1,580 | 0.9941 +/- 0.0008 | 16384 | multi_cta | 0.633 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,543 | 1,543 | 0.9939 +/- 0.0008 | 16384 | multi_cta | 0.648 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,533 | 1,533 | 0.9940 +/- 0.0008 | 16384 | multi_cta | 0.652 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **1.78x** (range 1.78x..1.78x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | not reached | - | 0.9155 +/- 0.0069 | 131072 | multi_cta | 1.296 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.6993 +/- 0.0118 | 2048 | single_cta | 0.684 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,580 | 1,580 | 0.9941 +/- 0.0008 | 16384 | multi_cta | 0.633 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,543 | 1,543 | 0.9939 +/- 0.0008 | 16384 | multi_cta | 0.648 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,533 | 1,533 | 0.9940 +/- 0.0008 | 16384 | multi_cta | 0.652 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | scoreall | not reached | - | 0.9155 +/- 0.0069 | 131072 | multi_cta | 1.296 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.6993 +/- 0.0118 | 2048 | single_cta | 0.684 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,580 | 1,580 | 0.9941 +/- 0.0008 | 16384 | multi_cta | 0.633 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,543 | 1,543 | 0.9939 +/- 0.0008 | 16384 | multi_cta | 0.648 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 1,533 | 1,533 | 0.9940 +/- 0.0008 | 16384 | multi_cta | 0.652 | - | itopk=16384,sw=1,it=0,rs=2 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,420 | 1,581 | 0.9096 +/- 0.0024 | 131072 | multi_cta | 45.062 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7132 +/- 0.0039 | 51200 | multi_cta | 10.827 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 24,567 | 33,835 | 0.9374 +/- 0.0013 | 4096 | multi_cta | 2.605 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 22,802 | 30,924 | 0.9254 +/- 0.0016 | 4096 | multi_cta | 2.807 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 24,384 | 33,389 | 0.9374 +/- 0.0013 | 4096 | multi_cta | 2.625 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **17.30x** (range 17.28x..17.33x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | not reached | - | 0.9245 +/- 0.0022 | 131072 | multi_cta | 51.913 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7132 +/- 0.0039 | 51200 | multi_cta | 10.827 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 13,942 | 20,389 | 0.9756 +/- 0.0007 | 8192 | multi_cta | 4.590 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 12,762 | 16,663 | 0.9591 +/- 0.0012 | 8192 | multi_cta | 5.015 | - | itopk=8192,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 13,872 | 19,222 | 0.9756 +/- 0.0007 | 8192 | multi_cta | 4.614 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.99 | scoreall | not reached | - | 0.9245 +/- 0.0022 | 131072 | multi_cta | 51.913 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7132 +/- 0.0039 | 51200 | multi_cta | 10.827 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 7,530 | 9,258 | 0.9956 +/- 0.0002 | 16384 | multi_cta | 8.500 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 6,796 | 6,808 | 0.9956 +/- 0.0002 | 16384 | multi_cta | 9.417 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 7,510 | 9,289 | 0.9956 +/- 0.0002 | 16384 | multi_cta | 8.522 | - | itopk=16384,sw=1,it=0,rs=2 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,693 | 1,881 | 0.9095 +/- 0.0030 | 131072 | multi_cta | 359.481 | noisy(10.8%) | itopk=131072,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7131 +/- 0.0049 | 51200 | multi_cta | 83.757 | noisy(14.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 30,599 | 47,322 | 0.9253 +/- 0.0020 | 4096 | multi_cta | 16.982 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 27,708 | 42,749 | 0.9254 +/- 0.0020 | 4096 | multi_cta | 18.672 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 31,050 | 50,417 | 0.9375 +/- 0.0016 | 4096 | multi_cta | 16.950 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **18.07x** (range 17.20x..19.55x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | not reached | - | 0.9245 +/- 0.0028 | 131072 | multi_cta | 413.735 | noisy(10.9%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7131 +/- 0.0049 | 51200 | multi_cta | 83.757 | noisy(14.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 15,727 | 21,892 | 0.9589 +/- 0.0015 | 8192 | multi_cta | 32.710 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 14,237 | 19,871 | 0.9592 +/- 0.0015 | 8192 | multi_cta | 36.243 | - | itopk=8192,sw=1,it=64,rs=1,sg=4 |
| 0.95 | auto | 16,147 | 21,027 | 0.9590 +/- 0.0015 | 8192 | multi_cta | 32.840 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.99 | scoreall | not reached | - | 0.9245 +/- 0.0028 | 131072 | multi_cta | 413.735 | noisy(10.9%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7131 +/- 0.0049 | 51200 | multi_cta | 83.757 | noisy(14.4%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 7,967 | 7,995 | 0.9956 +/- 0.0003 | 16384 | multi_cta | 64.589 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 7,700 | 9,494 | 0.9956 +/- 0.0003 | 16384 | multi_cta | 72.449 | noisy(13.4%) | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 8,043 | 10,226 | 0.9956 +/- 0.0003 | 16384 | multi_cta | 64.630 | - | itopk=16384,sw=1,it=0,rs=2 |
