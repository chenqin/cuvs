# synth46M-f16p72 / d5000_high (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `label` / `dataset` (nominal pass=nan, actual=0.04999, source=`file=filters/d5000_high/filter.u32bin`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b1` (batch=1, threads=1, stage=timing)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 2,786 | 2,812 | 0.9364 +/- 0.0040 | 32768 | multi_cta | 0.359 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7781 +/- 0.0074 | 2048 | single_cta | 0.303 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,024 | 3,024 | 0.9012 +/- 0.0049 | 512 | multi_cta | 0.331 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,942 | 2,942 | 0.9002 +/- 0.0049 | 512 | multi_cta | 0.340 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 2,847 | 2,847 | 0.9010 +/- 0.0049 | 512 | multi_cta | 0.351 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,845 | 2,851 | 0.9019 +/- 0.0049 | 512 | single_cta | 0.351 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.09x** (range 1.09x..1.09x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,819 | 2,613 | 0.9937 +/- 0.0012 | 131072 | multi_cta | 0.550 | - | itopk=131072,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7781 +/- 0.0074 | 2048 | single_cta | 0.303 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,746 | 2,176 | 0.9659 +/- 0.0027 | 1024 | multi_cta | 0.573 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 2,839 | 2,859 | 0.9596 +/- 0.0030 | 1024 | multi_cta | 0.352 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,677 | 2,706 | 0.9586 +/- 0.0031 | 1024 | multi_cta | 0.374 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 1,679 | 1,878 | 0.9599 +/- 0.0030 | 1024 | single_cta | 0.596 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.96x** (range 0.96x..0.96x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.56x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,819 | 1,885 | 0.9937 +/- 0.0012 | 131072 | multi_cta | 0.550 | tie | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7781 +/- 0.0074 | 2048 | single_cta | 0.303 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,587 | 1,638 | 0.9958 +/- 0.0006 | 4096 | multi_cta | 0.630 | tie | itopk=4096,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 2,610 | 2,648 | 0.9938 +/- 0.0011 | 4096 | multi_cta | 0.383 | tie | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,473 | 2,506 | 0.9936 +/- 0.0011 | 4096 | multi_cta | 0.404 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9824 +/- 0.0019 | 2048 | single_cta | 0.632 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.87x** (range 0.87x..0.87x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.44x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=timing)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 16,445 | 17,797 | 0.9036 +/- 0.0026 | 8192 | multi_cta | 3.892 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7874 +/- 0.0034 | 40968 | multi_cta | 1.608 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 156,833 | 156,833 | 0.9098 +/- 0.0022 | 512 | multi_cta | 0.408 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 156,801 | 156,801 | 0.9103 +/- 0.0022 | 512 | multi_cta | 0.408 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 148,843 | 148,843 | 0.9103 +/- 0.0022 | 512 | multi_cta | 0.430 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto_stock | 118,464 | 124,740 | 0.9100 +/- 0.0022 | 512 | multi_cta | 0.540 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **9.54x** (range 9.54x..9.54x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 11,726 | 11,877 | 0.9530 +/- 0.0017 | 32768 | multi_cta | 5.458 | tie | itopk=32768,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7874 +/- 0.0034 | 40968 | multi_cta | 1.608 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 71,442 | 78,209 | 0.9524 +/- 0.0016 | 512 | multi_cta | 0.896 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 112,044 | 124,356 | 0.9643 +/- 0.0013 | 1024 | multi_cta | 0.571 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 108,742 | 118,623 | 0.9598 +/- 0.0014 | 1024 | multi_cta | 0.589 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 56,143 | 68,569 | 0.9600 +/- 0.0014 | 1024 | multi_cta | 1.140 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **6.09x** (range 6.09x..6.09x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **9.56x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,114 | 4,132 | 0.9935 +/- 0.0006 | 131072 | multi_cta | 20.553 | tie | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7874 +/- 0.0034 | 40968 | multi_cta | 1.608 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 40,873 | 45,119 | 0.9915 +/- 0.0006 | 2048 | multi_cta | 1.566 | tie | itopk=2048,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 39,646 | 61,980 | 0.9954 +/- 0.0004 | 4096 | multi_cta | 1.614 | tie | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 40,596 | 55,165 | 0.9927 +/- 0.0005 | 2048 | multi_cta | 1.577 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.9845 +/- 0.0008 | 2048 | multi_cta | 1.220 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **13.13x** (range 13.13x..13.13x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=timing)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 18,452 | 20,975 | 0.9042 +/- 0.0032 | 8192 | multi_cta | 28.082 | - | itopk=8192,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7882 +/- 0.0043 | 40968 | multi_cta | 11.648 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 277,033 | 277,033 | 0.9217 +/- 0.0026 | 512 | multi_cta | 1.898 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 274,771 | 274,771 | 0.9105 +/- 0.0028 | 512 | multi_cta | 1.908 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 282,797 | 282,797 | 0.9105 +/- 0.0028 | 512 | multi_cta | 1.877 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto_stock | 280,914 | 287,594 | 0.9099 +/- 0.0028 | 512 | multi_cta | 1.903 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **15.01x** (range 15.01x..15.01x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 13,080 | 13,984 | 0.9532 +/- 0.0021 | 32768 | multi_cta | 43.409 | tie | itopk=32768,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7882 +/- 0.0043 | 40968 | multi_cta | 11.648 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 169,143 | 176,385 | 0.9520 +/- 0.0021 | 512 | multi_cta | 3.112 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 176,919 | 202,195 | 0.9601 +/- 0.0018 | 1024 | multi_cta | 2.958 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 175,730 | 198,008 | 0.9597 +/- 0.0018 | 1024 | multi_cta | 2.974 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 165,602 | 187,877 | 0.9596 +/- 0.0018 | 1024 | multi_cta | 3.165 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **12.93x** (range 12.93x..12.93x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **13.53x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,459 | 4,557 | 0.9931 +/- 0.0008 | 131072 | multi_cta | 164.044 | tie | itopk=131072,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.7882 +/- 0.0043 | 40968 | multi_cta | 11.648 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 62,034 | 74,840 | 0.9926 +/- 0.0007 | 2048 | multi_cta | 8.427 | tie | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 56,149 | 70,921 | 0.9930 +/- 0.0006 | 2048 | multi_cta | 9.268 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | 63,117 | 75,082 | 0.9927 +/- 0.0007 | 2048 | multi_cta | 8.323 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.9847 +/- 0.0010 | 2048 | multi_cta | 5.623 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **17.94x** (range 17.94x..17.94x) | - | - | - | - | - | tie | - |
