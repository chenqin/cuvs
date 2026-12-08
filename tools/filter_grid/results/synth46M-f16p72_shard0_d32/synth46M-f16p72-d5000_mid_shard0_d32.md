# synth46M-f16p72 / d5000_mid (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `label` / `dataset` (nominal pass=nan, actual=0.02231, source=`file=filters/d5000_mid/filter.u32bin`)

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
| 0.90 | scoreall | 2,413 | 2,737 | 0.9604 +/- 0.0030 | 65536 | multi_cta | 0.414 | - | itopk=65536,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7358 +/- 0.0074 | 2048 | single_cta | 0.333 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,826 | 2,826 | 0.9187 +/- 0.0039 | 512 | multi_cta | 0.354 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 2,975 | 2,990 | 0.9074 +/- 0.0042 | 512 | multi_cta | 0.336 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 2,753 | 2,753 | 0.9071 +/- 0.0042 | 512 | multi_cta | 0.363 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 2,647 | 2,662 | 0.9069 +/- 0.0043 | 512 | single_cta | 0.378 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.17x** (range 1.17x..1.17x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **1.23x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 2,413 | 2,469 | 0.9604 +/- 0.0030 | 65536 | multi_cta | 0.414 | - | itopk=65536,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7358 +/- 0.0074 | 2048 | single_cta | 0.333 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,721 | 2,155 | 0.9702 +/- 0.0020 | 1024 | multi_cta | 0.581 | - | itopk=1024,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 2,891 | 2,901 | 0.9558 +/- 0.0027 | 1024 | multi_cta | 0.346 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 2,674 | 2,683 | 0.9556 +/- 0.0027 | 1024 | multi_cta | 0.374 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 1,627 | 1,890 | 0.9650 +/- 0.0023 | 1024 | single_cta | 0.615 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.71x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.20x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,817 | 1,830 | 0.9914 +/- 0.0013 | 131072 | multi_cta | 0.550 | - | itopk=131072,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7358 +/- 0.0074 | 2048 | single_cta | 0.333 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,404 | 1,624 | 0.9945 +/- 0.0009 | 2048 | multi_cta | 0.712 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 2,645 | 2,711 | 0.9959 +/- 0.0009 | 4096 | multi_cta | 0.378 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 2,462 | 2,519 | 0.9957 +/- 0.0009 | 4096 | multi_cta | 0.406 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9877 +/- 0.0013 | 2048 | single_cta | 0.650 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.77x** (range 0.77x..0.77x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.46x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=timing)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 11,948 | 12,083 | 0.9027 +/- 0.0023 | 32768 | multi_cta | 5.357 | tie | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7594 +/- 0.0034 | 91806 | multi_cta | 2.401 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 148,638 | 148,638 | 0.9034 +/- 0.0021 | 512 | multi_cta | 0.431 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 158,157 | 158,663 | 0.9063 +/- 0.0019 | 512 | multi_cta | 0.405 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 147,653 | 147,653 | 0.9059 +/- 0.0019 | 512 | multi_cta | 0.433 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 139,016 | 139,653 | 0.9035 +/- 0.0021 | 512 | multi_cta | 0.460 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **12.44x** (range 12.44x..12.44x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **13.24x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 6,141 | 6,913 | 0.9639 +/- 0.0014 | 65536 | multi_cta | 10.422 | tie | itopk=65536,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7594 +/- 0.0034 | 91806 | multi_cta | 2.401 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 65,944 | 66,144 | 0.9663 +/- 0.0011 | 1024 | multi_cta | 0.971 | tie | itopk=1024,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 115,407 | 119,264 | 0.9543 +/- 0.0013 | 1024 | multi_cta | 0.555 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 109,752 | 112,974 | 0.9543 +/- 0.0013 | 1024 | multi_cta | 0.583 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 62,523 | 77,052 | 0.9609 +/- 0.0012 | 1024 | multi_cta | 1.024 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **10.74x** (range 10.74x..10.74x) | - | - | - | - | - | tie | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **18.79x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,065 | 3,096 | 0.9909 +/- 0.0007 | 131072 | multi_cta | 20.880 | - | itopk=131072,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7594 +/- 0.0034 | 91806 | multi_cta | 2.401 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 37,838 | 52,955 | 0.9940 +/- 0.0004 | 2048 | multi_cta | 1.691 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 40,903 | 58,549 | 0.9932 +/- 0.0004 | 2048 | multi_cta | 1.565 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | 40,236 | 53,533 | 0.9951 +/- 0.0004 | 4096 | multi_cta | 1.591 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9871 +/- 0.0006 | 2048 | multi_cta | 1.152 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **12.34x** (range 12.34x..12.34x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **13.34x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=timing)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 12,257 | 12,450 | 0.9028 +/- 0.0029 | 32768 | multi_cta | 41.840 | tie | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7595 +/- 0.0043 | 91806 | multi_cta | 18.392 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 254,327 | 254,327 | 0.9036 +/- 0.0026 | 512 | multi_cta | 2.059 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 284,201 | 284,599 | 0.9060 +/- 0.0024 | 512 | multi_cta | 1.868 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 282,271 | 282,271 | 0.9059 +/- 0.0024 | 512 | multi_cta | 1.862 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 255,778 | 258,018 | 0.9034 +/- 0.0026 | 512 | multi_cta | 2.044 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **20.75x** (range 20.75x..20.75x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **23.19x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 7,349 | 8,114 | 0.9636 +/- 0.0017 | 65536 | multi_cta | 82.407 | - | itopk=65536,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7595 +/- 0.0043 | 91806 | multi_cta | 18.392 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 155,791 | 162,019 | 0.9524 +/- 0.0018 | 512 | multi_cta | 3.336 | - | itopk=512,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 186,641 | 195,199 | 0.9542 +/- 0.0016 | 1024 | multi_cta | 2.809 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 184,784 | 191,924 | 0.9542 +/- 0.0016 | 1024 | multi_cta | 2.873 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto_stock | 153,010 | 172,374 | 0.9608 +/- 0.0015 | 1024 | multi_cta | 3.401 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **21.20x** (range 21.20x..21.20x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **25.40x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,632 | 3,681 | 0.9909 +/- 0.0008 | 131072 | multi_cta | 165.721 | - | itopk=131072,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7595 +/- 0.0043 | 91806 | multi_cta | 18.392 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 57,180 | 74,541 | 0.9940 +/- 0.0005 | 2048 | multi_cta | 9.126 | - | itopk=2048,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 58,582 | 73,131 | 0.9932 +/- 0.0005 | 2048 | multi_cta | 8.936 | tie | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | 57,956 | 75,152 | 0.9932 +/- 0.0005 | 2048 | multi_cta | 8.950 | - | itopk=2048,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9872 +/- 0.0008 | 2048 | multi_cta | 6.304 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **15.74x** (range 15.74x..15.74x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **16.13x** | - | - | - | - | - | - | - |
