# synth46M-f16p72 / u04 (`shard0_d32`, k=1024, run=`k_synth46M`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.04, actual=0.04002, source=`seed=1003`)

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
| 0.90 | scoreall | 1,447 | 1,447 | 0.9044 +/- 0.0037 | 16384 | multi_cta | 0.691 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 1,476 | 1,476 | 0.9578 +/- 0.0030 | 1024 | single_cta | 0.679 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,775 | 1,775 | 0.9969 +/- 0.0002 | 16384 | multi_cta | 0.563 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,535 | 1,535 | 0.9190 +/- 0.0035 | 2048 | multi_cta | 0.651 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 1,390 | 1,390 | 0.9045 +/- 0.0037 | 16384 | multi_cta | 0.719 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | **ratio (twohop/scoreall)** | **1.23x** (range 1.23x..1.23x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,429 | 1,436 | 0.9783 +/- 0.0019 | 32768 | multi_cta | 0.700 | - | itopk=32768,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 1,476 | 1,476 | 0.9578 +/- 0.0030 | 1024 | single_cta | 0.679 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,775 | 1,775 | 0.9969 +/- 0.0002 | 16384 | multi_cta | 0.563 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,510 | 1,520 | 0.9711 +/- 0.0021 | 4096 | multi_cta | 0.662 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 1,371 | 1,378 | 0.9736 +/- 0.0024 | 32768 | multi_cta | 0.729 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.24x** (range 1.24x..1.24x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9842 +/- 0.0017 | 32768 | multi_cta | 0.815 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.9702 +/- 0.0026 | 2048 | single_cta | 0.704 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,775 | 1,775 | 0.9969 +/- 0.0002 | 16384 | multi_cta | 0.563 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,478 | 1,480 | 0.9914 +/- 0.0010 | 8192 | multi_cta | 0.677 | - | itopk=8192,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9843 +/- 0.0017 | 32768 | multi_cta | 0.845 | - | itopk=32768,sw=1,it=64,rs=2 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 10,262 | 10,489 | 0.9076 +/- 0.0014 | 16384 | multi_cta | 6.237 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 6,988 | 6,988 | 0.9617 +/- 0.0010 | 25587 | multi_cta | 9.159 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 50,925 | 51,013 | 0.9011 +/- 0.0013 | 2048 | multi_cta | 1.257 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 39,470 | 42,561 | 0.9161 +/- 0.0012 | 2048 | multi_cta | 1.622 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 10,223 | 10,449 | 0.9077 +/- 0.0014 | 16384 | multi_cta | 6.261 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **4.96x** (range 4.95x..4.97x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 5,346 | 7,635 | 0.9759 +/- 0.0008 | 32768 | multi_cta | 11.971 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 6,988 | 6,988 | 0.9617 +/- 0.0010 | 25587 | multi_cta | 9.159 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 30,228 | 33,924 | 0.9624 +/- 0.0006 | 4096 | multi_cta | 2.117 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 20,786 | 28,623 | 0.9706 +/- 0.0007 | 4096 | multi_cta | 3.079 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 5,333 | 7,612 | 0.9759 +/- 0.0008 | 32768 | multi_cta | 12.000 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **5.65x** (range 5.65x..5.66x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9856 +/- 0.0006 | 32768 | multi_cta | 14.110 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.9728 +/- 0.0009 | 51174 | multi_cta | 11.157 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 9,793 | 15,505 | 0.9969 +/- 0.0000 | 16384 | multi_cta | 6.535 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 10,921 | 11,698 | 0.9914 +/- 0.0003 | 8192 | multi_cta | 5.860 | - | itopk=8192,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9856 +/- 0.0006 | 32768 | multi_cta | 14.142 | - | itopk=32768,sw=1,it=64,rs=2 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 10,892 | 11,164 | 0.9076 +/- 0.0018 | 16384 | multi_cta | 47.117 | tie | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 8,212 | 8,212 | 0.9616 +/- 0.0013 | 25587 | multi_cta | 71.499 | noisy(13.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 72,149 | 75,064 | 0.9071 +/- 0.0015 | 2048 | multi_cta | 7.200 | tie | itopk=2048,sw=1,it=64,rs=2 |
| 0.90 | twohop_stones | 45,166 | 51,235 | 0.9161 +/- 0.0015 | 2048 | multi_cta | 11.470 | - | itopk=2048,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 11,169 | 11,438 | 0.9075 +/- 0.0018 | 16384 | multi_cta | 47.422 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **6.62x** (range 6.58x..6.66x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 6,350 | 8,352 | 0.9759 +/- 0.0011 | 32768 | multi_cta | 93.721 | noisy(14.1%) | itopk=32768,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 8,212 | 8,212 | 0.9616 +/- 0.0013 | 25587 | multi_cta | 71.499 | noisy(13.5%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 38,572 | 46,104 | 0.9624 +/- 0.0008 | 4096 | multi_cta | 13.390 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 22,928 | 32,283 | 0.9707 +/- 0.0009 | 4096 | multi_cta | 22.369 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 6,375 | 8,554 | 0.9803 +/- 0.0009 | 32768 | multi_cta | 94.787 | noisy(15.1%) | itopk=32768,sw=1,it=0,rs=2 |
| 0.95 | **ratio (twohop/scoreall)** | **6.07x** (range 6.02x..7.05x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | not reached | - | 0.9856 +/- 0.0007 | 32768 | multi_cta | 110.639 | noisy(13.7%) | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.9728 +/- 0.0011 | 51174 | multi_cta | 87.307 | noisy(14.5%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 10,485 | 17,909 | 0.9969 +/- 0.0001 | 16384 | multi_cta | 49.159 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 11,650 | 12,533 | 0.9914 +/- 0.0004 | 8192 | multi_cta | 44.266 | - | itopk=8192,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.9856 +/- 0.0007 | 32768 | multi_cta | 110.873 | noisy(14.5%) | itopk=32768,sw=1,it=64,rs=2 |
