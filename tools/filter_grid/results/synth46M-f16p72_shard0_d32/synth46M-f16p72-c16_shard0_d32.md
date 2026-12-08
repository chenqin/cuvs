# synth46M-f16p72 / c16 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.16, actual=0.16000, source=`file=filters/c16/filter.u32bin`)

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
| 0.90 | scoreall | 2,248 | 2,248 | 0.9090 +/- 0.0054 | 32768 | multi_cta | 0.445 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7394 +/- 0.0084 | 2048 | single_cta | 0.351 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,998 | 2,998 | 0.9414 +/- 0.0040 | 128 | multi_cta | 0.334 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,856 | 2,856 | 0.9658 +/- 0.0030 | 256 | multi_cta | 0.350 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 2,840 | 2,840 | 0.9670 +/- 0.0029 | 256 | multi_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 2,836 | 2,836 | 0.9443 +/- 0.0039 | 128 | single_cta | 0.353 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **1.33x** (range 1.33x..1.33x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 1,955 | 1,961 | 0.9508 +/- 0.0041 | 65536 | multi_cta | 0.511 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7394 +/- 0.0084 | 2048 | single_cta | 0.351 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,994 | 2,997 | 0.9673 +/- 0.0029 | 256 | multi_cta | 0.334 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,856 | 2,856 | 0.9658 +/- 0.0030 | 256 | multi_cta | 0.350 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 2,840 | 2,840 | 0.9670 +/- 0.0029 | 256 | multi_cta | 0.352 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 2,832 | 2,835 | 0.9664 +/- 0.0029 | 256 | single_cta | 0.353 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **1.53x** (range 1.53x..1.53x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 868 | 872 | 0.9908 +/- 0.0017 | 131072 | multi_cta | 1.152 | tie | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7394 +/- 0.0084 | 2048 | single_cta | 0.351 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,310 | 1,399 | 0.9931 +/- 0.0014 | 1024 | multi_cta | 0.763 | tie | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | not reached | - | 0.9895 +/- 0.0017 | 1024 | multi_cta | 0.380 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.9887 +/- 0.0018 | 1024 | multi_cta | 0.398 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 1,243 | 1,287 | 0.9920 +/- 0.0015 | 2048 | single_cta | 0.804 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.51x** (range 1.51x..1.51x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=screen)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 12,446 | 14,426 | 0.9086 +/- 0.0027 | 13004 | multi_cta | 5.142 | - | itopk=13004,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | not reached | - | 0.7439 +/- 0.0040 | 2048 | multi_cta | 1.070 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 169,578 | 172,848 | 0.9644 +/- 0.0014 | 256 | multi_cta | 0.377 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 162,070 | 167,638 | 0.9663 +/- 0.0014 | 256 | multi_cta | 0.395 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 161,050 | 164,164 | 0.9646 +/- 0.0014 | 256 | multi_cta | 0.397 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 136,533 | 136,533 | 0.9648 +/- 0.0014 | 256 | multi_cta | 0.469 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **13.63x** (range 13.63x..13.63x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 5,293 | 5,535 | 0.9528 +/- 0.0020 | 32768 | multi_cta | 12.091 | - | itopk=32768,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | not reached | - | 0.7439 +/- 0.0040 | 2048 | multi_cta | 1.070 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 169,578 | 170,309 | 0.9644 +/- 0.0014 | 256 | multi_cta | 0.377 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 162,070 | 163,440 | 0.9663 +/- 0.0014 | 256 | multi_cta | 0.395 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 161,050 | 161,752 | 0.9646 +/- 0.0014 | 256 | multi_cta | 0.397 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 136,533 | 136,533 | 0.9648 +/- 0.0014 | 256 | multi_cta | 0.469 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **32.04x** (range 32.04x..32.04x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,459 | 1,464 | 0.9918 +/- 0.0008 | 131072 | multi_cta | 43.855 | tie | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7439 +/- 0.0040 | 2048 | multi_cta | 1.070 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 47,000 | 57,323 | 0.9925 +/- 0.0007 | 1024 | multi_cta | 1.362 | tie | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 67,244 | 91,560 | 0.9942 +/- 0.0006 | 2048 | multi_cta | 0.952 | tie | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 66,427 | 100,596 | 0.9943 +/- 0.0006 | 2048 | multi_cta | 0.963 | - | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | 38,712 | 56,092 | 0.9928 +/- 0.0007 | 2048 | multi_cta | 1.653 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **32.21x** (range 32.21x..32.21x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **46.08x** | - | - | - | - | - | - | - |
