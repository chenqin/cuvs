# synth46M-f16p72 / rand10 (`shard0_d32`, k=10, run=`stage3_synth46M`)

- **Shape / Regime**: `per_query_uniform` / `per_query` (nominal pass=0.1, actual=0.10000, source=`file=fsbench/rand10/filters.u32bin`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b1` (batch=1, threads=1, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 4,048 | 4,048 | 0.9313 +/- 0.0116 | 640 | multi_cta | 0.247 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,101 | 4,101 | 0.9266 +/- 0.0110 | 256 | multi_cta | 0.244 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,862 | 2,862 | 0.9664 +/- 0.0094 | 256 | multi_cta | 0.349 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,691 | 2,691 | 0.9816 +/- 0.0070 | 512 | multi_cta | 0.372 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.71x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 3,870 | 3,950 | 0.9652 +/- 0.0072 | 1280 | multi_cta | 0.258 | tie | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,988 | 4,033 | 0.9656 +/- 0.0078 | 512 | multi_cta | 0.251 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,862 | 2,862 | 0.9664 +/- 0.0094 | 256 | multi_cta | 0.349 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,691 | 2,691 | 0.9816 +/- 0.0070 | 512 | multi_cta | 0.372 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.74x** (range 0.74x..0.74x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 3,269 | 3,425 | 0.9977 +/- 0.0009 | 10240 | multi_cta | 0.306 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,224 | 3,254 | 0.9930 +/- 0.0024 | 2048 | multi_cta | 0.310 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,794 | 1,947 | 0.9918 +/- 0.0042 | 1024 | multi_cta | 0.557 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 2,551 | 2,627 | 1.0000 +/- 0.0000 | 8192 | multi_cta | 0.392 | tie | itopk=8192,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **0.55x** (range 0.55x..0.55x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.78x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 186,035 | 186,035 | 0.9664 +/- 0.0068 | 1280 | multi_cta | 0.344 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop | 146,610 | 146,610 | 0.9340 +/- 0.0133 | 128 | multi_cta | 0.437 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 144,563 | 144,563 | 0.9520 +/- 0.0111 | 128 | multi_cta | 0.443 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **0.79x** (range 0.79x..0.79x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 186,035 | 186,035 | 0.9664 +/- 0.0068 | 1280 | multi_cta | 0.344 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 145,350 | 146,098 | 0.9734 +/- 0.0078 | 256 | multi_cta | 0.440 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 144,563 | 144,563 | 0.9520 +/- 0.0111 | 128 | multi_cta | 0.443 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.78x** (range 0.78x..0.78x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 73,432 | 109,607 | 0.9973 +/- 0.0012 | 10240 | multi_cta | 0.872 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 42,472 | 118,118 | 0.9965 +/- 0.0014 | 1024 | multi_cta | 1.507 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 135,198 | 135,729 | 0.9906 +/- 0.0044 | 512 | multi_cta | 0.473 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **0.58x** (range 0.58x..0.58x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.84x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=stage3)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 205,528 | 205,528 | 0.9338 +/- 0.0100 | 640 | multi_cta | 3.711 | tie | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 187,648 | 187,648 | 0.9338 +/- 0.0133 | 128 | multi_cta | 3.254 | tie | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 191,421 | 191,421 | 0.9357 +/- 0.0123 | 64 | multi_cta | 3.370 | tie | itopk=64,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **0.91x** (range 0.91x..0.91x) | - | - | - | - | - | tie | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **0.93x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 178,881 | 197,646 | 0.9885 +/- 0.0035 | 5120 | multi_cta | 3.943 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop | 156,213 | 174,795 | 0.9734 +/- 0.0069 | 256 | multi_cta | 3.979 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 182,237 | 183,368 | 0.9520 +/- 0.0109 | 128 | multi_cta | 3.321 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.87x** (range 0.87x..0.87x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.02x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 55,121 | 157,189 | 0.9972 +/- 0.0012 | 10240 | multi_cta | 11.231 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop | 94,373 | 141,149 | 0.9962 +/- 0.0013 | 1024 | multi_cta | 7.276 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 117,704 | 168,108 | 0.9982 +/- 0.0007 | 1024 | multi_cta | 5.283 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **1.71x** (range 1.71x..1.71x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **2.14x** | - | - | - | - | - | - | - |
