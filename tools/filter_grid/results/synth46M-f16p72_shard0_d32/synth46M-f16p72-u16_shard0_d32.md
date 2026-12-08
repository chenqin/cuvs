# synth46M-f16p72 / u16 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.16, actual=0.15995, source=`seed=1004`)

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
| 0.90 | scoreall | 4,236 | 4,236 | 0.9091 +/- 0.0022 | 128 | multi_cta | 0.236 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,235 | 4,235 | 0.9092 +/- 0.0022 | 32 | single_cta | 0.236 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,014 | 3,014 | 0.9564 +/- 0.0019 | 128 | multi_cta | 0.332 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,903 | 2,903 | 0.9571 +/- 0.0018 | 128 | multi_cta | 0.344 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 4,982 | 4,982 | 0.9016 +/- 0.0026 | 64 | single_cta | 0.201 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 3,400 | 3,400 | 0.9934 +/- 0.0005 | 512 | single_cta | 0.294 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.71x** (range 0.71x..0.71x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,180 | 4,190 | 0.9591 +/- 0.0015 | 256 | multi_cta | 0.239 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 3,988 | 4,145 | 0.9710 +/- 0.0013 | 128 | single_cta | 0.251 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,014 | 3,014 | 0.9564 +/- 0.0019 | 128 | multi_cta | 0.332 | tie | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,903 | 2,903 | 0.9571 +/- 0.0018 | 128 | multi_cta | 0.344 | tie | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,923 | 4,043 | 0.9556 +/- 0.0016 | 256 | multi_cta | 0.255 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,400 | 3,400 | 0.9934 +/- 0.0005 | 512 | single_cta | 0.294 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.72x** (range 0.72x..0.72x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 3,478 | 3,506 | 0.9906 +/- 0.0007 | 1024 | multi_cta | 0.288 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,425 | 3,599 | 0.9934 +/- 0.0005 | 512 | single_cta | 0.293 | noisy(13.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,782 | 2,784 | 0.9901 +/- 0.0008 | 512 | multi_cta | 0.359 | tie | itopk=512,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 2,696 | 2,701 | 0.9904 +/- 0.0008 | 512 | multi_cta | 0.371 | tie | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 3,273 | 3,284 | 0.9906 +/- 0.0007 | 1024 | multi_cta | 0.306 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,400 | 3,400 | 0.9934 +/- 0.0005 | 512 | single_cta | 0.294 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.80x** (range 0.80x..0.80x) | - | - | - | - | - | tie | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 237,835 | 237,835 | 0.9079 +/- 0.0022 | 128 | multi_cta | 0.269 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 238,257 | 238,257 | 0.9081 +/- 0.0022 | 200 | multi_cta | 0.269 | - | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 174,633 | 174,633 | 0.9546 +/- 0.0019 | 128 | multi_cta | 0.366 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 168,941 | 168,941 | 0.9791 +/- 0.0012 | 256 | multi_cta | 0.379 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 288,993 | 288,993 | 0.9016 +/- 0.0026 | 64 | single_cta | 0.221 | - | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 160,768 | 160,768 | 0.9931 +/- 0.0006 | 512 | multi_cta | 0.398 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.74x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 236,378 | 236,689 | 0.9614 +/- 0.0014 | 256 | multi_cta | 0.271 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 226,368 | 233,485 | 0.9703 +/- 0.0013 | 800 | multi_cta | 0.283 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 174,633 | 174,633 | 0.9546 +/- 0.0019 | 128 | multi_cta | 0.366 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 168,941 | 168,941 | 0.9791 +/- 0.0012 | 256 | multi_cta | 0.379 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 223,112 | 230,840 | 0.9558 +/- 0.0016 | 256 | multi_cta | 0.287 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 160,768 | 160,768 | 0.9931 +/- 0.0006 | 512 | multi_cta | 0.398 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.74x** (range 0.73x..0.74x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 158,944 | 159,167 | 0.9900 +/- 0.0007 | 1024 | multi_cta | 0.403 | tie,noisy(25.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 160,552 | 169,019 | 0.9931 +/- 0.0006 | 3201 | multi_cta | 0.401 | noisy(16.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 157,668 | 158,683 | 0.9908 +/- 0.0008 | 512 | multi_cta | 0.406 | tie,noisy(6.9%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 156,491 | 157,024 | 0.9905 +/- 0.0008 | 512 | multi_cta | 0.409 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 151,571 | 151,734 | 0.9901 +/- 0.0007 | 1024 | multi_cta | 0.422 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 160,768 | 160,768 | 0.9931 +/- 0.0006 | 512 | multi_cta | 0.398 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.99x** (range 0.92x..1.28x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 1,009,938 | 1,097,255 | 0.9084 +/- 0.0028 | 128 | multi_cta | 0.540 | noisy(13.8%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 1,048,394 | 1,048,394 | 0.9084 +/- 0.0028 | 200 | multi_cta | 0.524 | noisy(14.5%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 523,452 | 523,452 | 0.9551 +/- 0.0024 | 128 | multi_cta | 1.020 | noisy(9.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 513,109 | 575,377 | 0.9557 +/- 0.0024 | 128 | multi_cta | 1.048 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 1,304,040 | 1,304,040 | 0.9016 +/- 0.0032 | 64 | single_cta | 0.417 | noisy(53.5%) | itopk=64,sw=4,it=0,rs=1 |
| 0.90 | auto_stock | 237,666 | 237,666 | 0.9931 +/- 0.0007 | 512 | multi_cta | 2.210 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.52x** (range 0.43x..0.55x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 698,593 | 799,460 | 0.9617 +/- 0.0018 | 256 | multi_cta | 0.779 | noisy(4.7%) | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 508,572 | 745,365 | 0.9704 +/- 0.0017 | 800 | multi_cta | 1.071 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 523,452 | 523,452 | 0.9551 +/- 0.0024 | 128 | multi_cta | 1.020 | noisy(9.9%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 513,109 | 519,508 | 0.9557 +/- 0.0024 | 128 | multi_cta | 1.048 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 696,428 | 798,776 | 0.9561 +/- 0.0020 | 256 | multi_cta | 0.793 | noisy(5.3%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 237,666 | 237,666 | 0.9931 +/- 0.0007 | 512 | multi_cta | 2.210 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.75x** (range 0.68x..0.78x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 284,935 | 285,815 | 0.9902 +/- 0.0009 | 1024 | multi_cta | 1.842 | tie | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 211,800 | 287,462 | 0.9931 +/- 0.0007 | 3201 | multi_cta | 2.657 | noisy(15.1%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 268,352 | 272,194 | 0.9908 +/- 0.0010 | 512 | multi_cta | 1.954 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 264,966 | 266,725 | 0.9904 +/- 0.0010 | 512 | multi_cta | 1.996 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 283,871 | 284,872 | 0.9902 +/- 0.0009 | 1024 | multi_cta | 1.862 | noisy(3.2%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 237,666 | 237,666 | 0.9931 +/- 0.0007 | 512 | multi_cta | 2.210 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.94x** (range 0.94x..0.94x) | - | - | - | - | - | tie | - |
