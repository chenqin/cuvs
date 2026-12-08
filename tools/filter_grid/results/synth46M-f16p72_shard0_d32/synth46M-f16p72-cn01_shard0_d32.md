# synth46M-f16p72 / cn01 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `clustered` / `near` (nominal pass=0.01, actual=0.01000, source=`file=filters/cn01/filter.u32bin`)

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
| 0.90 | scoreall | 4,378 | 4,378 | 0.9272 +/- 0.0013 | 256 | multi_cta | 0.228 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 3,650 | 3,650 | 0.9868 +/- 0.0005 | 32 | single_cta | 0.275 | noisy(17.8%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,667 | 3,667 | 0.9308 +/- 0.0016 | 256 | multi_cta | 0.273 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 2,864 | 2,864 | 0.9402 +/- 0.0015 | 256 | multi_cta | 0.349 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 3,058 | 3,058 | 0.9678 +/- 0.0010 | 512 | multi_cta | 0.327 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 3,312 | 3,312 | 0.9310 +/- 0.0016 | 256 | single_cta | 0.302 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.84x** (range 0.84x..0.84x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,182 | 4,247 | 0.9613 +/- 0.0009 | 512 | multi_cta | 0.239 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,650 | 3,650 | 0.9868 +/- 0.0005 | 32 | single_cta | 0.275 | noisy(17.8%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,388 | 3,516 | 0.9641 +/- 0.0012 | 512 | multi_cta | 0.295 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 2,755 | 2,800 | 0.9569 +/- 0.0012 | 323 | multi_cta | 0.363 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,058 | 3,058 | 0.9678 +/- 0.0010 | 512 | multi_cta | 0.327 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 3,084 | 3,180 | 0.9639 +/- 0.0012 | 512 | single_cta | 0.324 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.81x** (range 0.81x..0.81x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 3,189 | 3,238 | 0.9935 +/- 0.0003 | 2048 | multi_cta | 0.314 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9900 +/- 0.0004 | 64 | single_cta | 0.290 | noisy(13.3%) | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,726 | 1,760 | 0.9905 +/- 0.0006 | 1024 | multi_cta | 0.579 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 2,509 | 2,588 | 0.9962 +/- 0.0003 | 2048 | multi_cta | 0.399 | tie | itopk=2048,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 1,644 | 1,726 | 0.9903 +/- 0.0006 | 1024 | multi_cta | 0.608 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | auto_stock | not reached | - | 0.9639 +/- 0.0012 | 512 | single_cta | 0.324 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.54x** (range 0.54x..0.54x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.79x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 247,317 | 249,407 | 0.9264 +/- 0.0013 | 256 | multi_cta | 0.259 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 168,408 | 168,408 | 0.9865 +/- 0.0005 | 3200 | multi_cta | 0.381 | noisy(16.4%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 199,013 | 199,013 | 0.9288 +/- 0.0017 | 256 | multi_cta | 0.322 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 163,145 | 163,145 | 0.9384 +/- 0.0015 | 256 | multi_cta | 0.392 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 151,454 | 151,454 | 0.9666 +/- 0.0011 | 512 | multi_cta | 0.423 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | 182,526 | 182,526 | 0.9288 +/- 0.0017 | 256 | multi_cta | 0.351 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.80x** (range 0.80x..0.81x) | - | - | - | - | - | tie | - |
| 0.95 | scoreall | 230,630 | 236,230 | 0.9619 +/- 0.0009 | 512 | multi_cta | 0.278 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 168,408 | 168,408 | 0.9865 +/- 0.0005 | 3200 | multi_cta | 0.381 | noisy(16.4%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 165,453 | 177,892 | 0.9605 +/- 0.0013 | 512 | multi_cta | 0.387 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 157,459 | 158,437 | 0.9526 +/- 0.0014 | 323 | multi_cta | 0.406 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 151,454 | 151,454 | 0.9666 +/- 0.0011 | 512 | multi_cta | 0.423 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 153,295 | 163,128 | 0.9607 +/- 0.0013 | 512 | multi_cta | 0.417 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.72x** (range 0.71x..0.72x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 107,662 | 115,437 | 0.9938 +/- 0.0003 | 2048 | multi_cta | 0.594 | noisy(3.0%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 149,591 | 151,110 | 0.9903 +/- 0.0004 | 6400 | multi_cta | 0.428 | noisy(14.3%) | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | twohop | 64,581 | 64,709 | 0.9907 +/- 0.0006 | 1024 | multi_cta | 0.991 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 105,467 | 106,236 | 0.9917 +/- 0.0005 | 1024 | multi_cta | 0.607 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 100,446 | 101,205 | 0.9918 +/- 0.0005 | 1024 | multi_cta | 0.637 | - | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9607 +/- 0.0013 | 512 | multi_cta | 0.417 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.60x** (range 0.60x..0.62x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.98x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 865,736 | 987,695 | 0.9078 +/- 0.0019 | 161 | multi_cta | 0.623 | noisy(10.1%) | itopk=161,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 246,706 | 246,706 | 0.9864 +/- 0.0006 | 3200 | multi_cta | 2.174 | noisy(21.4%) | itopk=32,sw=1,it=0,rs=1 |
| 0.90 | twohop | 370,562 | 529,549 | 0.9354 +/- 0.0019 | 256 | multi_cta | 1.421 | noisy(17.4%) | itopk=256,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 295,280 | 471,213 | 0.9380 +/- 0.0020 | 256 | multi_cta | 1.774 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 294,928 | 294,928 | 0.9426 +/- 0.0018 | 256 | multi_cta | 1.795 | - | itopk=256,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto_stock | 456,718 | 456,718 | 0.9118 +/- 0.0024 | 161 | multi_cta | 1.188 | - | itopk=161,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.43x** (range 0.35x..0.46x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 425,341 | 454,139 | 0.9626 +/- 0.0011 | 512 | multi_cta | 1.277 | tie,noisy(5.8%) | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 246,706 | 246,706 | 0.9864 +/- 0.0006 | 3200 | multi_cta | 2.174 | noisy(21.4%) | itopk=32,sw=1,it=0,rs=1 |
| 0.95 | twohop | 282,369 | 319,351 | 0.9605 +/- 0.0017 | 512 | multi_cta | 1.836 | tie | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 214,968 | 237,499 | 0.9530 +/- 0.0018 | 323 | multi_cta | 2.443 | - | itopk=323,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 282,604 | 291,095 | 0.9663 +/- 0.0014 | 512 | multi_cta | 1.882 | noisy(4.3%) | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | 290,648 | 318,866 | 0.9607 +/- 0.0017 | 512 | multi_cta | 1.830 | noisy(3.2%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.66x** (range 0.64x..0.69x) | - | - | - | - | - | tie | - |
| 0.99 | scoreall | 167,940 | 204,805 | 0.9937 +/- 0.0004 | 2048 | multi_cta | 3.244 | noisy(8.5%) | itopk=2048,sw=1,it=0,rs=2 |
| 0.99 | scoreall_stock | 207,472 | 209,356 | 0.9902 +/- 0.0005 | 6400 | multi_cta | 2.588 | noisy(13.5%) | itopk=64,sw=1,it=0,rs=1 |
| 0.99 | twohop | 137,680 | 138,254 | 0.9907 +/- 0.0007 | 1024 | multi_cta | 3.766 | noisy(6.1%) | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 149,759 | 151,644 | 0.9917 +/- 0.0006 | 1024 | multi_cta | 3.483 | tie | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 149,173 | 152,391 | 0.9917 +/- 0.0006 | 1024 | multi_cta | 3.521 | noisy(10.7%) | itopk=1024,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto_stock | not reached | - | 0.9607 +/- 0.0017 | 512 | multi_cta | 1.830 | noisy(3.2%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.82x** (range 0.79x..0.91x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.89x** | - | - | - | - | - | - | - |
