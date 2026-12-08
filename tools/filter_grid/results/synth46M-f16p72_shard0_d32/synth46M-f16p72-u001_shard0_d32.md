# synth46M-f16p72 / u001 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.001, actual=0.00100, source=`file=filters/u001/filter.u32bin`)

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
| 0.90 | scoreall | 3,017 | 3,017 | 0.9344 +/- 0.0015 | 26008 | multi_cta | 0.331 | - | itopk=26008,sw=1,it=0,rs=2 |
| 0.90 | scoreall_stock | 2,720 | 2,807 | 0.9230 +/- 0.0017 | 512 | single_cta | 0.368 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop | 2,255 | 2,610 | 0.9683 +/- 0.0006 | 65536 | multi_cta | 0.444 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.90 | auto | 2,679 | 2,679 | 0.9340 +/- 0.0015 | 26008 | multi_cta | 0.373 | - | itopk=26008,sw=1,it=0,rs=2 |
| 0.90 | auto_stock | not reached | - | 0.8664 +/- 0.0020 | 256 | single_cta | 0.344 | noisy(3.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.75x** (range 0.73x..0.77x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 2,401 | 2,836 | 0.9876 +/- 0.0007 | 65536 | multi_cta | 0.417 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.95 | scoreall_stock | 2,490 | 2,577 | 0.9666 +/- 0.0012 | 1024 | single_cta | 0.402 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 2,255 | 2,350 | 0.9683 +/- 0.0006 | 65536 | multi_cta | 0.444 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.95 | auto | 2,178 | 2,529 | 0.9875 +/- 0.0007 | 65536 | multi_cta | 0.459 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.95 | auto_stock | not reached | - | 0.8664 +/- 0.0020 | 256 | single_cta | 0.344 | noisy(3.1%) | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.94x** (range 0.92x..0.94x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 1,253 | 1,957 | 0.9939 +/- 0.0005 | 32768 | multi_cta | 0.798 | - | itopk=32768,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9871 +/- 0.0007 | 2048 | single_cta | 0.421 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9683 +/- 0.0006 | 65536 | multi_cta | 0.444 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.99 | auto | 1,191 | 1,792 | 0.9938 +/- 0.0005 | 32768 | multi_cta | 0.840 | - | itopk=32768,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.8664 +/- 0.0020 | 256 | single_cta | 0.344 | noisy(3.1%) | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 21,031 | 21,155 | 0.9017 +/- 0.0018 | 6502 | multi_cta | 3.043 | - | itopk=6502,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | 15,229 | 20,412 | 0.9362 +/- 0.0016 | 512 | multi_cta | 4.203 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,661 | 5,055 | 0.9680 +/- 0.0006 | 65536 | multi_cta | 17.481 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.90 | auto | 20,730 | 20,730 | 0.9022 +/- 0.0018 | 6502 | multi_cta | 3.087 | - | itopk=6502,sw=1,it=64,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.8865 +/- 0.0020 | 256 | multi_cta | 2.869 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.17x** (range 0.17x..0.18x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 14,430 | 14,883 | 0.9587 +/- 0.0013 | 10321 | multi_cta | 4.435 | - | itopk=10321,sw=1,it=64,rs=1 |
| 0.95 | scoreall_stock | 9,836 | 13,022 | 0.9699 +/- 0.0011 | 1024 | multi_cta | 6.507 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,661 | 4,030 | 0.9680 +/- 0.0006 | 65536 | multi_cta | 17.481 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.95 | auto | 14,302 | 14,730 | 0.9587 +/- 0.0013 | 10321 | multi_cta | 4.475 | noisy(3.1%) | itopk=10321,sw=1,it=64,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.8865 +/- 0.0020 | 256 | multi_cta | 2.869 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.25x** (range 0.25x..0.26x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 4,580 | 5,626 | 0.9942 +/- 0.0005 | 32768 | multi_cta | 13.975 | - | itopk=32768,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9873 +/- 0.0007 | 2048 | multi_cta | 11.219 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9680 +/- 0.0006 | 65536 | multi_cta | 17.481 | - | itopk=65536,sw=1,it=0,rs=2 |
| 0.99 | auto | 4,564 | 5,634 | 0.9941 +/- 0.0005 | 32768 | multi_cta | 14.023 | - | itopk=32768,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.8865 +/- 0.0020 | 256 | multi_cta | 2.869 | - | itopk=256,sw=1,it=0,rs=1 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 24,008 | 24,047 | 0.9020 +/- 0.0023 | 6502 | multi_cta | 21.747 | - | itopk=6502,sw=1,it=64,rs=1 |
| 0.90 | scoreall_stock | 16,223 | 22,000 | 0.9362 +/- 0.0020 | 512 | multi_cta | 32.387 | noisy(3.2%) | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | twohop | 4,227 | 5,243 | 0.9680 +/- 0.0007 | 65536 | multi_cta | 139.432 | noisy(11.2%) | itopk=65536,sw=1,it=64,rs=2 |
| 0.90 | auto | 23,949 | 23,949 | 0.9015 +/- 0.0023 | 6502 | multi_cta | 21.903 | - | itopk=6502,sw=1,it=64,rs=1 |
| 0.90 | auto_stock | not reached | - | 0.8863 +/- 0.0025 | 256 | multi_cta | 21.637 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.18x** (range 0.17x..0.19x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 15,689 | 17,527 | 0.9622 +/- 0.0015 | 10321 | multi_cta | 33.557 | noisy(16.8%) | itopk=10321,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | 11,432 | 14,254 | 0.9698 +/- 0.0015 | 1024 | multi_cta | 50.931 | noisy(17.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 4,227 | 4,496 | 0.9680 +/- 0.0007 | 65536 | multi_cta | 139.432 | noisy(11.2%) | itopk=65536,sw=1,it=64,rs=2 |
| 0.95 | auto | 15,906 | 17,247 | 0.9585 +/- 0.0016 | 10321 | multi_cta | 33.076 | - | itopk=10321,sw=1,it=64,rs=1 |
| 0.95 | auto_stock | not reached | - | 0.8863 +/- 0.0025 | 256 | multi_cta | 21.637 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.27x** (range 0.22x..0.29x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 4,768 | 6,235 | 0.9942 +/- 0.0006 | 32768 | multi_cta | 108.868 | noisy(18.2%) | itopk=32768,sw=1,it=64,rs=1 |
| 0.99 | scoreall_stock | not reached | - | 0.9871 +/- 0.0010 | 2048 | multi_cta | 88.653 | noisy(4.5%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | not reached | - | 0.9680 +/- 0.0007 | 65536 | multi_cta | 138.810 | noisy(8.3%) | itopk=65536,sw=1,it=0,rs=2 |
| 0.99 | auto | 4,841 | 5,792 | 0.9942 +/- 0.0006 | 32768 | multi_cta | 109.010 | noisy(7.4%) | itopk=32768,sw=1,it=64,rs=1 |
| 0.99 | auto_stock | not reached | - | 0.8863 +/- 0.0025 | 256 | multi_cta | 21.637 | - | itopk=256,sw=1,it=0,rs=1 |
