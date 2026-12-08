# synth46M-f16p72 / u08 (`shard0_d32`, k=10, run=`synth46M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.08, actual=0.07995, source=`seed=1008`)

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
| 0.90 | scoreall | 4,477 | 4,477 | 0.9011 +/- 0.0020 | 256 | multi_cta | 0.223 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 4,155 | 4,287 | 0.9262 +/- 0.0018 | 64 | single_cta | 0.241 | noisy(3.9%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 3,256 | 3,256 | 0.9681 +/- 0.0015 | 256 | multi_cta | 0.307 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 3,243 | 3,243 | 0.9760 +/- 0.0013 | 256 | multi_cta | 0.308 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 4,118 | 4,118 | 0.9015 +/- 0.0020 | 256 | multi_cta | 0.243 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 3,168 | 3,908 | 0.9917 +/- 0.0005 | 512 | single_cta | 0.316 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.73x** (range 0.73x..0.73x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 4,060 | 4,125 | 0.9586 +/- 0.0013 | 512 | multi_cta | 0.246 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 3,765 | 3,881 | 0.9601 +/- 0.0013 | 128 | single_cta | 0.267 | noisy(15.0%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 3,256 | 3,256 | 0.9681 +/- 0.0015 | 256 | multi_cta | 0.307 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 3,243 | 3,243 | 0.9760 +/- 0.0013 | 256 | multi_cta | 0.308 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 3,762 | 3,816 | 0.9587 +/- 0.0013 | 512 | multi_cta | 0.266 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 3,168 | 3,504 | 0.9917 +/- 0.0005 | 512 | single_cta | 0.316 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.80x** (range 0.80x..0.80x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 3,306 | 3,365 | 0.9925 +/- 0.0005 | 2048 | multi_cta | 0.302 | tie | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 3,205 | 3,255 | 0.9917 +/- 0.0005 | 512 | single_cta | 0.313 | noisy(12.4%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 2,123 | 2,320 | 0.9943 +/- 0.0005 | 1024 | multi_cta | 0.471 | tie | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 2,947 | 3,024 | 0.9949 +/- 0.0006 | 1024 | multi_cta | 0.339 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 3,115 | 3,165 | 0.9925 +/- 0.0005 | 2048 | multi_cta | 0.321 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 3,168 | 3,181 | 0.9917 +/- 0.0005 | 512 | single_cta | 0.316 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.64x** (range 0.64x..0.64x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.89x** | - | - | - | - | - | - | - |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 239,063 | 239,239 | 0.9007 +/- 0.0020 | 256 | multi_cta | 0.268 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 232,842 | 233,156 | 0.9252 +/- 0.0018 | 800 | multi_cta | 0.275 | - | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 180,448 | 180,448 | 0.9690 +/- 0.0014 | 256 | multi_cta | 0.355 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 177,713 | 177,713 | 0.9764 +/- 0.0013 | 256 | multi_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 220,528 | 220,528 | 0.9007 +/- 0.0020 | 256 | multi_cta | 0.290 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | auto_stock | 130,184 | 201,983 | 0.9918 +/- 0.0006 | 512 | multi_cta | 0.492 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.75x** (range 0.75x..0.76x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 224,444 | 226,256 | 0.9575 +/- 0.0014 | 512 | multi_cta | 0.285 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 209,225 | 215,830 | 0.9596 +/- 0.0013 | 1601 | multi_cta | 0.307 | noisy(23.1%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 180,448 | 180,448 | 0.9690 +/- 0.0014 | 256 | multi_cta | 0.355 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 177,713 | 177,713 | 0.9764 +/- 0.0013 | 256 | multi_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 207,917 | 209,804 | 0.9574 +/- 0.0014 | 512 | multi_cta | 0.308 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 130,184 | 162,870 | 0.9918 +/- 0.0006 | 512 | multi_cta | 0.492 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.80x** (range 0.80x..0.81x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 129,810 | 136,480 | 0.9922 +/- 0.0005 | 2048 | multi_cta | 0.493 | tie,noisy(3.7%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 129,901 | 135,820 | 0.9918 +/- 0.0006 | 6404 | multi_cta | 0.493 | noisy(12.9%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 75,400 | 80,630 | 0.9911 +/- 0.0007 | 512 | multi_cta | 0.849 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 124,044 | 138,893 | 0.9952 +/- 0.0005 | 1024 | multi_cta | 0.516 | tie | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 123,965 | 129,900 | 0.9922 +/- 0.0005 | 2048 | multi_cta | 0.516 | noisy(3.3%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 130,184 | 131,579 | 0.9918 +/- 0.0006 | 512 | multi_cta | 0.492 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **0.58x** (range 0.58x..0.60x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **0.96x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 661,912 | 676,427 | 0.9017 +/- 0.0025 | 256 | multi_cta | 0.876 | noisy(84.6%) | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | scoreall_stock | 604,635 | 604,635 | 0.9257 +/- 0.0023 | 800 | multi_cta | 0.896 | noisy(8.2%) | itopk=64,sw=1,it=0,rs=1 |
| 0.90 | twohop | 536,010 | 536,010 | 0.9415 +/- 0.0026 | 102 | multi_cta | 0.981 | noisy(3.3%) | itopk=102,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 525,162 | 769,143 | 0.9535 +/- 0.0023 | 128 | multi_cta | 1.042 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 976,827 | 976,827 | 0.9126 +/- 0.0028 | 102 | single_cta | 0.549 | noisy(17.1%) | itopk=102,sw=4,it=0,rs=2 |
| 0.90 | auto_stock | 186,133 | 688,353 | 0.9919 +/- 0.0007 | 512 | multi_cta | 2.843 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.90 | **ratio (twohop/scoreall)** | **0.81x** (range 0.75x..2.21x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 442,912 | 478,129 | 0.9578 +/- 0.0017 | 512 | multi_cta | 1.270 | noisy(9.5%) | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | scoreall_stock | 379,059 | 444,302 | 0.9599 +/- 0.0017 | 1601 | multi_cta | 1.546 | noisy(27.1%) | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop | 331,262 | 472,797 | 0.9689 +/- 0.0018 | 256 | multi_cta | 1.590 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 525,162 | 541,310 | 0.9535 +/- 0.0023 | 128 | multi_cta | 1.042 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | 423,673 | 519,520 | 0.9578 +/- 0.0017 | 512 | multi_cta | 1.266 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | auto_stock | 186,133 | 415,040 | 0.9919 +/- 0.0007 | 512 | multi_cta | 2.843 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | **ratio (twohop/scoreall)** | **0.75x** (range 0.71x..0.79x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.19x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 172,908 | 190,332 | 0.9922 +/- 0.0006 | 2048 | multi_cta | 3.027 | tie | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | scoreall_stock | 180,708 | 200,268 | 0.9919 +/- 0.0007 | 6404 | multi_cta | 2.892 | noisy(11.9%) | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop | 175,437 | 183,108 | 0.9911 +/- 0.0009 | 512 | multi_cta | 2.964 | tie | itopk=512,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 185,406 | 226,006 | 0.9953 +/- 0.0006 | 1024 | multi_cta | 2.837 | - | itopk=1024,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 177,608 | 194,489 | 0.9922 +/- 0.0007 | 2048 | multi_cta | 2.990 | noisy(3.7%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | auto_stock | 186,133 | 196,391 | 0.9919 +/- 0.0007 | 512 | multi_cta | 2.843 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | **ratio (twohop/scoreall)** | **1.01x** (range 1.00x..1.02x) | - | - | - | - | - | tie | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.07x** | - | - | - | - | - | - | - |
