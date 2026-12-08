# deep10M-f16 / u16b (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.16, actual=0.15997, source=`seed=4004`)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 250,761 | 305,073 | 0.9552 +/- 0.0009 | 256 | multi_cta | 0.255 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop | 181,441 | 181,441 | 0.9804 +/- 0.0006 | 128 | multi_cta | 0.353 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 177,551 | 177,551 | 0.9930 +/- 0.0003 | 256 | multi_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **0.72x** (range 0.72x..0.72x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 250,761 | 255,846 | 0.9552 +/- 0.0009 | 256 | multi_cta | 0.255 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop | 181,441 | 181,441 | 0.9804 +/- 0.0006 | 128 | multi_cta | 0.353 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 177,551 | 177,551 | 0.9930 +/- 0.0003 | 256 | multi_cta | 0.360 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.72x** (range 0.72x..0.72x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 170,672 | 202,745 | 0.9958 +/- 0.0003 | 1024 | multi_cta | 0.375 | tie | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | twohop | 178,597 | 179,329 | 0.9933 +/- 0.0003 | 256 | multi_cta | 0.358 | tie | itopk=256,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 177,551 | 177,551 | 0.9930 +/- 0.0003 | 256 | multi_cta | 0.360 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **1.05x** (range 1.05x..1.05x) | - | - | - | - | - | tie | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 703,582 | 784,800 | 0.9454 +/- 0.0013 | 128 | single_cta | 1.070 | - | itopk=128,sw=4,it=0,rs=1 |
| 0.90 | twohop | 793,573 | 953,030 | 0.9175 +/- 0.0016 | 32 | single_cta | 0.663 | - | itopk=32,sw=4,it=0,rs=1 |
| 0.90 | twohop_stones | 767,868 | 767,868 | 0.9177 +/- 0.0017 | 32 | single_cta | 0.707 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **1.13x** (range 1.13x..1.13x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 643,631 | 678,586 | 0.9569 +/- 0.0011 | 256 | multi_cta | 0.965 | - | itopk=256,sw=1,it=0,rs=2 |
| 0.95 | twohop | 532,197 | 658,687 | 0.9805 +/- 0.0008 | 128 | multi_cta | 0.992 | - | itopk=128,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 519,129 | 531,016 | 0.9807 +/- 0.0008 | 128 | multi_cta | 1.028 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.83x** (range 0.83x..0.83x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 308,295 | 372,635 | 0.9958 +/- 0.0003 | 1024 | multi_cta | 2.072 | tie | itopk=1024,sw=1,it=0,rs=2 |
| 0.99 | twohop | 325,199 | 375,658 | 0.9931 +/- 0.0004 | 256 | multi_cta | 1.605 | tie | itopk=256,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 316,967 | 367,658 | 0.9931 +/- 0.0004 | 256 | multi_cta | 1.650 | tie | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **1.05x** (range 1.05x..1.05x) | - | - | - | - | - | tie | - |
