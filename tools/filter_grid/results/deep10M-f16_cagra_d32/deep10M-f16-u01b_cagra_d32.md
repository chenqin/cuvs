# deep10M-f16 / u01b (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.01, actual=0.01001, source=`file=filters/u01b/filter.u32bin`)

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
| 0.90 | scoreall | 135,674 | 164,181 | 0.9817 +/- 0.0005 | 2048 | multi_cta | 0.472 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop | 208,196 | 208,196 | 0.9219 +/- 0.0013 | 256 | multi_cta | 0.307 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 190,456 | 190,456 | 0.9769 +/- 0.0006 | 256 | multi_cta | 0.336 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **1.53x** (range 1.53x..1.53x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 135,674 | 146,741 | 0.9817 +/- 0.0005 | 2048 | multi_cta | 0.472 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop | 177,361 | 189,205 | 0.9662 +/- 0.0008 | 512 | multi_cta | 0.361 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 190,456 | 190,456 | 0.9769 +/- 0.0006 | 256 | multi_cta | 0.336 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **1.31x** (range 1.31x..1.31x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.40x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 78,916 | 103,762 | 0.9964 +/- 0.0002 | 4096 | multi_cta | 0.811 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | twohop | 69,188 | 88,370 | 0.9925 +/- 0.0004 | 1024 | multi_cta | 0.925 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 171,241 | 174,962 | 0.9933 +/- 0.0003 | 512 | multi_cta | 0.374 | - | itopk=512,sw=1,it=0,rs=2,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **0.88x** (range 0.88x..0.88x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **2.17x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 188,281 | 276,395 | 0.9817 +/- 0.0006 | 2048 | multi_cta | 3.055 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.90 | twohop | 386,370 | 396,637 | 0.9030 +/- 0.0019 | 128 | single_cta | 1.344 | - | itopk=128,sw=4,it=0,rs=2 |
| 0.90 | twohop_stones | 626,019 | 626,019 | 0.9117 +/- 0.0016 | 64 | single_cta | 0.856 | - | itopk=64,sw=2,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **2.05x** (range 2.05x..2.05x) | - | - | - | - | - | - | - |
| 0.90 | **ratio (twohop_stones/scoreall)** | **3.32x** | - | - | - | - | - | - | - |
| 0.95 | scoreall | 188,281 | 222,459 | 0.9817 +/- 0.0006 | 2048 | multi_cta | 3.055 | - | itopk=2048,sw=1,it=0,rs=2 |
| 0.95 | twohop | 286,687 | 317,556 | 0.9663 +/- 0.0010 | 512 | multi_cta | 1.819 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 336,245 | 525,444 | 0.9769 +/- 0.0008 | 256 | multi_cta | 1.556 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **1.52x** (range 1.52x..1.52x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.79x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 98,070 | 137,504 | 0.9965 +/- 0.0003 | 4096 | multi_cta | 6.242 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.99 | twohop | 132,500 | 158,674 | 0.9924 +/- 0.0005 | 1024 | multi_cta | 3.938 | - | itopk=1024,sw=1,it=64,rs=2 |
| 0.99 | twohop_stones | 302,318 | 308,543 | 0.9929 +/- 0.0004 | 512 | multi_cta | 1.790 | - | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **1.35x** (range 1.35x..1.35x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **3.08x** | - | - | - | - | - | - | - |
