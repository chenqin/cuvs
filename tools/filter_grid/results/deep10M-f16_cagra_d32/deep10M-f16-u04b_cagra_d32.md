# deep10M-f16 / u04b (`cagra_d32`, k=10, run=`deep10M_core_d32`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.04, actual=0.03999, source=`seed=4003`)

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
| 0.90 | scoreall | 234,501 | 234,501 | 0.9535 +/- 0.0009 | 512 | multi_cta | 0.273 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | twohop | 199,175 | 199,175 | 0.9772 +/- 0.0006 | 256 | multi_cta | 0.321 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 196,765 | 196,765 | 0.9859 +/- 0.0005 | 256 | multi_cta | 0.325 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **0.85x** (range 0.85x..0.85x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 234,501 | 234,501 | 0.9535 +/- 0.0009 | 512 | multi_cta | 0.273 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | twohop | 199,175 | 199,175 | 0.9772 +/- 0.0006 | 256 | multi_cta | 0.321 | - | itopk=256,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 196,765 | 196,765 | 0.9859 +/- 0.0005 | 256 | multi_cta | 0.325 | - | itopk=256,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.85x** (range 0.85x..0.85x) | - | - | - | - | - | - | - |
| 0.99 | scoreall | 137,749 | 160,493 | 0.9967 +/- 0.0002 | 2048 | multi_cta | 0.465 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 184,359 | 186,952 | 0.9929 +/- 0.0003 | 512 | multi_cta | 0.347 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 184,494 | 191,675 | 0.9957 +/- 0.0003 | 512 | multi_cta | 0.347 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **1.34x** (range 1.34x..1.34x) | - | - | - | - | - | - | - |
| 0.99 | **ratio (twohop_stones/scoreall)** | **1.34x** | - | - | - | - | - | - | - |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | 441,618 | 490,576 | 0.9539 +/- 0.0011 | 512 | multi_cta | 1.322 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.90 | twohop | 730,768 | 808,926 | 0.9115 +/- 0.0018 | 64 | single_cta | 0.724 | - | itopk=64,sw=2,it=0,rs=1 |
| 0.90 | twohop_stones | 690,049 | 690,313 | 0.9003 +/- 0.0018 | 32 | single_cta | 0.782 | - | itopk=32,sw=4,it=0,rs=2,sg=4 |
| 0.90 | **ratio (twohop/scoreall)** | **1.65x** (range 1.65x..1.65x) | - | - | - | - | - | - | - |
| 0.95 | scoreall | 441,618 | 445,151 | 0.9539 +/- 0.0011 | 512 | multi_cta | 1.322 | - | itopk=512,sw=1,it=0,rs=2 |
| 0.95 | twohop | 426,821 | 563,704 | 0.9637 +/- 0.0011 | 128 | single_cta | 1.234 | - | itopk=128,sw=2,it=0,rs=1 |
| 0.95 | twohop_stones | 572,751 | 603,755 | 0.9616 +/- 0.0010 | 128 | multi_cta | 0.948 | - | itopk=128,sw=1,it=0,rs=1,sg=4 |
| 0.95 | **ratio (twohop/scoreall)** | **0.97x** (range 0.97x..0.97x) | - | - | - | - | - | - | - |
| 0.95 | **ratio (twohop_stones/scoreall)** | **1.30x** | - | - | - | - | - | - | - |
| 0.99 | scoreall | 189,203 | 266,381 | 0.9966 +/- 0.0003 | 2048 | multi_cta | 3.027 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 308,998 | 318,538 | 0.9930 +/- 0.0004 | 512 | multi_cta | 1.693 | - | itopk=512,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 302,100 | 329,436 | 0.9956 +/- 0.0003 | 512 | multi_cta | 1.728 | tie | itopk=512,sw=1,it=0,rs=1,sg=4 |
| 0.99 | **ratio (twohop/scoreall)** | **1.63x** (range 1.63x..1.63x) | - | - | - | - | - | - | - |
