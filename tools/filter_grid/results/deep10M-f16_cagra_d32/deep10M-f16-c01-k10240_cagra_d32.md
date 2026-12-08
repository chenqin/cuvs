# deep10M-f16 / c01 (`cagra_d32`, k=10240, run=`k_deep10M`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.01, actual=0.01000, source=`file=filters/c01/filter.u32bin`)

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
| 0.90 | twohop | 1,258 | 1,590 | 0.9880 +/- 0.0006 | 16384 | multi_cta | 0.795 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 1,155 | 1,333 | 0.9905 +/- 0.0005 | 16384 | multi_cta | 0.866 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 1,258 | 1,402 | 0.9880 +/- 0.0006 | 16384 | multi_cta | 0.795 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 1,155 | 1,234 | 0.9905 +/- 0.0005 | 16384 | multi_cta | 0.866 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | not reached | - | 0.9895 +/- 0.0006 | 16384 | multi_cta | 0.982 | - | itopk=16384,sw=1,it=160,rs=1 |
| 0.99 | twohop_stones | 1,155 | 1,156 | 0.9905 +/- 0.0005 | 16384 | multi_cta | 0.866 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 9,378 | 9,378 | 0.9909 +/- 0.0001 | 16384 | multi_cta | 6.825 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 7,575 | 8,675 | 0.9072 +/- 0.0007 | 10240 | multi_cta | 8.449 | - | itopk=10240,sw=1,it=160,rs=1,sg=4 |
| 0.95 | twohop | 9,378 | 9,378 | 0.9909 +/- 0.0001 | 16384 | multi_cta | 6.825 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 6,933 | 7,254 | 0.9929 +/- 0.0001 | 16384 | multi_cta | 9.232 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | 9,378 | 9,378 | 0.9909 +/- 0.0001 | 16384 | multi_cta | 6.825 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 6,933 | 6,955 | 0.9929 +/- 0.0001 | 16384 | multi_cta | 9.232 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 11,663 | 11,663 | 0.9910 +/- 0.0002 | 16384 | multi_cta | 50.748 | noisy(8.2%) | itopk=16384,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 10,816 | 11,358 | 0.9070 +/- 0.0009 | 10240 | multi_cta | 56.716 | noisy(8.9%) | itopk=10240,sw=1,it=160,rs=1,sg=4 |
| 0.95 | twohop | 11,663 | 11,663 | 0.9910 +/- 0.0002 | 16384 | multi_cta | 50.748 | noisy(8.2%) | itopk=16384,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 8,848 | 9,832 | 0.9929 +/- 0.0001 | 16384 | multi_cta | 69.422 | noisy(3.8%) | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | twohop | 11,663 | 11,663 | 0.9910 +/- 0.0002 | 16384 | multi_cta | 50.748 | noisy(8.2%) | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 8,848 | 8,915 | 0.9929 +/- 0.0001 | 16384 | multi_cta | 69.422 | noisy(3.8%) | itopk=16384,sw=1,it=0,rs=1,sg=4 |
