# deep10M-f16 / c04 (`cagra_d32`, k=10240, run=`k_deep10M`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.04, actual=0.04000, source=`file=filters/c04/filter.u32bin`)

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
| 0.90 | twohop | 1,862 | 1,862 | 0.9463 +/- 0.0012 | 10240 | multi_cta | 0.537 | - | itopk=10240,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,922 | 1,922 | 0.9152 +/- 0.0019 | 10240 | multi_cta | 0.520 | - | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 1,714 | 1,723 | 0.9502 +/- 0.0011 | 10240 | multi_cta | 0.583 | - | itopk=10240,sw=1,it=64,rs=2 |
| 0.95 | twohop_stones | 1,176 | 1,504 | 0.9961 +/- 0.0002 | 16384 | multi_cta | 0.850 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | twohop | 1,154 | 1,229 | 0.9963 +/- 0.0002 | 16384 | multi_cta | 0.867 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 1,176 | 1,220 | 0.9961 +/- 0.0002 | 16384 | multi_cta | 0.850 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 13,272 | 13,272 | 0.9245 +/- 0.0006 | 10240 | multi_cta | 4.822 | - | itopk=10240,sw=1,it=0,rs=1 |
| 0.90 | twohop_stones | 12,058 | 12,058 | 0.9216 +/- 0.0006 | 10240 | multi_cta | 5.308 | - | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 13,192 | 13,196 | 0.9514 +/- 0.0004 | 10240 | multi_cta | 4.852 | - | itopk=10240,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 11,261 | 11,467 | 0.9513 +/- 0.0004 | 10240 | multi_cta | 5.683 | - | itopk=10240,sw=1,it=64,rs=2,sg=4 |
| 0.99 | twohop | 8,188 | 8,569 | 0.9967 +/- 0.0001 | 16384 | multi_cta | 7.816 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 7,406 | 7,670 | 0.9964 +/- 0.0001 | 16384 | multi_cta | 8.641 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | twohop | 16,628 | 16,628 | 0.9533 +/- 0.0005 | 10240 | multi_cta | 37.307 | noisy(17.3%) | itopk=10240,sw=1,it=160,rs=2 |
| 0.90 | twohop_stones | 13,872 | 13,872 | 0.9215 +/- 0.0008 | 10240 | multi_cta | 40.161 | noisy(7.4%) | itopk=10240,sw=1,it=0,rs=1,sg=4 |
| 0.95 | twohop | 16,628 | 16,628 | 0.9533 +/- 0.0005 | 10240 | multi_cta | 37.307 | noisy(17.3%) | itopk=10240,sw=1,it=160,rs=2 |
| 0.95 | twohop_stones | 13,352 | 13,493 | 0.9551 +/- 0.0004 | 10240 | multi_cta | 45.757 | noisy(10.7%) | itopk=10240,sw=1,it=160,rs=2,sg=4 |
| 0.99 | twohop | 10,563 | 11,161 | 0.9967 +/- 0.0001 | 16384 | multi_cta | 58.129 | noisy(8.5%) | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 9,599 | 9,730 | 0.9964 +/- 0.0001 | 16384 | multi_cta | 66.411 | noisy(6.5%) | itopk=16384,sw=1,it=0,rs=1,sg=4 |
