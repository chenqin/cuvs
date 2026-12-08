# Overview: synth46M-f16p72 (`shard0_d32`, k=10240)

## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).

## Two-Hop vs Score-All Summary (`b64x8`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | - | - | 11,625 | 10,837 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | - | - | 11,625 | 6,839 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | - | - | 5,912 | 4,175 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | - | - | 9,475 | 7,966 | - |
| c04 | clustered | dataset | 4.000% | 0.95 | - | - | 9,475 | 7,966 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | - | - | 4,955 | 4,248 | - |
| u01 | uniform | dataset | 0.999% | 0.90 | - | - | 10,665 | 4,942 | - |
| u01 | uniform | dataset | 0.999% | 0.95 | - | - | 5,658 | 4,044 | - |
| u01 | uniform | dataset | 0.999% | 0.99 | - | - | <0.99 (0.981) | 1,797 | - |
| u04 | uniform | dataset | 4.002% | 0.90 | - | - | 12,562 | 8,902 | - |
| u04 | uniform | dataset | 4.002% | 0.95 | - | - | 6,216 | 5,633 | - |
| u04 | uniform | dataset | 4.002% | 0.99 | - | - | <0.99 (0.987) | 3,027 | - |

## Two-Hop vs Score-All Summary (`b64`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | - | - | 8,825 | 10,240 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | - | - | 8,825 | 6,309 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | - | - | 4,759 | 3,333 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | - | - | 7,289 | 6,671 | - |
| c04 | clustered | dataset | 4.000% | 0.95 | - | - | 7,289 | 6,671 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | - | - | 3,902 | 3,461 | - |
| u01 | uniform | dataset | 0.999% | 0.90 | - | - | 8,379 | 4,193 | - |
| u01 | uniform | dataset | 0.999% | 0.95 | - | - | 4,497 | 3,346 | - |
| u01 | uniform | dataset | 0.999% | 0.99 | - | - | <0.99 (0.981) | 1,431 | - |
| u04 | uniform | dataset | 4.002% | 0.90 | - | - | 9,454 | 7,498 | - |
| u04 | uniform | dataset | 4.002% | 0.95 | - | - | 5,144 | 4,798 | - |
| u04 | uniform | dataset | 4.002% | 0.99 | - | - | <0.99 (0.987) | 2,503 | - |

## Two-Hop vs Score-All Summary (`b1`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | - | - | 1,632 | 1,795 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | - | - | 1,632 | 1,490 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | - | - | 1,632 | 1,490 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | - | - | 1,437 | 1,493 | - |
| c04 | clustered | dataset | 4.000% | 0.95 | - | - | 1,437 | 1,493 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | - | - | 1,437 | 1,493 | - |
| u01 | uniform | dataset | 0.999% | 0.90 | - | - | 1,719 | 1,705 | - |
| u01 | uniform | dataset | 0.999% | 0.95 | - | - | 1,719 | 1,700 | - |
| u01 | uniform | dataset | 0.999% | 0.99 | - | - | <0.99 (0.982) | 611 | - |
| u04 | uniform | dataset | 4.002% | 0.90 | - | - | 1,793 | 1,765 | - |
| u04 | uniform | dataset | 4.002% | 0.95 | - | - | 1,793 | 1,765 | - |
| u04 | uniform | dataset | 4.002% | 0.99 | - | - | <0.99 (0.987) | 1,153 | - |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64x8`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | - | - | 5,658 | 11,625 | - | - |
| 4% | - | - | 6,216 | 9,475 | - | - |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | - | - | 4,497 | 8,825 | - | - |
| 4% | - | - | 5,144 | 7,289 | - | - |
