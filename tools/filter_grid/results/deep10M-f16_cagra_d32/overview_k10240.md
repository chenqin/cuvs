# Overview: deep10M-f16 (`cagra_d32`, k=10240)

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
| c01 | clustered | dataset | 1.000% | 0.90 | - | - | 11,663 | 10,816 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | - | - | 11,663 | 8,848 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | - | - | 11,663 | 8,848 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | - | - | 16,628 | 13,872 | - |
| c04 | clustered | dataset | 4.000% | 0.95 | - | - | 16,628 | 13,352 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | - | - | 10,563 | 9,599 | - |
| u01 | uniform | dataset | 1.002% | 0.90 | - | - | 16,641 | 5,276 | - |
| u01 | uniform | dataset | 1.002% | 0.95 | - | - | 16,641 | 5,276 | - |
| u01 | uniform | dataset | 1.002% | 0.99 | - | - | <0.99 (0.988) | 3,415 | - |
| u04 | uniform | dataset | 4.000% | 0.90 | - | - | 21,071 | 10,352 | - |
| u04 | uniform | dataset | 4.000% | 0.95 | - | - | 21,071 | 10,352 | - |
| u04 | uniform | dataset | 4.000% | 0.99 | - | - | 12,847 | 6,213 | - |
| u16 | uniform | dataset | 16.005% | 0.90 | - | - | 16,630 | 12,396 | - |
| u16 | uniform | dataset | 16.005% | 0.95 | - | - | 16,630 | 12,396 | - |
| u16 | uniform | dataset | 16.005% | 0.99 | - | - | 10,475 | 9,034 | - |

## Two-Hop vs Score-All Summary (`b64`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | - | - | 9,378 | 7,575 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | - | - | 9,378 | 6,933 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | - | - | 9,378 | 6,933 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | - | - | 13,272 | 12,058 | - |
| c04 | clustered | dataset | 4.000% | 0.95 | - | - | 13,192 | 11,261 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | - | - | 8,188 | 7,406 | - |
| u01 | uniform | dataset | 1.002% | 0.90 | - | - | 14,540 | 4,252 | - |
| u01 | uniform | dataset | 1.002% | 0.95 | - | - | 14,540 | 4,252 | - |
| u01 | uniform | dataset | 1.002% | 0.99 | - | - | <0.99 (0.988) | 2,645 | - |
| u04 | uniform | dataset | 4.000% | 0.90 | - | - | 16,310 | 7,940 | - |
| u04 | uniform | dataset | 4.000% | 0.95 | - | - | 16,310 | 7,940 | - |
| u04 | uniform | dataset | 4.000% | 0.99 | - | - | 9,923 | 4,849 | - |
| u16 | uniform | dataset | 16.005% | 0.90 | - | - | 13,097 | 11,604 | - |
| u16 | uniform | dataset | 16.005% | 0.95 | - | - | 13,097 | 11,604 | - |
| u16 | uniform | dataset | 16.005% | 0.99 | - | - | 8,071 | 7,126 | - |

## Two-Hop vs Score-All Summary (`b1`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | - | - | 1,258 | 1,155 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | - | - | 1,258 | 1,155 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | - | - | <0.99 (0.989) | 1,155 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | - | - | 1,862 | 1,922 | - |
| c04 | clustered | dataset | 4.000% | 0.95 | - | - | 1,714 | 1,176 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | - | - | 1,154 | 1,176 | - |
| u01 | uniform | dataset | 1.002% | 0.90 | - | - | 2,507 | 1,812 | - |
| u01 | uniform | dataset | 1.002% | 0.95 | - | - | 2,507 | 1,812 | - |
| u01 | uniform | dataset | 1.002% | 0.99 | - | - | <0.99 (0.988) | 571 | - |
| u04 | uniform | dataset | 4.000% | 0.90 | - | - | 2,222 | 1,788 | - |
| u04 | uniform | dataset | 4.000% | 0.95 | - | - | 2,222 | 1,788 | - |
| u04 | uniform | dataset | 4.000% | 0.99 | - | - | 1,336 | 1,788 | - |
| u16 | uniform | dataset | 16.005% | 0.90 | - | - | 1,907 | 1,925 | - |
| u16 | uniform | dataset | 16.005% | 0.95 | - | - | 1,907 | 1,925 | - |
| u16 | uniform | dataset | 16.005% | 0.99 | - | - | 1,222 | 1,216 | - |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64x8`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | - | - | 16,641 | 11,663 | - | - |
| 4% | - | - | 21,071 | 16,628 | - | - |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | - | - | 14,540 | 9,378 | - | - |
| 4% | - | - | 16,310 | 13,192 | - | - |
