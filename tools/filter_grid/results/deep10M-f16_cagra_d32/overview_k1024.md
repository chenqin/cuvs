# Overview: deep10M-f16 (`cagra_d32`, k=1024)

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
| c01 | clustered | dataset | 1.000% | 0.90 | <0.90 (0.512) | <0.90 (0.458) | 68,143 | 47,600 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | <0.95 (0.512) | <0.95 (0.458) | 68,143 | 47,600 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | <0.99 (0.512) | <0.99 (0.458) | 20,418 | 24,692 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 1,755 | <0.90 (0.671) | 65,813 | 59,040 | **37.50x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 1,479 | <0.95 (0.671) | 65,813 | 58,853 | **44.50x** |
| c04 | clustered | dataset | 4.000% | 0.99 | <0.99 (0.961) | <0.99 (0.671) | 34,267 | 30,471 | - |
| u01 | uniform | dataset | 1.002% | 0.90 | <0.90 (0.805) | 2,212 | 70,858 | 40,355 | - |
| u01 | uniform | dataset | 1.002% | 0.95 | <0.95 (0.805) | 2,212 | 70,858 | 40,355 | - |
| u01 | uniform | dataset | 1.002% | 0.99 | <0.99 (0.805) | 2,212 | <0.99 (0.989) | 20,492 | - |
| u04 | uniform | dataset | 4.000% | 0.90 | 10,933 | 8,426 | 148,654 | 96,393 | **13.60x** |
| u04 | uniform | dataset | 4.000% | 0.95 | 10,933 | 8,426 | 82,143 | 45,724 | **7.51x** |
| u04 | uniform | dataset | 4.000% | 0.99 | 9,134 | 8,426 | 42,702 | 39,184 | **4.67x** |

## Two-Hop vs Score-All Summary (`b64`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | <0.90 (0.512) | <0.90 (0.458) | 50,812 | 38,518 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | <0.95 (0.512) | <0.95 (0.458) | 50,812 | 38,518 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | <0.99 (0.512) | <0.99 (0.458) | 18,014 | 20,915 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 1,418 | <0.90 (0.671) | 45,861 | 43,175 | **32.35x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 1,192 | <0.95 (0.671) | 45,861 | 43,175 | **38.49x** |
| c04 | clustered | dataset | 4.000% | 0.99 | <0.99 (0.961) | <0.99 (0.671) | 27,777 | 25,356 | - |
| u01 | uniform | dataset | 1.002% | 0.90 | <0.90 (0.806) | 1,857 | 54,521 | 36,247 | - |
| u01 | uniform | dataset | 1.002% | 0.95 | <0.95 (0.806) | 1,857 | 54,521 | 36,247 | - |
| u01 | uniform | dataset | 1.002% | 0.99 | <0.99 (0.806) | 1,857 | <0.99 (0.989) | 18,939 | - |
| u04 | uniform | dataset | 4.000% | 0.90 | 10,350 | 7,023 | 73,764 | 67,828 | **7.13x** |
| u04 | uniform | dataset | 4.000% | 0.95 | 10,350 | 7,023 | 55,233 | 40,161 | **5.34x** |
| u04 | uniform | dataset | 4.000% | 0.99 | 8,656 | 7,023 | 34,764 | 34,505 | **4.02x** |

## Two-Hop vs Score-All Summary (`b1`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | <0.90 (0.533) | <0.90 (0.480) | 1,882 | 1,562 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | <0.95 (0.533) | <0.95 (0.480) | 1,882 | 1,562 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | <0.99 (0.533) | <0.99 (0.480) | 1,882 | 1,520 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 906 | <0.90 (0.671) | 1,582 | 1,572 | **1.75x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 906 | <0.95 (0.671) | 1,582 | 1,572 | **1.75x** |
| c04 | clustered | dataset | 4.000% | 0.99 | <0.99 (0.964) | <0.99 (0.671) | 1,582 | 1,572 | - |
| u01 | uniform | dataset | 1.002% | 0.90 | <0.90 (0.815) | 1,128 | 2,279 | 1,490 | - |
| u01 | uniform | dataset | 1.002% | 0.95 | <0.95 (0.815) | 1,128 | 2,279 | 1,490 | - |
| u01 | uniform | dataset | 1.002% | 0.99 | <0.99 (0.815) | 1,128 | <0.99 (0.988) | 1,487 | - |
| u04 | uniform | dataset | 4.000% | 0.90 | 1,509 | 1,511 | 2,110 | 1,540 | **1.40x** |
| u04 | uniform | dataset | 4.000% | 0.95 | 1,509 | 1,511 | 2,093 | 1,518 | **1.39x** |
| u04 | uniform | dataset | 4.000% | 0.99 | 1,261 | 1,511 | 2,093 | 1,507 | **1.66x** |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64x8`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | - | - | 70,858 | 68,143 | - | - |
| 4% | 7.51x | 44.50x | 82,143 | 65,813 | 10,933 | 1,479 |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | - | - | 54,521 | 50,812 | - | - |
| 4% | 5.34x | 38.49x | 55,233 | 45,861 | 10,350 | 1,192 |

## `auto` Mode Resolution Summary

| Filter | Shape | Pass % | Resolved Modes | Mean Overhead vs Explicit (%) |
|---|---|---|---|---|
| c01 | clustered | 1.000% | PASSING_TWO_HOP:104 | +1.4% |
| c04 | clustered | 4.000% | PASSING_TWO_HOP:84 | +1.2% |
| u01 | uniform | 1.002% | SCORE_ALL:31 | +2.4% |
| u04 | uniform | 4.000% | SCORE_ALL:40, indistinguishable:4 | +1.3% |
