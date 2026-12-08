# Overview: synth46M-f16p72 (`shard0_d32`, k=1024)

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
| c01 | clustered | dataset | 1.000% | 0.90 | <0.90 (0.828) | <0.90 (0.785) | 37,576 | 26,640 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | <0.95 (0.828) | <0.95 (0.785) | 19,291 | 25,669 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | <0.99 (0.828) | <0.99 (0.785) | 9,723 | 12,966 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 1,693 | <0.90 (0.713) | 30,599 | 27,708 | **18.07x** |
| c04 | clustered | dataset | 4.000% | 0.95 | <0.95 (0.924) | <0.95 (0.713) | 15,727 | 14,237 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | <0.99 (0.924) | <0.99 (0.713) | 7,967 | 7,700 | - |
| u01 | uniform | dataset | 0.999% | 0.90 | <0.90 (0.740) | 2,159 | 33,688 | 20,024 | - |
| u01 | uniform | dataset | 0.999% | 0.95 | <0.95 (0.740) | 2,159 | 17,814 | 17,152 | - |
| u01 | uniform | dataset | 0.999% | 0.99 | <0.99 (0.740) | <0.99 (0.987) | 4,717 | 5,070 | - |
| u04 | uniform | dataset | 4.002% | 0.90 | 10,892 | 8,212 | 72,149 | 45,166 | **6.62x** |
| u04 | uniform | dataset | 4.002% | 0.95 | 6,350 | 8,212 | 38,572 | 22,928 | **6.07x** |
| u04 | uniform | dataset | 4.002% | 0.99 | <0.99 (0.986) | <0.99 (0.973) | 10,485 | 11,650 | - |

## Two-Hop vs Score-All Summary (`b64`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | <0.90 (0.828) | <0.90 (0.785) | 30,097 | 22,128 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | <0.95 (0.828) | <0.95 (0.785) | 17,237 | 22,084 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | <0.99 (0.828) | <0.99 (0.785) | 9,226 | 11,991 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 1,420 | <0.90 (0.713) | 24,567 | 22,802 | **17.30x** |
| c04 | clustered | dataset | 4.000% | 0.95 | <0.95 (0.925) | <0.95 (0.713) | 13,942 | 12,762 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | <0.99 (0.925) | <0.99 (0.713) | 7,530 | 6,796 | - |
| u01 | uniform | dataset | 0.999% | 0.90 | <0.90 (0.741) | 1,814 | 27,769 | 18,467 | - |
| u01 | uniform | dataset | 0.999% | 0.95 | <0.95 (0.741) | 1,814 | 16,014 | 15,986 | - |
| u01 | uniform | dataset | 0.999% | 0.99 | <0.99 (0.741) | <0.99 (0.987) | 4,578 | 4,928 | - |
| u04 | uniform | dataset | 4.002% | 0.90 | 10,262 | 6,988 | 50,925 | 39,470 | **4.96x** |
| u04 | uniform | dataset | 4.002% | 0.95 | 5,346 | 6,988 | 30,228 | 20,786 | **5.65x** |
| u04 | uniform | dataset | 4.002% | 0.99 | <0.99 (0.986) | <0.99 (0.973) | 9,793 | 10,921 | - |

## Two-Hop vs Score-All Summary (`b1`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | <0.90 (0.838) | <0.90 (0.792) | 1,919 | 1,524 | - |
| c01 | clustered | dataset | 1.000% | 0.95 | <0.95 (0.838) | <0.95 (0.792) | 1,919 | 1,524 | - |
| c01 | clustered | dataset | 1.000% | 0.99 | <0.99 (0.838) | <0.99 (0.792) | 1,919 | 1,513 | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 889 | <0.90 (0.699) | 1,580 | 1,543 | **1.78x** |
| c04 | clustered | dataset | 4.000% | 0.95 | <0.95 (0.916) | <0.95 (0.699) | 1,580 | 1,543 | - |
| c04 | clustered | dataset | 4.000% | 0.99 | <0.99 (0.916) | <0.99 (0.699) | 1,580 | 1,543 | - |
| u01 | uniform | dataset | 0.999% | 0.90 | <0.90 (0.715) | 1,115 | 1,946 | 1,469 | - |
| u01 | uniform | dataset | 0.999% | 0.95 | <0.95 (0.715) | 1,115 | 1,946 | 1,447 | - |
| u01 | uniform | dataset | 0.999% | 0.99 | <0.99 (0.715) | <0.99 (0.988) | 1,791 | 1,417 | - |
| u04 | uniform | dataset | 4.002% | 0.90 | 1,447 | 1,476 | 1,775 | 1,535 | **1.23x** |
| u04 | uniform | dataset | 4.002% | 0.95 | 1,429 | 1,476 | 1,775 | 1,510 | **1.24x** |
| u04 | uniform | dataset | 4.002% | 0.99 | <0.99 (0.984) | <0.99 (0.970) | 1,775 | 1,478 | - |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64x8`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | - | - | 17,814 | 25,669 | - | - |
| 4% | 6.07x | - | 38,572 | 15,727 | 6,350 | - |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | - | - | 16,014 | 22,084 | - | - |
| 4% | 5.65x | - | 30,228 | 13,942 | 5,346 | - |

## `auto` Mode Resolution Summary

| Filter | Shape | Pass % | Resolved Modes | Mean Overhead vs Explicit (%) |
|---|---|---|---|---|
| c01 | clustered | 1.000% | PASSING_TWO_HOP:132 | +1.1% |
| c04 | clustered | 4.000% | PASSING_TWO_HOP:128 | +1.0% |
| u01 | uniform | 0.999% | SCORE_ALL:31 | +1.9% |
| u04 | uniform | 4.002% | SCORE_ALL:87 | +0.6% |
