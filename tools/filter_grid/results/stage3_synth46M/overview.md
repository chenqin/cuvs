# Overview: synth46M-f16p72 (Stage 3 Per-Query, k=10)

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
| d5000 | per_query_label | per_query | 2.000% | 0.90 | <0.90 (0.605) | - | 103,668 | 120,603 | - |
| d5000 | per_query_label | per_query | 2.000% | 0.95 | <0.95 (0.605) | - | 47,088 | 113,009 | - |
| d5000 | per_query_label | per_query | 2.000% | 0.99 | <0.99 (0.605) | - | 47,088 | 46,504 | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.90 | 27,632 | - | <0.90 (0.726) | <0.90 (0.726) | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.95 | 10,345 | - | <0.95 (0.726) | <0.95 (0.726) | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.99 | <0.99 (0.975) | - | <0.99 (0.726) | <0.99 (0.726) | - |
| rand1 | per_query_uniform | per_query | 1.000% | 0.90 | 62,910 | - | 70,995 | 168,789 | **2.68x** |
| rand1 | per_query_uniform | per_query | 1.000% | 0.95 | 53,542 | - | 37,257 | 146,537 | **2.74x** |
| rand1 | per_query_uniform | per_query | 1.000% | 0.99 | 42,549 | - | 18,760 | 39,828 | **0.94x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.90 | 205,528 | - | 187,648 | 191,421 | **0.93x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.95 | 178,881 | - | 156,213 | 182,237 | **1.02x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.99 | 55,121 | - | 94,373 | 117,704 | **2.14x** |

## Two-Hop vs Score-All Summary (`b64`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| d5000 | per_query_label | per_query | 2.000% | 0.90 | <0.90 (0.606) | - | 31,070 | 87,967 | - |
| d5000 | per_query_label | per_query | 2.000% | 0.95 | <0.95 (0.606) | - | 31,070 | 87,967 | - |
| d5000 | per_query_label | per_query | 2.000% | 0.99 | <0.99 (0.606) | - | 31,070 | 33,710 | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.90 | 18,739 | - | <0.90 (0.726) | <0.90 (0.726) | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.95 | 9,812 | - | <0.95 (0.726) | <0.95 (0.726) | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.99 | <0.99 (0.975) | - | <0.99 (0.726) | <0.99 (0.726) | - |
| rand1 | per_query_uniform | per_query | 1.000% | 0.90 | 78,287 | - | 58,787 | 132,453 | **1.69x** |
| rand1 | per_query_uniform | per_query | 1.000% | 0.95 | 78,287 | - | 25,490 | 121,660 | **1.55x** |
| rand1 | per_query_uniform | per_query | 1.000% | 0.99 | 32,670 | - | 14,830 | 31,490 | **0.96x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.90 | 186,035 | - | 146,610 | 144,563 | **0.79x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.95 | 186,035 | - | 145,350 | 144,563 | **0.78x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.99 | 73,432 | - | 42,472 | 135,198 | **1.84x** |

## Two-Hop vs Score-All Summary (`b1`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| d5000 | per_query_label | per_query | 2.000% | 0.90 | 1,909 | <0.90 (0.853) | 2,727 | 2,413 | **1.43x** |
| d5000 | per_query_label | per_query | 2.000% | 0.95 | 1,346 | <0.95 (0.853) | 1,643 | 2,413 | **1.79x** |
| d5000 | per_query_label | per_query | 2.000% | 0.99 | <0.99 (0.989) | <0.99 (0.853) | 1,643 | 2,413 | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.90 | 2,977 | 2,814 | <0.90 (0.729) | <0.90 (0.729) | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.95 | 2,719 | 2,814 | <0.95 (0.729) | <0.95 (0.729) | - |
| rand01 | per_query_uniform | per_query | 0.100% | 0.99 | 1,700 | <0.99 (0.951) | <0.99 (0.729) | <0.99 (0.729) | - |
| rand1 | per_query_uniform | per_query | 1.000% | 0.90 | 3,603 | 3,123 | 2,171 | 2,841 | **0.79x** |
| rand1 | per_query_uniform | per_query | 1.000% | 0.95 | 3,286 | 3,123 | 2,171 | 2,799 | **0.85x** |
| rand1 | per_query_uniform | per_query | 1.000% | 0.99 | 3,184 | 2,865 | 2,171 | 2,799 | **0.88x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.90 | 4,048 | 4,101 | 2,862 | 2,691 | **0.71x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.95 | 3,870 | 3,988 | 2,862 | 2,691 | **0.74x** |
| rand10 | per_query_uniform | per_query | 10.000% | 0.99 | 3,269 | 3,224 | 1,794 | 2,551 | **0.78x** |
