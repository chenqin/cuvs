# Overview: synth46M-f16p72 (`shard0_d32`, k=10)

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
| c001 | clustered | dataset | 0.100% | 0.90 | 1,758 | <0.90 (0.766) | 232,232 | 241,463 | **137.33x** |
| c001 | clustered | dataset | 0.100% | 0.95 | 663 | <0.95 (0.766) | 141,641 | 108,163 | **213.77x** |
| c001 | clustered | dataset | 0.100% | 0.99 | <0.99 (0.960) | <0.99 (0.766) | 35,955 | 32,858 | - |
| c01 | clustered | dataset | 1.000% | 0.90 | 3,150 | <0.90 (0.670) | 146,415 | 145,218 | **46.47x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,848 | <0.95 (0.670) | 76,658 | 67,646 | **41.49x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 610 | <0.99 (0.670) | 18,649 | 17,557 | **30.59x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 6,546 | <0.90 (0.691) | 253,721 | 252,397 | **38.76x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 3,616 | <0.95 (0.691) | 126,354 | 155,233 | **42.93x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 1,370 | <0.99 (0.691) | 40,590 | 38,546 | **29.64x** |
| c16 | clustered | dataset | 16.000% | 0.90 | 13,667 | <0.90 (0.743) | 523,674 | 495,061 | **38.32x** |
| c16 | clustered | dataset | 16.000% | 0.95 | 5,888 | <0.95 (0.743) | 315,761 | 305,016 | **53.63x** |
| c16 | clustered | dataset | 16.000% | 0.99 | 1,619 | <0.99 (0.743) | 100,605 | <0.99 (0.990) | **62.13x** |
| cn01 | clustered | near | 1.000% | 0.90 | 865,736 | 246,706 | 370,562 | 295,280 | **0.43x** |
| cn01 | clustered | near | 1.000% | 0.95 | 425,341 | 246,706 | 282,369 | 214,968 | **0.66x** |
| cn01 | clustered | near | 1.000% | 0.99 | 167,940 | 207,472 | 137,680 | 149,759 | **0.89x** |
| cn04 | clustered | near | 4.000% | 0.90 | 1,339,385 | 507,098 | 315,616 | 505,246 | **0.38x** |
| cn04 | clustered | near | 4.000% | 0.95 | 716,739 | 507,098 | 315,616 | 302,886 | **0.44x** |
| cn04 | clustered | near | 4.000% | 0.99 | <0.99 (0.990) | 205,255 | 110,119 | 157,255 | - |
| d5000_low | label | dataset | 0.000% | 0.90 | <0.90 (0.000) | <0.90 (0.000) | <0.90 (0.000) | <0.90 (0.000) | - |
| d5000_low | label | dataset | 0.000% | 0.95 | <0.95 (0.000) | <0.95 (0.000) | <0.95 (0.000) | <0.95 (0.000) | - |
| d5000_low | label | dataset | 0.000% | 0.99 | <0.99 (0.000) | <0.99 (0.000) | <0.99 (0.000) | <0.99 (0.000) | - |
| d5000_mid | label | dataset | 2.231% | 0.90 | 12,257 | <0.90 (0.759) | 254,327 | 284,201 | **23.19x** |
| d5000_mid | label | dataset | 2.231% | 0.95 | 7,349 | <0.95 (0.759) | 155,791 | 186,641 | **25.40x** |
| d5000_mid | label | dataset | 2.231% | 0.99 | 3,632 | <0.99 (0.759) | 57,180 | 58,582 | **16.13x** |
| d5000_high | label | dataset | 4.999% | 0.90 | 18,452 | <0.90 (0.788) | 277,033 | 274,771 | **15.01x** |
| d5000_high | label | dataset | 4.999% | 0.95 | 13,080 | <0.95 (0.788) | 169,143 | 176,919 | **13.53x** |
| d5000_high | label | dataset | 4.999% | 0.99 | 3,459 | <0.99 (0.788) | 62,034 | 56,149 | **17.94x** |
| m04 | mixed | dataset | 4.003% | 0.90 | 230,691 | 346,247 | 328,670 | 319,967 | **1.42x** |
| m04 | mixed | dataset | 4.003% | 0.95 | 229,479 | 212,837 | 268,110 | 231,380 | **1.17x** |
| m04 | mixed | dataset | 4.003% | 0.99 | 91,508 | 74,340 | 83,688 | <0.99 (0.988) | **0.91x** |
| u001 | uniform | dataset | 0.100% | 0.90 | 24,008 | 16,223 | 4,227 | - | **0.18x** |
| u001 | uniform | dataset | 0.100% | 0.95 | 15,689 | 11,432 | 4,227 | - | **0.27x** |
| u001 | uniform | dataset | 0.100% | 0.99 | 4,768 | <0.99 (0.987) | <0.99 (0.968) | - | - |
| u005 | uniform | dataset | 0.501% | 0.90 | 95,428 | 72,891 | 11,608 | - | **0.12x** |
| u005 | uniform | dataset | 0.501% | 0.95 | 68,230 | 48,030 | 3,367 | - | **0.05x** |
| u005 | uniform | dataset | 0.501% | 0.99 | 18,445 | 14,741 | <0.99 (0.960) | - | - |
| u01 | uniform | dataset | 0.999% | 0.90 | 174,033 | 167,268 | 206,428 | 329,682 | **1.89x** |
| u01 | uniform | dataset | 0.999% | 0.95 | 106,456 | 100,426 | 91,879 | 238,969 | **2.24x** |
| u01 | uniform | dataset | 0.999% | 0.99 | 35,476 | 39,959 | <0.99 (0.988) | 114,806 | **3.24x** |
| u02 | uniform | dataset | 1.999% | 0.90 | 289,639 | 231,360 | 318,602 | 355,337 | **1.23x** |
| u02 | uniform | dataset | 1.999% | 0.95 | 170,463 | 169,002 | 263,551 | 353,032 | **2.07x** |
| u02 | uniform | dataset | 1.999% | 0.99 | 68,535 | 51,310 | 89,618 | 96,204 | **1.40x** |
| u04 | uniform | dataset | 4.002% | 0.90 | 441,698 | 395,168 | 349,724 | 344,030 | **0.79x** |
| u04 | uniform | dataset | 4.002% | 0.95 | 288,243 | 347,230 | 246,557 | 344,030 | **1.19x** |
| u04 | uniform | dataset | 4.002% | 0.99 | 91,744 | 74,960 | 104,194 | 199,843 | **2.18x** |
| u08 | uniform | dataset | 7.995% | 0.90 | 661,912 | 604,635 | 536,010 | 525,162 | **0.81x** |
| u08 | uniform | dataset | 7.995% | 0.95 | 442,912 | 379,059 | 331,262 | 525,162 | **1.19x** |
| u08 | uniform | dataset | 7.995% | 0.99 | 172,908 | 180,708 | 175,437 | 185,406 | **1.07x** |
| u10 | uniform | dataset | 10.009% | 0.90 | 1,088,937 | 647,820 | 456,050 | 530,569 | **0.49x** |
| u10 | uniform | dataset | 10.009% | 0.95 | 550,597 | 429,771 | 456,050 | 530,569 | **0.96x** |
| u10 | uniform | dataset | 10.009% | 0.99 | 172,449 | 191,869 | 173,333 | 275,350 | **1.60x** |
| u16 | uniform | dataset | 15.995% | 0.90 | 1,009,938 | 1,048,394 | 523,452 | 513,109 | **0.52x** |
| u16 | uniform | dataset | 15.995% | 0.95 | 698,593 | 508,572 | 523,452 | 513,109 | **0.75x** |
| u16 | uniform | dataset | 15.995% | 0.99 | 284,935 | 211,800 | 268,352 | 264,966 | **0.94x** |
| u25 | uniform | dataset | 24.990% | 0.90 | - | - | - | - | - |
| u25 | uniform | dataset | 24.990% | 0.95 | - | - | - | - | - |
| u25 | uniform | dataset | 24.990% | 0.99 | - | - | - | - | - |
| u50 | uniform | dataset | 50.018% | 0.90 | 1,491,694 | 1,071,995 | 419,371 | 477,819 | **0.32x** |
| u50 | uniform | dataset | 50.018% | 0.95 | 829,931 | 847,466 | 385,195 | 300,639 | **0.46x** |
| u50 | uniform | dataset | 50.018% | 0.99 | 398,673 | 369,905 | 235,879 | 234,237 | **0.59x** |

## Two-Hop vs Score-All Summary (`b64`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c001 | clustered | dataset | 0.100% | 0.90 | 1,586 | <0.90 (0.767) | 154,087 | 155,727 | **98.19x** |
| c001 | clustered | dataset | 0.100% | 0.95 | 598 | <0.95 (0.767) | 80,973 | 64,281 | **135.38x** |
| c001 | clustered | dataset | 0.100% | 0.99 | <0.99 (0.960) | <0.99 (0.767) | 31,719 | 31,502 | - |
| c01 | clustered | dataset | 1.000% | 0.90 | 3,104 | <0.90 (0.670) | 107,326 | 103,416 | **34.57x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,570 | <0.95 (0.670) | 62,524 | 62,453 | **39.81x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 598 | <0.99 (0.670) | 16,825 | 16,695 | **28.13x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 6,202 | <0.90 (0.691) | 148,231 | 148,929 | **24.01x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 3,065 | <0.95 (0.691) | 96,068 | 103,208 | **33.67x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 1,234 | <0.99 (0.691) | 31,034 | 34,798 | **28.20x** |
| c16 | clustered | dataset | 16.000% | 0.90 | 12,453 | <0.90 (0.743) | 172,970 | 165,162 | **13.89x** |
| c16 | clustered | dataset | 16.000% | 0.95 | 5,294 | <0.95 (0.743) | 172,970 | 165,162 | **32.67x** |
| c16 | clustered | dataset | 16.000% | 0.99 | 1,459 | <0.99 (0.743) | 47,314 | <0.99 (0.990) | **32.43x** |
| cn01 | clustered | near | 1.000% | 0.90 | 247,317 | 168,408 | 199,013 | 163,145 | **0.80x** |
| cn01 | clustered | near | 1.000% | 0.95 | 230,630 | 168,408 | 165,453 | 157,459 | **0.72x** |
| cn01 | clustered | near | 1.000% | 0.99 | 107,662 | 149,591 | 64,581 | 105,467 | **0.98x** |
| cn04 | clustered | near | 4.000% | 0.90 | 379,961 | 226,627 | 174,766 | 167,674 | **0.46x** |
| cn04 | clustered | near | 4.000% | 0.95 | 241,952 | 226,627 | 174,766 | 167,674 | **0.72x** |
| cn04 | clustered | near | 4.000% | 0.99 | <0.99 (0.990) | 146,375 | 54,926 | 104,648 | - |
| d5000_low | label | dataset | 0.000% | 0.90 | <0.90 (0.000) | <0.90 (0.000) | <0.90 (0.000) | <0.90 (0.000) | - |
| d5000_low | label | dataset | 0.000% | 0.95 | <0.95 (0.000) | <0.95 (0.000) | <0.95 (0.000) | <0.95 (0.000) | - |
| d5000_low | label | dataset | 0.000% | 0.99 | <0.99 (0.000) | <0.99 (0.000) | <0.99 (0.000) | <0.99 (0.000) | - |
| d5000_mid | label | dataset | 2.231% | 0.90 | 11,948 | <0.90 (0.759) | 148,638 | 158,157 | **13.24x** |
| d5000_mid | label | dataset | 2.231% | 0.95 | 6,141 | <0.95 (0.759) | 65,944 | 115,407 | **18.79x** |
| d5000_mid | label | dataset | 2.231% | 0.99 | 3,065 | <0.99 (0.759) | 37,838 | 40,903 | **13.34x** |
| d5000_high | label | dataset | 4.999% | 0.90 | 16,445 | <0.90 (0.787) | 156,833 | 156,801 | **9.54x** |
| d5000_high | label | dataset | 4.999% | 0.95 | 11,726 | <0.95 (0.787) | 71,442 | 112,044 | **9.56x** |
| d5000_high | label | dataset | 4.999% | 0.99 | 3,114 | <0.99 (0.787) | 40,873 | 39,646 | **13.13x** |
| m04 | mixed | dataset | 4.003% | 0.90 | 176,084 | 158,108 | 177,741 | 171,304 | **1.01x** |
| m04 | mixed | dataset | 4.003% | 0.95 | 172,607 | 158,108 | 150,528 | 165,596 | **0.96x** |
| m04 | mixed | dataset | 4.003% | 0.99 | 73,665 | 60,277 | 49,261 | <0.99 (0.989) | **0.67x** |
| u001 | uniform | dataset | 0.100% | 0.90 | 21,031 | 15,229 | 3,661 | - | **0.17x** |
| u001 | uniform | dataset | 0.100% | 0.95 | 14,430 | 9,836 | 3,661 | - | **0.25x** |
| u001 | uniform | dataset | 0.100% | 0.99 | 4,580 | <0.99 (0.987) | <0.99 (0.968) | - | - |
| u005 | uniform | dataset | 0.501% | 0.90 | 75,070 | 57,589 | 11,139 | - | **0.15x** |
| u005 | uniform | dataset | 0.501% | 0.95 | 53,536 | 40,094 | 2,827 | - | **0.05x** |
| u005 | uniform | dataset | 0.501% | 0.99 | 16,488 | 12,754 | <0.99 (0.960) | - | - |
| u01 | uniform | dataset | 0.999% | 0.90 | 131,437 | 122,001 | 155,750 | 185,156 | **1.41x** |
| u01 | uniform | dataset | 0.999% | 0.95 | 88,575 | 84,097 | 74,056 | 178,432 | **2.01x** |
| u01 | uniform | dataset | 0.999% | 0.99 | 29,788 | 33,131 | <0.99 (0.988) | 74,542 | **2.50x** |
| u02 | uniform | dataset | 1.999% | 0.90 | 165,236 | 165,859 | 178,169 | 196,602 | **1.19x** |
| u02 | uniform | dataset | 1.999% | 0.95 | 130,908 | 120,250 | 162,138 | 195,004 | **1.49x** |
| u02 | uniform | dataset | 1.999% | 0.99 | 53,397 | 43,306 | 68,177 | 82,967 | **1.55x** |
| u04 | uniform | dataset | 4.002% | 0.90 | 223,485 | 210,368 | 194,418 | 192,290 | **0.87x** |
| u04 | uniform | dataset | 4.002% | 0.95 | 164,779 | 174,818 | 187,606 | 192,290 | **1.17x** |
| u04 | uniform | dataset | 4.002% | 0.99 | 75,535 | 62,029 | 70,399 | 136,802 | **1.81x** |
| u08 | uniform | dataset | 7.995% | 0.90 | 239,063 | 232,842 | 180,448 | 177,713 | **0.75x** |
| u08 | uniform | dataset | 7.995% | 0.95 | 224,444 | 209,225 | 180,448 | 177,713 | **0.80x** |
| u08 | uniform | dataset | 7.995% | 0.99 | 129,810 | 129,901 | 75,400 | 124,044 | **0.96x** |
| u10 | uniform | dataset | 10.009% | 0.90 | 251,102 | 236,969 | 177,326 | 174,988 | **0.71x** |
| u10 | uniform | dataset | 10.009% | 0.95 | 226,207 | 206,613 | 177,326 | 174,988 | **0.78x** |
| u10 | uniform | dataset | 10.009% | 0.99 | 129,619 | 148,976 | 74,211 | 162,022 | **1.25x** |
| u16 | uniform | dataset | 15.995% | 0.90 | 237,835 | 238,257 | 174,633 | 168,941 | **0.73x** |
| u16 | uniform | dataset | 15.995% | 0.95 | 236,378 | 226,368 | 174,633 | 168,941 | **0.74x** |
| u16 | uniform | dataset | 15.995% | 0.99 | 158,944 | 160,552 | 157,668 | 156,491 | **0.99x** |
| u25 | uniform | dataset | 24.990% | 0.90 | - | - | - | - | - |
| u25 | uniform | dataset | 24.990% | 0.95 | - | - | - | - | - |
| u25 | uniform | dataset | 24.990% | 0.99 | - | - | - | - | - |
| u50 | uniform | dataset | 50.018% | 0.90 | 424,326 | 236,212 | 170,498 | 163,220 | **0.40x** |
| u50 | uniform | dataset | 50.018% | 0.95 | 237,181 | 236,212 | 170,498 | 163,220 | **0.72x** |
| u50 | uniform | dataset | 50.018% | 0.99 | 214,810 | 172,197 | 140,646 | 140,769 | **0.66x** |

## Two-Hop vs Score-All Summary (`b1`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c001 | clustered | dataset | 0.100% | 0.90 | 1,060 | <0.90 (0.765) | 3,192 | 3,275 | **3.09x** |
| c001 | clustered | dataset | 0.100% | 0.95 | 443 | <0.95 (0.765) | 1,992 | 2,948 | **6.66x** |
| c001 | clustered | dataset | 0.100% | 0.99 | <0.99 (0.960) | <0.99 (0.765) | 1,917 | 2,677 | - |
| c01 | clustered | dataset | 1.000% | 0.90 | 1,821 | <0.90 (0.651) | 2,944 | 2,635 | **1.62x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,041 | <0.95 (0.651) | 2,844 | 2,477 | **2.73x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 439 | <0.99 (0.651) | <0.99 (0.988) | <0.99 (0.989) | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 1,766 | <0.90 (0.674) | 2,861 | 2,763 | **1.62x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 1,766 | <0.95 (0.674) | 2,324 | 2,696 | **1.53x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 791 | <0.99 (0.674) | <0.99 (0.990) | <0.99 (0.990) | - |
| c16 | clustered | dataset | 16.000% | 0.90 | 1,959 | <0.90 (0.732) | 3,000 | 2,869 | **1.53x** |
| c16 | clustered | dataset | 16.000% | 0.95 | 1,322 | <0.95 (0.732) | 2,998 | 2,869 | **2.27x** |
| c16 | clustered | dataset | 16.000% | 0.99 | 868 | <0.99 (0.732) | 1,313 | <0.99 (0.988) | **1.51x** |
| cn01 | clustered | near | 1.000% | 0.90 | 4,378 | 3,650 | 3,667 | 2,864 | **0.84x** |
| cn01 | clustered | near | 1.000% | 0.95 | 4,182 | 3,650 | 3,388 | 2,755 | **0.81x** |
| cn01 | clustered | near | 1.000% | 0.99 | 3,189 | <0.99 (0.990) | 1,726 | 2,509 | **0.79x** |
| cn04 | clustered | near | 4.000% | 0.90 | 6,431 | 4,035 | 3,012 | 2,888 | **0.47x** |
| cn04 | clustered | near | 4.000% | 0.95 | 4,266 | 4,035 | 3,012 | 2,888 | **0.71x** |
| cn04 | clustered | near | 4.000% | 0.99 | <0.99 (0.990) | 3,339 | 1,398 | 2,674 | - |
| d5000_low | label | dataset | 0.000% | 0.90 | <0.90 (0.000) | <0.90 (0.000) | <0.90 (0.000) | <0.90 (0.000) | - |
| d5000_low | label | dataset | 0.000% | 0.95 | <0.95 (0.000) | <0.95 (0.000) | <0.95 (0.000) | <0.95 (0.000) | - |
| d5000_low | label | dataset | 0.000% | 0.99 | <0.99 (0.000) | <0.99 (0.000) | <0.99 (0.000) | <0.99 (0.000) | - |
| d5000_mid | label | dataset | 2.231% | 0.90 | 2,413 | <0.90 (0.736) | 2,826 | 2,975 | **1.23x** |
| d5000_mid | label | dataset | 2.231% | 0.95 | 2,413 | <0.95 (0.736) | 1,721 | 2,891 | **1.20x** |
| d5000_mid | label | dataset | 2.231% | 0.99 | 1,817 | <0.99 (0.736) | 1,404 | 2,645 | **1.46x** |
| d5000_high | label | dataset | 4.999% | 0.90 | 2,786 | <0.90 (0.778) | 3,024 | 2,942 | **1.09x** |
| d5000_high | label | dataset | 4.999% | 0.95 | 1,819 | <0.95 (0.778) | 1,746 | 2,839 | **1.56x** |
| d5000_high | label | dataset | 4.999% | 0.99 | 1,819 | <0.99 (0.778) | 1,587 | 2,610 | **1.44x** |
| m04 | mixed | dataset | 4.003% | 0.90 | 3,718 | 3,511 | 3,128 | 3,018 | **0.84x** |
| m04 | mixed | dataset | 4.003% | 0.95 | 3,675 | 3,511 | 2,998 | 2,924 | **0.82x** |
| m04 | mixed | dataset | 4.003% | 0.99 | 3,086 | 3,164 | <0.99 (0.989) | <0.99 (0.987) | - |
| u001 | uniform | dataset | 0.100% | 0.90 | 3,017 | 2,720 | 2,255 | - | **0.75x** |
| u001 | uniform | dataset | 0.100% | 0.95 | 2,401 | 2,490 | 2,255 | - | **0.94x** |
| u001 | uniform | dataset | 0.100% | 0.99 | 1,253 | <0.99 (0.987) | <0.99 (0.968) | - | - |
| u005 | uniform | dataset | 0.501% | 0.90 | 2,982 | 2,973 | 2,306 | - | **0.77x** |
| u005 | uniform | dataset | 0.501% | 0.95 | 2,982 | 2,973 | 1,760 | - | **0.59x** |
| u005 | uniform | dataset | 0.501% | 0.99 | 1,257 | 2,606 | <0.99 (0.961) | - | - |
| u01 | uniform | dataset | 0.999% | 0.90 | 3,540 | 3,465 | 3,164 | 3,154 | **0.89x** |
| u01 | uniform | dataset | 0.999% | 0.95 | 3,369 | 3,155 | 2,276 | 3,070 | **0.91x** |
| u01 | uniform | dataset | 0.999% | 0.99 | 1,285 | 2,884 | <0.99 (0.988) | 2,892 | **2.25x** |
| u02 | uniform | dataset | 1.999% | 0.90 | 3,522 | 3,472 | 3,098 | 3,508 | **1.00x** |
| u02 | uniform | dataset | 1.999% | 0.95 | 3,368 | 3,449 | 3,038 | 3,486 | **1.04x** |
| u02 | uniform | dataset | 1.999% | 0.99 | 1,346 | 2,741 | 2,131 | 3,171 | **2.36x** |
| u04 | uniform | dataset | 4.002% | 0.90 | 4,006 | 3,763 | 3,296 | 3,295 | **0.82x** |
| u04 | uniform | dataset | 4.002% | 0.95 | 3,586 | 3,763 | 3,198 | 3,295 | **0.92x** |
| u04 | uniform | dataset | 4.002% | 0.99 | 3,157 | 3,352 | 2,232 | 3,177 | **1.01x** |
| u08 | uniform | dataset | 7.995% | 0.90 | 4,477 | 4,155 | 3,256 | 3,243 | **0.73x** |
| u08 | uniform | dataset | 7.995% | 0.95 | 4,060 | 3,765 | 3,256 | 3,243 | **0.80x** |
| u08 | uniform | dataset | 7.995% | 0.99 | 3,306 | 3,205 | 2,123 | 2,947 | **0.89x** |
| u10 | uniform | dataset | 10.009% | 0.90 | 4,343 | 4,228 | 3,206 | 3,185 | **0.74x** |
| u10 | uniform | dataset | 10.009% | 0.95 | 4,030 | 3,686 | 3,206 | 3,185 | **0.80x** |
| u10 | uniform | dataset | 10.009% | 0.99 | 3,305 | 3,297 | 1,645 | 2,917 | **0.88x** |
| u16 | uniform | dataset | 15.995% | 0.90 | 4,236 | 4,235 | 3,014 | 2,903 | **0.71x** |
| u16 | uniform | dataset | 15.995% | 0.95 | 4,180 | 3,988 | 3,014 | 2,903 | **0.72x** |
| u16 | uniform | dataset | 15.995% | 0.99 | 3,478 | 3,425 | 2,782 | 2,696 | **0.80x** |
| u25 | uniform | dataset | 24.990% | 0.90 | - | - | - | - | - |
| u25 | uniform | dataset | 24.990% | 0.95 | - | - | - | - | - |
| u25 | uniform | dataset | 24.990% | 0.99 | - | - | - | - | - |
| u50 | uniform | dataset | 50.018% | 0.90 | 7,219 | 4,172 | 2,944 | 2,810 | **0.41x** |
| u50 | uniform | dataset | 50.018% | 0.95 | 4,172 | 4,172 | 2,944 | 2,810 | **0.71x** |
| u50 | uniform | dataset | 50.018% | 0.99 | 3,055 | 3,650 | <0.99 (0.988) | <0.99 (0.989) | - |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64x8`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 0.1% | 0.27x | 213.77x | 4,227 | 141,641 | 15,689 | 663 |
| 1% | 2.24x | 41.49x | 238,969 | 76,658 | 106,456 | 1,848 |
| 4% | 1.19x | 42.93x | 344,030 | 155,233 | 288,243 | 3,616 |
| 16% | 0.75x | 53.63x | 523,452 | 315,761 | 698,593 | 5,888 |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 0.1% | 0.25x | 135.38x | 3,661 | 80,973 | 14,430 | 598 |
| 1% | 2.01x | 39.81x | 178,432 | 62,524 | 88,575 | 1,570 |
| 4% | 1.17x | 33.67x | 192,290 | 103,208 | 164,779 | 3,065 |
| 16% | 0.74x | 32.67x | 174,633 | 172,970 | 236,378 | 5,294 |

## `auto` Mode Resolution Summary

| Filter | Shape | Pass % | Resolved Modes | Mean Overhead vs Explicit (%) |
|---|---|---|---|---|
| c001 | clustered | 0.100% | PASSING_TWO_HOP:287 | +4.9% |
| c01 | clustered | 1.000% | PASSING_TWO_HOP:282 | +6.7% |
| c04 | clustered | 4.000% | PASSING_TWO_HOP:265 | +5.6% |
| c16 | clustered | 16.000% | PASSING_TWO_HOP:244 | -0.6% |
| cn01 | clustered | 1.000% | PASSING_TWO_HOP:217, indistinguishable:45, SCORE_ALL:3 | +1.5% |
| cn04 | clustered | 4.000% | PASSING_TWO_HOP:187, indistinguishable:68 | +1.6% |
| d5000_high | label | 4.999% | PASSING_TWO_HOP:196 | +3.0% |
| d5000_low | label | 0.000% | indistinguishable:150, SCORE_ALL:4 | - |
| d5000_mid | label | 2.231% | PASSING_TWO_HOP:193 | +1.4% |
| m04 | mixed | 4.003% | PASSING_TWO_HOP:233, indistinguishable:29, mixed:1 | +1.7% |
| u001 | uniform | 0.100% | SCORE_ALL:189, indistinguishable:9 | +3.3% |
| u005 | uniform | 0.501% | SCORE_ALL:164 | +1.4% |
| u01 | uniform | 0.999% | SCORE_ALL:16, indistinguishable:13 | +11.2% |
| u02 | uniform | 1.999% | SCORE_ALL:185, indistinguishable:17 | +4.6% |
| u04 | uniform | 4.002% | SCORE_ALL:32 | -5.7% |
| u08 | uniform | 7.995% | SCORE_ALL:177, indistinguishable:30 | +4.5% |
| u10 | uniform | 10.009% | SCORE_ALL:202, indistinguishable:20 | +3.5% |
| u16 | uniform | 15.995% | SCORE_ALL:152, indistinguishable:37 | -5.2% |
| u25 | uniform | 24.990% | unmatched | - |
| u50 | uniform | 50.018% | PASSING_TWO_HOP:103, indistinguishable:50, SCORE_ALL:5, mixed:3 | +5.9% |
