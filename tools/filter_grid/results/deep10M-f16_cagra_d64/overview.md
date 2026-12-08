# Overview: deep10M-f16 (`cagra_d64`, k=10)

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
| c01 | clustered | dataset | 1.000% | 0.90 | 2,520 | <0.90 (0.557) | 90,984 | 116,202 | **46.12x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,740 | <0.95 (0.557) | 41,100 | 50,746 | **29.17x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 495 | <0.99 (0.557) | 3,455 | <0.99 (0.989) | **6.97x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 10,796 | <0.90 (0.800) | 274,639 | 337,643 | **31.28x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 8,210 | <0.95 (0.800) | 185,309 | 193,690 | **23.59x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 2,720 | <0.99 (0.800) | 46,806 | 46,686 | **17.21x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 40,042 | 39,849 | 118,108 | - | **2.95x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 32,711 | 30,699 | 50,574 | - | **1.55x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 20,437 | 17,286 | 13,121 | - | **0.64x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 208,277 | 177,105 | 318,626 | 501,270 | **2.41x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 165,456 | 177,105 | 318,626 | 501,270 | **3.03x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 121,849 | 116,499 | 262,198 | 213,807 | **2.15x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 443,126 | 403,091 | 401,285 | 416,168 | **0.94x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 443,126 | 403,091 | 293,089 | 291,645 | **0.66x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 216,513 | 243,954 | 293,089 | 291,645 | **1.35x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 833,942 | 685,460 | 701,786 | 696,795 | **0.84x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 701,066 | 685,460 | 572,693 | 516,832 | **0.82x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 328,489 | 360,534 | 438,635 | 259,237 | **1.34x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 1,322,400 | 691,334 | 583,863 | 564,211 | **0.44x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 869,860 | 691,334 | 428,599 | 440,140 | **0.51x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 430,021 | 384,822 | 428,599 | 440,140 | **1.02x** |

## Two-Hop vs Score-All Summary (`b64`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 2,144 | <0.90 (0.558) | 55,526 | 102,592 | **47.85x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,432 | <0.95 (0.558) | 35,308 | 43,061 | **30.07x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 404 | <0.99 (0.558) | 2,784 | <0.99 (0.989) | **6.89x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 10,555 | <0.90 (0.800) | 158,689 | 155,705 | **15.03x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 6,877 | <0.95 (0.800) | 115,963 | 147,053 | **21.38x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 2,199 | <0.99 (0.800) | 35,845 | 41,753 | **18.99x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 40,042 | 39,849 | 87,473 | - | **2.18x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 32,711 | 30,699 | 46,792 | - | **1.43x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 19,645 | 17,286 | 13,121 | - | **0.67x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 132,129 | 133,387 | 156,565 | 180,507 | **1.37x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 132,129 | 133,387 | 156,565 | 180,507 | **1.37x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 96,447 | 89,606 | 156,565 | 138,491 | **1.62x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 192,274 | 188,498 | 175,501 | 167,121 | **0.91x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 192,274 | 188,498 | 168,136 | 167,121 | **0.87x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 128,401 | 130,806 | 168,136 | 167,121 | **1.31x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 346,752 | 238,940 | 161,721 | 159,735 | **0.47x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 239,429 | 238,940 | 157,346 | 155,388 | **0.66x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 184,357 | 173,808 | 155,224 | 151,843 | **0.84x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 1,322,400 | 519,821 | 309,110 | 294,702 | **0.23x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 869,860 | 519,821 | 309,110 | 294,702 | **0.36x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 430,021 | 384,822 | 240,888 | 246,657 | **0.57x** |

## Two-Hop vs Score-All Summary (`b1`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 1,389 | <0.90 (0.557) | 1,842 | 2,419 | **1.74x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 970 | <0.95 (0.557) | 1,745 | 1,401 | **1.80x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 310 | <0.99 (0.557) | <0.99 (0.989) | <0.99 (0.987) | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 2,553 | <0.90 (0.792) | 2,819 | 2,745 | **1.10x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 2,183 | <0.95 (0.792) | 2,621 | 2,574 | **1.20x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 1,383 | <0.99 (0.792) | 1,743 | 2,275 | **1.64x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 17,840 | 14,910 | 14,269 | - | **0.80x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 14,253 | 12,605 | 11,085 | - | **0.78x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 5,912 | 7,883 | 9,378 | - | **1.59x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 3,846 | 3,652 | 3,556 | 3,261 | **0.92x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 3,846 | 3,527 | 3,496 | 3,261 | **0.91x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 3,474 | 3,522 | 2,646 | 3,016 | **0.87x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 29,853 | 21,820 | 23,672 | 14,964 | **0.79x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 29,853 | 21,820 | 23,672 | 14,964 | **0.79x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 20,653 | 21,820 | 20,022 | 14,964 | **0.97x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 33,607 | 28,452 | 22,486 | 13,104 | **0.67x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 30,641 | 28,452 | 22,486 | 13,104 | **0.73x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 26,385 | 28,452 | 22,486 | 2,620 | **0.85x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 41,041 | 29,025 | 21,797 | 20,583 | **0.53x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 30,051 | 29,025 | 21,797 | 20,583 | **0.73x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 29,450 | 27,314 | 21,412 | 20,220 | **0.73x** |

## Two-Hop vs Score-All Summary (`b8`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 2,031 | <0.90 (0.559) | 11,709 | 19,149 | **9.43x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,356 | <0.95 (0.559) | 2,795 | 17,993 | **13.27x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 389 | <0.99 (0.559) | 2,795 | <0.99 (0.988) | **7.18x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 8,020 | <0.90 (0.801) | 20,011 | 19,848 | **2.50x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 5,577 | <0.95 (0.801) | 19,273 | 19,001 | **3.46x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 2,031 | <0.99 (0.801) | 10,614 | 17,846 | **8.79x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 22,556 | 20,207 | 17,937 | - | **0.80x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 20,773 | 18,521 | 15,340 | - | **0.74x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 11,916 | 11,046 | 10,100 | - | **0.85x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 26,279 | 26,347 | 19,793 | 23,066 | **0.88x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 26,279 | 24,975 | 19,793 | 23,066 | **0.88x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 22,722 | 23,617 | 19,793 | 22,727 | **1.00x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 29,591 | 28,736 | 23,118 | 20,879 | **0.78x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 29,591 | 28,736 | 20,936 | 20,879 | **0.71x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 24,029 | 24,733 | 20,936 | 20,879 | **0.87x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 45,098 | 30,831 | 21,706 | 21,414 | **0.48x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 30,821 | 30,831 | 21,415 | 21,127 | **0.69x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 28,590 | 26,541 | 19,451 | 18,903 | **0.68x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 53,558 | 31,044 | 22,591 | 21,616 | **0.42x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 45,532 | 31,044 | 22,591 | 21,616 | **0.50x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 30,799 | 27,424 | 21,778 | 20,810 | **0.71x** |

## Two-Hop vs Score-All Summary (`b1x8`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 2,153 | <0.90 (0.553) | 14,758 | 19,527 | **9.07x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,444 | <0.95 (0.553) | 13,416 | 11,277 | **9.29x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 408 | <0.99 (0.553) | <0.99 (0.989) | <0.99 (0.987) | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 6,494 | <0.90 (0.792) | 19,995 | 19,432 | **3.08x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 5,703 | <0.95 (0.792) | 19,677 | 18,979 | **3.45x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 2,055 | <0.99 (0.792) | 12,722 | 15,889 | **7.73x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 10,171 | 9,691 | 15,403 | - | **1.51x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 8,071 | 6,867 | 14,211 | - | **1.76x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 3,767 | 6,554 | 8,839 | - | **2.35x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 25,957 | 26,673 | 19,132 | 21,947 | **0.85x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 16,688 | 16,079 | 19,132 | 21,947 | **1.32x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 14,754 | 8,675 | 19,132 | 17,911 | **1.30x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 29,267 | 28,105 | 20,672 | 20,633 | **0.71x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 28,587 | 28,105 | 20,672 | 20,633 | **0.72x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 26,112 | 16,466 | 20,672 | 20,633 | **0.79x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 42,225 | 28,741 | 22,074 | 21,747 | **0.52x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 28,853 | 28,741 | 21,877 | 21,676 | **0.76x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 28,121 | 22,688 | 19,349 | 18,755 | **0.69x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 49,020 | 29,025 | 21,797 | 20,583 | **0.44x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 41,133 | 29,025 | 21,797 | 20,583 | **0.53x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 29,450 | 27,314 | 21,412 | 20,220 | **0.73x** |

## Two-Hop vs Score-All Summary (`b1024`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 2,737 | <0.90 (0.539) | 87,026 | 113,114 | **41.32x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,681 | <0.95 (0.539) | 46,313 | 46,599 | **27.71x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 612 | <0.99 (0.539) | <0.99 (0.989) | 9,475 | **15.48x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 11,021 | <0.90 (0.801) | 351,105 | 459,912 | **41.73x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 7,070 | <0.95 (0.801) | 194,032 | 237,915 | **33.65x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 2,222 | <0.99 (0.801) | 47,483 | 47,003 | **21.37x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 52,273 | 11,935 | 83,103 | - | **1.59x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 40,920 | 11,935 | 33,110 | - | **0.81x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 23,018 | 11,935 | 13,692 | - | **0.59x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 253,089 | <0.90 (0.254) | 888,886 | 923,175 | **3.65x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 204,838 | <0.95 (0.254) | 348,958 | 684,356 | **3.34x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 131,445 | <0.99 (0.254) | 310,640 | 202,734 | **2.36x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 819,835 | <0.90 (0.775) | 1,606,723 | 1,610,667 | **1.96x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 631,910 | <0.95 (0.775) | 865,417 | 816,670 | **1.37x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 252,060 | <0.99 (0.775) | 375,567 | 347,461 | **1.49x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 2,166,686 | 1,483,896 | 1,236,423 | 1,237,739 | **0.57x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 1,346,968 | 718,646 | 1,236,423 | 1,237,739 | **0.92x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 482,016 | <0.99 (0.979) | 573,830 | 301,019 | **1.19x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 3,701,569 | 1,489,022 | 1,199,625 | 1,204,113 | **0.33x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 2,113,814 | 766,399 | 1,199,625 | 1,204,113 | **0.57x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 812,997 | 234,950 | 645,283 | 615,679 | **0.79x** |

## Two-Hop vs Score-All Summary (`b1024x8`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 2,737 | <0.90 (0.539) | 87,026 | 113,114 | **41.32x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,681 | <0.95 (0.539) | 46,313 | 46,599 | **27.71x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 612 | <0.99 (0.539) | <0.99 (0.989) | 9,475 | **15.48x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 11,044 | <0.90 (0.801) | 380,789 | 551,548 | **49.94x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 7,115 | <0.95 (0.801) | 204,071 | 256,314 | **36.02x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 2,265 | <0.99 (0.801) | 49,670 | 47,924 | **21.93x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 52,273 | 11,935 | 85,557 | - | **1.64x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 40,920 | 11,935 | 33,869 | - | **0.83x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 23,018 | 11,935 | 13,692 | - | **0.59x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 263,019 | <0.90 (0.254) | 1,121,742 | 1,135,592 | **4.32x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 211,485 | <0.95 (0.254) | 438,839 | 721,509 | **3.41x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 147,495 | <0.99 (0.254) | 324,814 | 208,292 | **2.20x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 909,861 | <0.90 (0.775) | 2,087,252 | 1,877,568 | **2.29x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 708,911 | <0.95 (0.775) | 1,258,872 | 1,103,240 | **1.78x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 264,731 | <0.99 (0.775) | 394,938 | 368,885 | **1.49x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 2,696,828 | 1,943,164 | 1,810,565 | 1,739,524 | **0.67x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 1,597,274 | 929,416 | 1,810,565 | 1,739,524 | **1.13x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 523,824 | <0.99 (0.979) | 607,798 | 316,495 | **1.16x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 3,701,569 | 1,844,663 | 1,735,590 | 1,697,066 | **0.47x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 2,595,609 | 954,561 | 1,735,590 | 1,697,066 | **0.67x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 936,781 | 234,950 | 691,773 | 657,369 | **0.74x** |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64x8`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | 3.03x | 29.17x | 501,270 | 50,746 | 165,456 | 1,740 |
| 4% | 0.66x | 23.59x | 293,089 | 193,690 | 443,126 | 8,210 |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 1% | 1.37x | 30.07x | 180,507 | 43,061 | 132,129 | 1,432 |
| 4% | 0.87x | 21.38x | 168,136 | 147,053 | 192,274 | 6,877 |

## `auto` Mode Resolution Summary

| Filter | Shape | Pass % | Resolved Modes | Mean Overhead vs Explicit (%) |
|---|---|---|---|---|
| c01 | clustered | 1.000% | PASSING_TWO_HOP:376 | +1.5% |
| c04 | clustered | 4.000% | PASSING_TWO_HOP:422 | +0.1% |
| u001 | uniform | 0.102% | SCORE_ALL:182, mixed:28, indistinguishable:7, PASSING_TWO_HOP:2 | +10.5% |
| u01 | uniform | 1.002% | SCORE_ALL:61, indistinguishable:2 | -40.5% |
| u04 | uniform | 3.990% | SCORE_ALL:42, indistinguishable:2 | +8.2% |
| u16 | uniform | 15.989% | PASSING_TWO_HOP:234, indistinguishable:28, mixed:2 | +2.4% |
| u50 | uniform | 50.034% | PASSING_TWO_HOP:121, indistinguishable:38, mixed:15, SCORE_ALL:5 | +4.2% |
