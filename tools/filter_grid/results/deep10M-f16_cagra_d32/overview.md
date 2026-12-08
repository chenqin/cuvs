# Overview: deep10M-f16 (`cagra_d32`, k=10)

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
| c001 | clustered | dataset | 0.100% | 0.90 | 794 | <0.90 (0.554) | 185,208 | 147,794 | **233.30x** |
| c001 | clustered | dataset | 0.100% | 0.95 | 672 | <0.95 (0.554) | 76,481 | 68,477 | **113.86x** |
| c001 | clustered | dataset | 0.100% | 0.99 | <0.99 (0.965) | <0.99 (0.554) | 24,342 | 21,238 | - |
| c01 | clustered | dataset | 1.000% | 0.90 | 2,735 | <0.90 (0.540) | 86,395 | 126,533 | **46.26x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,697 | <0.95 (0.540) | 46,496 | 46,201 | **27.39x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 620 | <0.99 (0.540) | <0.99 (0.990) | 9,555 | **15.42x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 16,079 | <0.90 (0.790) | 237,803 | 235,338 | **14.79x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 9,061 | <0.95 (0.790) | 140,169 | 175,592 | **19.38x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 3,844 | <0.99 (0.790) | <0.99 (0.990) | 43,045 | **11.20x** |
| c16 | clustered | dataset | 16.000% | 0.90 | 105,030 | 71,330 | 331,659 | 509,488 | **4.85x** |
| c16 | clustered | dataset | 16.000% | 0.95 | 48,735 | <0.95 (0.934) | 331,659 | 314,050 | **6.81x** |
| c16 | clustered | dataset | 16.000% | 0.99 | 12,406 | <0.99 (0.934) | 174,396 | 170,561 | **14.06x** |
| cn01 | clustered | near | 1.000% | 0.90 | 1,807,034 | 206,187 | 765,613 | 1,053,334 | **0.58x** |
| cn01 | clustered | near | 1.000% | 0.95 | 1,807,034 | 206,187 | 765,613 | 1,053,334 | **0.58x** |
| cn01 | clustered | near | 1.000% | 0.99 | 1,807,034 | 206,187 | 441,415 | 587,364 | **0.33x** |
| cn04 | clustered | near | 4.000% | 0.90 | 1,766,595 | 526,795 | 735,346 | 1,046,188 | **0.59x** |
| cn04 | clustered | near | 4.000% | 0.95 | 1,766,595 | 526,795 | 735,346 | 988,485 | **0.56x** |
| cn04 | clustered | near | 4.000% | 0.99 | 1,070,645 | 526,795 | 550,648 | 532,511 | **0.51x** |
| m04 | mixed | dataset | 4.001% | 0.90 | 441,950 | 212,603 | 353,263 | 552,207 | **1.25x** |
| m04 | mixed | dataset | 4.001% | 0.95 | 363,606 | 212,603 | 259,462 | 343,651 | **0.95x** |
| m04 | mixed | dataset | 4.001% | 0.99 | 177,248 | 126,446 | 187,041 | 196,228 | **1.11x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 41,251 | 40,325 | 22,684 | - | **0.55x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 32,711 | 30,699 | 17,479 | - | **0.53x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 18,094 | 17,286 | 13,117 | - | **0.72x** |
| u005 | uniform | dataset | 0.497% | 0.90 | 137,042 | 166,251 | 222,669 | - | **1.62x** |
| u005 | uniform | dataset | 0.497% | 0.95 | 111,408 | 123,481 | 95,707 | - | **0.86x** |
| u005 | uniform | dataset | 0.497% | 0.99 | 67,697 | 74,333 | <0.99 (0.988) | - | - |
| u01b | uniform | dataset | 1.001% | 0.90 | 188,281 | - | 386,370 | 626,019 | **3.32x** |
| u01b | uniform | dataset | 1.001% | 0.95 | 188,281 | - | 286,687 | 336,245 | **1.79x** |
| u01b | uniform | dataset | 1.001% | 0.99 | 98,070 | - | 132,500 | 302,318 | **3.08x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 256,572 | 261,727 | 457,203 | 527,616 | **2.06x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 212,034 | 215,959 | 288,735 | 340,573 | **1.61x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 94,484 | 104,360 | 133,219 | 286,330 | **3.03x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 565,845 | 519,684 | 541,386 | 357,530 | **0.96x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 436,479 | 410,360 | 438,278 | 354,573 | **1.00x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 166,316 | 228,745 | 316,631 | 310,613 | **1.90x** |
| u04b | uniform | dataset | 3.999% | 0.90 | 441,618 | - | 730,768 | 690,049 | **1.65x** |
| u04b | uniform | dataset | 3.999% | 0.95 | 441,618 | - | 426,821 | 572,751 | **1.30x** |
| u04b | uniform | dataset | 3.999% | 0.99 | 189,203 | - | 308,998 | 302,100 | **1.63x** |
| u08 | uniform | dataset | 7.999% | 0.90 | 722,161 | 625,650 | 809,098 | 560,657 | **1.12x** |
| u08 | uniform | dataset | 7.999% | 0.95 | 583,067 | 398,813 | 403,443 | 336,786 | **0.69x** |
| u08 | uniform | dataset | 7.999% | 0.99 | 300,512 | 284,205 | 341,797 | 336,786 | **1.14x** |
| u10 | uniform | dataset | 10.015% | 0.90 | 887,727 | 880,549 | 658,371 | 648,591 | **0.74x** |
| u10 | uniform | dataset | 10.015% | 0.95 | 582,804 | 451,887 | 504,022 | 328,607 | **0.86x** |
| u10 | uniform | dataset | 10.015% | 0.99 | 298,883 | 338,677 | 335,245 | 328,607 | **1.12x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 1,061,039 | 771,954 | 537,483 | 511,104 | **0.51x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 731,454 | 771,954 | 537,483 | 511,104 | **0.73x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 295,424 | 417,639 | 326,211 | 317,732 | **1.10x** |
| u16b | uniform | dataset | 15.997% | 0.90 | 703,582 | - | 793,573 | 767,868 | **1.13x** |
| u16b | uniform | dataset | 15.997% | 0.95 | 643,631 | - | 532,197 | 519,129 | **0.83x** |
| u16b | uniform | dataset | 15.997% | 0.99 | 308,295 | - | 325,199 | 316,967 | **1.05x** |
| u25 | uniform | dataset | 24.992% | 0.90 | - | - | - | - | - |
| u25 | uniform | dataset | 24.992% | 0.95 | - | - | - | - | - |
| u25 | uniform | dataset | 24.992% | 0.99 | - | - | - | - | - |
| u50 | uniform | dataset | 50.034% | 0.90 | 1,499,874 | 862,960 | 455,429 | 424,773 | **0.30x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 869,860 | 858,453 | 310,100 | 297,434 | **0.36x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 430,021 | 384,822 | 240,888 | 246,657 | **0.57x** |

## Two-Hop vs Score-All Summary (`b64`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c001 | clustered | dataset | 0.100% | 0.90 | 788 | <0.90 (0.555) | 146,430 | 112,951 | **185.78x** |
| c001 | clustered | dataset | 0.100% | 0.95 | 606 | <0.95 (0.555) | 63,346 | 63,986 | **105.57x** |
| c001 | clustered | dataset | 0.100% | 0.99 | <0.99 (0.965) | <0.99 (0.555) | 22,385 | 19,785 | - |
| c01 | clustered | dataset | 1.000% | 0.90 | 2,705 | <0.90 (0.541) | 67,049 | 106,892 | **39.51x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,667 | <0.95 (0.541) | 39,496 | 35,590 | **23.69x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 608 | <0.99 (0.541) | <0.99 (0.990) | 9,299 | **15.29x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 15,680 | <0.90 (0.790) | 177,922 | 172,089 | **11.35x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 8,093 | <0.95 (0.790) | 74,071 | 114,994 | **14.21x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 3,236 | <0.99 (0.790) | <0.99 (0.990) | 38,428 | **11.87x** |
| c16 | clustered | dataset | 16.000% | 0.90 | 86,326 | 61,431 | 181,817 | 175,371 | **2.11x** |
| c16 | clustered | dataset | 16.000% | 0.95 | 40,803 | <0.95 (0.934) | 181,817 | 175,371 | **4.46x** |
| c16 | clustered | dataset | 16.000% | 0.99 | 12,067 | <0.99 (0.934) | 70,825 | 110,703 | **9.17x** |
| cn01 | clustered | near | 1.000% | 0.90 | 488,212 | 139,350 | 289,787 | 215,379 | **0.59x** |
| cn01 | clustered | near | 1.000% | 0.95 | 488,212 | 139,350 | 289,787 | 215,379 | **0.59x** |
| cn01 | clustered | near | 1.000% | 0.99 | 488,212 | 139,350 | 219,279 | 182,094 | **0.45x** |
| cn04 | clustered | near | 4.000% | 0.90 | 464,242 | 236,017 | 196,307 | 192,830 | **0.42x** |
| cn04 | clustered | near | 4.000% | 0.95 | 464,242 | 236,017 | 192,660 | 188,575 | **0.41x** |
| cn04 | clustered | near | 4.000% | 0.99 | 252,449 | 236,017 | 184,429 | 178,017 | **0.73x** |
| m04 | mixed | dataset | 4.001% | 0.90 | 193,448 | 156,978 | 185,311 | 178,043 | **0.96x** |
| m04 | mixed | dataset | 4.001% | 0.95 | 176,997 | 156,978 | 177,660 | 178,043 | **1.01x** |
| m04 | mixed | dataset | 4.001% | 0.99 | 116,094 | 98,987 | 67,040 | 113,405 | **0.98x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 40,042 | 39,849 | 22,438 | - | **0.56x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 32,711 | 30,699 | 17,479 | - | **0.53x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 18,094 | 17,286 | 13,117 | - | **0.72x** |
| u005 | uniform | dataset | 0.497% | 0.90 | 102,228 | 129,819 | 174,339 | - | **1.71x** |
| u005 | uniform | dataset | 0.497% | 0.95 | 93,179 | 97,730 | 78,062 | - | **0.84x** |
| u005 | uniform | dataset | 0.497% | 0.99 | 52,513 | 61,039 | <0.99 (0.988) | - | - |
| u01b | uniform | dataset | 1.001% | 0.90 | 135,674 | - | 208,196 | 190,456 | **1.53x** |
| u01b | uniform | dataset | 1.001% | 0.95 | 135,674 | - | 177,361 | 190,456 | **1.40x** |
| u01b | uniform | dataset | 1.001% | 0.99 | 78,916 | - | 69,188 | 171,241 | **2.17x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 183,109 | 185,759 | 207,941 | 191,863 | **1.14x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 169,134 | 164,504 | 178,385 | 191,863 | **1.13x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 79,184 | 88,093 | 73,705 | 173,067 | **2.19x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 241,821 | 228,701 | 198,937 | 198,042 | **0.82x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 240,061 | 223,870 | 198,937 | 198,042 | **0.83x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 129,422 | 166,588 | 185,662 | 185,579 | **1.43x** |
| u04b | uniform | dataset | 3.999% | 0.90 | 234,501 | - | 199,175 | 196,765 | **0.85x** |
| u04b | uniform | dataset | 3.999% | 0.95 | 234,501 | - | 199,175 | 196,765 | **0.85x** |
| u04b | uniform | dataset | 3.999% | 0.99 | 137,749 | - | 184,359 | 184,494 | **1.34x** |
| u08 | uniform | dataset | 7.999% | 0.90 | 252,476 | 245,999 | 189,476 | 186,575 | **0.75x** |
| u08 | uniform | dataset | 7.999% | 0.95 | 242,905 | 222,472 | 189,476 | 186,575 | **0.78x** |
| u08 | uniform | dataset | 7.999% | 0.99 | 175,416 | 168,266 | 189,476 | 186,575 | **1.08x** |
| u10 | uniform | dataset | 10.015% | 0.90 | 249,767 | 250,093 | 184,303 | 183,955 | **0.74x** |
| u10 | uniform | dataset | 10.015% | 0.95 | 242,716 | 231,334 | 184,303 | 183,955 | **0.76x** |
| u10 | uniform | dataset | 10.015% | 0.99 | 175,308 | 174,258 | 184,258 | 183,955 | **1.05x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 264,447 | 246,729 | 184,761 | 178,820 | **0.70x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 252,475 | 246,729 | 184,761 | 178,820 | **0.73x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 173,009 | 193,112 | 184,761 | 178,820 | **1.07x** |
| u16b | uniform | dataset | 15.997% | 0.90 | 250,761 | - | 181,441 | 177,551 | **0.72x** |
| u16b | uniform | dataset | 15.997% | 0.95 | 250,761 | - | 181,441 | 177,551 | **0.72x** |
| u16b | uniform | dataset | 15.997% | 0.99 | 170,672 | - | 178,597 | 177,551 | **1.05x** |
| u25 | uniform | dataset | 24.992% | 0.90 | - | - | - | - | - |
| u25 | uniform | dataset | 24.992% | 0.95 | - | - | - | - | - |
| u25 | uniform | dataset | 24.992% | 0.99 | - | - | - | - | - |
| u50 | uniform | dataset | 50.034% | 0.90 | 399,885 | 249,552 | 177,774 | 169,623 | **0.44x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 250,775 | 249,552 | 177,774 | 169,623 | **0.71x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 233,938 | 186,800 | 145,742 | 146,204 | **0.62x** |

## Two-Hop vs Score-All Summary (`b1`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c001 | clustered | dataset | 0.100% | 0.90 | 552 | <0.90 (0.569) | 2,995 | 3,052 | **5.53x** |
| c001 | clustered | dataset | 0.100% | 0.95 | 447 | <0.95 (0.569) | 2,727 | 2,889 | **6.46x** |
| c001 | clustered | dataset | 0.100% | 0.99 | <0.99 (0.966) | <0.99 (0.569) | 2,727 | 2,889 | - |
| c01 | clustered | dataset | 1.000% | 0.90 | 1,881 | <0.90 (0.535) | 2,226 | 2,761 | **1.47x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,305 | <0.95 (0.535) | 2,226 | 2,565 | **1.97x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 449 | <0.99 (0.535) | <0.99 (0.988) | <0.99 (0.990) | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 3,182 | <0.90 (0.783) | 3,139 | 3,031 | **0.99x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 2,679 | <0.95 (0.783) | 1,673 | 2,817 | **1.05x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 1,908 | <0.99 (0.783) | 1,401 | 2,630 | **1.38x** |
| c16 | clustered | dataset | 16.000% | 0.90 | 3,504 | 3,371 | 3,150 | 3,040 | **0.90x** |
| c16 | clustered | dataset | 16.000% | 0.95 | 3,088 | <0.95 (0.931) | 3,150 | 3,040 | **1.02x** |
| c16 | clustered | dataset | 16.000% | 0.99 | 2,805 | <0.99 (0.931) | <0.99 (0.990) | 2,756 | **0.98x** |
| cn01 | clustered | near | 1.000% | 0.90 | 9,071 | 3,272 | 6,226 | 4,886 | **0.69x** |
| cn01 | clustered | near | 1.000% | 0.95 | 9,071 | 3,272 | 6,226 | 4,886 | **0.69x** |
| cn01 | clustered | near | 1.000% | 0.99 | 9,071 | 3,272 | 4,313 | 3,618 | **0.48x** |
| cn04 | clustered | near | 4.000% | 0.90 | 8,214 | 4,196 | 4,385 | 4,286 | **0.53x** |
| cn04 | clustered | near | 4.000% | 0.95 | 8,214 | 4,196 | 4,385 | 4,286 | **0.53x** |
| cn04 | clustered | near | 4.000% | 0.99 | 4,459 | 4,196 | 3,320 | 3,199 | **0.74x** |
| m04 | mixed | dataset | 4.001% | 0.90 | 4,133 | 3,726 | 3,412 | 3,345 | **0.83x** |
| m04 | mixed | dataset | 4.001% | 0.95 | 3,977 | 3,726 | 3,312 | 3,345 | **0.84x** |
| m04 | mixed | dataset | 4.001% | 0.99 | 3,590 | 3,726 | 2,121 | 3,097 | **0.86x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 3,511 | 3,497 | 5,899 | - | **1.68x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 3,362 | 3,164 | 5,899 | - | **1.75x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 1,322 | 2,938 | 4,764 | - | **3.60x** |
| u005 | uniform | dataset | 0.497% | 0.90 | 3,816 | 3,887 | 3,525 | - | **0.92x** |
| u005 | uniform | dataset | 0.497% | 0.95 | 3,643 | 3,505 | 2,482 | - | **0.68x** |
| u005 | uniform | dataset | 0.497% | 0.99 | 3,312 | 3,220 | <0.99 (0.988) | - | - |
| u01 | uniform | dataset | 1.002% | 0.90 | 3,988 | 4,013 | 3,598 | 3,291 | **0.90x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 3,843 | 3,920 | 3,496 | 3,291 | **0.91x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 3,471 | 3,454 | 2,550 | 3,195 | **0.92x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 4,338 | 4,312 | 3,412 | 3,424 | **0.79x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 4,338 | 4,297 | 3,412 | 3,424 | **0.79x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 3,604 | 3,879 | 3,335 | 3,346 | **0.93x** |
| u08 | uniform | dataset | 7.999% | 0.90 | 4,465 | 4,327 | 3,222 | 3,218 | **0.72x** |
| u08 | uniform | dataset | 7.999% | 0.95 | 4,273 | 3,973 | 3,222 | 3,218 | **0.75x** |
| u08 | uniform | dataset | 7.999% | 0.99 | 3,769 | 3,551 | 3,222 | 3,218 | **0.85x** |
| u10 | uniform | dataset | 10.015% | 0.90 | 4,417 | 4,363 | 3,331 | 3,152 | **0.75x** |
| u10 | uniform | dataset | 10.015% | 0.95 | 4,259 | 4,131 | 3,155 | 3,152 | **0.74x** |
| u10 | uniform | dataset | 10.015% | 0.99 | 3,751 | 3,656 | 3,155 | 3,152 | **0.84x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 4,564 | 4,434 | 3,167 | 3,051 | **0.69x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 4,528 | 4,434 | 3,167 | 3,051 | **0.70x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 3,743 | 4,078 | 3,167 | 3,051 | **0.85x** |
| u25 | uniform | dataset | 24.992% | 0.90 | - | - | - | - | - |
| u25 | uniform | dataset | 24.992% | 0.95 | - | - | - | - | - |
| u25 | uniform | dataset | 24.992% | 0.99 | - | - | - | - | - |
| u50 | uniform | dataset | 50.034% | 0.90 | 6,777 | 4,457 | 3,075 | 2,925 | **0.45x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 4,481 | 4,457 | 3,075 | 2,925 | **0.69x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 4,220 | 3,907 | 2,923 | 2,788 | **0.69x** |

## Two-Hop vs Score-All Summary (`b8`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 2,486 | <0.90 (0.538) | 19,240 | 21,626 | **8.70x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,569 | <0.95 (0.538) | 3,636 | 19,116 | **12.18x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 582 | <0.99 (0.538) | 3,636 | 8,309 | **14.29x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 11,364 | <0.90 (0.789) | 22,781 | 22,028 | **2.00x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 6,738 | <0.95 (0.789) | 11,131 | 21,320 | **3.16x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 2,933 | <0.99 (0.789) | <0.99 (0.989) | 19,629 | **6.69x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 22,559 | 21,154 | 18,597 | - | **0.82x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 20,779 | 18,537 | 15,364 | - | **0.74x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 8,636 | 11,050 | 10,143 | - | **1.17x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 29,283 | 29,278 | 26,745 | 24,489 | **0.91x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 27,875 | 28,999 | 26,745 | 24,489 | **0.96x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 25,192 | 25,117 | 17,529 | 24,155 | **0.96x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 31,731 | 30,229 | 25,364 | 25,496 | **0.80x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 31,731 | 30,229 | 25,364 | 25,496 | **0.80x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 26,021 | 26,755 | 25,014 | 25,066 | **0.96x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 34,571 | 31,739 | 23,316 | 22,489 | **0.67x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 32,671 | 31,739 | 23,316 | 22,489 | **0.71x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 26,889 | 29,749 | 23,316 | 22,489 | **0.87x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 51,954 | 32,615 | 22,709 | 21,616 | **0.44x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 32,651 | 32,615 | 22,709 | 21,616 | **0.70x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 30,799 | 27,424 | 21,778 | 20,810 | **0.71x** |

## Two-Hop vs Score-All Summary (`b1x8`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 3,072 | <0.90 (0.534) | 17,333 | 20,718 | **6.74x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,669 | <0.95 (0.534) | 14,849 | 14,863 | **8.91x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 630 | <0.99 (0.534) | <0.99 (0.988) | <0.99 (0.989) | - |
| c04 | clustered | dataset | 4.000% | 0.90 | 8,329 | <0.90 (0.785) | 22,683 | 21,853 | **2.72x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 6,376 | <0.95 (0.785) | 13,584 | 21,352 | **3.35x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 2,929 | <0.99 (0.785) | 9,314 | 15,545 | **5.31x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 17,536 | 16,268 | 14,295 | - | **0.82x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 14,784 | 13,515 | 11,078 | - | **0.75x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 6,273 | 8,150 | 8,601 | - | **1.37x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 27,757 | 27,789 | 25,666 | 22,960 | **0.92x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 25,747 | 24,713 | 25,666 | 22,960 | **1.00x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 19,594 | 20,418 | 18,030 | 22,807 | **1.16x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 29,598 | 25,660 | 24,032 | 23,740 | **0.81x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 29,559 | 25,567 | 24,032 | 23,740 | **0.81x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 20,653 | 21,820 | 20,022 | 23,740 | **1.15x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 33,607 | 29,868 | 22,818 | 18,189 | **0.68x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 30,641 | 29,868 | 22,818 | 18,189 | **0.74x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 26,385 | 28,452 | 22,818 | 18,189 | **0.86x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 47,021 | 30,071 | 22,006 | 20,646 | **0.47x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 30,394 | 30,071 | 22,006 | 20,646 | **0.72x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 29,450 | 27,314 | 21,412 | 20,220 | **0.73x** |

## Two-Hop vs Score-All Summary (`b1024`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 2,737 | <0.90 (0.539) | 87,026 | 113,114 | **41.32x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,681 | <0.95 (0.539) | 46,313 | 46,599 | **27.71x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 612 | <0.99 (0.539) | <0.99 (0.989) | 9,475 | **15.48x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 16,525 | <0.90 (0.790) | 477,138 | 428,217 | **28.87x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 8,318 | <0.95 (0.790) | 184,397 | 176,169 | **22.17x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 3,280 | <0.99 (0.790) | <0.99 (0.990) | 43,408 | **13.23x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 52,273 | 11,935 | 22,413 | - | **0.43x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 40,920 | 11,935 | 17,626 | - | **0.43x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 23,018 | 11,935 | 13,692 | - | **0.59x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 312,571 | <0.90 (0.488) | 887,531 | 1,097,513 | **3.51x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 250,537 | <0.95 (0.488) | 382,285 | 618,553 | **2.47x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 100,662 | <0.99 (0.488) | 132,416 | 330,720 | **3.29x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 946,855 | 451,623 | 1,353,198 | 1,271,161 | **1.43x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 735,681 | <0.95 (0.937) | 981,755 | 701,182 | **1.33x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 259,393 | <0.99 (0.937) | 444,247 | 388,446 | **1.71x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 2,323,988 | 940,386 | 2,004,357 | 1,946,722 | **0.86x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 1,272,572 | 459,770 | 1,156,930 | 1,055,836 | **0.91x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 373,071 | 186,478 | 667,993 | 602,909 | **1.79x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 3,388,978 | 1,931,779 | 760,442 | 746,073 | **0.22x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 1,453,131 | 1,018,394 | 760,442 | 746,073 | **0.52x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 726,852 | 193,042 | 314,363 | 284,617 | **0.43x** |

## Two-Hop vs Score-All Summary (`b1024x8`)

| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |
|---|---|---|---|---|---|---|---|---|---|
| c01 | clustered | dataset | 1.000% | 0.90 | 2,737 | <0.90 (0.539) | 87,026 | 113,114 | **41.32x** |
| c01 | clustered | dataset | 1.000% | 0.95 | 1,681 | <0.95 (0.539) | 46,313 | 46,599 | **27.71x** |
| c01 | clustered | dataset | 1.000% | 0.99 | 612 | <0.99 (0.539) | <0.99 (0.989) | 9,475 | **15.48x** |
| c04 | clustered | dataset | 4.000% | 0.90 | 16,564 | <0.90 (0.791) | 507,469 | 463,563 | **30.64x** |
| c04 | clustered | dataset | 4.000% | 0.95 | 9,899 | <0.95 (0.791) | 207,616 | 181,009 | **20.97x** |
| c04 | clustered | dataset | 4.000% | 0.99 | 4,053 | <0.99 (0.791) | <0.99 (0.990) | 43,840 | **10.82x** |
| u001 | uniform | dataset | 0.102% | 0.90 | 52,273 | 11,935 | 22,413 | - | **0.43x** |
| u001 | uniform | dataset | 0.102% | 0.95 | 40,920 | 11,935 | 17,626 | - | **0.43x** |
| u001 | uniform | dataset | 0.102% | 0.99 | 23,018 | 11,935 | 13,692 | - | **0.59x** |
| u01 | uniform | dataset | 1.002% | 0.90 | 326,528 | <0.90 (0.488) | 932,616 | 1,169,189 | **3.58x** |
| u01 | uniform | dataset | 1.002% | 0.95 | 260,473 | <0.95 (0.488) | 391,406 | 652,480 | **2.50x** |
| u01 | uniform | dataset | 1.002% | 0.99 | 111,587 | <0.99 (0.488) | 138,625 | 350,110 | **3.14x** |
| u04 | uniform | dataset | 3.990% | 0.90 | 1,089,260 | 591,934 | 1,512,506 | 1,654,879 | **1.52x** |
| u04 | uniform | dataset | 3.990% | 0.95 | 816,628 | <0.95 (0.937) | 1,075,849 | 749,205 | **1.32x** |
| u04 | uniform | dataset | 3.990% | 0.99 | 276,762 | <0.99 (0.937) | 466,784 | 405,822 | **1.69x** |
| u16 | uniform | dataset | 15.989% | 0.90 | 3,041,677 | 1,215,517 | 2,652,486 | 2,585,793 | **0.87x** |
| u16 | uniform | dataset | 15.989% | 0.95 | 1,445,822 | 648,951 | 1,287,284 | 1,143,963 | **0.89x** |
| u16 | uniform | dataset | 15.989% | 0.99 | 396,013 | 226,951 | 717,128 | 639,646 | **1.81x** |
| u50 | uniform | dataset | 50.034% | 0.90 | 3,859,208 | 2,190,185 | 1,407,468 | 1,382,172 | **0.36x** |
| u50 | uniform | dataset | 50.034% | 0.95 | 1,707,210 | 1,281,603 | 1,407,468 | 1,382,172 | **0.82x** |
| u50 | uniform | dataset | 50.034% | 0.99 | 803,977 | 235,333 | 331,286 | 299,103 | **0.41x** |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64x8`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 0.1% | 0.53x | 113.86x | 17,479 | 76,481 | 32,711 | 672 |
| 1% | 1.61x | 27.39x | 340,573 | 46,496 | 212,034 | 1,697 |
| 4% | 1.30x | 19.38x | 572,751 | 175,592 | 441,618 | 9,061 |
| 16% | 0.73x | 6.81x | 537,483 | 331,659 | 731,454 | 48,735 |

## Uniform vs Clustered vs Mixed Side-by-Side (`b64`, recall >= 0.95)

| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |
|---|---|---|---|---|---|---|
| 0.1% | 0.53x | 105.57x | 17,479 | 63,986 | 32,711 | 606 |
| 1% | 1.13x | 23.69x | 191,863 | 39,496 | 169,134 | 1,667 |
| 4% | 0.83x | 14.21x | 199,175 | 114,994 | 240,061 | 8,093 |
| 16% | 0.73x | 4.46x | 184,761 | 181,817 | 252,475 | 40,803 |

## `auto` Mode Resolution Summary

| Filter | Shape | Pass % | Resolved Modes | Mean Overhead vs Explicit (%) |
|---|---|---|---|---|
| c001 | clustered | 0.100% | PASSING_TWO_HOP:281 | +7.1% |
| c01 | clustered | 1.000% | PASSING_TWO_HOP:410 | -6.5% |
| c04 | clustered | 4.000% | PASSING_TWO_HOP:427 | -9.3% |
| c16 | clustered | 16.000% | PASSING_TWO_HOP:249, indistinguishable:4 | -1.4% |
| cn01 | clustered | 1.000% | PASSING_TWO_HOP:168, indistinguishable:52, SCORE_ALL:1 | -12.3% |
| cn04 | clustered | 4.000% | PASSING_TWO_HOP:168, indistinguishable:85, SCORE_ALL:2 | +5.4% |
| m04 | mixed | 4.001% | PASSING_TWO_HOP:265, indistinguishable:39 | -2.3% |
| u001 | uniform | 0.102% | SCORE_ALL:290, indistinguishable:1 | +3.8% |
| u005 | uniform | 0.497% | SCORE_ALL:149 | -12.7% |
| u01 | uniform | 1.002% | SCORE_ALL:60, indistinguishable:5 | +11.9% |
| u04 | uniform | 3.990% | SCORE_ALL:40, indistinguishable:2 | +7.9% |
| u08 | uniform | 7.999% | SCORE_ALL:171, indistinguishable:23 | -0.8% |
| u10 | uniform | 10.015% | SCORE_ALL:172, indistinguishable:25 | -13.1% |
| u16 | uniform | 15.989% | SCORE_ALL:343, indistinguishable:26 | +8.8% |
| u25 | uniform | 24.992% | unmatched | - |
| u50 | uniform | 50.034% | PASSING_TWO_HOP:150, indistinguishable:41 | -14.6% |
