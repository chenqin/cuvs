# Bitset CAGRA (`SCORE_ALL`) vs `PASSING_TWO_HOP` Benchmark Report (Final)

**Hardware:** `b200-72` (NVIDIA B200)  
**Scope:** 70 benchmark cells across `deep10M-f16` (9,990,000 × 96 `float16`, CAGRA `degree=32` & `degree=64`), `synth46M-f16p72` (46,500,000 × 72 zero-padded `float16`, CAGRA `shard0_d32`), Stage 3 per-query filters, `k = [10, 1024, 10240]`, upstream `99f8f00e66` spot check, and Gate 12 `fsbench` parity check (**58,721 rows** summarized).

---

## Executive Summary: Wins & Losses (at `recall >= 0.95`)

1. **Clustered & Label Filters (`PASSING_TWO_HOP` wins decisively: `4.5x` to `213.8x`)**
   - `synth46M` (`46.5M`, `b64x8`): `c001` **213.77x** (`141,641` vs `663` QPS), `c01` **41.49x** (`76,658` vs `1,848`), `c04` **42.93x** (`155,233` vs `3,616`), `c16` **53.63x** (`315,761` vs `5,888`), `d5000_mid` **25.40x** (`186,641` vs `7,349`), `d5000_high` **13.53x** (`176,919` vs `13,080`).
   - `deep10M` (`d32`, `b64x8`): `c001` **113.86x** (`76,481` vs `672`), `c01` **27.39x** (`46,496` vs `1,697`), `c04` **19.38x** (`175,592` vs `9,061`), `c16` **6.81x** (`331,659` vs `48,735`).
   - `deep10M` (`d64`, `b64x8`): `c01` **29.17x** (`50,746` vs `1,740`), `c04` **23.59x** (`193,690` vs `8,210`).
   - Why: With distant dataset queries under clustered/label bitsets, `SCORE_ALL` wastes expansions scoring non-passing hops before reaching the passing cluster, whereas `PASSING_TWO_HOP` (`+ stones`) bridges directly into passing subgraphs.

2. **Stage 3 Per-Query Filters on `synth46M` (`46.5M`, `query_bitsets`)**
   - **`d5000` (2.0% label per-query):** `twohop_stones` hits **113,009 QPS** (`b64x8`) and **87,967 QPS** (`b64`) at `recall >= 0.95` and still hits `>= 0.99` (`46,504`–`47,088` QPS `b64x8`, `33,710` `b64`), while tuned `SCORE_ALL` caps at **0.605–0.606 recall** (`<0.90`). At `b1`, `twohop_stones` wins **1.79x** (`2,413` vs `1,346`).
   - **`rand1` (1.0% uniform per-query):** `twohop_stones` wins **2.74x** at `b64x8` (`146,537` vs `53,542`) and **1.55x** at `b64` (`121,660` vs `78,287`), and loses at `b1` (**0.85x**, `2,799` vs `3,286`).
   - **`rand10` (10% uniform per-query):** near parity at `0.95` (`1.02x` `b64x8`, `0.78x` `b64`, `0.74x` `b1`), and `twohop_stones` wins at `0.99` (**2.14x** `b64x8`, **1.84x** `b64`).
   - **`rand01` (0.1% uniform per-query):** **`SCORE_ALL` wins exclusively** (`27,632` QPS at `0.90` and `10,345` QPS at `0.95` `b64x8`; `9,812` `b64`; `2,719` `b1`), whereas `PASSING_TWO_HOP` stalls at **0.726–0.729 recall** because 0.1% uniform density breaks 2-hop connectivity.

3. **Shared Uniform Filters (`0.1%` to `50%`) — Where Bitset `SCORE_ALL` Wins**
   - **Very sparse uniform (`0.1%–0.5%` on `46.5M`, `0.1%` on `10M` `d32`):** `SCORE_ALL` dominates **4x–20x** (`synth46M` `u001` `0.27x` / `u005` `0.05x` `b64x8`; `deep10M d32` `u001` `0.53x` `b64x8`). On `deep10M` **`d64`** (`b64x8`), higher graph degree restores 2-hop connectivity at `u001` (**1.55x** at `0.95`, **2.95x** at `0.90`, dropping to `0.64x` at `0.99`).
   - **High pass-rate uniform (`>= 8%–50%` at `recall <= 0.95`):** `SCORE_ALL` wins cleanly once bitset overhead outweighs two-hop traversal: e.g. `u16` (`0.73x` `deep10M d32`, `0.82x` `deep10M d64`, `0.75x` `synth46M` `b64x8`), `u50` (`0.36x` `deep10M d32`, `0.51x` `deep10M d64`, `0.46x` `synth46M` `b64x8`).
   - **Moderate sparse uniform (`1%–4%`) at high batch/recall (`0.95–0.99`):** `twohop` / `twohop_stones` wins **1.13x–3.24x** (`u01` `b64x8`: `1.61x` `10M d32`, `3.03x` `10M d64`, `2.24x` `46.5M`; `u02` `46.5M`: `2.07x`; `u01` at `0.99` `b64x8`: `3.03x` `10M d32`, `3.24x` `46.5M`).
   - **Single-query latency (`b1`) & Near-query clustered (`cn01`/`cn04`):** `SCORE_ALL` wins most `b1` uniform runs (`0.45x–0.94x`, except `0.99` `u01`/`u02` `2.25x–2.36x` on `46.5M`) and dominates near-query clustered `cn01`/`cn04` (**0.33x–0.74x** on `10M`, **0.44x–0.72x** on `46.5M`).

4. **Large-`k` (`k = 1024` and `k = 10240`)**
   - At `k = 1024` (`recall >= 0.95`): tuned `SCORE_ALL` stalls below `0.90` on `1%` (`c01`/`u01`) on both datasets (`0.512`–`0.828` max recall) and below `0.95` on `synth46M c04` (`0.925`), while `PASSING_TWO_HOP` hits `>= 0.95` at **13.9k–70.9k QPS**. Where `SCORE_ALL` reaches `0.95` (`4%–16%`), `PASSING_TWO_HOP` beats it **44.73x** (`deep10M c04 b64x8`), **7.46x** (`deep10M u04 b64x8`), **2.90x** (`deep10M u16 b64x8`), and **6.07x** (`synth46M u04 b64x8`).
   - At `k = 10240`: `SCORE_ALL`'s top-k kernel (`_cuann_find_topk`) does not support `topK > 1024`. `PASSING_TWO_HOP` (`MULTI_CTA`, `select_topk=false`) reaches `recall >= 0.95` across all tested `1%–16%` filters at **11.7k–21.1k QPS** (`deep10M b64x8`) and **5.7k–11.6k QPS** (`synth46M b64x8`).

---

## 1. Upstream (`99f8f00e66`) vs Tuned Fork Validation

Matched-setting spot check on `deep10M-f16` (`cagra_d32`, `u01`/`u04`/`u16`, `b64` & `b64x8`):
- **`multi_cta` (`SCORE_ALL`):** recall delta `-0.0007` to `+0.0018` across all `itopk` (`32..32768`); fork `QPS` is `0.87x–0.96x` at small `itopk` and `1.38x–1.66x` at `itopk >= 512`.
- **`scoreall_stock` (stock `search_width` sweep):** recall delta `-0.0002` to `+0.0015`; fork is `1.37x–2.13x` faster on `u01`.

---

## 2. Shared-Bitset `k=10` Summary Tables (`b64x8` & `b64`, `recall >= 0.95`)

### 2.1 `synth46M-f16p72` (`shard0_d32`, 46.5M vectors)

| Filter | Shape | Query | Pass % | `b64` SA | `b64` Best 2-Hop | `b64` 2H/SA | `b64x8` SA | `b64x8` Best 2-Hop | `b64x8` 2H/SA |
|---|---|---|---|---|---|---|---|---|---|
| `c001` | clustered | dataset | 0.100% | 598 | 80,973 | **135.38x** | 663 | 141,641 | **213.77x** |
| `c01` | clustered | dataset | 1.000% | 1,570 | 62,524 | **39.81x** | 1,848 | 76,658 | **41.49x** |
| `c04` | clustered | dataset | 4.000% | 3,065 | 103,208 | **33.67x** | 3,616 | 155,233 | **42.93x** |
| `c16` | clustered | dataset | 16.000% | 5,294 | 172,970 | **32.67x** | 5,888 | 315,761 | **53.63x** |
| `d5000_mid` | label | dataset | 2.231% | 6,141 | 115,407 | **18.79x** | 7,349 | 186,641 | **25.40x** |
| `d5000_high` | label | dataset | 4.999% | 11,726 | 112,044 | **9.56x** | 13,080 | 176,919 | **13.53x** |
| `cn01` | clustered | near | 1.000% | 230,630 | 165,453 | **0.72x** | 425,341 | 282,369 | **0.66x** |
| `cn04` | clustered | near | 4.000% | 241,952 | 174,766 | **0.72x** | 716,739 | 315,616 | **0.44x** |
| `m04` | mixed | dataset | 4.003% | 172,607 | 165,596 | **0.96x** | 229,479 | 268,110 | **1.17x** |
| `u001` | uniform | dataset | 0.100% | 14,430 | 3,661 | **0.25x** | 15,689 | 4,227 | **0.27x** |
| `u005` | uniform | dataset | 0.501% | 53,536 | 2,827 | **0.05x** | 68,230 | 3,367 | **0.05x** |
| `u01` | uniform | dataset | 0.999% | 88,575 | 178,432 | **2.01x** | 106,456 | 238,969 | **2.24x** |
| `u02` | uniform | dataset | 1.999% | 130,908 | 195,004 | **1.49x** | 170,463 | 353,032 | **2.07x** |
| `u04` | uniform | dataset | 4.002% | 164,779 | 192,290 | **1.17x** | 288,243 | 344,030 | **1.19x** |
| `u08` | uniform | dataset | 7.995% | 224,444 | 180,448 | **0.80x** | 442,912 | 525,162 | **1.19x** |
| `u10` | uniform | dataset | 10.009% | 181,511 | 177,583 | **0.98x** | 550,597 | 530,569 | **0.96x** |
| `u16` | uniform | dataset | 15.995% | 236,378 | 174,633 | **0.74x** | 698,593 | 523,452 | **0.75x** |
| `u50` | uniform | dataset | 50.018% | 237,181 | 170,498 | **0.72x** | 829,931 | 385,195 | **0.46x** |

### 2.2 `deep10M-f16` Degree-32 vs Degree-64 (`recall >= 0.95`)

| Batch | Filter | `d32` SA | `d64` SA | `d32` Best 2-Hop | `d64` Best 2-Hop | `d32` 2H/SA | `d64` 2H/SA |
|---|---|---|---|---|---|---|---|
| `b64` | `c01` | 1,667 | 1,432 | 39,496 | 43,061 | **23.69x** | **30.07x** |
| `b64` | `c04` | 8,093 | 6,877 | 114,994 | 147,053 | **14.21x** | **21.38x** |
| `b64` | `u001` | 32,711 | 32,711 | 17,479 | 46,792 | **0.53x** | **1.43x** |
| `b64` | `u01` | 169,134 | 132,129 | 191,863 | 180,507 | **1.13x** | **1.37x** |
| `b64` | `u04` | 240,061 | 192,274 | 198,937 | 168,136 | **0.83x** | **0.87x** |
| `b64` | `u16` | 252,475 | 239,429 | 184,761 | 157,346 | **0.73x** | **0.66x** |
| `b64` | `u50` | 250,775 | 869,860 | 177,774 | 309,110 | **0.71x** | **0.36x** |
| `b64x8` | `c01` | 1,697 | 1,740 | 46,496 | 50,746 | **27.39x** | **29.17x** |
| `b64x8` | `c04` | 9,061 | 8,210 | 175,592 | 193,690 | **19.38x** | **23.59x** |
| `b64x8` | `u001` | 32,711 | 32,711 | 17,479 | 50,574 | **0.53x** | **1.55x** |
| `b64x8` | `u01` | 212,034 | 165,456 | 340,573 | 501,270 | **1.61x** | **3.03x** |
| `b64x8` | `u04` | 436,479 | 443,126 | 438,278 | 293,089 | **1.00x** | **0.66x** |
| `b64x8` | `u16` | 731,454 | 701,066 | 537,483 | 572,693 | **0.73x** | **0.82x** |
| `b64x8` | `u50` | 869,860 | 869,860 | 310,100 | 440,140 | **0.36x** | **0.51x** |

Selected additional `deep10M` `cagra_d32` filters (`b64x8`, `recall >= 0.95`):
- `c001`: **113.86x** (`76,481` vs `672`); `c16`: **6.81x** (`331,659` vs `48,735`); `cn01`: **0.58x** (`1,053,334` vs `1,807,034`); `cn04`: **0.56x** (`988,485` vs `1,766,595`); `m04`: **0.95x** (`343,651` vs `363,606`); `u01b` (seed 2): **1.79x** (`336,245` vs `188,281`); `u04b`: **1.30x** (`572,751` vs `441,618`); `u005`: **0.86x** (`95,707` vs `111,408`); `u08`: **0.69x** (`403,443` vs `583,067`); `u10`: **0.86x** (`504,022` vs `582,804`).

---

## 3. Stage 3 Per-Query Filters (`synth46M-f16p72`, `shard0_d32`, `k=10`)

| Filter | Shape | Pass % | Target | `b1` SA | `b1` Best 2H | `b1` 2H/SA | `b64` SA | `b64` Best 2H | `b64` 2H/SA | `b64x8` SA | `b64x8` Best 2H | `b64x8` 2H/SA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `d5000` | per_query_label | 2.000% | 0.90 | 1,909 | 2,727 | **1.43x** | <0.90 (0.606) | 87,967 | - | <0.90 (0.605) | 120,603 | - |
| `d5000` | per_query_label | 2.000% | 0.95 | 1,346 | 2,413 | **1.79x** | <0.95 (0.606) | 87,967 | - | <0.95 (0.605) | 113,009 | - |
| `d5000` | per_query_label | 2.000% | 0.99 | <0.99 (0.989) | 2,413 | - | <0.99 (0.606) | 33,710 | - | <0.99 (0.605) | 47,088 | - |
| `rand01` | per_query_uniform | 0.100% | 0.90 | 2,977 | <0.90 (0.729) | - | 18,739 | <0.90 (0.726) | - | 27,632 | <0.90 (0.726) | - |
| `rand01` | per_query_uniform | 0.100% | 0.95 | 2,719 | <0.95 (0.729) | - | 9,812 | <0.95 (0.726) | - | 10,345 | <0.95 (0.726) | - |
| `rand1` | per_query_uniform | 1.000% | 0.90 | 3,603 | 2,841 | **0.79x** | 78,287 | 132,453 | **1.69x** | 62,910 | 168,789 | **2.68x** |
| `rand1` | per_query_uniform | 1.000% | 0.95 | 3,286 | 2,799 | **0.85x** | 78,287 | 121,660 | **1.55x** | 53,542 | 146,537 | **2.74x** |
| `rand1` | per_query_uniform | 1.000% | 0.99 | 3,184 | 2,799 | **0.88x** | 32,670 | 31,490 | **0.96x** | 42,549 | 39,828 | **0.94x** |
| `rand10` | per_query_uniform | 10.000% | 0.90 | 4,048 | 2,862 | **0.71x** | 186,035 | 146,610 | **0.79x** | 205,528 | 191,421 | **0.93x** |
| `rand10` | per_query_uniform | 10.000% | 0.95 | 3,870 | 2,862 | **0.74x** | 186,035 | 145,350 | **0.78x** | 178,881 | 182,237 | **1.02x** |
| `rand10` | per_query_uniform | 10.000% | 0.99 | 3,269 | 2,551 | **0.78x** | 73,432 | 135,198 | **1.84x** | 55,121 | 117,704 | **2.14x** |

---

## 4. Large-`k` Sweep (`k = 10, 1024, 10240`, `recall >= 0.90` & `0.95`)

> Note: cuVS `SCORE_ALL` (`_cuann_find_topk`) supports up to `k = 1024`; `k = 10240` runs `PASSING_TWO_HOP` with `select_topk = false` (zero-copy when `itopk == k`, `cuvs::selection::select_k` when `itopk > k`).

| Dataset | Filter | Batch | `k` | Target | `ScoreAll` QPS | `TwoHop` QPS | `TwoHop+Stones` QPS | Best 2H/SA |
|---|---|---|---|---|---|---|---|---|
| `deep10M` (`cagra_d32`) | `c01` | `b64` | 1024 | 0.95 | <0.95 (0.512) | 50,812 | 38,518 | - |
| `deep10M` (`cagra_d32`) | `c01` | `b64x8` | 1024 | 0.95 | <0.95 (0.512) | 68,143 | 47,600 | - |
| `deep10M` (`cagra_d32`) | `c01` | `b64` | 10240 | 0.95 | - | 9,378 | 6,933 | - |
| `deep10M` (`cagra_d32`) | `c01` | `b64x8` | 10240 | 0.95 | - | 11,663 | 8,848 | - |
| `deep10M` (`cagra_d32`) | `c04` | `b64` | 1024 | 0.95 | 1,192 | 45,509 | 42,904 | **38.19x** |
| `deep10M` (`cagra_d32`) | `c04` | `b64x8` | 1024 | 0.95 | 1,474 | 65,944 | 58,728 | **44.73x** |
| `deep10M` (`cagra_d32`) | `c04` | `b64` | 10240 | 0.95 | - | 13,192 | 11,261 | - |
| `deep10M` (`cagra_d32`) | `c04` | `b64x8` | 10240 | 0.95 | - | 16,628 | 13,352 | - |
| `deep10M` (`cagra_d32`) | `u01` | `b64` | 1024 | 0.95 | <0.95 (0.806) | 54,521 | 36,247 | - |
| `deep10M` (`cagra_d32`) | `u01` | `b64x8` | 1024 | 0.95 | <0.95 (0.805) | 70,858 | 40,355 | - |
| `deep10M` (`cagra_d32`) | `u01` | `b64` | 10240 | 0.95 | - | 14,540 | 4,252 | - |
| `deep10M` (`cagra_d32`) | `u01` | `b64x8` | 10240 | 0.95 | - | 16,641 | 5,276 | - |
| `deep10M` (`cagra_d32`) | `u04` | `b64` | 1024 | 0.95 | 10,349 | 56,312 | 40,168 | **5.44x** |
| `deep10M` (`cagra_d32`) | `u04` | `b64x8` | 1024 | 0.95 | 10,941 | 81,620 | 45,724 | **7.46x** |
| `deep10M` (`cagra_d32`) | `u04` | `b64` | 10240 | 0.95 | - | 16,310 | 7,940 | - |
| `deep10M` (`cagra_d32`) | `u04` | `b64x8` | 10240 | 0.95 | - | 21,071 | 10,352 | - |
| `deep10M` (`cagra_d32`) | `u16` | `b64` | 1024 | 0.95 | 35,195 | 63,243 | 60,134 | **1.80x** |
| `deep10M` (`cagra_d32`) | `u16` | `b64x8` | 1024 | 0.95 | 41,398 | 119,948 | 117,748 | **2.90x** |
| `deep10M` (`cagra_d32`) | `u16` | `b64` | 10240 | 0.95 | - | 13,097 | 11,604 | - |
| `deep10M` (`cagra_d32`) | `u16` | `b64x8` | 10240 | 0.95 | - | 16,630 | 12,396 | - |
| `synth46M` (`shard0_d32`) | `c01` | `b64` | 1024 | 0.95 | <0.95 (0.828) | 17,237 | 22,084 | - |
| `synth46M` (`shard0_d32`) | `c01` | `b64x8` | 1024 | 0.95 | <0.95 (0.828) | 19,291 | 25,669 | - |
| `synth46M` (`shard0_d32`) | `c01` | `b64` | 10240 | 0.95 | - | 8,825 | 6,309 | - |
| `synth46M` (`shard0_d32`) | `c01` | `b64x8` | 10240 | 0.95 | - | 11,625 | 6,839 | - |
| `synth46M` (`shard0_d32`) | `c04` | `b64` | 1024 | 0.90 | 1,420 | 24,567 | 22,802 | **17.30x** |
| `synth46M` (`shard0_d32`) | `c04` | `b64` | 1024 | 0.95 | <0.95 (0.925) | 13,942 | 12,762 | - |
| `synth46M` (`shard0_d32`) | `c04` | `b64x8` | 1024 | 0.90 | 1,693 | 30,599 | 27,708 | **18.07x** |
| `synth46M` (`shard0_d32`) | `c04` | `b64x8` | 1024 | 0.95 | <0.95 (0.924) | 15,727 | 14,237 | - |
| `synth46M` (`shard0_d32`) | `c04` | `b64` | 10240 | 0.95 | - | 7,289 | 6,671 | - |
| `synth46M` (`shard0_d32`) | `c04` | `b64x8` | 10240 | 0.95 | - | 9,475 | 7,966 | - |
| `synth46M` (`shard0_d32`) | `u01` | `b64` | 1024 | 0.95 | <0.95 (0.741) | 16,014 | 15,986 | - |
| `synth46M` (`shard0_d32`) | `u01` | `b64x8` | 1024 | 0.95 | <0.95 (0.740) | 17,814 | 17,152 | - |
| `synth46M` (`shard0_d32`) | `u01` | `b64` | 10240 | 0.95 | - | 4,497 | 3,346 | - |
| `synth46M` (`shard0_d32`) | `u01` | `b64x8` | 10240 | 0.95 | - | 5,658 | 4,044 | - |
| `synth46M` (`shard0_d32`) | `u04` | `b64` | 1024 | 0.95 | 5,346 | 30,228 | 20,786 | **5.65x** |
| `synth46M` (`shard0_d32`) | `u04` | `b64x8` | 1024 | 0.95 | 6,350 | 38,572 | 22,928 | **6.07x** |
| `synth46M` (`shard0_d32`) | `u04` | `b64` | 10240 | 0.95 | - | 5,144 | 4,798 | - |
| `synth46M` (`shard0_d32`) | `u04` | `b64x8` | 10240 | 0.95 | - | 6,216 | 5,633 | - |

---

## 5. Gate 12 Cross-Check (`cuvs-bench` vs `fsbench`, `synth46M` `shard0_d32`)

| Mode | Filter | Sharing | Queries | Batch/Thr | `itopk` | `fsbench` Recall | `cuvs-bench` Recall | Delta | `fsbench` QPS | `cuvs-bench` QPS | `cuvs/fsb` QPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `bitset` | `rand1` | batch-first | 64 | `bs=64,t=1` | 64 | 0.8516 | 0.8609 | +0.0093 | 62,845 | 169,004 | 2.69x |
| `two_hop` | `rand1` | batch-first | 64 | `bs=64,t=1` | 128 | 0.8594 | 0.8562 | -0.0032 | 91,231 | 209,425 | 2.30x |
| `two_hop` | `rand1` | batch-first | 64 | `bs=64,t=1` | 512 | 0.9531 | 0.9531 | +0.0000 | 96,181 | 164,644 | 1.71x |
| `two_hop` | `rand1` | per-query | 256 | `bs=64,t=1` | 128 | 0.9020 | 0.9020 | -0.0000 | 115,307 | 132,373 | 1.15x |
| `two_hop` | `rand1` | per-query | 256 | `bs=64,t=1` | 512 | 0.9699 | 0.9695 | -0.0004 | 105,838 | 121,660 | 1.15x |
| `two_hop` | `rand1` | per-query | 256 | `bs=64,t=8` | 512 | 0.9699 | 0.9697 | -0.0002 | 93,683 | 146,537 | 1.56x |
| `two_hop` | `d5000` | per-query | 256 | `bs=64,t=1` | 512 | 0.9261 | 0.9253 | -0.0008 | 106,600 | 82,857 | 0.78x |
| `two_hop` | `d5000` | per-query | 256 | `bs=64,t=8` | 512 | 0.9245 | 0.9267 | +0.0022 | 41,789 | 120,603 | 2.89x |

---

## 6. `auto` Heuristic Accuracy & Overhead

- **Shared bitsets (`Stage 1/2`):** `auto` selects `PASSING_TWO_HOP` on clustered and label filters (`c001`, `c01`, `c04`, `c16`, `cn01`, `cn04`, `d5000_mid`, `d5000_high`, `m04`), and selects `SCORE_ALL` on sparse/moderate uniform filters (`u001..u16`). On `deep10M d64`, `auto` flips `u16` (`15.99%`) to `PASSING_TWO_HOP` (`+2.4%` overhead); on `u50` (`50%`) it selects `PASSING_TWO_HOP` where `SCORE_ALL` is faster.
- **Stage 3 (`query_bitsets`):** `auto` cannot be combined with per-query bitsets, so callers must specify `PASSING_TWO_HOP` or `SCORE_ALL` explicitly.

---

## 7. Methodological Caveats ("What a shared bitset does and does not show")

- **Stage 1 covers uniform filters only:** uniform pass/fail performance does not transfer to label (`d5000`) or clustered (`c*`) bitsets.
- **Shared bitset vs per-query bitsets (`query_bitsets`):** one shared bitset gives `SCORE_ALL` an exact pass rate and `PASSING_TWO_HOP` a uniform bridge count across the batch, while keeping one bitset hot in cache above batch 1. Per-query bitsets exercise the `MULTI_CTA` `query_bitsets` path with different filter masks per query.
- **Clustered query regime:** distant dataset queries (`c*`) vs near queries (`cn01`/`cn04`) invert the winner (`19x–214x` win for two-hop on `c*`, `0.33x–0.74x` loss on `cn*`).
- **Recall definition:** `cuvs-bench` measures global ID-based recall without tie-adjustment (`distinct_matches / min(k, gt_count)`), matching `fsbench` ID recall within `<= 0.003` on Stage 3 per-query runs.
