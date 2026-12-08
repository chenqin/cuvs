# synth46M-f16p72 / c01 (`shard0_d32`, k=1024, run=`k_synth46M`)

- **Shape / Regime**: `clustered` / `dataset` (nominal pass=0.01, actual=0.01000, source=`file=filters/c01/filter.u32bin`)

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
| 0.90 | scoreall | not reached | - | 0.8375 +/- 0.0094 | 131072 | multi_cta | 1.339 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.7916 +/- 0.0102 | 2048 | single_cta | 0.996 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,919 | 1,919 | 0.9954 +/- 0.0002 | 16384 | multi_cta | 0.521 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,524 | 1,524 | 0.9886 +/- 0.0005 | 8192 | multi_cta | 0.656 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.90 | auto | 1,794 | 1,794 | 0.9924 +/- 0.0005 | 16384 | multi_cta | 0.557 | - | itopk=16384,sw=1,it=64,rs=1 |
| 0.95 | scoreall | not reached | - | 0.8375 +/- 0.0094 | 131072 | multi_cta | 1.339 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7916 +/- 0.0102 | 2048 | single_cta | 0.996 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,919 | 1,919 | 0.9954 +/- 0.0002 | 16384 | multi_cta | 0.521 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,524 | 1,524 | 0.9886 +/- 0.0005 | 8192 | multi_cta | 0.656 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 1,794 | 1,794 | 0.9924 +/- 0.0005 | 16384 | multi_cta | 0.557 | - | itopk=16384,sw=1,it=64,rs=1 |
| 0.99 | scoreall | not reached | - | 0.8375 +/- 0.0094 | 131072 | multi_cta | 1.339 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7916 +/- 0.0102 | 2048 | single_cta | 0.996 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,919 | 1,919 | 0.9954 +/- 0.0002 | 16384 | multi_cta | 0.521 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,513 | 1,522 | 0.9956 +/- 0.0005 | 16384 | multi_cta | 0.661 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | 1,794 | 1,794 | 0.9924 +/- 0.0005 | 16384 | multi_cta | 0.557 | - | itopk=16384,sw=1,it=64,rs=1 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.8276 +/- 0.0033 | 131072 | multi_cta | 54.363 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.7854 +/- 0.0036 | 2048 | multi_cta | 39.108 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 30,097 | 35,505 | 0.9307 +/- 0.0007 | 4096 | multi_cta | 2.126 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 22,128 | 30,381 | 0.9308 +/- 0.0011 | 4096 | multi_cta | 2.892 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 29,794 | 30,200 | 0.9016 +/- 0.0012 | 4096 | multi_cta | 2.148 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | scoreall | not reached | - | 0.8276 +/- 0.0033 | 131072 | multi_cta | 54.363 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7854 +/- 0.0036 | 2048 | multi_cta | 39.108 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 17,237 | 21,951 | 0.9640 +/- 0.0006 | 8192 | multi_cta | 3.713 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 22,084 | 22,096 | 0.9574 +/- 0.0006 | 4096 | multi_cta | 2.898 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.95 | auto | 21,848 | 23,802 | 0.9574 +/- 0.0006 | 4096 | multi_cta | 2.929 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | scoreall | not reached | - | 0.8276 +/- 0.0033 | 131072 | multi_cta | 54.363 | - | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7854 +/- 0.0036 | 2048 | multi_cta | 39.108 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 9,226 | 10,738 | 0.9927 +/- 0.0001 | 16384 | multi_cta | 6.937 | - | itopk=16384,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 11,991 | 11,995 | 0.9911 +/- 0.0002 | 8192 | multi_cta | 5.337 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | 11,920 | 12,366 | 0.9911 +/- 0.0002 | 8192 | multi_cta | 5.369 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.8275 +/- 0.0042 | 131072 | multi_cta | 431.135 | noisy(17.9%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | not reached | - | 0.7853 +/- 0.0045 | 2048 | multi_cta | 309.982 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.90 | twohop | 37,576 | 38,381 | 0.9016 +/- 0.0015 | 4096 | multi_cta | 13.747 | - | itopk=4096,sw=1,it=64,rs=1 |
| 0.90 | twohop_stones | 26,640 | 41,377 | 0.9308 +/- 0.0015 | 4096 | multi_cta | 19.563 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | 37,548 | 38,511 | 0.9016 +/- 0.0015 | 4096 | multi_cta | 13.785 | - | itopk=4096,sw=1,it=0,rs=1 |
| 0.95 | scoreall | not reached | - | 0.8275 +/- 0.0042 | 131072 | multi_cta | 431.135 | noisy(17.9%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | not reached | - | 0.7853 +/- 0.0045 | 2048 | multi_cta | 309.982 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.95 | twohop | 19,291 | 26,554 | 0.9640 +/- 0.0008 | 8192 | multi_cta | 26.712 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 25,669 | 25,888 | 0.9575 +/- 0.0008 | 4096 | multi_cta | 20.039 | - | itopk=4096,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | 25,698 | 25,937 | 0.9574 +/- 0.0008 | 4096 | multi_cta | 20.111 | - | itopk=4096,sw=1,it=0,rs=2,sg=4 |
| 0.99 | scoreall | not reached | - | 0.8275 +/- 0.0042 | 131072 | multi_cta | 431.135 | noisy(17.9%) | itopk=131072,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.7853 +/- 0.0045 | 2048 | multi_cta | 309.982 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 9,723 | 11,469 | 0.9926 +/- 0.0002 | 16384 | multi_cta | 52.950 | - | itopk=16384,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 12,966 | 13,017 | 0.9912 +/- 0.0002 | 8192 | multi_cta | 39.746 | - | itopk=8192,sw=1,it=64,rs=2,sg=4 |
| 0.99 | auto | 13,042 | 13,574 | 0.9911 +/- 0.0002 | 8192 | multi_cta | 39.602 | - | itopk=8192,sw=1,it=0,rs=2,sg=4 |
