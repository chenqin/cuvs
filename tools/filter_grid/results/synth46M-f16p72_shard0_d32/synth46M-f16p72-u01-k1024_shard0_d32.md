# synth46M-f16p72 / u01 (`shard0_d32`, k=1024, run=`k_synth46M`)

- **Shape / Regime**: `uniform` / `dataset` (nominal pass=0.01, actual=0.00999, source=`file=filters/u01/filter.u32bin`)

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
| 0.90 | scoreall | not reached | - | 0.7150 +/- 0.0031 | 32768 | multi_cta | 0.815 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | 1,115 | 1,115 | 0.9839 +/- 0.0015 | 1024 | single_cta | 0.898 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 1,946 | 1,946 | 0.9873 +/- 0.0004 | 16384 | multi_cta | 0.514 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 1,469 | 1,469 | 0.9373 +/- 0.0020 | 4096 | multi_cta | 0.681 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | not reached | - | 0.7150 +/- 0.0031 | 32768 | multi_cta | 0.907 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall | not reached | - | 0.7150 +/- 0.0031 | 32768 | multi_cta | 0.815 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | 1,115 | 1,115 | 0.9839 +/- 0.0015 | 1024 | single_cta | 0.898 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 1,946 | 1,946 | 0.9873 +/- 0.0004 | 16384 | multi_cta | 0.514 | - | itopk=16384,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 1,447 | 1,460 | 0.9801 +/- 0.0010 | 8192 | multi_cta | 0.691 | - | itopk=8192,sw=1,it=0,rs=1,sg=4 |
| 0.95 | auto | not reached | - | 0.7150 +/- 0.0031 | 32768 | multi_cta | 0.907 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall | not reached | - | 0.7150 +/- 0.0031 | 32768 | multi_cta | 0.815 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.9878 +/- 0.0013 | 2048 | single_cta | 0.942 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 1,791 | 1,895 | 0.9956 +/- 0.0001 | 32768 | multi_cta | 0.558 | - | itopk=32768,sw=1,it=0,rs=2 |
| 0.99 | twohop_stones | 1,417 | 1,427 | 0.9957 +/- 0.0002 | 16384 | multi_cta | 0.706 | - | itopk=16384,sw=1,it=0,rs=2,sg=4 |
| 0.99 | auto | not reached | - | 0.7150 +/- 0.0031 | 32768 | multi_cta | 0.907 | - | itopk=32768,sw=1,it=64,rs=2 |

## Batch config: `b64` (batch=64, threads=1, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.7406 +/- 0.0009 | 32768 | multi_cta | 14.095 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | 1,814 | 1,814 | 0.9833 +/- 0.0006 | 102479 | multi_cta | 35.286 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 27,769 | 30,313 | 0.9140 +/- 0.0007 | 4096 | multi_cta | 2.305 | - | itopk=4096,sw=1,it=0,rs=2 |
| 0.90 | twohop_stones | 18,467 | 24,750 | 0.9343 +/- 0.0007 | 4096 | multi_cta | 3.466 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | not reached | - | 0.7406 +/- 0.0009 | 32768 | multi_cta | 14.140 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall | not reached | - | 0.7406 +/- 0.0009 | 32768 | multi_cta | 14.095 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | 1,814 | 1,814 | 0.9833 +/- 0.0006 | 102479 | multi_cta | 35.286 | - | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 16,014 | 18,987 | 0.9635 +/- 0.0003 | 8192 | multi_cta | 3.997 | - | itopk=8192,sw=1,it=0,rs=2 |
| 0.95 | twohop_stones | 15,986 | 16,017 | 0.9506 +/- 0.0005 | 4096 | multi_cta | 4.004 | - | itopk=4096,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | not reached | - | 0.7406 +/- 0.0009 | 32768 | multi_cta | 14.140 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall | not reached | - | 0.7406 +/- 0.0009 | 32768 | multi_cta | 14.095 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.9869 +/- 0.0005 | 204959 | multi_cta | 39.158 | - | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 4,578 | 6,918 | 0.9945 +/- 0.0001 | 32768 | multi_cta | 13.981 | - | itopk=32768,sw=1,it=0,rs=1 |
| 0.99 | twohop_stones | 4,928 | 6,590 | 0.9944 +/- 0.0001 | 16384 | multi_cta | 12.987 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.7406 +/- 0.0009 | 32768 | multi_cta | 14.140 | - | itopk=32768,sw=1,it=64,rs=2 |

## Batch config: `b64x8` (batch=64, threads=8, stage=finals)

| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |
|---|---|---|---|---|---|---|---|---|---|
| 0.90 | scoreall | not reached | - | 0.7404 +/- 0.0011 | 32768 | multi_cta | 109.535 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.90 | scoreall_stock | 2,159 | 2,159 | 0.9833 +/- 0.0007 | 102479 | multi_cta | 281.516 | noisy(10.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.90 | twohop | 33,688 | 38,324 | 0.9140 +/- 0.0009 | 4096 | multi_cta | 15.298 | - | itopk=4096,sw=1,it=64,rs=2 |
| 0.90 | twohop_stones | 20,024 | 27,196 | 0.9343 +/- 0.0008 | 4096 | multi_cta | 25.688 | - | itopk=4096,sw=1,it=0,rs=1,sg=4 |
| 0.90 | auto | not reached | - | 0.7401 +/- 0.0011 | 32768 | multi_cta | 110.068 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall | not reached | - | 0.7404 +/- 0.0011 | 32768 | multi_cta | 109.535 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.95 | scoreall_stock | 2,159 | 2,159 | 0.9833 +/- 0.0007 | 102479 | multi_cta | 281.516 | noisy(10.1%) | itopk=1024,sw=1,it=0,rs=1 |
| 0.95 | twohop | 17,814 | 21,373 | 0.9604 +/- 0.0005 | 8192 | multi_cta | 29.027 | - | itopk=8192,sw=1,it=0,rs=1 |
| 0.95 | twohop_stones | 17,152 | 17,215 | 0.9506 +/- 0.0006 | 4096 | multi_cta | 30.139 | - | itopk=4096,sw=1,it=64,rs=2,sg=4 |
| 0.95 | auto | not reached | - | 0.7401 +/- 0.0011 | 32768 | multi_cta | 110.068 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall | not reached | - | 0.7404 +/- 0.0011 | 32768 | multi_cta | 109.535 | - | itopk=32768,sw=1,it=64,rs=2 |
| 0.99 | scoreall_stock | not reached | - | 0.9869 +/- 0.0006 | 204959 | multi_cta | 312.406 | noisy(7.1%) | itopk=2048,sw=1,it=0,rs=1 |
| 0.99 | twohop | 4,717 | 7,191 | 0.9945 +/- 0.0001 | 32768 | multi_cta | 109.658 | - | itopk=32768,sw=1,it=64,rs=1 |
| 0.99 | twohop_stones | 5,070 | 6,863 | 0.9944 +/- 0.0001 | 16384 | multi_cta | 101.649 | - | itopk=16384,sw=1,it=0,rs=1,sg=4 |
| 0.99 | auto | not reached | - | 0.7401 +/- 0.0011 | 32768 | multi_cta | 110.068 | - | itopk=32768,sw=1,it=64,rs=2 |
