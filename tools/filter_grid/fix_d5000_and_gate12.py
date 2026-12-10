# SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import json, subprocess, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/w/tools/filter_grid")
from run_grid import inject_primers, write_yaml_and_symlink, run_cuvs_bench_case
from cuvs_bench.generate_filters.__main__ import write_u32bin

def write_ibin(path: Path, arr: np.ndarray):
    arr = np.asarray(arr, dtype=np.int32)
    with open(path, "wb") as f:
        np.array([arr.shape[0], arr.shape[1]], dtype=np.uint32).tofile(f)
        arr.tofile(f)

def write_f16bin(path: Path, arr: np.ndarray):
    arr = np.asarray(arr, dtype=np.float16)
    with open(path, "wb") as f:
        np.array([arr.shape[0], arr.shape[1]], dtype=np.uint32).tofile(f)
        arr.tofile(f)

data_root = Path("/w/data")
idx_src = data_root / "synth46M-f16p72" / "index" / "shard0_d32"
run_dir = Path("/w/runs/stage3_synth46M")
cfg_dir = run_dir / "cfg"
cfg_dir.mkdir(parents=True, exist_ok=True)
fork_exe = "/w/build/bench/ann"

# 1. Create d5000/truth-k10.ibin from truth-k1000.i64
d5000_dir = data_root / "synth46M-f16p72" / "fsbench" / "d5000"
d5000_raw = np.fromfile("/fsdata/synth/filters/d5000/truth-k1000.i64", dtype=np.int64).reshape(256, 1000)
d5000_k10 = d5000_raw[:, :10].astype(np.int32)
write_ibin(d5000_dir / "truth-k10.ibin", d5000_k10)
print("Wrote d5000/truth-k10.ibin:", d5000_k10.shape, "neg rows:", int((d5000_k10 < 0).any(axis=1).sum()))

# Run Stage 3 d5000
itopks_pq = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
ds_entry = {
    "name": "synth46M-s3-d5000",
    "base_file": "synth46M-f16p72/base.f16bin",
    "query_file": "synth46M-f16p72/fsbench/queries_256.f16bin",
    "filter_file": str(d5000_dir / "filters.u32bin"),
    "query_filter_file": str(d5000_dir / "query_filter.u32bin"),
    "groundtruth_neighbors_file": str(d5000_dir / "truth-k10.ibin"),
    "groundtruth_filtered": True,
    "distance": "euclidean",
    "dtype": "half",
    "dims": 72,
}
out_dir = run_dir / "synth46M-s3-d5000_shard0_d32"
out_dir.mkdir(parents=True, exist_ok=True)
sa_known = [{"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": "known", "itopk": it, "label": "scoreall"} for it in itopks_pq]
sa_stock = [{"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": 0.0, "itopk": it, "label": "scoreall_stock"} for it in itopks_pq]
th_0 = [{"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 0.0, "itopk": it, "label": "twohop"} for it in itopks_pq]
th_st = [{"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 4.0, "itopk": it, "label": "twohop_stones"} for it in itopks_pq]
sa_fixed = [{"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": 0.98, "itopk": it, "label": "scoreall"} for it in [32, 64, 128, 256, 512, 1024]]
groups = {
    "s3_b1_sa": [{k: [v] for k, v in p.items()} for p in inject_primers(sa_known + sa_stock)],
    "s3_th": [{k: [v] for k, v in p.items()} for p in inject_primers(th_0 + th_st)],
    "s3_sa_fixed": [{k: [v] for k, v in p.items()} for p in inject_primers(sa_fixed)],
}
ds_yaml, algo_yaml = write_yaml_and_symlink(
    data_root, "synth46M-f16p72", ds_entry, idx_src, "shard0_d32", 32, 64, groups, cfg_dir
)
for grp in ("s3_b1_sa", "s3_th"):
    jout = out_dir / f"cuvs_cagra,{grp},k10,bs1,t1,s3_b1,rep0.json"
    run_cuvs_bench_case(data_root, ds_entry["name"], ds_yaml, algo_yaml, grp, 1, "latency", 1, "256x", fork_exe, jout)
for grp in ("s3_th", "s3_sa_fixed"):
    for bs, mode, thr, mt in ((64, "latency", 1, "20x"), (64, "throughput", 8, "5x")):
        jout = out_dir / f"cuvs_cagra,{grp},k10,bs{bs},t{thr},s3_b{bs},rep0.json"
        run_cuvs_bench_case(data_root, ds_entry["name"], ds_yaml, algo_yaml, grp, bs, mode, thr, mt, fork_exe, jout)

# 2. Gate 12 fixed: 64-query shared filter0 on rand1 + per-query d5000 & rand1
r1_dir = data_root / "synth46M-f16p72" / "fsbench" / "rand1"
q256 = np.memmap(str(data_root / "synth46M-f16p72" / "fsbench" / "queries_256.f16bin"), mode="r", dtype=np.float16, offset=8, shape=(256, 72))
q64_path = data_root / "synth46M-f16p72" / "fsbench" / "queries_64.f16bin"
write_f16bin(q64_path, np.array(q256[:64], copy=True))
tb64 = np.memmap(str(r1_dir / "truth-k10-b64.ibin"), mode="r", dtype=np.int32, offset=8, shape=(256, 10))
tb64_64_path = r1_dir / "truth-k10-b64-64q.ibin"
write_ibin(tb64_64_path, np.array(tb64[:64], copy=True))

ds_g12 = {
    "name": "synth46M-g12-rand1f0-64q",
    "base_file": "synth46M-f16p72/base.f16bin",
    "query_file": str(q64_path),
    "filter_file": str(r1_dir / "filter0.u32bin"),
    "groundtruth_neighbors_file": str(tb64_64_path),
    "groundtruth_filtered": True,
    "distance": "euclidean",
    "dtype": "half",
    "dims": 72,
}
g12_out = run_dir / "gate12_crosscheck_v2"
g12_out.mkdir(parents=True, exist_ok=True)
g12_groups = {
    "g12_check": [{k: [v] for k, v in p.items()} for p in inject_primers([
        {"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": "known", "itopk": 64, "label": "g12_sa64"},
        {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 4.0, "itopk": 128, "label": "g12_th128"},
        {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 4.0, "itopk": 512, "label": "g12_th512"},
    ])]
}
ds_yaml, algo_yaml = write_yaml_and_symlink(data_root, "synth46M-f16p72", ds_g12, idx_src, "shard0_d32", 32, 64, g12_groups, cfg_dir)
run_cuvs_bench_case(data_root, ds_g12["name"], ds_yaml, algo_yaml, "g12_check", 64, "latency", 1, "2.0s", fork_exe, g12_out / "cuvs_cagra,g12_64q,k10,bs64,t1,g12,rep0.json")

# Also run fsbench on exact matching 64q shared filter0, plus per-query rand1 & d5000 (bs64 t1 & t8)
fsb_lines = []
for args in [
    ["--algo", "cagra", "--filter", "bitset", "--sharing", "batch-first", "--queries", "64", "--k", "10", "--batch", "64", "--threads", "1", "--reps", "50", "--itopk", "64", "--search-algo", "multi_cta", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "batch-first", "--queries", "64", "--k", "10", "--batch", "64", "--threads", "1", "--reps", "50", "--itopk", "128", "--stone-gate", "4", "--search-algo", "multi_cta", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "batch-first", "--queries", "64", "--k", "10", "--batch", "64", "--threads", "1", "--reps", "50", "--itopk", "512", "--stone-gate", "4", "--search-algo", "multi_cta", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "per-query", "--k", "10", "--batch", "64", "--threads", "1", "--reps", "50", "--itopk", "128", "--stone-gate", "4", "--search-algo", "multi_cta", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "per-query", "--k", "10", "--batch", "64", "--threads", "1", "--reps", "50", "--itopk", "512", "--stone-gate", "4", "--search-algo", "multi_cta", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "per-query", "--k", "10", "--batch", "64", "--threads", "8", "--reps", "50", "--itopk", "512", "--stone-gate", "4", "--search-algo", "multi_cta", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "per-query", "--k", "10", "--batch", "64", "--threads", "1", "--reps", "50", "--itopk", "512", "--stone-gate", "4", "--search-algo", "multi_cta", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/d5000"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "per-query", "--k", "10", "--batch", "64", "--threads", "8", "--reps", "50", "--itopk", "512", "--stone-gate", "4", "--search-algo", "multi_cta", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/d5000"],
]:
    p = subprocess.run(["/w/tools/fsbench", "search"] + args, capture_output=True, text=True, check=True)
    for line in p.stdout.strip().splitlines():
        fsb_lines.append(json.loads(line))
with open(g12_out / "fsbench_crosscheck.json", "w") as f:
    json.dump(fsb_lines, f, indent=2)
print("FIXED Gate 12 + d5000 COMPLETE")
