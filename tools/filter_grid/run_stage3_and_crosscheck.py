# SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import json, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/w/tools/filter_grid")
from run_grid import inject_primers, write_yaml_and_symlink, run_cuvs_bench_case

data_root = Path("/w/data")
idx_src = data_root / "synth46M-f16p72" / "index" / "shard0_d32"
run_dir = Path("/w/runs/stage3_synth46M")
cfg_dir = run_dir / "cfg"
cfg_dir.mkdir(parents=True, exist_ok=True)
fork_exe = "/w/build/bench/ann"

# Stage 3 per-query runs on d5000, rand01, rand1, rand10
itopks_pq = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
for fset, default_rate in (("d5000", 0.98), ("rand01", 0.999), ("rand1", 0.99), ("rand10", 0.90)):
    fdir = data_root / "synth46M-f16p72" / "fsbench" / fset
    ds_entry = {
        "name": f"synth46M-s3-{fset}",
        "base_file": "synth46M-f16p72/base.f16bin",
        "query_file": "synth46M-f16p72/fsbench/queries_256.f16bin",
        "filter_file": str(fdir / "filters.u32bin"),
        "query_filter_file": str(fdir / "query_filter.u32bin"),
        "groundtruth_neighbors_file": str(fdir / "truth-k10.ibin"),
        "groundtruth_filtered": True,
        "distance": "euclidean",
        "dtype": "half",
        "dims": 72,
    }
    out_dir = run_dir / f"synth46M-s3-{fset}_shard0_d32"
    out_dir.mkdir(parents=True, exist_ok=True)

    # b1 arms (all 3: scoreall known, scoreall rate=0, twohop, twohop_stones)
    sa_known = [{"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": "known", "itopk": it, "label": "scoreall"} for it in itopks_pq]
    sa_stock = [{"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": 0.0, "itopk": it, "label": "scoreall_stock"} for it in itopks_pq]
    th_0 = [{"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 0.0, "itopk": it, "label": "twohop"} for it in itopks_pq]
    th_st = [{"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 4.0, "itopk": it, "label": "twohop_stones"} for it in itopks_pq]
    sa_fixed = [{"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": default_rate, "itopk": it, "label": "scoreall"} for it in [32, 64, 128, 256, 512, 1024]]

    groups = {
        "s3_b1_sa": [{k: [v] for k, v in p.items()} for p in inject_primers(sa_known + sa_stock)],
        "s3_th": [{k: [v] for k, v in p.items()} for p in inject_primers(th_0 + th_st)],
        "s3_sa_fixed": [{k: [v] for k, v in p.items()} for p in inject_primers(sa_fixed)],
    }
    ds_yaml, algo_yaml = write_yaml_and_symlink(
        data_root, "synth46M-f16p72", ds_entry, idx_src, "shard0_d32", 32, 64, groups, cfg_dir
    )
    # Run b1
    for grp in ("s3_b1_sa", "s3_th"):
        jout = out_dir / f"cuvs_cagra,{grp},k10,bs1,t1,s3_b1,rep0.json"
        if not jout.exists():
            run_cuvs_bench_case(data_root, ds_entry["name"], ds_yaml, algo_yaml, grp, 1, "latency", 1, "256x", fork_exe, jout)
    # Run b64 & b64x8 for twohop + fixed scoreall
    for grp in ("s3_th", "s3_sa_fixed"):
        for bs, mode, thr, mt in ((64, "latency", 1, "20x"), (64, "throughput", 8, "5x")):
            jout = out_dir / f"cuvs_cagra,{grp},k10,bs{bs},t{thr},s3_b{bs},rep0.json"
            if not jout.exists():
                run_cuvs_bench_case(data_root, ds_entry["name"], ds_yaml, algo_yaml, grp, bs, mode, thr, mt, fork_exe, jout)

# Gate 12: Cross-check vs fsbench on rand1 filter 0 (shared batch-first b64) and d5000 (per-query b64)
r1_dir = data_root / "synth46M-f16p72" / "fsbench" / "rand1"
from cuvs_bench.generate_filters.__main__ import write_u32bin
f_raw = np.memmap(str(r1_dir / "filters.u32bin"), mode="r", dtype=np.uint32, offset=8, shape=(256, 1453105))
f0_path = r1_dir / "filter0.u32bin"
write_u32bin(str(f0_path), np.array(f_raw[0:1], copy=True))

ds_g12 = {
    "name": "synth46M-g12-rand1f0",
    "base_file": "synth46M-f16p72/base.f16bin",
    "query_file": "synth46M-f16p72/fsbench/queries_256.f16bin",
    "filter_file": str(f0_path),
    "groundtruth_neighbors_file": str(r1_dir / "truth-k10-b64.ibin"),
    "groundtruth_filtered": True,
    "distance": "euclidean",
    "dtype": "half",
    "dims": 72,
}
g12_out = run_dir / "gate12_crosscheck"
g12_out.mkdir(parents=True, exist_ok=True)
g12_groups = {
    "g12_check": [{k: [v] for k, v in p.items()} for p in inject_primers([
        {"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": "known", "itopk": 64, "label": "g12_sa64"},
        {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 4.0, "itopk": 128, "label": "g12_th128"},
        {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 4.0, "itopk": 512, "label": "g12_th512"},
    ])]
}
ds_yaml, algo_yaml = write_yaml_and_symlink(data_root, "synth46M-f16p72", ds_g12, idx_src, "shard0_d32", 32, 64, g12_groups, cfg_dir)
j_g12 = g12_out / "cuvs_cagra,g12_check,k10,bs64,t1,g12,rep0.json"
run_cuvs_bench_case(data_root, ds_g12["name"], ds_yaml, algo_yaml, "g12_check", 64, "latency", 1, "20x", fork_exe, j_g12)
j_g12_x8 = g12_out / "cuvs_cagra,g12_check,k10,bs64,t8,g12,rep0.json"
run_cuvs_bench_case(data_root, ds_g12["name"], ds_yaml, algo_yaml, "g12_check", 64, "throughput", 8, "5x", fork_exe, j_g12_x8)

# Run /w/tools/fsbench on the exact matching cells
fsb_lines = []
for args in [
    ["--algo", "cagra", "--filter", "bitset", "--sharing", "batch-first", "--k", "10", "--batch", "64", "--threads", "1", "--reps", "5", "--itopk", "64", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "batch-first", "--k", "10", "--batch", "64", "--threads", "1", "--reps", "5", "--itopk", "128", "--stone-gate", "4", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "batch-first", "--k", "10", "--batch", "64", "--threads", "8", "--reps", "5", "--itopk", "512", "--stone-gate", "4", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/rand1"],
    ["--algo", "cagra", "--filter", "two_hop", "--sharing", "per-query", "--k", "10", "--batch", "64", "--threads", "8", "--reps", "5", "--itopk", "512", "--stone-gate", "4", "--data", "/fsdata/synth", "--filters", "/fsdata/synth/filters/d5000"],
]:
    p = subprocess.run(["/w/tools/fsbench", "search"] + args, capture_output=True, text=True, check=True)
    for line in p.stdout.strip().splitlines():
        fsb_lines.append(json.loads(line))
with open(g12_out / "fsbench_crosscheck.json", "w") as f:
    json.dump(fsb_lines, f, indent=2)
print("GATE 12 fsbench lines:", json.dumps(fsb_lines, indent=2))
