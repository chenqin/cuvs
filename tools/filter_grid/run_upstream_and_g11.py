# SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary

import json, sys
from pathlib import Path
sys.path.insert(0, "/w/tools/filter_grid")
from run_grid import (
    CORE_FILTERS, EXTRA_FILTERS,
    ensure_filter_and_truth, write_yaml_and_symlink,
    run_cuvs_bench_case, inject_primers, build_arm_blocks,
)
from cuvs_bench.backends._utils import expand_param_grid

data_root = Path("/w/data")
idx_src = data_root / "deep10M-f16" / "index" / "cagra_d32"

# 1. Upstream 6-cell spot check (u01, u04, u16 x {b64, b64x8}) using scoreall & scoreall_stock
up_dir = Path("/w/runs/upstream_spot_d32")
up_cfg = up_dir / "cfg"
up_cfg.mkdir(parents=True, exist_ok=True)
up_exe = "/w/upstream-build/bench/ann"

for fid in ("u01", "u04", "u16"):
    fspec = next(f for f in CORE_FILTERS if f["id"] == fid)
    ds_entry = ensure_filter_and_truth(data_root, "deep10M-f16", fspec, 9990000)
    ds_full = ds_entry["name"]
    out_dir = up_dir / f"{ds_full}_cagra_d32"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build upstream scoreall (rate=0) + scoreall_stock (rate="known")
    sa_params = expand_param_grid(build_arm_blocks("scoreall", fspec, wide=False))
    sk_params = expand_param_grid(build_arm_blocks("scoreall_stock", fspec, wide=False))
    ds_yaml, algo_yaml = write_yaml_and_symlink(
        data_root, "deep10M-f16", ds_entry, idx_src, "cagra_d32", 32, 64,
        {
            "up_scoreall": [{k: [v] for k, v in p.items()} for p in inject_primers(sa_params)],
            "up_stock": [{k: [v] for k, v in p.items()} for p in inject_primers(sk_params)],
        },
        up_cfg,
    )
    for grp in ("up_scoreall", "up_stock"):
        for bs, mode, thr, mt in ((64, "latency", 1, "144x"), (64, "throughput", 8, "90x")):
            jout = out_dir / f"cuvs_cagra,{grp},k10,bs{bs},t{thr},spot,rep0.json"
            if not jout.exists():
                run_cuvs_bench_case(data_root, ds_full, ds_yaml, algo_yaml, grp, bs, mode, thr, mt, up_exe, jout)

# 2. Gate 11 Agreement Check: Stage 1 (u02, u04) vs Stage 2 (u02s2, u04s2) with identical search params
g11_dir = Path("/w/runs/gate11_deep10M")
g11_cfg = g11_dir / "cfg"
g11_cfg.mkdir(parents=True, exist_ok=True)
fork_exe = "/w/build/bench/ann"

test_params = inject_primers([
    {"algo": "multi_cta", "filter_expansion": "score_all", "filtering_rate": 0.0, "itopk": 256, "max_iterations": 0, "num_random_samplings": 1, "label": "g11_sa"},
    {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 0.0, "filtering_rate": "known", "itopk": 256, "max_iterations": 0, "num_random_samplings": 1, "label": "g11_th"},
    {"algo": "multi_cta", "filter_expansion": "passing_two_hop", "two_hop_bridges": 0, "two_hop_stone_gate": 4.0, "filtering_rate": "known", "itopk": 256, "max_iterations": 0, "num_random_samplings": 1, "label": "g11_st"},
])

all_fspecs = {f["id"]: f for f in CORE_FILTERS + EXTRA_FILTERS}
g11_recalls = {}
for fid in ("u02", "u02s2", "u04", "u04s2"):
    fspec = all_fspecs[fid]
    ds_entry = ensure_filter_and_truth(data_root, "deep10M-f16", fspec, 9990000)
    ds_full = ds_entry["name"]
    out_dir = g11_dir / ds_full
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_yaml, algo_yaml = write_yaml_and_symlink(
        data_root, "deep10M-f16", ds_entry, idx_src, "cagra_d32", 32, 64,
        {"g11": [{k: [v] for k, v in p.items()} for p in test_params]},
        g11_cfg,
    )
    jout = out_dir / "cuvs_cagra,g11,k10,bs64,t1,g11,rep0.json"
    run_cuvs_bench_case(data_root, ds_full, ds_yaml, algo_yaml, "g11", 64, "latency", 1, "144x", fork_exe, jout)
    with open(jout) as f:
        d = json.load(f)
    g11_recalls[fid] = {b.get("label"): (b.get("Recall"), b.get("gt_short_queries")) for b in d["benchmarks"]}

print("=== GATE 11 RECALL AGREEMENT ===")
for base_id in ("u02", "u04"):
    s1 = g11_recalls[base_id]
    s2 = g11_recalls[base_id + "s2"]
    for k in s1:
        if "primer" in k:
            continue
        r1, sq1 = s1[k]
        r2, sq2 = s2[k]
        print(f"  {base_id} {k}: Stage1={r1:.6f} (short={sq1}) vs Stage2={r2:.6f} (short={sq2}) |delta|={abs(r1-r2):.6f}")
