#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary
#
"""Run second-seed checks on deep10M and shared d5000 label bitsets on synth46M."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuvs_bench.backends._utils import expand_param_grid
from cuvs_bench.generate_filters.__main__ import write_u32bin
from run_grid import (
    BATCH_CFGS_ALL,
    build_arm_blocks,
    ensure_filter_and_truth,
    inject_primers,
    run_cuvs_bench_case,
    select_candidates_from_screen,
    write_yaml_and_symlink,
)


def main() -> None:
    data_root = Path("/w/data")
    exe_dir = "/w/build/bench/ann"

    # A. Second seed check on deep10M (u01b, u04b, u16b)
    d10_idx = data_root / "deep10M-f16" / "index" / "cagra_d32"
    d10_run = Path("/w/runs/deep10M_core_d32")
    d10_cfg = d10_run / "cfg"
    d10_cfg.mkdir(parents=True, exist_ok=True)

    alt_filters = [
        {"id": "u01b", "shape": "uniform", "rate": 0.01, "stage": 2, "seed": 4002, "queries": "dataset"},
        {"id": "u04b", "shape": "uniform", "rate": 0.04, "stage": 1, "seed": 4003, "queries": "dataset"},
        {"id": "u16b", "shape": "uniform", "rate": 0.16, "stage": 1, "seed": 4004, "queries": "dataset"},
    ]
    for fspec in alt_filters:
        ds_entry = ensure_filter_and_truth(data_root, "deep10M-f16", fspec, 9990000)
        ds_full = ds_entry["name"]
        out_dir = d10_run / f"{ds_full}_cagra_d32"
        out_dir.mkdir(parents=True, exist_ok=True)
        arms = ["scoreall", "twohop", "twohop_stones"]
        groups = {}
        for arm in arms:
            blocks = build_arm_blocks(arm, fspec, wide=False)
            groups[arm] = [{k: [v] for k, v in p.items()} for p in inject_primers(expand_param_grid(blocks))]
        ds_yaml, algo_yaml = write_yaml_and_symlink(
            data_root, "deep10M-f16", ds_entry, d10_idx, "cagra_d32", 32, 64, groups, d10_cfg
        )
        scr = {}
        for arm in arms:
            jout = out_dir / f"cuvs_cagra,{arm},k10,bs64,t1,screen,rep0.json"
            if not jout.exists():
                run_cuvs_bench_case(data_root, ds_full, ds_yaml, algo_yaml, arm, 64, "latency", 1, "144x", exe_dir, jout)
            scr[arm] = jout
        cands = select_candidates_from_screen(scr)
        tlist = [p for arm in arms for p in cands.get(arm, [])]
        if tlist:
            ds_yaml, algo_yaml = write_yaml_and_symlink(
                data_root, "deep10M-f16", ds_entry, d10_idx, "cagra_d32", 32, 64,
                {"finals": [{k: [v] for k, v in p.items()} for p in inject_primers(tlist)]}, d10_cfg,
            )
            for bcfg in BATCH_CFGS_ALL[1:]:
                bs, thr, bname = bcfg["batch_size"], bcfg["threads"], bcfg["name"]
                jout = out_dir / f"cuvs_cagra,finals,k10,bs{bs},t{thr},{bname},rep0.json"
                if not jout.exists():
                    run_cuvs_bench_case(
                        data_root, ds_full, ds_yaml, algo_yaml, "finals",
                        bs, bcfg["mode"], thr, bcfg["min_time_final"], exe_dir, jout,
                    )

    # B. Shared label bitsets from d5000 on synth46M (low, mid, high pass-rate labels)
    f_mm = np.memmap(
        "/w/data/synth46M-f16p72/fsbench/d5000/filters.u32bin",
        mode="r", dtype=np.uint32, offset=8, shape=(256, 1453105),
    )
    rates = []
    for i in range(256):
        pc = int(sum(int(x).bit_count() for x in f_mm[i, :10000].tolist()))
        rates.append((pc / (10000 * 32), i))
    rates.sort()
    picks = [("d5000_low", rates[0][1]), ("d5000_mid", rates[128][1]), ("d5000_high", rates[-1][1])]

    s46_idx = data_root / "synth46M-f16p72" / "index" / "shard0_d32"
    s46_run = Path("/w/runs/synth46M_core_d32")
    s46_cfg = s46_run / "cfg"
    s46_cfg.mkdir(parents=True, exist_ok=True)
    for lbl_id, r_idx in picks:
        fdir = data_root / "synth46M-f16p72" / "filters" / lbl_id
        fdir.mkdir(parents=True, exist_ok=True)
        bpath = fdir / "filter.u32bin"
        if not bpath.exists():
            write_u32bin(str(bpath), np.array(f_mm[r_idx : r_idx + 1], copy=True))
        gt_dir = fdir / "gt_k100"
        gt_file = gt_dir / "groundtruth.neighbors.ibin"
        if not gt_file.exists():
            subprocess.run(
                [
                    sys.executable, "-m", "cuvs_bench.generate_groundtruth",
                    str(data_root / "synth46M-f16p72" / "base.f16bin"),
                    "--queries", str(data_root / "synth46M-f16p72" / "queries.f16bin"),
                    "--output", str(gt_dir),
                    "-k", "100", "--metric", "sqeuclidean", "--dtype", "float16",
                    "--filter-bitset", str(bpath),
                ],
                check=True,
            )
        full_pc = int(sum(int(x).bit_count() for x in f_mm[r_idx].tolist()))
        exact_rate = full_pc / 46499330.0
        print(f"{lbl_id} (row={r_idx}): pass_rate={exact_rate:.5f}")
        fspec = {"id": lbl_id, "shape": "label", "rate": exact_rate, "stage": 2, "seed": None, "queries": "dataset"}
        ds_name = f"synth46M-f16p72-{lbl_id}"
        ds_entry = {
            "name": ds_name,
            "base_file": "synth46M-f16p72/base.f16bin",
            "query_file": "synth46M-f16p72/queries.f16bin",
            "filter_file": str(bpath),
            "groundtruth_neighbors_file": str(gt_file),
            "groundtruth_filtered": True,
            "distance": "euclidean",
            "dtype": "half",
            "dims": 72,
        }
        out_dir = s46_run / f"{ds_name}_shard0_d32"
        out_dir.mkdir(parents=True, exist_ok=True)
        arms = ["scoreall", "scoreall_stock", "twohop", "twohop_stones", "auto"]
        groups = {}
        for arm in arms:
            blocks = build_arm_blocks(arm, fspec, wide=True)
            groups[arm] = [{k: [v] for k, v in p.items()} for p in inject_primers(expand_param_grid(blocks))]
        ds_yaml, algo_yaml = write_yaml_and_symlink(
            data_root, "synth46M-f16p72", ds_entry, s46_idx, "shard0_d32", 32, 64, groups, s46_cfg
        )
        scr = {}
        for arm in arms:
            jout = out_dir / f"cuvs_cagra,{arm},k10,bs64,t1,screen,rep0.json"
            if not jout.exists():
                run_cuvs_bench_case(data_root, ds_name, ds_yaml, algo_yaml, arm, 64, "latency", 1, "144x", exe_dir, jout)
            scr[arm] = jout
        cands = select_candidates_from_screen(scr)
        tlist = [p for arm in arms for p in cands.get(arm, [])]
        if tlist:
            ds_yaml, algo_yaml = write_yaml_and_symlink(
                data_root, "synth46M-f16p72", ds_entry, s46_idx, "shard0_d32", 32, 64,
                {"timing": [{k: [v] for k, v in p.items()} for p in inject_primers(tlist)]}, s46_cfg,
            )
            for bcfg in BATCH_CFGS_ALL:
                bs, thr, bname = bcfg["batch_size"], bcfg["threads"], bcfg["name"]
                jout = out_dir / f"cuvs_cagra,timing,k10,bs{bs},t{thr},{bname},rep0.json"
                if not jout.exists():
                    run_cuvs_bench_case(
                        data_root, ds_name, ds_yaml, algo_yaml, "timing",
                        bs, bcfg["mode"], thr, bcfg["min_time_timing"], exe_dir, jout,
                    )
    print("SECOND SEED + SHARED D5000 LABELS COMPLETE")


if __name__ == "__main__":
    main()
