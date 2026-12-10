#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary
#
"""Run filtered CAGRA evaluation at large top-k (k=1024 and k=10240)."""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuvs_bench.backends._utils import expand_param_grid
from cuvs_bench.generate_groundtruth.utils import write_bin
from run_grid import (
    BATCH_CFGS_ALL,
    CORE_FILTERS,
    EXTRA_FILTERS,
    inject_primers,
    run_cuvs_bench_case,
    select_candidates_from_screen,
    write_yaml_and_symlink,
)

DEFAULT_FILTERS_DEEP = ["u01", "u04", "u16", "c01", "c04"]
DEFAULT_FILTERS_SYNTH = ["u01", "u04", "c01", "c04"]


def ensure_gt_k(data_root: Path, dataset: str, fid: str, k_target: int) -> Path:
    """Ensure exact filtered groundtruth of depth >= k_target exists for (dataset, fid)."""
    ds_dir = data_root / dataset
    fspec = next(f for f in CORE_FILTERS + EXTRA_FILTERS if f["id"] == fid)
    fdir = ds_dir / "filters" / fid
    bitset_path = fdir / "filter.u32bin"
    if not bitset_path.exists():
        base_rows = 9990000 if dataset == "deep10M-f16" else 46499330
        cmd = [sys.executable, "-m", "cuvs_bench.generate_filters", fspec["shape"]]
        if fspec["shape"] == "uniform":
            cmd += ["--n-rows", str(base_rows), "--rate", str(fspec["rate"]), "--seed", str(fspec["seed"]), "--out", str(bitset_path)]
        elif fspec["shape"] == "clustered":
            cmd += ["--base", str(ds_dir / "base.f16bin"), "--n-seeds", "64", "--rate", str(fspec["rate"]), "--seed", str(fspec["seed"]), "--out", str(bitset_path)]
        subprocess.run(cmd, check=True)

    gt10k = fdir / "gt_k10240" / "groundtruth.neighbors.ibin"
    if not gt10k.exists():
        subprocess.run(
            [
                sys.executable, "-m", "cuvs_bench.generate_groundtruth",
                str(ds_dir / "base.f16bin"),
                "--queries", str(ds_dir / "queries.f16bin"),
                "--output", str(fdir / "gt_k10240"),
                "-k", "10240", "--metric", "sqeuclidean", "--dtype", "float16",
                "--filter-bitset", str(bitset_path),
            ],
            check=True,
        )

    if k_target == 1024:
        gt1k = fdir / "gt_k1024" / "groundtruth.neighbors.ibin"
        if not gt1k.exists():
            from cuvs_bench.generate_groundtruth.utils import memmap_bin_file

            mm = memmap_bin_file(str(gt10k), np.int32)
            gt1k.parent.mkdir(parents=True, exist_ok=True)
            write_bin(str(gt1k), np.array(mm[:, :1024], copy=True))
        return gt1k
    return gt10k


def build_k1024_groups(fspec: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    shape, rate = fspec["shape"], fspec["rate"]
    base_itopks = [1024, 2048, 4096, 8192, 16384, 32768]
    sa_itopks = list(base_itopks) + ([65536, 131072] if shape in ("clustered", "label", "mixed") else [])
    groups: Dict[str, List[Dict[str, Any]]] = {}

    sa_blocks = [{
        "algo": ["multi_cta"],
        "itopk": sa_itopks,
        "num_random_samplings": [1, 2],
        "max_iterations": [0, 64],
        "filter_expansion": ["score_all"],
        "filtering_rate": [0.0],
        "label": ["scoreall"],
    }]
    stock_b = [it for it in [1024, 2048] if it / max(1e-4, rate) <= 262144]
    stock_blocks = [{"algo": ["auto"], "filter_expansion": ["score_all"], "itopk": [1024, 2048], "label": ["scoreall_stock_A"]}]
    if stock_b:
        stock_blocks.append({
            "algo": ["auto"], "filter_expansion": ["score_all"], "filtering_rate": ["known"],
            "itopk": stock_b, "label": ["scoreall_stock_B"],
        })
    th_blocks = [{
        "algo": ["multi_cta"],
        "itopk": base_itopks,
        "num_random_samplings": [1, 2],
        "max_iterations": [0, 64],
        "filter_expansion": ["passing_two_hop"],
        "two_hop_bridges": [0],
        "two_hop_stone_gate": [0.0],
        "filtering_rate": ["known"],
        "label": ["twohop"],
    }]
    ths_blocks = copy.deepcopy(th_blocks)
    ths_blocks[0]["two_hop_stone_gate"] = [4.0]
    ths_blocks[0]["label"] = ["twohop_stones"]

    gates = [0.0, 4.0] if shape in ("clustered", "label", "mixed") else [0.0]
    auto_blocks = [{
        "algo": ["multi_cta"],
        "itopk": base_itopks,
        "num_random_samplings": [1, 2],
        "max_iterations": [0, 64],
        "filter_expansion": ["auto"],
        "filtering_rate": [0.0],
        "two_hop_stone_gate": gates,
        "label": ["auto"],
    }]

    for name, blks in (
        ("scoreall", sa_blocks),
        ("scoreall_stock", stock_blocks),
        ("twohop", th_blocks),
        ("twohop_stones", ths_blocks),
        ("auto", auto_blocks),
    ):
        groups[name] = [{kk: [vv] for kk, vv in p.items()} for p in inject_primers(expand_param_grid(blks), k=1024)]
    return groups


def build_k10240_groups() -> Dict[str, List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for arm, sg in (("twohop", 0.0), ("twohop_stones", 4.0)):
        blks = [{
            "algo": ["multi_cta"],
            "itopk": [10240, 16384, 32768],
            "num_random_samplings": [1, 2],
            "max_iterations": [0, 64, 160, 360],
            "filter_expansion": ["passing_two_hop"],
            "two_hop_bridges": [0],
            "two_hop_stone_gate": [sg],
            "filtering_rate": ["known"],
            "select_topk": [False],
            "label": [arm],
        }]
        groups[arm] = [{kk: [vv] for kk, vv in p.items()} for p in inject_primers(expand_param_grid(blks), k=10240)]
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description="Run k=1024 and k=10240 filtered CAGRA sweeps")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--exe-dir", required=True)
    parser.add_argument("--dataset", required=True, choices=["deep10M-f16", "synth46M-f16p72"])
    parser.add_argument("--index-name", required=True)
    parser.add_argument("--degree", type=int, default=32)
    parser.add_argument("--inter-degree", type=int, default=64)
    parser.add_argument("--k-values", default="1024,10240")
    parser.add_argument("--filter-ids", default=None)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    run_dir = Path(args.run_dir)
    cfg_dir = run_dir / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    idx_src = data_root / args.dataset / "index" / args.index_name
    dims = 72 if args.dataset.startswith("synth46M") else 96

    default_fids = DEFAULT_FILTERS_DEEP if args.dataset == "deep10M-f16" else DEFAULT_FILTERS_SYNTH
    fids = [x.strip() for x in args.filter_ids.split(",")] if args.filter_ids else default_fids
    k_vals = [int(x.strip()) for x in args.k_values.split(",") if x.strip()]

    for fid in fids:
        fspec = next(f for f in CORE_FILTERS + EXTRA_FILTERS if f["id"] == fid)
        for k_val in k_vals:
            gt_file = ensure_gt_k(data_root, args.dataset, fid, k_val)
            ds_name = f"{args.dataset}-{fid}-k{k_val}"
            ds_entry = {
                "name": ds_name,
                "base_file": f"{args.dataset}/base.f16bin",
                "query_file": f"{args.dataset}/queries.f16bin",
                "filter_file": str(data_root / args.dataset / "filters" / fid / "filter.u32bin"),
                "groundtruth_neighbors_file": str(gt_file),
                "groundtruth_filtered": True,
                "distance": "euclidean",
                "dtype": "half",
                "dims": dims,
            }
            out_dir = run_dir / f"{ds_name}_{args.index_name}"
            out_dir.mkdir(parents=True, exist_ok=True)

            groups = build_k1024_groups(fspec) if k_val == 1024 else build_k10240_groups()
            arms = list(groups.keys())
            ds_yaml, algo_yaml = write_yaml_and_symlink(
                data_root, args.dataset, ds_entry, idx_src, args.index_name,
                args.degree, args.inter_degree, groups, cfg_dir,
            )
            scr = {}
            for arm in arms:
                jout = out_dir / f"cuvs_cagra,{arm},k{k_val},bs64,t1,screen,rep0.json"
                if not jout.exists():
                    run_cuvs_bench_case(
                        data_root, ds_name, ds_yaml, algo_yaml, arm,
                        64, "latency", 1, "144x", args.exe_dir, jout, k=k_val,
                    )
                scr[arm] = jout

            cands = select_candidates_from_screen(scr)
            tlist = [p for arm in arms for p in cands.get(arm, [])]
            if not tlist:
                continue
            cfgs = [
                {"name": "b64", "batch_size": 64, "mode": "latency", "threads": 1, "min_time": "720x"},
                {"name": "b64x8", "batch_size": 64, "mode": "throughput", "threads": 8, "min_time": "90x"},
                {"name": "b1", "batch_size": 1, "mode": "latency", "threads": 1, "min_time": "1024x"},
            ]
            # Timing (rep0) + 2 extra finals reps for b64 & b64x8 (and 1 rep b1)
            for rep in range(3):
                ordered = list(tlist) if rep != 1 else list(reversed(tlist))
                ds_yaml, algo_yaml = write_yaml_and_symlink(
                    data_root, args.dataset, ds_entry, idx_src, args.index_name,
                    args.degree, args.inter_degree,
                    {"finals": [{kk: [vv] for kk, vv in p.items()} for p in inject_primers(ordered, k=k_val)]},
                    cfg_dir,
                )
                for bcfg in cfgs:
                    if bcfg["name"] == "b1" and rep > 0:
                        continue
                    jout = out_dir / f"cuvs_cagra,finals,k{k_val},bs{bcfg['batch_size']},t{bcfg['threads']},{bcfg['name']},rep{rep}.json"
                    if not jout.exists():
                        run_cuvs_bench_case(
                            data_root, ds_name, ds_yaml, algo_yaml, "finals",
                            bcfg["batch_size"], bcfg["mode"], bcfg["threads"], bcfg["min_time"],
                            args.exe_dir, jout, k=k_val,
                        )
    print(f"K-SWEEP COMPLETE for {args.dataset} k={k_vals} filters={fids}")


if __name__ == "__main__":
    main()
