#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary
#
"""Benchmark driver for fair cuvs-bench filtered CAGRA evaluation."""

import argparse
import copy
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

TARGETS = (0.90, 0.95, 0.99)
MAX_HASH_ENTRIES = 1 << 32

# Search grid definitions matching notes/cuvs-bench-filter-plan.md
BLOCK_M_BASE = {
    "algo": ["multi_cta"],
    "itopk": [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768],
    "num_random_samplings": [1, 2],
    "max_iterations": [0, 64],
}
BLOCK_M_WIDE = {
    "algo": ["multi_cta"],
    "itopk": [65536, 131072, 262144],
    "num_random_samplings": [1, 2],
    "max_iterations": [0, 64],
}
BLOCK_S_BASE = {
    "algo": ["single_cta"],
    "itopk": [32, 64, 128, 256, 512],
    "search_width": [1, 2, 4],
    "num_random_samplings": [1, 2],
    "max_iterations": [0],
}

CORE_FILTERS = [
    {"id": "u001", "shape": "uniform", "rate": 0.001, "stage": 2, "seed": 1001, "queries": "dataset"},
    {"id": "u01", "shape": "uniform", "rate": 0.01, "stage": 2, "seed": 1002, "queries": "dataset"},
    {"id": "u04", "shape": "uniform", "rate": 0.04, "stage": 1, "seed": 1003, "queries": "dataset"},
    {"id": "u16", "shape": "uniform", "rate": 0.16, "stage": 1, "seed": 1004, "queries": "dataset"},
    {"id": "u50", "shape": "uniform", "rate": 0.50, "stage": 1, "seed": 1005, "queries": "dataset"},
    {"id": "c01", "shape": "clustered", "rate": 0.01, "stage": 2, "seed": 2001, "queries": "dataset"},
    {"id": "c04", "shape": "clustered", "rate": 0.04, "stage": 2, "seed": 2002, "queries": "dataset"},
]

EXTRA_FILTERS = [
    {"id": "u005", "shape": "uniform", "rate": 0.005, "stage": 2, "seed": 1006, "queries": "dataset"},
    {"id": "u02", "shape": "uniform", "rate": 0.02, "stage": 1, "seed": 1007, "queries": "dataset"},
    {"id": "u02s2", "shape": "uniform", "rate": 0.02, "stage": 2, "seed": 1007, "queries": "dataset"},
    {"id": "u04s2", "shape": "uniform", "rate": 0.04, "stage": 2, "seed": 1003, "queries": "dataset"},
    {"id": "u08", "shape": "uniform", "rate": 0.08, "stage": 1, "seed": 1008, "queries": "dataset"},
    {"id": "u10", "shape": "uniform", "rate": 0.10, "stage": 1, "seed": 1009, "queries": "dataset"},
    {"id": "u25", "shape": "uniform", "rate": 0.25, "stage": 1, "seed": 1010, "queries": "dataset", "auto_only": True},
    {"id": "c001", "shape": "clustered", "rate": 0.001, "stage": 2, "seed": 2003, "queries": "dataset"},
    {"id": "c16", "shape": "clustered", "rate": 0.16, "stage": 2, "seed": 2004, "queries": "dataset"},
    {"id": "cn01", "shape": "clustered", "rate": 0.01, "stage": 2, "seed": 2001, "queries": "near"},
    {"id": "cn04", "shape": "clustered", "rate": 0.04, "stage": 2, "seed": 2002, "queries": "near"},
    {"id": "m04", "shape": "mixed", "rate": 0.04, "stage": 2, "seed": 3001, "queries": "dataset"},
]

BATCH_CFGS_ALL = [
    {"name": "b1", "batch_size": 1, "mode": "latency", "threads": 1, "min_time_screen": "2048x", "min_time_timing": "2048x", "min_time_final": "9216x"},
    {"name": "b64", "batch_size": 64, "mode": "latency", "threads": 1, "min_time_screen": "144x", "min_time_timing": "720x", "min_time_final": "720x"},
    {"name": "b64x8", "batch_size": 64, "mode": "throughput", "threads": 8, "min_time_screen": "72x", "min_time_timing": "90x", "min_time_final": "90x"},
]

BATCH_CFGS_CORE_EXTRA = [
    {"name": "b1x8", "batch_size": 1, "mode": "throughput", "threads": 8, "min_time_timing": "256x", "min_time_final": "1152x"},
    {"name": "b8", "batch_size": 8, "mode": "latency", "threads": 1, "min_time_timing": "1152x", "min_time_final": "2304x"},
    {"name": "b1024", "batch_size": 1024, "mode": "latency", "threads": 1, "min_time_timing": "180x", "min_time_final": "180x"},
    {"name": "b1024x8", "batch_size": 1024, "mode": "throughput", "threads": 8, "min_time_timing": "23x", "min_time_final": "23x"},
]


def _host_cmd_prefix(use_container: bool, gpu: int, cpus: Optional[str] = None) -> List[str]:
    if not use_container:
        env_prefix = []
        if cpus:
            env_prefix = ["taskset", "-c", cpus]
        return env_prefix
    runner = os.environ.get("CUVS_BENCH_CONTAINER_RUNNER")
    if not runner:
        raise RuntimeError(
            "Container mode requires CUVS_BENCH_CONTAINER_RUNNER to be set to the container "
            "launcher script path (or pass --no-container to run directly on the host)."
        )
    return [runner, f"run_g{gpu}_{os.getpid()}", str(gpu)]


def _cagra_effective_itopk(sp: Dict[str, Any], pass_rate: float) -> float:
    itopk = float(sp.get("itopk", 64))
    kernel = sp.get("algo", "multi_cta")
    exp = sp.get("filter_expansion", "score_all")
    rate_cfg = sp.get("filtering_rate", None)
    if exp == "passing_two_hop":
        return itopk
    if kernel in ("single_cta", "multi_kernel"):
        return itopk
    # multi_cta or auto under score_all
    if rate_cfg is None or rate_cfg == 0 or rate_cfg == 0.0:
        return itopk
    fr = (1.0 - pass_rate) if rate_cfg == "known" else float(rate_cfg)
    if fr <= 0.0:
        return itopk
    # cuVS formula: max(k, itopk) scaled by ~1/(1 - filtering_rate) (heuristic)
    denom = max(1e-4, 1.0 - fr)
    return max(itopk, min(float(MAX_HASH_ENTRIES), itopk / denom))


def _primer_for_case(sp: Dict[str, Any], k: int = 10) -> Tuple[str, Dict[str, Any]]:
    algo = sp.get("algo", "multi_cta")
    exp = sp.get("filter_expansion", "score_all")
    stone = 4.0 if float(sp.get("two_hop_stone_gate", 0.0) or 0.0) > 0.0 else 0.0
    key = (algo, exp, stone > 0.0, sp.get("select_topk", True))
    p = {
        "algo": algo,
        "filter_expansion": exp,
        "itopk": max(32, k),
        "max_iterations": 2,
        "label": f"primer:{algo}:{exp}:s{int(stone)}",
    }
    if "select_topk" in sp:
        p["select_topk"] = sp["select_topk"]
    if exp == "passing_two_hop":
        p["two_hop_bridges"] = 0
        p["two_hop_stone_gate"] = stone
        p["filtering_rate"] = "known"
    elif exp == "auto":
        p["filtering_rate"] = 0.0
        if stone > 0:
            p["two_hop_stone_gate"] = stone
    else:
        fr = sp.get("filtering_rate", 0.0)
        p["filtering_rate"] = 0.0 if fr is None else fr
    return json.dumps(key), p


def inject_primers(search_params: List[Dict[str, Any]], k: int = 10) -> List[Dict[str, Any]]:
    seen = {}
    primers = []
    for sp in search_params:
        kk, p = _primer_for_case(sp, k=k)
        if kk not in seen:
            seen[kk] = True
            primers.append(p)
    return primers + list(search_params)


def build_arm_blocks(
    arm: str,
    filter_spec: Dict[str, Any],
    wide: bool = False,
    auto_full: bool = True,
) -> List[Dict[str, Any]]:
    shape = filter_spec["shape"]
    rate = filter_spec["rate"]
    m_blocks = [copy.deepcopy(BLOCK_M_BASE)]
    if wide and shape in ("clustered", "label", "mixed"):
        m_blocks.append(copy.deepcopy(BLOCK_M_WIDE))
    s_block = copy.deepcopy(BLOCK_S_BASE)

    def _add_fixed(blocks, fixed):
        out = []
        for b in blocks:
            nb = copy.deepcopy(b)
            for k, v in fixed.items():
                nb[k] = v if isinstance(v, list) else [v]
            out.append(nb)
        return out

    if arm == "scoreall":
        return _add_fixed(
            m_blocks + [s_block],
            {"filter_expansion": "score_all", "filtering_rate": 0.0, "label": "scoreall"},
        )
    if arm == "twohop":
        return _add_fixed(
            [copy.deepcopy(BLOCK_M_BASE), s_block],
            {
                "filter_expansion": "passing_two_hop",
                "two_hop_bridges": 0,
                "two_hop_stone_gate": 0.0,
                "filtering_rate": "known",
                "label": "twohop",
            },
        )
    if arm == "twohop_stones":
        return _add_fixed(
            [copy.deepcopy(BLOCK_M_BASE), s_block],
            {
                "filter_expansion": "passing_two_hop",
                "two_hop_bridges": 0,
                "two_hop_stone_gate": 4.0,
                "filtering_rate": "known",
                "label": "twohop_stones",
            },
        )
    if arm == "scoreall_stock":
        # Stock caller (rate=0/omitted vs known) at nominal itopk
        itopks = [32, 64, 128, 256, 512, 1024, 2048]
        blocks = [
            {
                "algo": ["auto"],
                "filter_expansion": ["score_all"],
                "itopk": itopks,
                "label": ["scoreall_stock_A"],
            }
        ]
        # Drop effective > 32768 (or 262144 for wide)
        max_eff = 262144 if wide and shape in ("clustered", "label", "mixed") else 32768
        kept_b = [it for it in itopks if it / max(1e-4, rate) <= max_eff]
        if kept_b:
            blocks.append(
                {
                    "algo": ["auto"],
                    "filter_expansion": ["score_all"],
                    "filtering_rate": ["known"],
                    "itopk": kept_b,
                    "label": ["scoreall_stock_B"],
                }
            )
        return blocks
    if arm == "auto":
        gates = [0.0, 4.0] if shape in ("clustered", "label", "mixed") else [0.0]
        if not auto_full and shape == "uniform" and rate in (0.01, 0.04):
            blocks = [
                {
                    "algo": ["multi_cta"],
                    "itopk": [64, 256, 1024, 4096],
                    "num_random_samplings": [1],
                    "max_iterations": [0],
                    "filter_expansion": ["auto"],
                    "filtering_rate": [0.0],
                    "two_hop_stone_gate": [0.0],
                    "label": ["auto"],
                }
            ]
        else:
            blocks = _add_fixed(
                [copy.deepcopy(BLOCK_M_BASE), s_block],
                {
                    "filter_expansion": "auto",
                    "filtering_rate": 0.0,
                    "two_hop_stone_gate": gates,
                    "label": "auto",
                },
            )
        blocks.append(
            {
                "algo": ["auto"],
                "itopk": [32, 64, 128, 256, 512, 1024, 2048],
                "filter_expansion": ["auto"],
                "label": ["auto_stock"],
            }
        )
        return blocks
    raise ValueError(f"Unknown arm: {arm}")


def ensure_filter_and_truth(
    data_root: Path,
    dataset: str,
    fspec: Dict[str, Any],
    base_rows: int,
    python_exe: str = sys.executable,
) -> Dict[str, Any]:
    """Ensure filter bitset, optional near queries, and Stage 2 truth exist for fspec."""
    ds_dir = data_root / dataset
    fdir = ds_dir / "filters" / fspec["id"]
    fdir.mkdir(parents=True, exist_ok=True)
    entry: Dict[str, Any] = {
        "name": f"{dataset}-{fspec['id']}",
        "base_file": f"{dataset}/base.f16bin",
        "query_file": f"{dataset}/queries.f16bin",
        "distance": "euclidean",
        "dtype": "half",
        "dims": 72 if dataset.startswith("synth46M") else 96,
    }

    if fspec["stage"] == 1:
        entry["filtering_rate"] = round(1.0 - fspec["rate"], 6)
        entry["filter_seed"] = fspec["seed"]
        entry["groundtruth_neighbors_file"] = f"{dataset}/groundtruth_unfilt.ibin"
        entry["groundtruth_filtered"] = False
        return entry

    bitset_path = fdir / "filter.u32bin"
    q_path = fdir / "queries_near.f16bin" if fspec["queries"] == "near" else ds_dir / "queries.f16bin"
    gt_dir = fdir / "gt_k100"
    gt_file = gt_dir / "groundtruth.neighbors.ibin"

    if not bitset_path.exists() or (fspec["queries"] == "near" and not q_path.exists()):
        cmd = [python_exe, "-m", "cuvs_bench.generate_filters", fspec["shape"]]
        if fspec["shape"] == "uniform":
            cmd += ["--n-rows", str(base_rows), "--rate", str(fspec["rate"]), "--seed", str(fspec["seed"]), "--out", str(bitset_path)]
        elif fspec["shape"] == "clustered":
            cmd += ["--base", str(ds_dir / "base.f16bin"), "--n-seeds", "64", "--rate", str(fspec["rate"]), "--seed", str(fspec["seed"]), "--out", str(bitset_path)]
        elif fspec["shape"] == "mixed":
            cmd += ["--base", str(ds_dir / "base.f16bin"), "--n-seeds", "64", "--cluster-frac", "0.5", "--rate", str(fspec["rate"]), "--seed", str(fspec["seed"]), "--out", str(bitset_path)]
        if fspec["queries"] == "near":
            cmd += ["--base", str(ds_dir / "base.f16bin"), "--emit-queries", "near", "--queries-out", str(q_path), "--n-queries", "9216"]
        subprocess.run(cmd, check=True)

    if not gt_file.exists():
        cmd = [
            python_exe, "-m", "cuvs_bench.generate_groundtruth",
            str(ds_dir / "base.f16bin"),
            "--queries", str(q_path),
            "--output", str(gt_dir),
            "-k", "100",
            "--metric", "sqeuclidean",
            "--dtype", "float16",
            "--filter-bitset", str(bitset_path),
        ]
        subprocess.run(cmd, check=True)

    entry["filter_file"] = str(bitset_path)
    entry["query_file"] = str(q_path)
    entry["groundtruth_neighbors_file"] = str(gt_file)
    entry["groundtruth_filtered"] = True
    return entry


def write_yaml_and_symlink(
    data_root: Path,
    dataset: str,
    ds_entry: Dict[str, Any],
    index_src: Path,
    index_name: str,
    degree: int,
    inter_degree: int,
    groups_dict: Dict[str, Any],
    cfg_dir: Path,
) -> Tuple[Path, Path]:
    ds_full = ds_entry["name"]
    sub_idx_dir = data_root / ds_full / "index"
    sub_idx_dir.mkdir(parents=True, exist_ok=True)
    # Name format from config_loaders.prepare_indexes:
    # f"cuvs_cagra_{group}.graph_degree{d}.intermediate_graph_degree{id}.graph_build_algoNN_DESCENT"
    # Using fixed index filename mapping via symlink per group
    for group in groups_dict:
        idx_stem = (
            f"cuvs_cagra_{group}.graph_degree{degree}.intermediate_graph_degree{inter_degree}"
            f".graph_build_algoNN_DESCENT"
        )
        from cuvs_bench.backends._utils import get_index_filename

        dst = sub_idx_dir / get_index_filename(idx_stem)
        if dst.is_symlink() or dst.exists():
            if dst.resolve() != index_src.resolve():
                dst.unlink()
                dst.symlink_to(index_src)
        else:
            dst.symlink_to(index_src)

    ds_yaml = cfg_dir / f"{ds_full}.datasets.yaml"
    with open(ds_yaml, "w") as f:
        yaml.safe_dump([ds_entry], f, sort_keys=False)

    algo_groups = {}
    for group, search_spec in groups_dict.items():
        algo_groups[group] = {
            "build": {
                "graph_degree": [degree],
                "intermediate_graph_degree": [inter_degree],
                "graph_build_algo": ["NN_DESCENT"],
            },
            "search": search_spec,
        }
    algo_yaml = cfg_dir / f"{ds_full}.cagra.yaml"
    with open(algo_yaml, "w") as f:
        yaml.safe_dump(
            {
                "name": "cuvs_cagra",
                "constraints": {
                    "build": "cuvs_bench.config.algos.constraints.cuvs_cagra_build",
                    "search": "cuvs_bench.config.algos.constraints.cuvs_cagra_search",
                },
                "groups": algo_groups,
            },
            f,
            sort_keys=False,
        )
    return ds_yaml, algo_yaml


def run_cuvs_bench_case(
    data_root: Path,
    ds_name: str,
    ds_yaml: Path,
    algo_yaml: Path,
    group: str,
    batch_size: int,
    search_mode: str,
    threads: int,
    min_time: str,
    exe_dir: str,
    out_copy: Path,
    timeout_s: Optional[float] = 1800.0,
    k: int = 10,
) -> Path:
    cmd = [
        sys.executable, "-m", "cuvs_bench.run",
        "--dataset", ds_name,
        "--dataset-path", str(data_root),
        "--dataset-configuration", str(ds_yaml),
        "--configuration", str(algo_yaml),
        "--algorithms", "cuvs_cagra",
        "--groups", group,
        "-k", str(k),
        "--batch-size", str(batch_size),
        "--search-mode", search_mode,
        "--search",
        "--force",
        "--executable-dir", exe_dir,
        "--gbench-args", f"--benchmark_min_time={min_time} --benchmark_min_warmup_time=0",
    ]
    if search_mode == "throughput" or threads > 1:
        cmd += ["--search-threads", str(threads)]
    if timeout_s is not None:
        cmd += ["--search-timeout", str(timeout_s)]

    res_json = data_root / ds_name / "result" / "search" / f"cuvs_cagra,{group},k{k},bs{batch_size}.json"
    partial_json = res_json.with_suffix(".partial.json")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    out_copy.parent.mkdir(parents=True, exist_ok=True)
    if res_json.exists():
        shutil.copyfile(res_json, out_copy)
    elif partial_json.exists():
        shutil.copyfile(partial_json, out_copy.with_suffix(".partial.json"))
    if p.returncode != 0:
        print(f"[WARN] {ds_name}/{group} bs={batch_size} t={threads} failed in {dt:.1f}s:\n{p.stderr[-800:]}")
    else:
        print(f"[OK] {ds_name}/{group} bs={batch_size} t={threads} ({dt:.1f}s) -> {out_copy.name}")
    return out_copy


def _parse_label_kv(lbl: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not lbl:
        return out
    for part in lbl.split("#"):
        if "=" in part:
            k, v = part.split("=", 1)
            v = v.strip().strip('"')
            if v in ("true", "false"):
                out[k] = v == "true"
            else:
                try:
                    out[k] = int(v) if "." not in v and "e" not in v.lower() else float(v)
                except ValueError:
                    out[k] = v
    return out


def _case_params_from_bench(b: Dict[str, Any]) -> Dict[str, Any]:
    lbl = _parse_label_kv(b.get("label", ""))
    sp = {
        "algo": lbl.get("algo", b.get("algo", "multi_cta")),
        "itopk": int(b.get("itopk", lbl.get("itopk", 64))),
        "max_iterations": int(b.get("max_iterations", lbl.get("max_iterations", 0))),
        "num_random_samplings": int(b.get("num_random_samplings", lbl.get("num_random_samplings", 1))),
        "filter_expansion": lbl.get("filter_expansion", "score_all"),
    }
    if "search_width" in b or "search_width" in lbl:
        sp["search_width"] = int(b.get("search_width", lbl.get("search_width", 1)))
    if "two_hop_bridges" in b or "two_hop_bridges" in lbl:
        val = b.get("two_hop_bridges", lbl.get("two_hop_bridges"))
        sp["two_hop_bridges"] = val
    if "two_hop_stone_gate" in b or "two_hop_stone_gate" in lbl:
        sp["two_hop_stone_gate"] = float(b.get("two_hop_stone_gate", lbl.get("two_hop_stone_gate", 0.0)))
    if "filtering_rate" in b or "filtering_rate" in lbl:
        sp["filtering_rate"] = b.get("filtering_rate", lbl.get("filtering_rate"))
    if "select_topk" in lbl:
        sp["select_topk"] = bool(lbl["select_topk"])
    elif "select_topk" in b:
        sp["select_topk"] = bool(b["select_topk"])
    sp["label"] = lbl.get("label", "")
    return sp


def select_candidates_from_screen(
    screen_jsons: Dict[str, Path],
    targets=TARGETS,
    max_cases: int = 80,
) -> Dict[str, List[Dict[str, Any]]]:
    """Select refined timing/final candidates per arm according to the protocol."""
    by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm, jpath in screen_jsons.items():
        if not jpath.exists():
            continue
        with open(jpath) as f:
            data = json.load(f)
        rows = []
        for b in data.get("benchmarks", []):
            if b.get("error_occurred"):
                continue
            sp = _case_params_from_bench(b)
            if str(sp.get("label", "")).startswith("primer"):
                continue
            rows.append(
                {
                    "sp": sp,
                    "arm": arm,
                    "kernel": sp["algo"],
                    "recall": float(b.get("Recall", 0.0)),
                    "qps": float(b.get("items_per_second", 0.0)),
                }
            )
        by_arm[arm] = rows

    selected: Dict[str, List[Dict[str, Any]]] = {}
    for arm, rows in by_arm.items():
        chosen_keys = set()
        chosen_list = []
        kernels = sorted({r["kernel"] for r in rows})
        for kname in kernels:
            krows = [r for r in rows if r["kernel"] == kname]
            for tgt in targets:
                above = sorted(
                    [r for r in krows if r["recall"] >= tgt - 0.003],
                    key=lambda r: -r["qps"],
                )
                for r in above[:3]:
                    key = json.dumps(r["sp"], sort_keys=True)
                    if key not in chosen_keys:
                        chosen_keys.add(key)
                        chosen_list.append(r["sp"])
                below = sorted(
                    [r for r in krows if r["recall"] < tgt - 0.003],
                    key=lambda r: (-r["recall"], -r["qps"]),
                )
                if below:
                    r = below[0]
                    key = json.dumps(r["sp"], sort_keys=True)
                    if key not in chosen_keys:
                        chosen_keys.add(key)
                        chosen_list.append(r["sp"])
        selected[arm] = chosen_list[:max_cases]
    return selected


def build_refined_params(
    arm: str,
    screen_json: Path,
    pass_rate: float,
    wide: bool = False,
) -> List[Dict[str, Any]]:
    """Compute refinement midpoints / edge extensions from a screen JSON."""
    if not screen_json.exists():
        return []
    with open(screen_json) as f:
        data = json.load(f)
    rows = []
    for b in data.get("benchmarks", []):
        if b.get("error_occurred"):
            continue
        sp = _case_params_from_bench(b)
        if str(sp.get("label", "")).startswith("primer"):
            continue
        rows.append((sp, float(b.get("Recall", 0.0)), float(b.get("items_per_second", 0.0))))

    new_params = []
    existing_keys = {json.dumps(sp, sort_keys=True) for sp, _, _ in rows}
    max_itopk_map = {"single_cta": 512, "multi_cta": 262144 if wide else 32768, "auto": 32768}

    by_k: Dict[str, List[Tuple[Dict[str, Any], float, float]]] = {}
    for item in rows:
        by_k.setdefault(item[0]["algo"], []).append(item)

    for kname, items in by_k.items():
        # Group by non-itopk keys
        ladders: Dict[str, List[Tuple[Dict[str, Any], float, float]]] = {}
        for sp, rec, qps in items:
            rest = {kk: vv for kk, vv in sp.items() if kk != "itopk"}
            ladders.setdefault(json.dumps(rest, sort_keys=True), []).append((sp, rec, qps))

        for _, ladder in ladders.items():
            ladder.sort(key=lambda x: x[0]["itopk"])
            for tgt in TARGETS:
                for idx, (sp, rec, _) in enumerate(ladder):
                    if rec >= tgt:
                        if rec - tgt > 0.02 and idx > 0 and ladder[idx - 1][1] < tgt:
                            lo = ladder[idx - 1][0]["itopk"]
                            hi = sp["itopk"]
                            m1 = max(lo + 1, int(round((lo * lo * hi) ** (1.0 / 3.0))))
                            m2 = min(hi - 1, int(round((lo * hi * hi) ** (1.0 / 3.0))))
                            for mid in sorted({m1, m2}):
                                cand = dict(sp, itopk=mid)
                                ck = json.dumps(cand, sort_keys=True)
                                if ck not in existing_keys:
                                    existing_keys.add(ck)
                                    new_params.append(cand)
                        break
                else:
                    # Edge extension if target not reached
                    last_sp, last_rec, _ = ladder[-1]
                    nxt = last_sp["itopk"] * 2
                    if nxt <= max_itopk_map.get(kname, 32768):
                        cand = dict(last_sp, itopk=nxt)
                        ck = json.dumps(cand, sort_keys=True)
                        if ck not in existing_keys:
                            existing_keys.add(ck)
                            new_params.append(cand)
    return new_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Run filtered CAGRA benchmark stages")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--exe-dir", required=True)
    parser.add_argument("--dataset", required=True, choices=["deep10M-f16", "synth46M-f16p72"])
    parser.add_argument("--index-name", required=True)
    parser.add_argument("--degree", type=int, default=32)
    parser.add_argument("--inter-degree", type=int, default=64)
    parser.add_argument("--matrix", choices=["core", "full"], default="core")
    parser.add_argument("--stages", default="screen,refine,timing,finals")
    parser.add_argument("--filter-ids", default=None, help="Comma-separated filter ids to run")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    run_dir = Path(args.run_dir)
    cfg_dir = run_dir / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Record env.json once
    env_path = run_dir / "env.json"
    if not env_path.exists():
        nv = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        with open(env_path, "w") as f:
            json.dump({"dataset": args.dataset, "index": args.index_name, "nvidia_smi": nv}, f, indent=2)

    base_rows = 9990000 if args.dataset == "deep10M-f16" else 46499330
    idx_src = data_root / args.dataset / "index" / args.index_name
    filters = list(CORE_FILTERS) if args.matrix == "core" else (list(CORE_FILTERS) + list(EXTRA_FILTERS))
    if args.filter_ids:
        wanted = {x.strip() for x in args.filter_ids.split(",") if x.strip()}
        filters = [f for f in filters if f["id"] in wanted]
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    wide = True  # Wide itopk supported for clustered/label filters in build_arm_blocks

    for fspec in filters:
        fid = fspec["id"]
        ds_entry = ensure_filter_and_truth(data_root, args.dataset, fspec, base_rows)
        ds_full = ds_entry["name"]
        f_out_dir = run_dir / f"{ds_full}_{args.index_name}"
        f_out_dir.mkdir(parents=True, exist_ok=True)

        if fspec.get("auto_only"):
            arms = ["auto"]
        else:
            arms = ["scoreall", "scoreall_stock", "twohop", "twohop_stones", "auto"]
            if fspec["rate"] <= 0.005 and fspec["shape"] == "uniform" and "twohop_stones" in arms:
                arms.remove("twohop_stones")

        screen_jsons: Dict[str, Path] = {}
        if "screen" in stages:
            groups_dict = {}
            for arm in arms:
                raw_blocks = build_arm_blocks(
                    arm, fspec, wide=wide, auto_full=(args.matrix == "full" or fspec["rate"] >= 0.16 or fspec["shape"] != "uniform")
                )
                from cuvs_bench.backends._utils import expand_param_grid

                expanded = expand_param_grid(raw_blocks)
                groups_dict[arm] = [{k: [v] for k, v in p.items()} for p in inject_primers(expanded)]
            ds_yaml, algo_yaml = write_yaml_and_symlink(
                data_root, args.dataset, ds_entry, idx_src, args.index_name,
                args.degree, args.inter_degree, groups_dict, cfg_dir,
            )
            for arm in arms:
                jout = f_out_dir / f"cuvs_cagra,{arm},k10,bs64,t1,screen,rep0.json"
                if not jout.exists():
                    run_cuvs_bench_case(
                        data_root, ds_full, ds_yaml, algo_yaml, arm,
                        64, "latency", 1, "144x", args.exe_dir, jout,
                    )
                screen_jsons[arm] = jout
        else:
            for arm in arms:
                jout = f_out_dir / f"cuvs_cagra,{arm},k10,bs64,t1,screen,rep0.json"
                if jout.exists():
                    screen_jsons[arm] = jout

        if "refine" in stages and screen_jsons:
            refine_groups = {}
            for arm, sj in screen_jsons.items():
                if arm == "scoreall_stock":
                    continue
                extra_p = build_refined_params(arm, sj, fspec["rate"], wide=wide)
                if extra_p:
                    refine_groups[f"{arm}_refine"] = [
                        {k: [v] for k, v in p.items()} for p in inject_primers(extra_p)
                    ]
            if refine_groups:
                ds_yaml, algo_yaml = write_yaml_and_symlink(
                    data_root, args.dataset, ds_entry, idx_src, args.index_name,
                    args.degree, args.inter_degree, refine_groups, cfg_dir,
                )
                for rg in refine_groups:
                    jout = f_out_dir / f"cuvs_cagra,{rg},k10,bs64,t1,refine,rep0.json"
                    if not jout.exists():
                        run_cuvs_bench_case(
                            data_root, ds_full, ds_yaml, algo_yaml, rg,
                            64, "latency", 1, "144x", args.exe_dir, jout,
                        )

        # Merge screen + refine when selecting candidates
        merged_jsons: Dict[str, Path] = {}
        for arm in arms:
            base_j = screen_jsons.get(arm)
            ref_j = f_out_dir / f"cuvs_cagra,{arm}_refine,k10,bs64,t1,refine,rep0.json"
            if base_j and base_j.exists():
                if ref_j.exists():
                    with open(base_j) as fb, open(ref_j) as fr:
                        db, dr = json.load(fb), json.load(fr)
                    db["benchmarks"].extend(dr.get("benchmarks", []))
                    comb = f_out_dir / f"cuvs_cagra,{arm},k10,bs64,t1,screen_merged,rep0.json"
                    with open(comb, "w") as fc:
                        json.dump(db, fc)
                    merged_jsons[arm] = comb
                else:
                    merged_jsons[arm] = base_j

        candidates = select_candidates_from_screen(merged_jsons)
        batch_cfgs = list(BATCH_CFGS_ALL)
        if fspec["id"] in {c["id"] for c in CORE_FILTERS} and args.dataset == "deep10M-f16":
            batch_cfgs.extend(BATCH_CFGS_CORE_EXTRA)

        if "timing" in stages and candidates:
            timing_list = []
            for arm in arms:
                timing_list.extend(candidates.get(arm, []))
            if timing_list:
                t_primed = inject_primers(timing_list)
                ds_yaml, algo_yaml = write_yaml_and_symlink(
                    data_root, args.dataset, ds_entry, idx_src, args.index_name,
                    args.degree, args.inter_degree,
                    {"timing": [{k: [v] for k, v in p.items()} for p in t_primed]},
                    cfg_dir,
                )
                for bcfg in batch_cfgs:
                    jout = f_out_dir / f"cuvs_cagra,timing,k10,bs{bcfg['batch_size']},t{bcfg['threads']},{bcfg['name']},rep0.json"
                    if not jout.exists():
                        run_cuvs_bench_case(
                            data_root, ds_full, ds_yaml, algo_yaml, "timing",
                            bcfg["batch_size"], bcfg["mode"], bcfg["threads"],
                            bcfg["min_time_timing"], args.exe_dir, jout,
                        )

        if "finals" in stages and candidates:
            # Select top-2 per (arm, target) + nearest below from timing (if present) else screen
            final_by_arm: Dict[str, List[Dict[str, Any]]] = {}
            for arm in arms:
                # Use b64 timing or screen recall/qps
                tim_j = f_out_dir / "cuvs_cagra,timing,k10,bs64,t1,b64,rep0.json"
                src_j = tim_j if tim_j.exists() else merged_jsons.get(arm)
                if not src_j or not src_j.exists():
                    continue
                with open(src_j) as f:
                    d = json.load(f)
                arows = []
                for b in d.get("benchmarks", []):
                    if b.get("error_occurred"):
                        continue
                    sp = _case_params_from_bench(b)
                    if str(sp.get("label", "")).startswith("primer"):
                        continue
                    lbl_name = str(sp.get("label", ""))
                    if src_j == tim_j and lbl_name != arm and not (arm == "scoreall_stock" and lbl_name.startswith("scoreall_stock")) and not (arm == "auto" and lbl_name.startswith("auto")):
                        continue
                    arows.append((sp, float(b.get("Recall", 0.0)), float(b.get("items_per_second", 0.0))))
                ckeys = set()
                clist = []
                for tgt in TARGETS:
                    above = sorted([x for x in arows if x[1] >= tgt], key=lambda x: -x[2])
                    for sp, _, _ in above[:2]:
                        k = json.dumps(sp, sort_keys=True)
                        if k not in ckeys:
                            ckeys.add(k)
                            clist.append(sp)
                    below = sorted([x for x in arows if x[1] < tgt], key=lambda x: (-x[1], -x[2]))
                    if below:
                        k = json.dumps(below[0][0], sort_keys=True)
                        if k not in ckeys:
                            ckeys.add(k)
                            clist.append(below[0][0])
                final_by_arm[arm] = clist

            if any(final_by_arm.values()):
                for rep in range(3):
                    ordered_list: List[Dict[str, Any]] = []
                    if rep == 0:
                        for arm in arms:
                            ordered_list.extend(final_by_arm.get(arm, []))
                    elif rep == 1:
                        for arm in reversed(arms):
                            ordered_list.extend(reversed(final_by_arm.get(arm, [])))
                    else:
                        rot_arms = arms[1:] + arms[:1]
                        for arm in rot_arms:
                            ordered_list.extend(final_by_arm.get(arm, []))
                    f_primed = inject_primers(ordered_list)
                    ds_yaml, algo_yaml = write_yaml_and_symlink(
                        data_root, args.dataset, ds_entry, idx_src, args.index_name,
                        args.degree, args.inter_degree,
                        {"finals": [{k: [v] for k, v in p.items()} for p in f_primed]},
                        cfg_dir,
                    )
                    for bcfg in batch_cfgs:
                        jout = f_out_dir / f"cuvs_cagra,finals,k10,bs{bcfg['batch_size']},t{bcfg['threads']},{bcfg['name']},rep{rep}.json"
                        if not jout.exists():
                            run_cuvs_bench_case(
                                data_root, ds_full, ds_yaml, algo_yaml, "finals",
                                bcfg["batch_size"], bcfg["mode"], bcfg["threads"],
                                bcfg["min_time_final"], args.exe_dir, jout,
                            )


if __name__ == "__main__":
    main()
