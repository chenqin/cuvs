#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Proprietary
#
"""Summarize cuvs-bench filtered CAGRA JSON runs into CSV, Pareto frontiers, and Markdown reports."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SHARED_BITSET_CAVEAT = """## What a shared bitset does and does not show
- **Stage 1 covers uniform filters only.** Its results do not transfer to label or clustered filters.
- **One bitset for all queries gives SCORE_ALL an exact rate and two-hop the same bridge count for every query.** With one filter per query, the baseline must pick one rate for a mixed batch, and both methods run the `query_bitsets` path of MULTI_CTA, which stages 1 and 2 never execute.
- **Memory locality.** Above batch 1, one bitset stays hot for the whole batch; 64 to 1024 different bitsets do not. Two-hop reads more filter words per step, so the shared case may favour it.
- **Query regime.** A clustered filter with queries from the whole set measures queries far from the passing rows. The near-query cells measure the other regime, at clustered 1% and 4% only.
- **Label filters in stage 2** run every query under one label's bitset, so queries are not paired with the label they would use in production. Only stage 3 keeps the pairing.
- **`auto` cannot be combined with one filter per query**, so its results do not apply to that workload.
- **Recall definition note.** `cuvs-bench` measures id-based recall summed over all queries without tie handling (`distinct_matches / min(k, gt_count)`), whereas `fsbench` averages per-query recall and also reports a tie-adjusted variant. `Recall_se` is the per-query standard error (`std / sqrt(N_queries)`).
"""

TARGETS = (0.90, 0.95, 0.99)
TIE_BAND = 0.003
NOISE_SPREAD_LIMIT = 0.03

FILTER_CATALOG: Dict[str, Dict[str, Any]] = {
    "u001": {"shape": "uniform", "rate": 0.001, "stage": 2, "seed": 1001, "queries": "dataset"},
    "u005": {"shape": "uniform", "rate": 0.005, "stage": 2, "seed": 1006, "queries": "dataset"},
    "u01": {"shape": "uniform", "rate": 0.01, "stage": 2, "seed": 1002, "queries": "dataset"},
    "u02": {"shape": "uniform", "rate": 0.02, "stage": 1, "seed": 1007, "queries": "dataset"},
    "u02s2": {"shape": "uniform", "rate": 0.02, "stage": 2, "seed": 1007, "queries": "dataset"},
    "u04": {"shape": "uniform", "rate": 0.04, "stage": 1, "seed": 1003, "queries": "dataset"},
    "u04s2": {"shape": "uniform", "rate": 0.04, "stage": 2, "seed": 1003, "queries": "dataset"},
    "u08": {"shape": "uniform", "rate": 0.08, "stage": 1, "seed": 1008, "queries": "dataset"},
    "u10": {"shape": "uniform", "rate": 0.10, "stage": 1, "seed": 1009, "queries": "dataset"},
    "u16": {"shape": "uniform", "rate": 0.16, "stage": 1, "seed": 1004, "queries": "dataset"},
    "u25": {"shape": "uniform", "rate": 0.25, "stage": 1, "seed": 1010, "queries": "dataset"},
    "u50": {"shape": "uniform", "rate": 0.50, "stage": 1, "seed": 1005, "queries": "dataset"},
    "c001": {"shape": "clustered", "rate": 0.001, "stage": 2, "seed": 2003, "queries": "dataset"},
    "c01": {"shape": "clustered", "rate": 0.01, "stage": 2, "seed": 2001, "queries": "dataset"},
    "c04": {"shape": "clustered", "rate": 0.04, "stage": 2, "seed": 2002, "queries": "dataset"},
    "c16": {"shape": "clustered", "rate": 0.16, "stage": 2, "seed": 2004, "queries": "dataset"},
    "cn01": {"shape": "clustered", "rate": 0.01, "stage": 2, "seed": 2001, "queries": "near"},
    "cn04": {"shape": "clustered", "rate": 0.04, "stage": 2, "seed": 2002, "queries": "near"},
    "m04": {"shape": "mixed", "rate": 0.04, "stage": 2, "seed": 3001, "queries": "dataset"},
    "u01b": {"shape": "uniform", "rate": 0.01, "stage": 2, "seed": 4002, "queries": "dataset"},
    "u04b": {"shape": "uniform", "rate": 0.04, "stage": 1, "seed": 4003, "queries": "dataset"},
    "u16b": {"shape": "uniform", "rate": 0.16, "stage": 1, "seed": 4004, "queries": "dataset"},
    "d5000_low": {"shape": "label", "rate": None, "stage": 2, "seed": None, "queries": "dataset"},
    "d5000_mid": {"shape": "label", "rate": None, "stage": 2, "seed": None, "queries": "dataset"},
    "d5000_high": {"shape": "label", "rate": None, "stage": 2, "seed": None, "queries": "dataset"},
    "d5000": {"shape": "per_query_label", "rate": 0.02, "stage": 3, "seed": None, "queries": "per_query"},
    "rand01": {"shape": "per_query_uniform", "rate": 0.001, "stage": 3, "seed": None, "queries": "per_query"},
    "rand1": {"shape": "per_query_uniform", "rate": 0.01, "stage": 3, "seed": None, "queries": "per_query"},
    "rand10": {"shape": "per_query_uniform", "rate": 0.10, "stage": 3, "seed": None, "queries": "per_query"},
    "rand1f0-64q": {"shape": "shared_filter0", "rate": 0.01, "stage": 12, "seed": None, "queries": "dataset"},
}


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


def _effective_itopk(itopk: int, kernel: str, exp: str, rate_cfg: Any, pass_rate: float) -> int:
    if exp == "passing_two_hop" or kernel in ("single_cta", "multi_kernel"):
        return itopk
    if rate_cfg is None or rate_cfg == 0 or rate_cfg == 0.0:
        return itopk
    fr = (1.0 - pass_rate) if rate_cfg == "known" else float(rate_cfg)
    if fr <= 0.0:
        return itopk
    return max(itopk, int(round(itopk / max(1e-4, 1.0 - fr))))


def _canonical_arm(arm: str) -> str:
    if arm.startswith("scoreall_stock"):
        return "scoreall_stock"
    if arm.startswith("auto_stock"):
        return "auto_stock"
    if arm.startswith("scoreall"):
        return "scoreall"
    if arm.startswith("twohop_stones"):
        return "twohop_stones"
    if arm.startswith("twohop"):
        return "twohop"
    if arm.startswith("auto"):
        return "auto"
    if arm.startswith("s3_"):
        return arm
    return arm


def _parse_cell_meta(run_id: str, parent_name: str, dataset_full: str) -> Dict[str, Any]:
    # Examples:
    # deep10M-f16-u001_cagra_d32
    # synth46M-f16p72-c01_shard0_d32
    # synth46M-s3-d5000_shard0_d32
    # deep10M-f16-u01_upstream_d32 (inside upstream_spot_d32)
    if dataset_full.startswith("deep10M-f16"):
        ds = "deep10M-f16"
        rest = dataset_full[len("deep10M-f16-"):] if "-" in dataset_full[len("deep10M-f16"):] else dataset_full
    elif dataset_full.startswith("synth46M-s3-"):
        ds = "synth46M-f16p72"
        rest = dataset_full[len("synth46M-s3-"):]
    elif dataset_full.startswith("synth46M-g12-"):
        ds = "synth46M-f16p72"
        rest = dataset_full[len("synth46M-g12-"):]
    elif dataset_full.startswith("synth46M-f16p72-"):
        ds = "synth46M-f16p72"
        rest = dataset_full[len("synth46M-f16p72-"):]
    else:
        ds = dataset_full
        rest = dataset_full

    m = re.search(r"_(cagra_d\d+|shard\d+_d\d+|upstream_d\d+)$", parent_name)
    idx_name = m.group(1) if m else "cagra_d32"
    if "upstream" in run_id and idx_name == "cagra_d32":
        idx_name = "upstream_d32"

    fid = re.sub(r"-k\d+$", "", rest)
    meta = FILTER_CATALOG.get(fid, {"shape": "unknown", "rate": None, "stage": 0, "seed": None, "queries": "dataset"})
    if meta["stage"] == 1:
        fsource = f"seed={meta['seed']}"
    elif meta["stage"] == 2:
        fsource = f"file=filters/{fid}/filter.u32bin"
    elif meta["stage"] in (3, 12):
        fsource = f"file=fsbench/{fid}/filters.u32bin"
    else:
        fsource = ""

    return {
        "dataset": ds,
        "index": idx_name,
        "filter_id": fid,
        "filter_shape": meta["shape"],
        "query_regime": meta["queries"],
        "nominal_pass_rate": meta["rate"],
        "filter_source": fsource,
    }


def _normalize_stage(group: str, raw_stage: str, run_id: str) -> str:
    if "upstream" in run_id:
        return "upstream_spot"
    if group == "timing":
        return "timing"
    if group == "finals":
        return "finals"
    if raw_stage in ("screen", "refine", "timing", "finals"):
        return raw_stage
    if raw_stage.startswith("s3_"):
        return "stage3"
    if raw_stage == "g12":
        return "gate12"
    return raw_stage


def _pareto_frontier(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    sub = df.sort_values(["qps", "recall"], ascending=[False, False]).copy()
    keep = []
    best_r = -1.0
    for idx, row in sub.iterrows():
        if row["recall"] > best_r:
            best_r = row["recall"]
            keep.append(idx)
    return sub.loc[keep].sort_values("recall").reset_index(drop=True)


def _interp_qps_at_target(frontier: pd.DataFrame, target: float) -> Optional[float]:
    if frontier.empty:
        return None
    rs = frontier["recall"].to_numpy()
    qs = frontier["qps"].to_numpy()
    if rs.max() < target:
        return None
    if rs.min() >= target:
        return float(qs[0])
    for i in range(1, len(rs)):
        if rs[i - 1] <= target <= rs[i]:
            if rs[i] == rs[i - 1]:
                return float(qs[i])
            w = (target - rs[i - 1]) / (rs[i] - rs[i - 1])
            return float(qs[i - 1] * (1.0 - w) + qs[i] * w)
    return None


def _annotate_auto_and_noise(df: pd.DataFrame) -> pd.DataFrame:
    """Populate noisy, tie, and auto_resolved_to columns on the combined dataframe."""
    if df.empty:
        return df
    df = df.copy()

    # 1. Noisy flag on finals repetitions (same cell + setting repeated across rep 0,1,2)
    setting_cols = [
        "run_id", "parent_dir", "batch_size", "threads", "stage", "canon_arm",
        "kernel_requested", "nominal_itopk", "search_width", "max_iterations",
        "num_random_samplings", "two_hop_stone_gate", "filtering_rate_param",
    ]
    non_primer = (~df["primer"]) & (df["stage"] == "finals")
    df["noisy"] = False
    if non_primer.any():
        fin = df[non_primer].copy()
        fin["filtering_rate_param_str"] = fin["filtering_rate_param"].astype(str)
        gcols = [c if c != "filtering_rate_param" else "filtering_rate_param_str" for c in setting_cols]
        stats = fin.groupby(gcols)["qps"].agg(["count", "mean", "min", "max"])
        stats["spread"] = (stats["max"] - stats["min"]) / stats["mean"].clip(lower=1e-9)
        noisy_keys = set(stats[(stats["count"] >= 2) & (stats["spread"] > NOISE_SPREAD_LIMIT)].index)
        if noisy_keys:
            fin_keys = [tuple(row) for row in fin[gcols].to_numpy()]
            noisy_idx = [idx for idx, k in zip(fin.index, fin_keys) if k in noisy_keys]
            df.loc[noisy_idx, "noisy"] = True

    # 2. Auto resolution inference by matching recall to explicit scoreall vs twohop on same cell
    df["auto_resolved_to"] = ""
    df["auto_sampling_overhead_pct"] = np.nan

    clean = df[(~df["primer"]) & (~df["refine_ratio_gt_1"])]
    ref_sa = clean[clean["canon_arm"] == "scoreall"]
    ref_th = clean[clean["canon_arm"].isin(["twohop", "twohop_stones"])]
    auto_mask = clean["canon_arm"].isin(["auto", "auto_stock"])
    if auto_mask.any() and (not ref_sa.empty or not ref_th.empty):
        match_cols = [
            "run_id", "parent_dir", "batch_size", "threads", "kernel_resolved",
            "nominal_itopk", "search_width", "max_iterations", "num_random_samplings",
        ]
        sa_lookup = (
            ref_sa.groupby(match_cols, as_index=True)[["recall", "qps"]]
            .median()
            .to_dict("index")
            if not ref_sa.empty
            else {}
        )
        th_lookup = (
            ref_th.groupby(match_cols + ["two_hop_stone_gate"], as_index=True)[["recall", "qps"]]
            .median()
            .to_dict("index")
            if not ref_th.empty
            else {}
        )
        for idx, row in clean[auto_mask].iterrows():
            key_sa = tuple(row[c] for c in match_cols)
            key_th = key_sa + (row["two_hop_stone_gate"],)
            sa_m = sa_lookup.get(key_sa)
            th_m = th_lookup.get(key_th) or th_lookup.get(key_sa + (0.0,))
            r_auto = float(row["recall"])
            if sa_m and th_m:
                dsa = abs(r_auto - sa_m["recall"])
                dth = abs(r_auto - th_m["recall"])
                if abs(sa_m["recall"] - th_m["recall"]) < 0.002:
                    df.at[idx, "auto_resolved_to"] = "indistinguishable"
                elif dsa <= dth and dsa <= 0.005:
                    df.at[idx, "auto_resolved_to"] = "SCORE_ALL"
                    if sa_m["qps"] > 0:
                        df.at[idx, "auto_sampling_overhead_pct"] = 100.0 * (sa_m["qps"] - row["qps"]) / sa_m["qps"]
                elif dth < dsa and dth <= 0.005:
                    df.at[idx, "auto_resolved_to"] = "PASSING_TWO_HOP"
                    if th_m["qps"] > 0:
                        df.at[idx, "auto_sampling_overhead_pct"] = 100.0 * (th_m["qps"] - row["qps"]) / th_m["qps"]
                else:
                    df.at[idx, "auto_resolved_to"] = "mixed"
            elif sa_m and abs(r_auto - sa_m["recall"]) <= 0.005:
                df.at[idx, "auto_resolved_to"] = "SCORE_ALL"
            elif th_m and abs(r_auto - th_m["recall"]) <= 0.005:
                df.at[idx, "auto_resolved_to"] = "PASSING_TWO_HOP"

    df["tie"] = False
    return df


def load_all_runs(run_dirs: List[Path]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for run_dir in run_dirs:
        if not run_dir.exists():
            continue
        run_id = run_dir.name
        for jpath in sorted(run_dir.rglob("*.json")):
            if (
                jpath.name in ("env.json", "fsbench_crosscheck.json")
                or "screen_merged" in jpath.name
                or ".cfg." in jpath.name
            ):
                continue
            parent_name = jpath.parent.name
            if parent_name in ("cfg",):
                continue
            is_partial = jpath.name.endswith(".partial.json")
            stem = jpath.name[:-len(".partial.json")] if is_partial else jpath.stem
            parts = stem.split(",")
            if len(parts) < 6:
                continue
            group = parts[1]
            k_val = int(parts[2].lstrip("k")) if parts[2].startswith("k") else 10
            bs = int(parts[3].replace("bs", ""))
            threads = int(parts[4].replace("t", ""))
            raw_stage = parts[5]
            rep = int(parts[6].replace("rep", "")) if len(parts) > 6 and parts[6].startswith("rep") else 0
            stage = _normalize_stage(group, raw_stage, run_id)

            try:
                with open(jpath) as f:
                    data = json.load(f)
            except Exception:
                continue

            ctx = data.get("context", {})
            dataset_full = str(ctx.get("dataset", parent_name))
            meta = _parse_cell_meta(run_id, parent_name, dataset_full)
            pass_count = ctx.get("filter_pass_count")
            n_rows_guess = 46499330 if meta["dataset"].startswith("synth46M") else 9990000
            actual_pass_rate = float(pass_count) / n_rows_guess if pass_count is not None else meta["nominal_pass_rate"]
            sm_count = int(ctx.get("gpu_sm_count", 148))

            for b in data.get("benchmarks", []):
                if b.get("error_occurred"):
                    continue
                lbl = _parse_label_kv(b.get("label", ""))
                arm = str(lbl.get("label", group))
                is_primer = arm.startswith("primer")
                kernel_req = str(lbl.get("algo", "multi_cta"))
                kernel_res = ("single_cta" if bs == 1 else "multi_cta") if kernel_req == "auto" else kernel_req
                exp = str(lbl.get("filter_expansion", "score_all"))
                itopk = int(b.get("itopk", 64))
                rate_cfg = b.get("filtering_rate", lbl.get("filtering_rate"))
                eff_itopk = _effective_itopk(itopk, kernel_res, exp, rate_cfg, actual_pass_rate or 0.1)
                qps = float(b.get("items_per_second", 0.0))
                tot_q = float(b.get("total_queries", 0.0))
                e2e = float(b.get("end_to_end", 0.0))
                e2e_qps = tot_q / e2e if e2e > 0 else qps
                qps_gap_gt_2 = abs(qps - e2e_qps) / max(1e-9, e2e_qps) > 0.02 if e2e > 0 else False
                refine_r = float(b.get("refine_ratio", 1.0))

                rows.append(
                    {
                        "run_id": run_id,
                        "dataset": meta["dataset"],
                        "index": meta["index"],
                        "filter_id": meta["filter_id"],
                        "filter_shape": meta["filter_shape"],
                        "query_regime": meta["query_regime"],
                        "nominal_pass_rate": meta["nominal_pass_rate"],
                        "actual_pass_rate": actual_pass_rate,
                        "filter_source": meta["filter_source"],
                        "dataset_filter": dataset_full,
                        "parent_dir": parent_name,
                        "stage": stage,
                        "raw_stage": raw_stage,
                        "rep": rep,
                        "group": group,
                        "k": k_val,
                        "arm": arm,
                        "canon_arm": _canonical_arm(arm),
                        "batch_size": bs,
                        "threads": threads,
                        "kernel_requested": kernel_req,
                        "kernel_resolved": kernel_res,
                        "filter_expansion": exp,
                        "nominal_itopk": itopk,
                        "effective_itopk": eff_itopk,
                        "search_width": int(b.get("search_width", 1)),
                        "max_iterations": int(b.get("max_iterations", 0)),
                        "num_random_samplings": int(b.get("num_random_samplings", 1)),
                        "two_hop_bridges": b.get("two_hop_bridges", lbl.get("two_hop_bridges", "")),
                        "two_hop_stone_gate": float(b.get("two_hop_stone_gate", lbl.get("two_hop_stone_gate", 0.0))),
                        "filtering_rate_param": rate_cfg if rate_cfg is not None else "",
                        "recall": float(b.get("Recall", 0.0)),
                        "recall_se": float(b.get("Recall_se", 0.0)),
                        "qps": qps,
                        "e2e_qps": e2e_qps,
                        "mean_latency_ms": float(b.get("Latency", 0.0)) * 1000.0,
                        "latency_p50_ms": b.get("latency_p50_ms"),
                        "latency_p99_ms": b.get("latency_p99_ms"),
                        "gpu_time_s": float(b.get("GPU", 0.0)),
                        "total_queries": int(tot_q),
                        "gt_short_queries": int(b.get("gt_short_queries", 0)),
                        "primer": is_primer,
                        "qps_gap_gt_2pct": qps_gap_gt_2,
                        "refine_ratio_gt_1": refine_r > 1.0 + 1e-6,
                        "partial": is_partial,
                        "sm_count": sm_count,
                    }
                )
    df = pd.DataFrame(rows)
    return _annotate_auto_and_noise(df)


def _select_preferred_stage(bdf: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    for stage_name in ("finals", "timing", "stage3", "upstream_spot", "gate12"):
        sub = bdf[bdf["stage"] == stage_name]
        if not sub.empty:
            return sub, stage_name
    return bdf, "screen"


def _aggregate_arm(adf: pd.DataFrame) -> pd.DataFrame:
    setting_cols = [
        "kernel_requested", "nominal_itopk", "search_width",
        "max_iterations", "num_random_samplings", "two_hop_stone_gate",
    ]
    return (
        adf.groupby(setting_cols, as_index=False)
        .agg(
            qps=("qps", "median"),
            qps_min=("qps", "min"),
            qps_max=("qps", "max"),
            qps_mean=("qps", "mean"),
            recall=("recall", "mean"),
            recall_se=("recall_se", "mean"),
            eff_itopk=("effective_itopk", "first"),
            kernel=("kernel_resolved", "first"),
            lat=("mean_latency_ms", "median"),
            p50=("latency_p50_ms", "median"),
            p99=("latency_p99_ms", "median"),
            reps=("rep", "nunique"),
            noisy=("noisy", "any"),
        )
    )


def _best_row_for_target(
    agg: pd.DataFrame, frontier: pd.DataFrame, tgt: float
) -> Optional[Dict[str, Any]]:
    if agg.empty:
        return None
    reach = agg[agg["recall"] >= tgt]
    if reach.empty:
        r = agg.sort_values(["recall", "qps"], ascending=[False, False]).iloc[0]
        return {"reached": False, "row": r, "iqps": None}
    r = reach.sort_values("qps", ascending=False).iloc[0]
    iqps = _interp_qps_at_target(frontier, tgt)
    return {"reached": True, "row": r, "iqps": iqps}


def _collect_cell_winners(clean: pd.DataFrame) -> pd.DataFrame:
    """Build per-(run_id, parent_dir, batch_cfg, target, arm) summary table."""
    arms_order = ["scoreall", "scoreall_stock", "twohop", "twohop_stones", "auto", "auto_stock"]
    summary_rows: List[Dict[str, Any]] = []

    for (run_id, ds_dir_name), gdf in clean.groupby(["run_id", "parent_dir"]):
        first = gdf.iloc[0]
        for (bs, thr), bdf in gdf.groupby(["batch_size", "threads"]):
            bcfg_name = f"b{bs}" if thr == 1 else f"b{bs}x{thr}"
            use_df, src_stage = _select_preferred_stage(bdf)

            arm_results: Dict[str, Dict[float, Dict[str, Any]]] = {}
            for arm in arms_order:
                adf = use_df[use_df["canon_arm"] == arm]
                if adf.empty:
                    continue
                agg = _aggregate_arm(adf)
                fr = _pareto_frontier(agg)
                arm_results[arm] = {}
                for tgt in TARGETS:
                    res = _best_row_for_target(agg, fr, tgt)
                    if res is not None:
                        arm_results[arm][tgt] = res

            for tgt in TARGETS:
                # Check tie within 0.003 recall between scoreall and twohop arms
                sa = arm_results.get("scoreall", {}).get(tgt)
                th = arm_results.get("twohop", {}).get(tgt)
                ths = arm_results.get("twohop_stones", {}).get(tgt)
                tie_vs_th = (
                    sa is not None and th is not None
                    and abs(float(sa["row"]["recall"]) - float(th["row"]["recall"])) <= TIE_BAND
                )
                tie_vs_ths = (
                    sa is not None and ths is not None
                    and abs(float(sa["row"]["recall"]) - float(ths["row"]["recall"])) <= TIE_BAND
                )
                for arm, tgt_map in arm_results.items():
                    res = tgt_map.get(tgt)
                    if res is None:
                        continue
                    r = res["row"]
                    spread = (r["qps_max"] - r["qps_min"]) / max(1e-9, r["qps_mean"]) if r["reps"] >= 2 else 0.0
                    is_tie = (arm in ("scoreall", "twohop") and tie_vs_th) or (arm == "twohop_stones" and tie_vs_ths)
                    summary_rows.append(
                        {
                            "run_id": run_id,
                            "dataset": first["dataset"],
                            "index": first["index"],
                            "filter_id": first["filter_id"],
                            "filter_shape": first["filter_shape"],
                            "query_regime": first["query_regime"],
                            "nominal_pass_rate": first["nominal_pass_rate"],
                            "actual_pass_rate": first["actual_pass_rate"],
                            "parent_dir": ds_dir_name,
                            "batch_cfg": bcfg_name,
                            "batch_size": int(bs),
                            "threads": int(thr),
                            "stage": src_stage,
                            "k": int(first["k"]),
                            "target": tgt,
                            "arm": arm,
                            "reached": res["reached"],
                            "qps": float(r["qps"]) if res["reached"] else None,
                            "qps_min": float(r["qps_min"]) if res["reached"] else None,
                            "qps_max": float(r["qps_max"]) if res["reached"] else None,
                            "interp_qps": res["iqps"],
                            "recall": float(r["recall"]),
                            "recall_se": float(r["recall_se"]),
                            "eff_itopk": int(r["eff_itopk"]),
                            "nominal_itopk": int(r["nominal_itopk"]),
                            "kernel": str(r["kernel"]),
                            "search_width": int(r["search_width"]),
                            "max_iterations": int(r["max_iterations"]),
                            "num_random_samplings": int(r["num_random_samplings"]),
                            "stone_gate": float(r["two_hop_stone_gate"]),
                            "mean_lat_ms": float(r["lat"]),
                            "p50_ms": None if pd.isna(r["p50"]) else float(r["p50"]),
                            "p99_ms": None if pd.isna(r["p99"]) else float(r["p99"]),
                            "reps": int(r["reps"]),
                            "rep_spread_pct": 100.0 * spread,
                            "noisy": bool(r["noisy"] or spread > NOISE_SPREAD_LIMIT),
                            "tie_flag": bool(is_tie),
                        }
                    )
    return pd.DataFrame(summary_rows)


def _write_cell_reports(clean: pd.DataFrame, winners: pd.DataFrame, out_dir: Path) -> None:
    for (run_id, ds_dir_name), gdf in clean.groupby(["run_id", "parent_dir"]):
        first = gdf.iloc[0]
        ds_sub = f"{first['dataset']}_{first['index']}"
        if "upstream" in run_id:
            ds_sub = "upstream_spot_d32"
        elif first["query_regime"] == "per_query" or "stage3" in run_id:
            ds_sub = "stage3_synth46M"
        cell_dir = out_dir / ds_sub
        cell_dir.mkdir(parents=True, exist_ok=True)
        fdir = out_dir / "frontier" / ds_sub
        fdir.mkdir(parents=True, exist_ok=True)

        lines = [
            f"# {first['dataset']} / {first['filter_id']} (`{first['index']}`, k={int(first['k'])}, run=`{run_id}`)",
            "",
            f"- **Shape / Regime**: `{first['filter_shape']}` / `{first['query_regime']}` "
            f"(nominal pass={first['nominal_pass_rate']}, actual={first['actual_pass_rate']:.5f}, source=`{first['filter_source']}`)"
            if pd.notna(first["actual_pass_rate"])
            else f"- **Shape / Regime**: `{first['filter_shape']}` / `{first['query_regime']}`",
            "",
            SHARED_BITSET_CAVEAT,
        ]

        cw = winners[(winners["run_id"] == run_id) & (winners["parent_dir"] == ds_dir_name)]
        for (bs, thr), bdf in gdf.groupby(["batch_size", "threads"]):
            bcfg_name = f"b{bs}" if thr == 1 else f"b{bs}x{thr}"
            use_df, src_stage = _select_preferred_stage(bdf)

            # Save frontier CSV per arm
            arm_frontiers = []
            for arm, adf in use_df.groupby("canon_arm"):
                agg = _aggregate_arm(adf)
                fr = _pareto_frontier(agg)
                fr["canon_arm"] = arm
                arm_frontiers.append(fr)
            if arm_frontiers:
                pd.concat(arm_frontiers, ignore_index=True).to_csv(
                    fdir / f"{ds_dir_name},{bcfg_name}.csv", index=False
                )

            bw = cw[cw["batch_cfg"] == bcfg_name]
            lines.append(f"## Batch config: `{bcfg_name}` (batch={bs}, threads={thr}, stage={src_stage})")
            lines.append("")
            lines.append("| Target | Arm | Best QPS | Interp QPS | Recall +/- SE | Eff itopk | Kernel | Mean Lat (ms) | Flags | Setting |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")

            for tgt in TARGETS:
                tw = bw[bw["target"] == tgt]
                if tw.empty:
                    continue
                for _, row in tw.iterrows():
                    flags = []
                    if row["tie_flag"]:
                        flags.append("tie")
                    if row["noisy"]:
                        flags.append(f"noisy({row['rep_spread_pct']:.1f}%)")
                    flag_s = ",".join(flags) if flags else "-"
                    qps_s = f"{row['qps']:,.0f}" if row["reached"] else "not reached"
                    iqps_s = f"{row['interp_qps']:,.0f}" if pd.notna(row["interp_qps"]) else "-"
                    set_s = f"itopk={int(row['nominal_itopk'])},sw={int(row['search_width'])},it={int(row['max_iterations'])},rs={int(row['num_random_samplings'])}"
                    if row["stone_gate"] > 0:
                        set_s += f",sg={row['stone_gate']:.0f}"
                    lines.append(
                        f"| {tgt:.2f} | {row['arm']} | {qps_s} | {iqps_s} | "
                        f"{row['recall']:.4f} +/- {row['recall_se']:.4f} | {int(row['eff_itopk'])} | "
                        f"{row['kernel']} | {row['mean_lat_ms']:.3f} | {flag_s} | {set_s} |"
                    )

                sa_r = tw[(tw["arm"] == "scoreall") & tw["reached"]]
                th_r = tw[(tw["arm"] == "twohop") & tw["reached"]]
                ths_r = tw[(tw["arm"] == "twohop_stones") & tw["reached"]]
                best_th_cands = pd.concat([th_r, ths_r], ignore_index=True)
                if not sa_r.empty and not th_r.empty:
                    sa = sa_r.iloc[0]
                    th = th_r.iloc[0]
                    med_ratio = th["qps"] / sa["qps"]
                    rmin = th["qps_min"] / max(1e-9, sa["qps_max"])
                    rmax = th["qps_max"] / max(1e-9, sa["qps_min"])
                    lines.append(
                        f"| {tgt:.2f} | **ratio (twohop/scoreall)** | **{med_ratio:.2f}x** (range {rmin:.2f}x..{rmax:.2f}x) | - | - | - | - | - | {'tie' if th['tie_flag'] else '-'} | - |"
                    )
                if not sa_r.empty and not best_th_cands.empty:
                    sa = sa_r.iloc[0]
                    bth = best_th_cands.sort_values("qps", ascending=False).iloc[0]
                    if bth["arm"] != "twohop":
                        med_ratio = bth["qps"] / sa["qps"]
                        lines.append(
                            f"| {tgt:.2f} | **ratio ({bth['arm']}/scoreall)** | **{med_ratio:.2f}x** | - | - | - | - | - | - | - |"
                        )
            lines.append("")

        sfile = cell_dir / f"{ds_dir_name}.md"
        sfile.write_text("\n".join(lines))
        print(f"Wrote {sfile}")


def _write_dataset_overviews(clean: pd.DataFrame, winners: pd.DataFrame, out_dir: Path) -> None:
    if winners.empty:
        return
    # Group by (dataset, index, k, is_stage3) excluding upstream_spot & gate12
    main_w = winners[(winners["stage"] != "upstream_spot") & (winners["stage"] != "gate12")].copy()
    main_clean = clean[(clean["stage"] != "upstream_spot") & (clean["stage"] != "gate12")].copy()
    main_w["is_s3"] = main_w["stage"] == "stage3"

    for (ds, idx_name, k_val, is_s3), dw in main_w.groupby(["dataset", "index", "k", "is_s3"]):
        sub_dir = out_dir / ("stage3_synth46M" if is_s3 else f"{ds}_{idx_name}")
        sub_dir.mkdir(parents=True, exist_ok=True)
        title_suffix = f"Stage 3 Per-Query, k={int(k_val)}" if is_s3 else f"`{idx_name}`, k={int(k_val)}"
        lines = [
            f"# Overview: {ds} ({title_suffix})",
            "",
            SHARED_BITSET_CAVEAT,
        ]

        for bcfg in ["b64x8", "b64", "b1", "b8", "b1x8", "b1024", "b1024x8"]:
            bw = dw[dw["batch_cfg"] == bcfg]
            if bw.empty:
                continue
            lines.append(f"## Two-Hop vs Score-All Summary (`{bcfg}`)")
            lines.append("")
            lines.append("| Filter | Shape | Query | Pass % | Target | ScoreAll QPS | Stock QPS | TwoHop QPS | TwoHop+Stones QPS | Best TwoHop / ScoreAll |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")

            cells = (
                bw[["filter_id", "filter_shape", "query_regime", "actual_pass_rate"]]
                .drop_duplicates()
                .sort_values(["filter_shape", "query_regime", "actual_pass_rate", "filter_id"])
            )
            for _, c in cells.iterrows():
                fid = c["filter_id"]
                fw = bw[bw["filter_id"] == fid]
                for tgt in TARGETS:
                    tw = fw[fw["target"] == tgt]
                    if tw.empty:
                        continue
                    def _q(arm: str) -> str:
                        r = tw[tw["arm"] == arm]
                        if r.empty:
                            return "-"
                        rr = r.iloc[0]
                        if not rr["reached"]:
                            return f"<{tgt:.2f} ({rr['recall']:.3f})"
                        return f"{rr['qps']:,.0f}"

                    def _qv(arm: str) -> Optional[float]:
                        r = tw[(tw["arm"] == arm) & tw["reached"]]
                        return float(r.iloc[0]["qps"]) if not r.empty else None

                    sa_q = _qv("scoreall")
                    th_q = _qv("twohop")
                    ths_q = _qv("twohop_stones")
                    best_th = max([x for x in (th_q, ths_q) if x is not None], default=None)
                    ratio_s = f"**{best_th / sa_q:.2f}x**" if (sa_q and best_th) else "-"
                    lines.append(
                        f"| {fid} | {c['filter_shape']} | {c['query_regime']} | {100.0*(c['actual_pass_rate'] or 0):.3f}% | "
                        f"{tgt:.2f} | {_q('scoreall')} | {_q('scoreall_stock')} | {_q('twohop')} | {_q('twohop_stones')} | {ratio_s} |"
                    )
            lines.append("")

        # Uniform vs Clustered side-by-side at b64x8 and b64 (rates 0.1%, 1%, 4%, 16%)
        for bcfg in ("b64x8", "b64"):
            bw = dw[(dw["batch_cfg"] == bcfg) & (dw["target"] == 0.95) & (dw["query_regime"] == "dataset")]
            if bw.empty:
                continue
            has_pair = False
            pair_lines = [
                f"## Uniform vs Clustered vs Mixed Side-by-Side (`{bcfg}`, recall >= 0.95)",
                "",
                "| Rate | Uniform TwoHop/SA | Clustered TwoHop/SA | Uniform Best TwoHop QPS | Clustered Best TwoHop QPS | Uniform SA QPS | Clustered SA QPS |",
                "|---|---|---|---|---|---|---|",
            ]
            for rate_val, label in ((0.001, "0.1%"), (0.01, "1%"), (0.04, "4%"), (0.16, "16%")):
                u = bw[(bw["filter_shape"] == "uniform") & (np.isclose(bw["nominal_pass_rate"].fillna(-1), rate_val))]
                cl = bw[(bw["filter_shape"] == "clustered") & (np.isclose(bw["nominal_pass_rate"].fillna(-1), rate_val))]
                if u.empty or cl.empty:
                    continue
                has_pair = True
                def _best(df_sub):
                    sa = df_sub[(df_sub["arm"] == "scoreall") & df_sub["reached"]]
                    th = df_sub[df_sub["arm"].isin(["twohop", "twohop_stones"]) & df_sub["reached"]]
                    sq = float(sa["qps"].max()) if not sa.empty else None
                    tq = float(th["qps"].max()) if not th.empty else None
                    ratio = f"{tq/sq:.2f}x" if (sq and tq) else "-"
                    return ratio, (f"{tq:,.0f}" if tq else "-"), (f"{sq:,.0f}" if sq else "-")
                ur, ut, us = _best(u)
                cr, ct, cs = _best(cl)
                pair_lines.append(f"| {label} | {ur} | {cr} | {ut} | {ct} | {us} | {cs} |")
            if has_pair:
                lines.extend(pair_lines)
                lines.append("")

        # Auto resolution summary across filters
        auto_sub = main_clean[
            (main_clean["dataset"] == ds)
            & (main_clean["index"] == idx_name)
            & (main_clean["k"] == k_val)
            & ((main_clean["stage"] == "stage3") == is_s3)
            & (main_clean["canon_arm"] == "auto")
            & (~main_clean["primer"])
        ]
        if not auto_sub.empty:
            lines.append("## `auto` Mode Resolution Summary")
            lines.append("")
            lines.append("| Filter | Shape | Pass % | Resolved Modes | Mean Overhead vs Explicit (%) |")
            lines.append("|---|---|---|---|---|")
            for fid, adf in auto_sub.groupby("filter_id"):
                vc = adf[adf["auto_resolved_to"] != ""]["auto_resolved_to"].value_counts().to_dict()
                vc_s = ", ".join(f"{k}:{v}" for k, v in vc.items()) if vc else "unmatched"
                ov = adf["auto_sampling_overhead_pct"].dropna()
                ov_s = f"{ov.mean():+.1f}%" if not ov.empty else "-"
                first_a = adf.iloc[0]
                lines.append(
                    f"| {fid} | {first_a['filter_shape']} | {100.0*(first_a['actual_pass_rate'] or 0):.3f}% | {vc_s} | {ov_s} |"
                )
            lines.append("")

        ov_name = "overview.md" if int(k_val) == 10 else f"overview_k{int(k_val)}.md"
        ov_file = sub_dir / ov_name
        ov_file.write_text("\n".join(lines))
        print(f"Wrote {ov_file}")

    # k-sweep comparison across k = 10, 1024, 10240 (where available)
    if len(main_w["k"].unique()) > 1:
        ks_present = sorted(int(x) for x in main_w["k"].unique())
        klines = [
            f"# Filtered CAGRA k-Sweep Comparison (k={ks_present}, `recall >= 0.90` & `0.95`)",
            "",
            "> Note: cuVS `SCORE_ALL` (`cagra::search` default top-k selector `_cuann_find_topk`) supports up to `k = 1024`; `k = 10240` runs `PASSING_TWO_HOP` with `select_topk = false` (and `cuvs::selection::select_k` when `itopk > k`).",
            "",
            "| Dataset | Filter | Batch | k | Target | ScoreAll QPS | TwoHop QPS | TwoHop+Stones QPS | TwoHop/SA |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        kw = main_w[(main_w["batch_cfg"].isin(["b64", "b64x8"])) & (main_w["target"].isin([0.90, 0.95]))]
        multi_k_pairs = {
            (ds, ix, fid)
            for (ds, ix, fid), grp in kw.groupby(["dataset", "index", "filter_id"])
            if grp["k"].nunique() > 1
        }
        kw = kw[kw.apply(lambda r: (r["dataset"], r["index"], r["filter_id"]) in multi_k_pairs, axis=1)]
        for (ds, ix, fid, bcfg, k_v, tgt), sub in kw.groupby(["dataset", "index", "filter_id", "batch_cfg", "k", "target"]):
            def _qk(arm):
                r = sub[sub["arm"] == arm]
                if r.empty:
                    return "-"
                rr = r.iloc[0]
                return f"{rr['qps']:,.0f}" if rr["reached"] else f"<{tgt:.2f} ({rr['recall']:.3f})"
            def _qkv(arm):
                r = sub[(sub["arm"] == arm) & sub["reached"]]
                return float(r.iloc[0]["qps"]) if not r.empty else None
            sa = _qkv("scoreall")
            bth = max([x for x in (_qkv("twohop"), _qkv("twohop_stones")) if x is not None], default=None)
            rat = f"**{bth/sa:.2f}x**" if (sa and bth) else "-"
            klines.append(
                f"| {ds} ({ix}) | {fid} | {bcfg} | {int(k_v)} | {tgt:.2f} | {_qk('scoreall')} | {_qk('twohop')} | {_qk('twohop_stones')} | {rat} |"
            )
        kcomp = out_dir / "k_sweep_comparison.md"
        kcomp.write_text("\n".join(klines))
        print(f"Wrote {kcomp}")

    # Also deep10M d32 vs d64 comparison if both exist
    d10_w = main_w[(main_w["dataset"] == "deep10M-f16") & (main_w["k"] == 10) & (main_w["batch_cfg"].isin(["b64", "b64x8"])) & (main_w["target"] == 0.95)]
    if set(d10_w["index"].unique()) >= {"cagra_d32", "cagra_d64"}:
        lines = [
            "# deep10M-f16 Degree-32 vs Degree-64 Comparison (`recall >= 0.95`)",
            "",
            "| Batch | Filter | d32 ScoreAll QPS | d64 ScoreAll QPS | d32 TwoHop QPS | d64 TwoHop QPS | d32 Stones QPS | d64 Stones QPS |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for bcfg in ("b64", "b64x8"):
            bw = d10_w[d10_w["batch_cfg"] == bcfg]
            for fid in sorted(bw["filter_id"].unique()):
                fw = bw[bw["filter_id"] == fid]
                if set(fw["index"].unique()) < {"cagra_d32", "cagra_d64"}:
                    continue
                def _g(ix, arm):
                    sub = fw[(fw["index"] == ix) & (fw["arm"] == arm) & fw["reached"]]
                    return f"{sub.iloc[0]['qps']:,.0f}" if not sub.empty else "-"
                lines.append(
                    f"| {bcfg} | {fid} | {_g('cagra_d32','scoreall')} | {_g('cagra_d64','scoreall')} | "
                    f"{_g('cagra_d32','twohop')} | {_g('cagra_d64','twohop')} | "
                    f"{_g('cagra_d32','twohop_stones')} | {_g('cagra_d64','twohop_stones')} |"
                )
        dcomp = out_dir / "deep10M_d32_vs_d64.md"
        dcomp.write_text("\n".join(lines))
        print(f"Wrote {dcomp}")


def _write_crosscheck(clean: pd.DataFrame, winners: pd.DataFrame, run_dirs: List[Path], out_dir: Path) -> None:
    lines = ["# Cross-Check Reports (Upstream Spot Check & Gate 12 vs `fsbench`)", ""]

    # 1. Upstream spot check vs Fork
    up_rows = clean[clean["run_id"].str.contains("upstream")]
    fk_rows = clean[(clean["dataset"] == "deep10M-f16") & (clean["index"] == "cagra_d32") & (clean["k"] == 10)]
    if not up_rows.empty and not fk_rows.empty:
        lines.append("## 1. Upstream (`99f8f00e66`) vs Fork (`cuvs-bench-filter`) Spot Check (`deep10M-f16`, `cagra_d32`)")
        lines.append("")
        lines.append("| Filter | Batch | Arm | Kernel | itopk/sw/it/rs | Upstream Recall | Fork Recall | Delta Recall | Upstream QPS | Fork QPS | Fork/Up QPS |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        def _norm_rate(v: Any) -> str:
            if v == "known":
                return "known"
            try:
                return "0" if float(v) == 0.0 else str(v)
            except Exception:
                return "0"
        for _, ur in up_rows.iterrows():
            ur_rate = _norm_rate(ur["filtering_rate_param"])
            fk = fk_rows[
                (fk_rows["filter_id"] == ur["filter_id"])
                & (fk_rows["batch_size"] == ur["batch_size"])
                & (fk_rows["threads"] == ur["threads"])
                & (fk_rows["canon_arm"] == ur["canon_arm"])
                & (fk_rows["kernel_resolved"] == ur["kernel_resolved"])
                & (fk_rows["nominal_itopk"] == ur["nominal_itopk"])
                & (fk_rows["search_width"] == ur["search_width"])
                & (fk_rows["max_iterations"] == ur["max_iterations"])
                & (fk_rows["num_random_samplings"] == ur["num_random_samplings"])
                & (fk_rows["filtering_rate_param"].map(_norm_rate) == ur_rate)
                & (fk_rows["stage"].isin(["finals", "timing", "screen"]))
            ]
            if fk.empty:
                continue
            fk_sub = fk[fk["stage"] == "finals"]
            if fk_sub.empty:
                fk_sub = fk[fk["stage"] == "timing"]
            if fk_sub.empty:
                fk_sub = fk
            f_rec = float(fk_sub["recall"].mean())
            f_qps = float(fk_sub["qps"].median())
            bcfg = f"b{int(ur['batch_size'])}" if ur["threads"] == 1 else f"b{int(ur['batch_size'])}x{int(ur['threads'])}"
            cfg_s = f"{int(ur['nominal_itopk'])}/{int(ur['search_width'])}/{int(ur['max_iterations'])}/{int(ur['num_random_samplings'])}"
            lines.append(
                f"| {ur['filter_id']} | {bcfg} | {ur['arm']} | {ur['kernel_resolved']} | {cfg_s} | "
                f"{ur['recall']:.4f} | {f_rec:.4f} | {f_rec - ur['recall']:+.4f} | "
                f"{ur['qps']:,.0f} | {f_qps:,.0f} | {f_qps / max(1e-9, ur['qps']):.3f}x |"
            )
        lines.append("")

    # 2. Gate 12: fsbench vs cuvs-bench
    fsb_files = [rd / "gate12_crosscheck_v2" / "fsbench_crosscheck.json" for rd in run_dirs]
    fsb_files = [p for p in fsb_files if p.exists()]
    if not fsb_files:
        fsb_files = [p for rd in run_dirs for p in rd.rglob("fsbench_crosscheck.json")]
    if fsb_files:
        fsb_rows = []
        for p in fsb_files:
            with open(p) as f:
                fsb_rows.extend(json.load(f))
        lines.append("## 2. Gate 12 Cross-Check: `cuvs-bench` vs `fsbench` (`synth46M` `shard0_d32`)")
        lines.append("")
        lines.append("| Mode | Filter Set | Sharing | Queries | Batch/Thr | itopk | fsbench Recall | cuvs-bench Recall | Delta Recall | fsbench QPS | cuvs-bench QPS | cuvs/fsb QPS |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for fr in fsb_rows:
            fset = fr.get("filter_set")
            sharing = fr.get("sharing")
            nq = int(fr.get("queries", 256))
            bs = int(fr.get("batch", 64))
            thr = int(fr.get("threads", 1))
            itopk = int(fr.get("itopk", 64))
            flt = fr.get("filter")
            arm_want = "scoreall" if flt == "bitset" else "twohop_stones"
            if sharing == "batch-first" and nq == 64:
                csub = clean[
                    (clean["filter_id"] == "rand1f0-64q")
                    & (clean["canon_arm"].str.startswith("g12_"))
                    & (clean["nominal_itopk"] == itopk)
                    & (clean["batch_size"] == bs)
                    & (clean["threads"] == thr)
                ]
            else:
                csub = clean[
                    (clean["filter_id"] == fset)
                    & (clean["stage"] == "stage3")
                    & (clean["canon_arm"] == arm_want)
                    & (clean["nominal_itopk"] == itopk)
                    & (clean["batch_size"] == bs)
                    & (clean["threads"] == thr)
                ]
            if csub.empty:
                c_rec, c_qps = None, None
            else:
                c_rec = float(csub.iloc[0]["recall"])
                c_qps = float(csub.iloc[0]["qps"])
            crec_s = f"{c_rec:.4f}" if c_rec is not None else "-"
            drec_s = f"{c_rec - fr['recall']:+.4f}" if c_rec is not None else "-"
            cqps_s = f"{c_qps:,.0f}" if c_qps is not None else "-"
            rqps_s = f"{c_qps / fr['qps']:.2f}x" if (c_qps is not None and fr.get("qps", 0) > 0) else "-"
            lines.append(
                f"| {flt} | {fset} | {sharing} | {nq} | bs={bs},t={thr} | {itopk} | "
                f"{fr['recall']:.4f} | {crec_s} | {drec_s} | {fr['qps']:,.0f} | {cqps_s} | {rqps_s} |"
            )
        lines.append("")

    cc_file = out_dir / "crosscheck.md"
    cc_file.write_text("\n".join(lines))
    print(f"Wrote {cc_file}")


def write_reports(df: pd.DataFrame, run_dirs: List[Path], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if df.empty:
        print("No rows found.")
        return

    clean = df[(~df["primer"]) & (~df["refine_ratio_gt_1"])].copy()
    if clean.empty:
        df.to_csv(out_dir / "all_cases.csv", index=False)
        print("No non-primer rows found.")
        return

    winners = _collect_cell_winners(clean)
    # Propagate tie flags back to all_cases rows matching tie cell+setting
    if not winners.empty and winners["tie_flag"].any():
        tie_cells = set(
            zip(
                winners.loc[winners["tie_flag"], "run_id"],
                winners.loc[winners["tie_flag"], "parent_dir"],
                winners.loc[winners["tie_flag"], "batch_size"],
                winners.loc[winners["tie_flag"], "threads"],
                winners.loc[winners["tie_flag"], "arm"],
                winners.loc[winners["tie_flag"], "nominal_itopk"],
            )
        )
        keys = list(zip(df["run_id"], df["parent_dir"], df["batch_size"], df["threads"], df["canon_arm"], df["nominal_itopk"]))
        df.loc[[k in tie_cells for k in keys], "tie"] = True

    df.to_csv(out_dir / "all_cases.csv", index=False)
    print(f"Wrote {out_dir / 'all_cases.csv'} ({len(df)} rows)")
    winners.to_csv(out_dir / "winners_by_target.csv", index=False)

    _write_cell_reports(clean, winners, out_dir)
    _write_dataset_overviews(clean, winners, out_dir)
    _write_crosscheck(clean, winners, run_dirs, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize cuvs-bench filter runs")
    parser.add_argument("--run-dir", nargs="+", required=True, help="One or more run directories")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    run_dirs = [Path(p) for p in args.run_dir]
    df = load_all_runs(run_dirs)
    print(f"Loaded {len(df)} total rows across {df['parent_dir'].nunique() if not df.empty else 0} cells")
    write_reports(df, run_dirs, Path(args.out_dir))


if __name__ == "__main__":
    main()
