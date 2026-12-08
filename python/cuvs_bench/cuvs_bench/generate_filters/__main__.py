#!/usr/bin/env python
#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Generate uniform, clustered, mixed, or fsbench-imported filter bitsets."""

import argparse
import json
import os
import sys
from typing import Optional, Tuple

import numpy as np

from cuvs_bench._bin_format import write_bin_header
from cuvs_bench.generate_groundtruth.utils import (
    add_jitter,
    memmap_bin_file,
    write_bin,
)


def pack_bool_mask(mask: np.ndarray) -> np.ndarray:
    """Pack a 1-D boolean array of length N into [1, ceil(N/32)] uint32 (LSB-first)."""
    n_rows = mask.shape[0]
    n_words = (n_rows + 31) // 32
    padded = np.zeros(n_words * 32, dtype=np.uint8)
    padded[:n_rows] = mask.astype(np.uint8)
    packed_u8 = np.packbits(padded, bitorder="little")
    return packed_u8.view("<u4").reshape(1, n_words)


def write_u32bin(path: str, arr: np.ndarray) -> None:
    """Write a 2-D uint32 array with cuvs-bench 8-byte header."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr_u32 = np.ascontiguousarray(arr, dtype=np.uint32)
    with open(path, "wb") as f:
        write_bin_header(f, arr_u32.shape[0], arr_u32.shape[1])
        arr_u32.tofile(f)


def _exact_sq_dists_to_seeds(base_path: str, seeds: np.ndarray, metric: str) -> np.ndarray:
    """Compute exact minimum squared L2 (or max inner product) distance from each row to seeds."""
    base = memmap_bin_file(base_path, None)
    n_rows = base.shape[0]
    chunk = 500000
    best = np.full(
        n_rows,
        -np.inf if metric == "inner_product" else np.inf,
        dtype=np.float32,
    )
    seeds_f32 = seeds.astype(np.float32)

    try:
        import torch

        use_torch = torch.cuda.is_available()
    except ImportError:
        torch = None
        use_torch = False

    if use_torch:
        s_t = torch.from_numpy(seeds_f32).cuda()
    for s0 in range(0, n_rows, chunk):
        s1 = min(s0 + chunk, n_rows)
        x_c = np.asarray(base[s0:s1, :], dtype=np.float32)
        if use_torch:
            x_t = torch.from_numpy(x_c).cuda()
            if metric == "inner_product":
                m = x_t @ s_t.T
                val, _ = m.max(dim=1)
            else:
                m = torch.cdist(
                    x_t, s_t, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
                ).pow(2)
                val, _ = m.min(dim=1)
            best[s0:s1] = val.cpu().numpy()
        else:
            if metric == "inner_product":
                m = x_c @ seeds_f32.T
                best[s0:s1] = m.max(axis=1)
            else:
                diff = x_c[:, None, :] - seeds_f32[None, :, :]
                best[s0:s1] = np.sum(diff * diff, axis=2).min(axis=1)
    return best


def generate_uniform(n_rows: int, rate: float, seed: int) -> np.ndarray:
    """Generate a uniform Bernoulli bitset passing ~rate fraction of n_rows."""
    rng = np.random.default_rng(seed)
    mask = rng.random(n_rows) < rate
    return mask


def generate_clustered(
    base_path: str,
    n_seeds: int,
    target_rate: float,
    seed: int,
    metric: str = "sqeuclidean",
) -> Tuple[np.ndarray, np.ndarray]:
    """Select n_seeds rows and include the rows closest to at least one seed."""
    base = memmap_bin_file(base_path, None)
    n_rows = base.shape[0]
    rng = np.random.default_rng(seed)
    seed_ids = np.sort(rng.choice(n_rows, size=min(n_seeds, n_rows), replace=False))
    seed_vecs = np.asarray(base[seed_ids, :], dtype=np.float32)
    scores = _exact_sq_dists_to_seeds(base_path, seed_vecs, metric)
    n_target = max(1, int(round(n_rows * target_rate)))
    if metric == "inner_product":
        top_idx = np.argpartition(-scores, kth=min(n_target, n_rows) - 1)[:n_target]
    else:
        top_idx = np.argpartition(scores, kth=min(n_target, n_rows) - 1)[:n_target]
    mask = np.zeros(n_rows, dtype=bool)
    mask[top_idx] = True
    return mask, seed_ids


def emit_near_queries(
    base_path: str,
    mask: np.ndarray,
    n_queries: int,
    seed: int,
    queries_out: str,
    normalize: bool = False,
) -> None:
    """Sample n_queries from passing rows (with Gaussian jitter) matching base dtype."""
    base = memmap_bin_file(base_path, None)
    pass_ids = np.flatnonzero(mask)
    if pass_ids.size == 0:
        raise ValueError("Cannot emit near queries for an empty passing set")
    rng = np.random.default_rng(seed)
    replace = pass_ids.size < n_queries
    chosen = np.sort(rng.choice(pass_ids, size=n_queries, replace=replace))
    sampled = np.asarray(base[chosen, :], dtype=np.float32)
    jittered = add_jitter(sampled, rng, normalize=normalize).astype(base.dtype)
    os.makedirs(os.path.dirname(os.path.abspath(queries_out)), exist_ok=True)
    write_bin(queries_out, jittered)


def convert_from_fsbench(
    filters_u32_path: str,
    n_rows: int,
    out_path: str,
    query_filter_path: Optional[str] = None,
    query_filter_out: Optional[str] = None,
) -> Tuple[int, int]:
    """Convert raw headerless fsbench filters.u32 / query_filter.u32 into .u32bin."""
    n_words = (n_rows + 31) // 32
    raw = np.fromfile(filters_u32_path, dtype=np.uint32)
    if raw.size % n_words != 0:
        raise ValueError(
            f"{filters_u32_path} u32 count {raw.size} not divisible by n_words={n_words}"
        )
    n_filters = raw.size // n_words
    write_u32bin(out_path, raw.reshape(n_filters, n_words))
    if query_filter_path and query_filter_out:
        qf = np.fromfile(query_filter_path, dtype=np.uint32)
        write_u32bin(query_filter_out, qf.reshape(-1, 1))
    return n_filters, n_words


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="cuvs_bench.generate_filters",
        description="Generate filter bitsets for cuvs-bench",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_u = sub.add_parser("uniform", help="Generate uniform Bernoulli filter")
    p_u.add_argument("--n-rows", type=int, required=True)
    p_u.add_argument("--rate", type=float, required=True, help="Pass fraction in (0, 1]")
    p_u.add_argument("--seed", type=int, default=42)
    p_u.add_argument("--out", required=True)
    p_u.add_argument("--base", default=None)
    p_u.add_argument("--emit-queries", choices=["near"], default=None)
    p_u.add_argument("--queries-out", default=None)
    p_u.add_argument("--n-queries", type=int, default=9216)

    p_c = sub.add_parser("clustered", help="Generate clustered k-nearest-seed filter")
    p_c.add_argument("--base", required=True)
    p_c.add_argument("--n-seeds", type=int, default=64)
    p_c.add_argument("--rate", type=float, required=True)
    p_c.add_argument("--seed", type=int, default=42)
    p_c.add_argument("--metric", default="sqeuclidean")
    p_c.add_argument("--out", required=True)
    p_c.add_argument("--emit-queries", choices=["near"], default=None)
    p_c.add_argument("--queries-out", default=None)
    p_c.add_argument("--n-queries", type=int, default=9216)

    p_m = sub.add_parser("mixed", help="Generate mixed clustered + uniform filter")
    p_m.add_argument("--base", required=True)
    p_m.add_argument("--n-seeds", type=int, default=64)
    p_m.add_argument("--cluster-frac", type=float, default=0.5)
    p_m.add_argument("--rate", type=float, required=True)
    p_m.add_argument("--seed", type=int, default=42)
    p_m.add_argument("--metric", default="sqeuclidean")
    p_m.add_argument("--out", required=True)
    p_m.add_argument("--emit-queries", choices=["near"], default=None)
    p_m.add_argument("--queries-out", default=None)
    p_m.add_argument("--n-queries", type=int, default=9216)

    p_f = sub.add_parser("from-fsbench", help="Convert fsbench filters.u32 / query_filter.u32")
    p_f.add_argument("--filters-u32", required=True)
    p_f.add_argument("--n-rows", type=int, required=True)
    p_f.add_argument("--out", required=True)
    p_f.add_argument("--query-filter", default=None)
    p_f.add_argument("--query-filter-out", default=None)

    args = parser.parse_args()

    if args.cmd == "uniform":
        mask = generate_uniform(args.n_rows, args.rate, args.seed)
        write_u32bin(args.out, pack_bool_mask(mask))
        print(
            json.dumps(
                {
                    "mode": "uniform",
                    "n_rows": args.n_rows,
                    "pass_count": int(mask.sum()),
                    "pass_rate": float(mask.mean()),
                    "out": args.out,
                }
            )
        )
        if args.emit_queries == "near":
            if not args.base or not args.queries_out:
                raise ValueError("--base and --queries-out required with --emit-queries")
            emit_near_queries(
                args.base, mask, args.n_queries, args.seed + 1000, args.queries_out
            )
    elif args.cmd == "clustered":
        mask, _ = generate_clustered(
            args.base, args.n_seeds, args.rate, args.seed, args.metric
        )
        write_u32bin(args.out, pack_bool_mask(mask))
        print(
            json.dumps(
                {
                    "mode": "clustered",
                    "n_rows": int(mask.size),
                    "pass_count": int(mask.sum()),
                    "pass_rate": float(mask.mean()),
                    "out": args.out,
                }
            )
        )
        if args.emit_queries == "near":
            if not args.queries_out:
                raise ValueError("--queries-out required with --emit-queries")
            emit_near_queries(
                args.base, mask, args.n_queries, args.seed + 1000, args.queries_out
            )
    elif args.cmd == "mixed":
        base = memmap_bin_file(args.base, None)
        n_rows = base.shape[0]
        c_rate = args.rate * args.cluster_frac
        u_rate = args.rate * (1.0 - args.cluster_frac)
        c_mask, _ = generate_clustered(
            args.base, args.n_seeds, c_rate, args.seed, args.metric
        )
        rng = np.random.default_rng(args.seed + 1)
        u_prob = u_rate / max(1e-9, 1.0 - float(c_mask.mean()))
        u_mask = (rng.random(n_rows) < min(1.0, u_prob)) & (~c_mask)
        mask = c_mask | u_mask
        write_u32bin(args.out, pack_bool_mask(mask))
        print(
            json.dumps(
                {
                    "mode": "mixed",
                    "n_rows": n_rows,
                    "pass_count": int(mask.sum()),
                    "pass_rate": float(mask.mean()),
                    "out": args.out,
                }
            )
        )
        if args.emit_queries == "near":
            if not args.queries_out:
                raise ValueError("--queries-out required with --emit-queries")
            emit_near_queries(
                args.base, mask, args.n_queries, args.seed + 1000, args.queries_out
            )
    elif args.cmd == "from-fsbench":
        nf, nw = convert_from_fsbench(
            args.filters_u32,
            args.n_rows,
            args.out,
            args.query_filter,
            args.query_filter_out,
        )
        print(json.dumps({"mode": "from-fsbench", "n_filters": nf, "n_words": nw, "out": args.out}))


if __name__ == "__main__":
    main()
