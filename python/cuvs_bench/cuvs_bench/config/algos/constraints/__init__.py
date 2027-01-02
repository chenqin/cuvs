#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
# Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.

import numpy as np


###############################################################################
#                                 Utilities                                   #
###############################################################################

dtype_sizes = {
    "float": 4,
    "fp8": 1,
    "half": 2,
}


###############################################################################
#                              cuVS constraints                               #
###############################################################################


def cuvs_cagra_build(params, dims):
    valid = True
    if "graph_degree" in params and "intermediate_graph_degree" in params:
        valid = params["graph_degree"] <= params["intermediate_graph_degree"]
    if params.get("merge_algo") == "FASTENER":
        levels = params.get("fastener_levels", 2)
        root_fanout = params.get("fastener_root_fanout", 2)
        lower_fanout = params.get("fastener_lower_fanout", 3)
        leader_fraction = params.get("fastener_leader_fraction", 0.02)
        max_leaders = params.get("fastener_max_leaders", 1024)
        leaf_size = params.get("fastener_leaf_size", 256)
        leaf_degree = params.get("fastener_leaf_degree", 4)
        valid = valid and levels > 0
        valid = valid and 1 <= root_fanout <= 32
        valid = valid and 1 <= lower_fanout <= 32
        valid = valid and 0.0 < leader_fraction <= 1.0
        valid = valid and max(root_fanout, lower_fanout) <= max_leaders <= 8192
        valid = valid and 1 <= leaf_size <= 256
        valid = valid and 1 <= leaf_degree <= 8
        if valid:
            max_spill = 255 // leaf_degree
            spill = root_fanout
            if lower_fanout > 1:
                for _ in range(1, levels):
                    if spill > max_spill // lower_fanout:
                        valid = False
                        break
                    spill *= lower_fanout
            valid = valid and spill <= max_spill
    return valid


def cuvs_ivf_pq_build(params, dims):
    if "pq_dim" in params:
        return params["pq_dim"] <= dims
    return True


def cuvs_ivf_pq_search(params, build_params, k, batch_size):
    ret = True
    if "internalDistanceDtype" in params and "smemLutDtype" in params:
        ret = (
            dtype_sizes[params["smemLutDtype"]]
            <= dtype_sizes[params["internalDistanceDtype"]]
        )

    if "nlist" in build_params and "nprobe" in params:
        ret = ret and build_params["nlist"] >= params["nprobe"]
    return ret


ALLOWED_CUVS_CAGRA_SEARCH_KEYS = frozenset(
    {
        "itopk",
        "search_width",
        "max_iterations",
        "max_queries",
        "persistent",
        "persistent_lifetime",
        "persistent_device_usage",
        "thread_block_size",
        "team_size",
        "hashmap_min_bitlen",
        "algo",
        "graph_memory_type",
        "internal_dataset_memory_type",
        "refine_ratio",
        "filter_expansion",
        "two_hop_bridges",
        "two_hop_stone_gate",
        "two_hop_low_latency",
        "num_random_samplings",
        "filtering_rate",
        "select_topk",
        "min_k",
        "label",
        "dynamic_batching",
        "dynamic_batching_max_batch_size",
        "dynamic_batching_conservative_dispatch",
        "dynamic_batching_dispatch_timeout_ms",
        "dynamic_batching_n_queues",
        "dataset_memory_type",
        "query_memory_type",
        "merge_mode",
    }
)


def cuvs_cagra_search(params, build_params, k, batch_size):
    unknown = set(params.keys()) - ALLOWED_CUVS_CAGRA_SEARCH_KEYS
    if unknown:
        raise ValueError(
            f"Unknown cuvs_cagra search parameter(s): {sorted(unknown)}"
        )
    if params.get("algo") == "single_cta" and params.get("itopk", 0) > 512:
        return False
    if params.get("min_k"):
        # The search has refine_ratio * k result columns, which the benchmark
        # calculates in single precision, and needs at least min_k. itopk has
        # no part in it. The other searches reject min_k: those combinations
        # are left out.
        ratio = np.float32(params.get("refine_ratio", 1))
        columns = max(k, int(ratio * np.float32(k)))
        composite = (
            build_params.get("num_dataset_splits", 1) > 1
            and build_params.get("merge_type", "PHYSICAL") == "LOGICAL"
        )
        return (
            params["min_k"] <= columns
            and not composite
            and params.get("algo", "auto") in ("auto", "multi_cta")
            and params.get("select_topk", True)
            and not params.get("persistent", False)
            and not params.get("dynamic_batching", False)
        )
    if "itopk" in params:
        return params["itopk"] >= k
    return True


def cuvs_mg_cagra_search(params, build_params, k, batch_size):
    # The search on several GPUs rejects min_k.
    if params.get("min_k"):
        return False
    return cuvs_cagra_search(params, build_params, k, batch_size)


def cuvs_ivf_sq_search(params, build_params, k, batch_size):
    if "nlist" in build_params and "nprobe" in params:
        return build_params["nlist"] >= params["nprobe"]
    return True


###############################################################################
#                              FAISS constraints                              #
###############################################################################


def faiss_gpu_ivf_sq_search(params, build_params, k, batch_size):
    if "nlist" in build_params and "nprobe" in params:
        return build_params["nlist"] >= params["nprobe"]
    return True


def faiss_cpu_ivf_sq_search(params, build_params, k, batch_size):
    if "nlist" in build_params and "nprobe" in params:
        return build_params["nlist"] >= params["nprobe"]
    return True


def faiss_gpu_ivf_pq_build(params, dims):
    ret = True
    # M must be defined
    ret = params["M"] <= dims and dims % params["M"] == 0
    if "use_cuvs" in params and params["use_cuvs"]:
        return ret
    pq_bits = params.get("bitsPerCode", 8)
    lookup_table_size = 4
    if "useFloat16" in params and params["useFloat16"]:
        lookup_table_size = 2
    # FAISS constraint to check if lookup table fits in shared memory
    # for now hard code maximum shared memory per block to 49 kB
    # (the value for A100 and V100)
    return ret and lookup_table_size * params["M"] * (2**pq_bits) <= 49152


def faiss_gpu_ivf_pq_search(params, build_params, k, batch_size):
    ret = True
    if "nlist" in build_params and "nprobe" in params:
        ret = ret and build_params["nlist"] >= params["nprobe"]
    return ret


###############################################################################
#                              hnswlib constraints                            #
###############################################################################


def hnswlib_search(params, build_params, k, batch_size):
    if "ef" in params:
        return params["ef"] >= k


###############################################################################
#                              DiskANN constraints                            #
###############################################################################


def diskann_memory_build(params, dim):
    ret = True
    if "R" in params and "L_build" in params:
        ret = params["R"] <= params["L_build"]
    return ret


def diskann_ssd_build(params, dim):
    ret = True
    if "R" in params and "L_build" in params:
        ret = params["R"] <= params["L_build"]
    if "QD" in params:
        ret = params["QD"] <= dim
    return ret
