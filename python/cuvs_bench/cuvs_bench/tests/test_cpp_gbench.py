#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
# Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.

"""
Unit tests for the C++ Google Benchmark backend.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile

from cuvs_bench.backends import (
    Dataset,
    CppGoogleBenchmarkBackend,
    get_registry,
)
from cuvs_bench.orchestrator.config_loaders import IndexConfig


class TestCppGoogleBenchmarkBackend:
    """Tests for CppGoogleBenchmarkBackend."""

    def test_backend_auto_registered(self):
        """Test that cpp_gbench backend is auto-registered on import."""
        registry = get_registry()
        assert registry.is_registered("cpp_gbench")

        backends = registry.list_backends()
        assert "cpp_gbench" in backends
        assert backends["cpp_gbench"] == CppGoogleBenchmarkBackend

    def test_backend_instantiation_missing_executable(self):
        """Test that backend raises error if executable doesn't exist."""
        config = {
            "name": "test_backend",
            "executable_path": "/nonexistent/path/to/executable",
        }

        with pytest.raises(FileNotFoundError, match="executable not found"):
            CppGoogleBenchmarkBackend(config)

    def test_backend_name_from_config(self):
        """Test that backend name comes from config."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            config = {
                "name": "my_custom_backend",
                "executable_path": str(temp_exec),
            }
            backend = CppGoogleBenchmarkBackend(config)

            # Name should come from config
            assert backend.name == "my_custom_backend"

        finally:
            temp_exec.unlink(missing_ok=True)

    def test_backend_requires_gpu_from_config(self):
        """
        Test requires_gpu property reads from config.

        GPU requirement is determined by config["requires_gpu"], matching
        the algorithms.yaml structure. If requires_gpu=True and no GPU is
        available, the backend will be skipped during pre-flight checks.
        """
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            # Test GPU backend (requires_gpu=True in config)
            gpu_config = {
                "name": "cuvs_ivf_flat",
                "executable_path": str(temp_exec),
                "requires_gpu": True,
            }
            gpu_backend = CppGoogleBenchmarkBackend(gpu_config)
            assert gpu_backend.requires_gpu is True

            # Test CPU backend (requires_gpu=False or not set)
            cpu_config = {
                "name": "faiss_cpu_flat",
                "executable_path": str(temp_exec),
                "requires_gpu": False,
            }
            cpu_backend = CppGoogleBenchmarkBackend(cpu_config)
            assert cpu_backend.requires_gpu is False

            # Test default (requires_gpu not set, defaults to False)
            default_config = {
                "name": "some_backend",
                "executable_path": str(temp_exec),
            }
            default_backend = CppGoogleBenchmarkBackend(default_config)
            assert default_backend.requires_gpu is False

        finally:
            temp_exec.unlink(missing_ok=True)

    def test_backend_config_defaults(self):
        """Test that backend uses default config values."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            # Minimal config
            config = {
                "name": "test_backend",
                "executable_path": str(temp_exec),
            }
            backend = CppGoogleBenchmarkBackend(config)

            # Check defaults
            assert backend.data_prefix == ""
            assert backend.warmup_time == 1.0
            assert backend.dataset_name == ""
            assert backend.output_filename == ("", "")
        finally:
            temp_exec.unlink(missing_ok=True)

    def test_backend_config_custom_values(self):
        """Test that backend respects custom config values."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            config = {
                "name": "custom_backend",
                "executable_path": str(temp_exec),
                "data_prefix": "custom_data/",
                "warmup_time": 2.5,
                "dataset": "sift-128-euclidean",
                "output_filename": (
                    "cuvs_ivf_flat,test",
                    "cuvs_ivf_flat,test,k10,bs1000",
                ),
                "algo": "cuvs_ivf_flat",
            }
            backend = CppGoogleBenchmarkBackend(config)

            assert backend.data_prefix == "custom_data/"
            assert backend.warmup_time == 2.5
            assert backend.dataset_name == "sift-128-euclidean"
            assert backend.output_filename == (
                "cuvs_ivf_flat,test",
                "cuvs_ivf_flat,test,k10,bs1000",
            )
            assert backend.algo == "cuvs_ivf_flat"
        finally:
            temp_exec.unlink(missing_ok=True)

    def test_get_backend_from_registry(self):
        """Test getting cpp_gbench backend from registry."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            registry = get_registry()
            backend = registry.get_backend(
                "cpp_gbench",
                {
                    "name": "registry_test_backend",
                    "executable_path": str(temp_exec),
                },
            )

            assert isinstance(backend, CppGoogleBenchmarkBackend)
            assert backend.name == "registry_test_backend"
        finally:
            temp_exec.unlink(missing_ok=True)


class TestCppBackendBuildSearch:
    """Test build and search operations."""

    def test_build_with_no_indexes(self):
        """Test that build returns skipped result when no indexes provided."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            backend = CppGoogleBenchmarkBackend(
                {"name": "test_backend", "executable_path": str(temp_exec)}
            )

            # Create dataset with file paths (C++ backend reads from files)
            dataset = Dataset(
                name="test",
                training_vectors=np.empty((0, 0)),
                query_vectors=np.empty((0, 0)),
                base_file="/path/to/base.fbin",
                query_file="/path/to/query.fbin",
            )

            # Build with empty indexes list
            result = backend.build(
                dataset=dataset, indexes=[], force=False, dry_run=False
            )

            assert result.success is True
            assert result.metadata.get("skipped") is True
            assert result.metadata.get("reason") == "no_indexes"
            assert result.build_time_seconds == 0.0

        finally:
            temp_exec.unlink(missing_ok=True)

    def test_search_with_no_indexes(self):
        """Test that search returns skipped result when no indexes provided."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            backend = CppGoogleBenchmarkBackend(
                {"name": "test_backend", "executable_path": str(temp_exec)}
            )

            dataset = Dataset(
                name="test",
                training_vectors=np.empty((0, 0)),
                query_vectors=np.empty((0, 0)),
                base_file="/path/to/base.fbin",
                query_file="/path/to/query.fbin",
            )

            # Search with empty indexes list
            result = backend.search(
                dataset=dataset, indexes=[], k=10, batch_size=1000
            )[0]

            assert result.success is True
            assert result.metadata.get("skipped") is True
            assert result.metadata.get("reason") == "no_indexes"
            assert result.search_time_ms == 0.0
            assert result.search_params == []  # Should be empty list, not dict

        finally:
            temp_exec.unlink(missing_ok=True)

    def test_build_dry_run(self):
        """Test build dry run mode."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            backend = CppGoogleBenchmarkBackend(
                {
                    "name": "test_backend",
                    "executable_path": str(temp_exec),
                    "data_prefix": "/data/",
                    "dataset": "sift-128-euclidean",
                    "output_filename": (
                        "cuvs_ivf_flat,test",
                        "cuvs_ivf_flat,test,k10,bs1000",
                    ),
                }
            )

            dataset = Dataset(
                name="sift-128-euclidean",
                training_vectors=np.empty((0, 0)),
                query_vectors=np.empty((0, 0)),
                base_file="sift-128-euclidean/base.fbin",
                query_file="sift-128-euclidean/query.fbin",
                groundtruth_neighbors_file="sift-128-euclidean/groundtruth.neighbors.ibin",
            )

            indexes = [
                IndexConfig(
                    name="cuvs_ivf_flat.nlist1024",
                    algo="cuvs_ivf_flat",
                    build_param={"nlist": 1024},
                    search_params=[{"nprobe": 10}, {"nprobe": 50}],
                    file="/data/sift-128-euclidean/index/cuvs_ivf_flat.nlist1024",
                )
            ]

            result = backend.build(
                dataset=dataset, indexes=indexes, force=False, dry_run=True
            )

            assert result.success is True
            assert result.metadata.get("dry_run") is True
            assert result.metadata.get("num_indexes") == 1

        finally:
            temp_exec.unlink(missing_ok=True)

    def test_search_dry_run(self):
        """Test search dry run mode."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            backend = CppGoogleBenchmarkBackend(
                {
                    "name": "test_backend",
                    "executable_path": str(temp_exec),
                    "data_prefix": "/data/",
                    "dataset": "sift-128-euclidean",
                    "output_filename": (
                        "cuvs_ivf_flat,test",
                        "cuvs_ivf_flat,test,k10,bs1000",
                    ),
                }
            )

            dataset = Dataset(
                name="sift-128-euclidean",
                training_vectors=np.empty((0, 0)),
                query_vectors=np.empty((0, 0)),
                base_file="sift-128-euclidean/base.fbin",
                query_file="sift-128-euclidean/query.fbin",
                groundtruth_neighbors_file="sift-128-euclidean/groundtruth.neighbors.ibin",
            )

            indexes = [
                IndexConfig(
                    name="cuvs_ivf_flat.nlist1024",
                    algo="cuvs_ivf_flat",
                    build_param={"nlist": 1024},
                    search_params=[{"nprobe": 10}, {"nprobe": 50}],
                    file="/data/sift-128-euclidean/index/cuvs_ivf_flat.nlist1024",
                )
            ]

            result = backend.search(
                dataset=dataset,
                indexes=indexes,
                k=10,
                batch_size=1000,
                dry_run=True,
            )[0]

            assert result.success is True
            assert result.metadata.get("dry_run") is True
            assert result.metadata.get("num_indexes") == 1
            assert (
                result.metadata.get("total_search_configs") == 2
            )  # 2 search params
            assert isinstance(result.search_params, list)

        finally:
            temp_exec.unlink(missing_ok=True)


class TestDatasetValidation:
    """Test dataset validation for C++ backend."""

    def test_build_requires_base_file(self):
        """Test that build raises error if base_file is missing."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            backend = CppGoogleBenchmarkBackend(
                {"name": "test_backend", "executable_path": str(temp_exec)}
            )

            # Dataset without base_file
            dataset = Dataset(
                name="test",
                training_vectors=np.empty((0, 0)),
                query_vectors=np.empty((0, 0)),
                query_file="/path/to/query.fbin",
                # base_file is None
            )

            indexes = [
                IndexConfig(
                    name="test_index",
                    algo="cuvs_ivf_flat",
                    build_param={"nlist": 1024},
                    search_params=[{"nprobe": 10}],
                    file="/path/to/index",
                )
            ]

            with pytest.raises(ValueError, match="base_file is required"):
                backend.build(dataset=dataset, indexes=indexes)

        finally:
            temp_exec.unlink(missing_ok=True)

    def test_build_requires_query_file(self):
        """Test that build raises error if query_file is missing."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_exec = Path(f.name)

        try:
            temp_exec.chmod(0o755)

            backend = CppGoogleBenchmarkBackend(
                {"name": "test_backend", "executable_path": str(temp_exec)}
            )

            # Dataset without query_file
            dataset = Dataset(
                name="test",
                training_vectors=np.empty((0, 0)),
                query_vectors=np.empty((0, 0)),
                base_file="/path/to/base.fbin",
                # query_file is None
            )

            indexes = [
                IndexConfig(
                    name="test_index",
                    algo="cuvs_ivf_flat",
                    build_param={"nlist": 1024},
                    search_params=[{"nprobe": 10}],
                    file="/path/to/index",
                )
            ]

            with pytest.raises(ValueError, match="query_file is required"):
                backend.build(dataset=dataset, indexes=indexes)

        finally:
            temp_exec.unlink(missing_ok=True)


class TestFilterHarnessEnhancements:
    """Tests for list-of-blocks expansion, strict keys, and metadata forwarding."""

    def test_expand_param_grid_list_of_blocks(self):
        from cuvs_bench.backends._utils import expand_param_grid

        blocks = [
            {"algo": ["multi_cta"], "itopk": [64, 128]},
            {"algo": ["single_cta"], "itopk": [32]},
        ]
        expanded = expand_param_grid(blocks)
        assert expanded == [
            {"algo": "multi_cta", "itopk": 64},
            {"algo": "multi_cta", "itopk": 128},
            {"algo": "single_cta", "itopk": 32},
        ]

    def test_cuvs_cagra_search_constraints_reject_unknown_and_large_single_cta(self):
        from cuvs_bench.config.algos.constraints import (
            cuvs_cagra_search,
            cuvs_mg_cagra_search,
        )

        assert cuvs_cagra_search(
            {"algo": "multi_cta", "itopk": 1024, "filter_expansion": "passing_two_hop"},
            {},
            k=10,
            batch_size=64,
        )
        assert cuvs_cagra_search(
            {
                "algo": "multi_cta",
                "itopk": 256,
                "filter_expansion": "passing_two_hop",
                "two_hop_low_latency": True,
                "max_queries": 4,
            },
            {},
            k=10,
            batch_size=1,
        )
        assert cuvs_cagra_search(
            {
                "algo": "multi_cta",
                "itopk": 1024,
                "filter_expansion": "passing_two_hop",
                "min_k": 1000,
                "refine_ratio": 3,
            },
            {},
            k=1000,
            batch_size=64,
        )
        # min_k has no itopk_size, and needs a result column per row
        min_k_params = {"algo": "multi_cta", "itopk": 64, "min_k": 1000}
        assert cuvs_cagra_search(min_k_params, {}, k=1000, batch_size=64)
        assert not cuvs_cagra_search(min_k_params, {}, k=999, batch_size=64)
        assert cuvs_cagra_search(
            {**min_k_params, "refine_ratio": 10}, {}, k=100, batch_size=64
        )
        assert cuvs_cagra_search(
            {"itopk": 64, "min_k": 1000}, {}, k=1000, batch_size=64
        )
        # The searches that reject min_k
        for other in (
            {"algo": "single_cta"},
            {"algo": "multi_kernel"},
            {"select_topk": False},
            {"persistent": True},
            {"dynamic_batching": True},
        ):
            assert not cuvs_cagra_search(
                {**min_k_params, **other}, {}, k=1000, batch_size=64
            )
        # A logical merge is searched as a composite index, which does as well
        splits = {"num_dataset_splits": 2, "merge_type": "LOGICAL"}
        assert not cuvs_cagra_search(
            min_k_params, splits, k=1000, batch_size=64
        )
        assert cuvs_cagra_search(
            min_k_params,
            {**splits, "merge_type": "PHYSICAL"},
            k=1000,
            batch_size=64,
        )
        # So does the search on several GPUs
        assert not cuvs_mg_cagra_search(
            min_k_params, {}, k=1000, batch_size=64
        )
        assert cuvs_mg_cagra_search({"itopk": 64}, {}, k=10, batch_size=64)
        # 1.05 in single precision is less, and leaves 104 columns for k = 100
        ratio = {**min_k_params, "refine_ratio": 1.05}
        assert cuvs_cagra_search(
            {**ratio, "min_k": 104}, {}, k=100, batch_size=64
        )
        assert not cuvs_cagra_search(
            {**ratio, "min_k": 105}, {}, k=100, batch_size=64
        )
        # The plan of the search with two_hop_low_latency, set by hand
        assert cuvs_cagra_search(
            {
                "algo": "multi_cta",
                "itopk": 9472,
                "max_iterations": 7,
                "thread_block_size": 512,
                "team_size": 16,
                "hashmap_min_bitlen": 17,
                "filter_expansion": "passing_two_hop",
            },
            {},
            k=10,
            batch_size=1,
        )
        assert not cuvs_cagra_search(
            {"algo": "single_cta", "itopk": 1024},
            {},
            k=10,
            batch_size=64,
        )
        with pytest.raises(ValueError, match="Unknown cuvs_cagra search parameter"):
            cuvs_cagra_search({"two_hop_bridge": 8}, {}, k=10, batch_size=64)

    def test_dataset_json_config_forwards_filter_metadata(self):
        dataset = Dataset(
            name="filtered_ds",
            training_vectors=np.empty((0, 0)),
            query_vectors=np.empty((0, 0)),
            base_file="base.f16bin",
            query_file="queries.f16bin",
            metadata={
                "dtype": "half",
                "filtering_rate": 0.9,
                "filter_seed": 42,
                "filter_file": "/tmp/f.u32bin",
                "groundtruth_filtered": True,
                "query_filter_file": "/tmp/qf.u32bin",
            },
        )
        cfg = CppGoogleBenchmarkBackend._dataset_json_config(dataset)
        assert cfg["dtype"] == "half"
        assert cfg["filtering_rate"] == 0.9
        assert cfg["filter_seed"] == 42
        assert cfg["filter_file"] == "/tmp/f.u32bin"
        assert cfg["groundtruth_filtered"] is True
        assert cfg["query_filter_file"] == "/tmp/qf.u32bin"

    def test_generate_filters_uniform_and_clustered(self):
        from cuvs_bench.generate_filters.__main__ import (
            convert_from_fsbench,
            generate_clustered,
            generate_uniform,
            pack_bool_mask,
            write_u32bin,
        )
        from cuvs_bench.generate_groundtruth.utils import write_bin

        m1 = generate_uniform(1000, 0.1, seed=1234)
        m2 = generate_uniform(1000, 0.1, seed=1234)
        m3 = generate_uniform(1000, 0.1, seed=9999)
        assert np.array_equal(m1, m2)
        assert not np.array_equal(m1, m3)

        packed = pack_bool_mask(m1)
        assert packed.shape == (1, (1000 + 31) // 32)
        assert packed.dtype == np.uint32
        assert sum(int(x).bit_count() for x in packed[0].tolist()) == int(m1.sum())

        with tempfile.TemporaryDirectory() as tmp:
            base_path = Path(tmp) / "base.f16bin"
            rng = np.random.default_rng(7)
            vecs = rng.standard_normal((256, 8)).astype(np.float16)
            write_bin(str(base_path), vecs)

            cmask, seeds = generate_clustered(str(base_path), n_seeds=4, target_rate=0.25, seed=11)
            assert seeds.shape == (4,)
            assert int(cmask.sum()) == 64

            raw_f = Path(tmp) / "filters.u32"
            out_f = Path(tmp) / "filters.u32bin"
            raw_qf = Path(tmp) / "qf.u32"
            out_qf = Path(tmp) / "qf.u32bin"
            packed_c = pack_bool_mask(cmask)
            packed_c.tofile(raw_f)
            np.array([0], dtype=np.uint32).tofile(raw_qf)
            n_f, n_w = convert_from_fsbench(
                str(raw_f), 256, str(out_f), str(raw_qf), str(out_qf)
            )
            assert (n_f, n_w) == (1, 8)
            assert out_f.exists() and out_qf.exists()

