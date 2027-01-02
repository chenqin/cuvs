#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
# Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
#
# cython: language_level=3

import warnings

import numpy as np

cimport cuvs.common.cydlpack

from cuvs.common.resources import auto_sync_resources

from cython.operator cimport dereference as deref
from libcpp cimport bool, cast
from libcpp.string cimport string

from cuvs.common cimport cydlpack

from cuvs.common.device_tensor_view import DeviceTensorView

from cuvs.distance_type cimport cuvsDistanceType

from pylibraft.common import auto_convert_output, cai_wrapper, device_ndarray
from pylibraft.common.cai_wrapper import wrap_array
from pylibraft.common.interruptible import cuda_interruptible

from cuvs.common.cydlpack import dl_data_type_to_numpy
from cuvs.distance import DISTANCE_NAMES, DISTANCE_TYPES
from cuvs.neighbors.common import _check_input_array

from libc.stdint cimport (
    int8_t,
    int32_t,
    int64_t,
    uint8_t,
    uint32_t,
    uint64_t,
    uintptr_t,
)
from libc.stdlib cimport free, malloc
from libc.string cimport strdup

from cuvs.common.dataset cimport (
    Dataset,
    cuvsDataset_t,
    cuvsDatasetDestroy,
    cuvsDatasetMakeStandardView,
    make_device_padded_dataset_handle,
)

from cuvs.common.dataset import make_device_padded_dataset
from cuvs.common.exceptions import check_cuvs
from cuvs.neighbors import ivf_pq
from cuvs.neighbors.filters import no_filter


cdef class AceParams:
    """
    Parameters for ACE (Augmented Core Extraction) graph building algorithm.

    ACE enables building indexes for datasets too large to fit in GPU memory by
    partitioning the dataset using balanced k-means and building sub-indexes
    for each partition independently.

    Parameters
    ----------
    npartitions : int, default = 0
        Number of partitions for ACE partitioned build. When set to 0 (default),
        the number of partitions is automatically derived based on available
        host and GPU memory to maximize partition size while ensuring the build
        fits in memory.

        Small values might improve recall but potentially degrade performance
        and increase memory usage. Partitions should not be too small to prevent
        issues in KNN graph construction. The partition size is on average 2 *
        (n_rows / npartitions) * dim * sizeof(T). 2 is because of the core and
        augmented vectors. Please account for imbalance in the partition sizes
        (up to 3x in our tests).

        If the specified number of partitions results in partitions that exceed
        available memory, the value will be automatically increased to fit
        memory constraints and a warning will be issued.
    ef_construction : int, default = 120
        The index quality for the ACE build. Bigger values increase the index
        quality. At some point, increasing this will no longer improve the
        quality.
    build_dir : str, default = "/tmp/ace_build"
        Directory to store ACE build artifacts (e.g., KNN graph, optimized
        graph). Used when `use_disk` is true or when the graph does not fit
        in host and GPU memory. This should be the fastest disk in the system
        and hold enough space for twice the dataset, final graph, and label
        mapping. The directory may already exist, but ACE's named artifacts
        must not already exist. Simultaneous builds must use different
        directories. On failure, ACE removes only artifacts it created and
        never deletes unrelated directory contents.
    use_disk : bool, default = False
        Whether to use disk-based storage for ACE build. When true, enables
        disk-based operations for memory-efficient graph construction.
    max_host_memory_gb : float, default = 0
        Maximum host memory to use for ACE build in GiB. When set to 0
        (default), uses available host memory. Useful for testing or
        when running alongside other memory-intensive processes.
    max_gpu_memory_gb : float, default = 0
        Maximum GPU memory to use for ACE build in GiB. When set to 0
        (default), uses available GPU memory. Useful for testing or
        when running alongside other memory-intensive processes.
    """
    cdef cuvsAceParams* params
    cdef bytes _build_dir_bytes  # Keep Python bytes alive for property access

    def __cinit__(self):
        check_cuvs(cuvsAceParamsCreate(&self.params))
        self._build_dir_bytes = b""

    def __dealloc__(self):
        if self.params != NULL:
            check_cuvs(cuvsAceParamsDestroy(self.params))

    def __init__(self, *,
                 npartitions=0,
                 ef_construction=120,
                 build_dir="/tmp/ace_build",
                 use_disk=False,
                 max_host_memory_gb=0,
                 max_gpu_memory_gb=0):
        self.params.npartitions = npartitions
        self.params.ef_construction = ef_construction
        self.params.use_disk = use_disk
        self.params.max_host_memory_gb = max_host_memory_gb
        self.params.max_gpu_memory_gb = max_gpu_memory_gb

        # Need to replace the default build_dir allocated by
        # cuvsAceParamsCreate
        # First free the old C string, then allocate new one
        if self.params.build_dir != NULL:
            free(<void*>self.params.build_dir)

        # Store Python bytes for property access
        self._build_dir_bytes = build_dir.encode('utf-8')
        # Allocate C memory and copy the string (strdup-like behavior)
        self.params.build_dir = strdup(self._build_dir_bytes)

    @property
    def npartitions(self):
        return self.params.npartitions

    @property
    def ef_construction(self):
        return self.params.ef_construction

    @property
    def build_dir(self):
        if self._build_dir_bytes:
            return self._build_dir_bytes.decode('utf-8')
        else:
            return ""

    @property
    def use_disk(self):
        return self.params.use_disk

    @property
    def max_host_memory_gb(self):
        return self.params.max_host_memory_gb

    @property
    def max_gpu_memory_gb(self):
        return self.params.max_gpu_memory_gb

    def get_handle(self):
        return <size_t>self.params


cdef class IndexParams:
    """
    Parameters to build index for CAGRA nearest neighbor search

    Parameters
    ----------

    metric : str, default = "sqeuclidean"
        String denoting the metric type, valid values for metric are
        ["sqeuclidean", "inner_product", "cosine"], where:

            - sqeuclidean is the euclidean distance without the square root
              operation, i.e.: distance(a,b) = \\sum_i (a_i - b_i)^2
            - inner_product distance is defined as
              distance(a, b) = \\sum_i a_i * b_i.
            - cosine distance is defined as
              distance(a, b) = 1 - \\sum_i a_i * b_i / ( ||a||_2 * ||b||_2).

    intermediate_graph_degree : int, default = 128
    graph_degree : int, default = 64
    build_algo: str, default = "ivf_pq"
        string denoting the graph building algorithm to use. Valid values for
        algo: ["ivf_pq", "nn_descent", "iterative_cagra_search", "ace"], where

            - ivf_pq will use the IVF-PQ algorithm for building the knn graph
            - nn_descent (experimental) will use the NN-Descent algorithm for
              building the knn graph. It is expected to be generally
              faster than ivf_pq.
            - iterative_cagra_search will iteratively build the knn graph using
              CAGRA's search() and optimize()
            - ace will use ACE (Augmented Core Extraction) for building indices
              for datasets too large to fit in GPU memory

    ivf_pq_build_params: cuvs.neighbors.ivf_pq.IndexParams, optional
        Parameters for IVF-PQ algorithm. If provided, it will be used for
        building the graph.
    ivf_pq_search_params: cuvs.neighbors.ivf_pq.SearchParams, optional
        Parameters for IVF-PQ search. If provided, it will be used for
        searching the graph.
    ace_params: AceParams, optional
        Parameters for ACE algorithm. If provided, it will be used for
        building the graph with ACE partitioning.
    refinement_rate: float, default = 1.0
    expected_pass_rate: float, default = 0.0
        The fraction of the rows that the filters of later searches are
        expected to pass, in (0, 1]. 0 means that it is not given. Set it for
        an index that serves candidate generation with filters (min_k of
        SearchParams): the graph degree that serves these searches best
        depends on how many rows pass the filter.

        With a value above 0, the build chooses the degrees that still have
        their default values: a graph_degree of 64 is replaced by 32 for a rate
        of at least 0.03 and by 48 for one of at least 0.01, and an
        intermediate_graph_degree of 128 by twice the chosen degree, unless
        graph_degree has another value. Any other degree is used as it is. A 64
        or 128 that is given explicitly is replaced too, because it cannot be
        told from the default. The properties of this object keep the given
        values; the chosen degree is the graph_degree of the index.

        The index keeps the rate, also in its file. It supports every other
        filter and search too, but its degree is not chosen for them.

    """

    def __cinit__(self):
        check_cuvs(cuvsCagraIndexParamsCreate(&self.params))
        self.ivf_pq_build_params = None
        self.ivf_pq_search_params = None
        self.ace_params = None

    def __dealloc__(self):
        if self.params != NULL:
            check_cuvs(cuvsCagraIndexParamsDestroy(self.params))

    def __init__(self, *,
                 metric="sqeuclidean",
                 intermediate_graph_degree=128,
                 graph_degree=64,
                 build_algo="ivf_pq",
                 nn_descent_niter=20,
                 ivf_pq_build_params: ivf_pq.IndexParams = None,
                 ivf_pq_search_params: ivf_pq.SearchParams = None,
                 ace_params: AceParams = None,
                 refinement_rate: float = 1.0,
                 expected_pass_rate=0.0):
        # Declare cdef variables at the top of the function
        cdef cuvsIvfPqParams_t ivf_pq_params_ptr
        cdef cuvsAceParams_t new_ace_params

        self.params.metric = <cuvsDistanceType>DISTANCE_TYPES[metric]
        self.params.intermediate_graph_degree = intermediate_graph_degree
        self.params.graph_degree = graph_degree
        if build_algo == "ivf_pq":
            self.params.build_algo = cuvsCagraGraphBuildAlgo.IVF_PQ
        elif build_algo == "nn_descent":
            self.params.build_algo = cuvsCagraGraphBuildAlgo.NN_DESCENT
        elif build_algo == "iterative_cagra_search":
            self.params.build_algo = \
                cuvsCagraGraphBuildAlgo.ITERATIVE_CAGRA_SEARCH
        elif build_algo == "ace":
            self.params.build_algo = cuvsCagraGraphBuildAlgo.ACE
        else:
            raise ValueError(f"Unknown build_algo '{build_algo}'")

        self.params.nn_descent_niter = nn_descent_niter
        self.params.expected_pass_rate = expected_pass_rate

        # Handle graph build params based on build algorithm
        if build_algo == "ace":
            if ace_params is None:
                ace_params = AceParams()
            self.ace_params = ace_params

            # Create a new C-allocated cuvsAceParams that the C API will own
            # We cannot pass the Python object's pointer directly because
            # cuvsCagraIndexParamsDestroy will try to delete it
            check_cuvs(cuvsAceParamsCreate(&new_ace_params))

            # Copy values from Python object to new C struct
            new_ace_params.npartitions = ace_params.params.npartitions
            new_ace_params.ef_construction = ace_params.params.ef_construction
            new_ace_params.use_disk = ace_params.params.use_disk
            new_ace_params.max_host_memory_gb = ace_params.params.max_host_memory_gb
            new_ace_params.max_gpu_memory_gb = ace_params.params.max_gpu_memory_gb

            # Copy the build_dir string
            if new_ace_params.build_dir != NULL:
                free(<void*>new_ace_params.build_dir)
            new_ace_params.build_dir = strdup(ace_params.params.build_dir)

            # Pass the new C struct to the index params
            self.params.graph_build_params = <void*>new_ace_params
        else:
            # For IVF-PQ algorithm, handle ivf_pq params
            # Cast the void* back to cuvsIvfPqParams_t
            ivf_pq_params_ptr = (
                <cuvsIvfPqParams_t>self.params.graph_build_params
            )

            if ivf_pq_build_params is not None:
                if ivf_pq_build_params.metric != self.metric:
                    raise ValueError(
                        "Metric mismatch with IVF-PQ build params"
                    )
                self.ivf_pq_build_params = ivf_pq_build_params
                ivf_pq_params_ptr.ivf_pq_build_params = (
                    <cuvsIvfPqIndexParams_t><size_t>
                    ivf_pq_build_params.get_handle()
                )

            if ivf_pq_search_params is not None:
                self.ivf_pq_search_params = ivf_pq_search_params
                ivf_pq_params_ptr.ivf_pq_search_params = (
                    <cuvsIvfPqSearchParams_t><size_t>
                    ivf_pq_search_params.get_handle()
                )

            ivf_pq_params_ptr.refinement_rate = refinement_rate

    def get_handle(self):
        return <size_t> self.params

    @property
    def metric(self):
        return DISTANCE_NAMES[self.params.metric]

    @property
    def intermediate_graph_degree(self):
        return self.params.intermediate_graph_degree

    @property
    def graph_degree(self):
        return self.params.graph_degree

    @property
    def build_algo(self):
        return self.params.build_algo

    @property
    def nn_descent_niter(self):
        return self.params.nn_descent_niter

    @property
    def refinement_rate(self):
        # refinement_rate only applies to IVF-PQ builds
        if self.params.build_algo == cuvsCagraGraphBuildAlgo.IVF_PQ:
            return (
                (<cuvsIvfPqParams_t>self.params.graph_build_params)
                .refinement_rate
            )
        else:
            # For ACE and other algorithms, refinement_rate doesn't apply
            return 1.0

    @property
    def expected_pass_rate(self):
        return self.params.expected_pass_rate


cdef class Index:
    def __cinit__(self):
        self.trained = False
        self.active_index_type = None
        self._dataset_owner = None
        self._dataset_source = None
        check_cuvs(cuvsCagraIndexCreate(&self.index))

    def __dealloc__(self):
        self._dataset_owner = None
        self._dataset_source = None
        if self.index is not NULL:
            check_cuvs(cuvsCagraIndexDestroy(self.index))

    @property
    def trained(self):
        return self.trained

    @property
    def dim(self):
        cdef int64_t dim
        check_cuvs(cuvsCagraIndexGetDims(self.index, &dim))
        return dim

    @property
    def graph_degree(self):
        cdef int64_t degree
        check_cuvs(cuvsCagraIndexGetGraphDegree(self.index, &degree))
        return degree

    @property
    def expected_pass_rate(self):
        """
        The expected_pass_rate of the IndexParams that the index was built
        with, or 0.0 if it was not given.
        """
        cdef float rate
        check_cuvs(cuvsCagraIndexGetExpectedPassRate(self.index, &rate))
        return rate

    def __len__(self):
        cdef int64_t size
        check_cuvs(cuvsCagraIndexGetSize(self.index, &size))
        return size

    @property
    def dtype(self):
        return dl_data_type_to_numpy(self.index.dtype)

    @property
    def dataset(self):
        if not self.trained:
            raise ValueError("Index needs to be built before getting dataset")

        # get the cagra dataset from the index without copying as dlpack
        output = DeviceTensorView()
        cdef cydlpack.DLManagedTensor * tensor = \
            <cydlpack.DLManagedTensor*><size_t>output.get_handle()
        check_cuvs(cuvsCagraIndexGetDataset(self.index, tensor))

        # since we're referencing memory internal to this cagra index in the
        # output view, keep the cagra index alive as long as the output view
        # is to avoid segfaulting
        output.parent = self

        return output

    @property
    def graph(self):
        if not self.trained:
            raise ValueError("Index needs to be built before getting graph")

        output = DeviceTensorView()
        cdef cydlpack.DLManagedTensor * tensor = \
            <cydlpack.DLManagedTensor*><size_t>output.get_handle()
        check_cuvs(cuvsCagraIndexGetGraph(self.index, tensor))
        output.parent = self
        return output

    def __repr__(self):
        # todo(dgd): update repr as we expose data through C API
        attr_str = []
        return "Index(type=CAGRA, metric=L2" + (", ".join(attr_str)) + ")"


cdef cuvsDataset_t _cagra_dataset_handle(Dataset obj) except? NULL:
    if obj.dataset == NULL:
        raise ValueError("dataset is uninitialized")
    return obj.dataset


cdef _keep_dataset_alive(Index idx, Dataset dataset, source=None):
    if dataset.is_owning:
        idx._dataset_owner = dataset
    else:
        if source is not None:
            idx._dataset_source = (dataset, source)
        else:
            idx._dataset_source = dataset


cdef _attach_device_padded_from_dlpack(
        Index idx,
        cuvsResources_t res,
        cydlpack.DLManagedTensor* src_dlpack):
    cdef Dataset padded = make_device_padded_dataset_handle(res, src_dlpack)
    check_cuvs(cuvsCagraUpdateDataset(
        res, padded.dataset, idx.index))
    _keep_dataset_alive(idx, padded)


@auto_sync_resources
def build(IndexParams index_params, dataset, resources=None):
    """
    Build the CAGRA index from the dataset for efficient search.

    The build performs two different steps- first an intermediate knn-graph is
    constructed, then it's optimized it to create the final graph. The
    index_params object controls the node degree of these graphs.

    It is required that both the dataset and the optimized graph fit the
    GPU memory.

    Note: When using ACE (Augmented Core Extraction) build algorithm, the
    dataset must be in host memory (CPU). The ACE algorithm is designed for
    datasets too large to fit in GPU memory.

    The following distance metrics are supported:
        - L2
        - InnerProduct
        - Cosine

    Parameters
    ----------
    index_params : IndexParams object
    dataset : CUDA array interface compliant matrix shape (n_samples, dim), or Dataset
        Supported dtype [float, half, int8, uint8]
        **Note:** For ACE build algorithm, the dataset MUST be in host memory.
        Use NumPy arrays or call .get() on CuPy arrays before passing.
        A ``Dataset`` with ``layout == "pq"`` builds an iterative CAGRA-Q
        index and requires ``metric="sqeuclidean"`` plus
        ``build_algo="iterative_cagra_search"``.
    {resources_docstring}

    Returns
    -------
    index: cuvs.cagra.Index

    Examples
    --------

    >>> import cupy as cp
    >>> from cuvs.neighbors import cagra
    >>> n_samples = 50000
    >>> n_features = 50
    >>> n_queries = 1000
    >>> k = 10
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> build_params = cagra.IndexParams(metric="sqeuclidean")
    >>> index = cagra.build(build_params, dataset)
    >>> queries = cp.random.random_sample((n_queries, n_features),
    ...                                   dtype=cp.float32)
    >>> distances, neighbors = cagra.search(cagra.SearchParams(),
    ...                                      index, queries,
    ...                                      k)
    >>> distances = cp.asarray(distances)
    >>> neighbors = cp.asarray(neighbors)
    """

    is_ace_build = (
        index_params.params.build_algo == cuvsCagraGraphBuildAlgo.ACE
    )

    cdef Index idx = Index()
    cdef cuvsCagraIndexParams* params = index_params.params
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef cuvsDataset_t dataset_handle = NULL
    cdef cuvsDataset_t dataset_view = NULL
    cdef cydlpack.DLManagedTensor* dataset_dlpack = NULL
    cdef Dataset padded
    cdef Dataset dataset_obj

    if isinstance(dataset, Dataset):
        dataset_obj = dataset
        dataset_handle = _cagra_dataset_handle(dataset_obj)

        with cuda_interruptible():
            check_cuvs(cuvsCagraBuild(
                res, params, dataset_handle, idx.index))
            idx.trained = True
            idx.active_index_type = np.dtype(
                dl_data_type_to_numpy(idx.index.dtype)).name
            idx._dataset_source = dataset_obj

            if dataset_obj.layout == "pq":
                _keep_dataset_alive(idx, dataset_obj)
                idx._dataset_source = None
            elif not is_ace_build:
                if (dataset_obj.layout == "padded" and
                        dataset_obj.memory_type == "device" and
                        dataset_obj.is_owning):
                    idx._dataset_owner = dataset_obj
                else:
                    index_data = idx.dataset
                    dataset_dlpack = \
                        <cydlpack.DLManagedTensor*><size_t>index_data.get_handle()
                    _attach_device_padded_from_dlpack(idx, res, dataset_dlpack)
    else:
        dataset_ai = wrap_array(dataset)
        _check_input_array(dataset_ai, [np.dtype('float32'),
                                        np.dtype('float16'),
                                        np.dtype('byte'),
                                        np.dtype('ubyte')])

        if is_ace_build and hasattr(dataset, '__cuda_array_interface__'):
            raise ValueError(
                "ACE build requires dataset to be in host memory. "
                "Please use NumPy arrays or transfer CuPy arrays to host with "
                "dataset.get() before calling build()."
            )

        dataset_dlpack = cydlpack.dlpack_c(dataset_ai)

        with cuda_interruptible():
            if is_ace_build:
    # ACE builds from host arrays via a temporary standard view.
                try:
                    check_cuvs(cuvsDatasetMakeStandardView(
                        res, dataset_dlpack, &dataset_view))
                    check_cuvs(cuvsCagraBuild(
                        res, params, dataset_view, idx.index))
                    idx.trained = True
                    idx.active_index_type = dataset_ai.dtype.name
                    idx._dataset_source = dataset
                finally:
                    if dataset_view != NULL:
                        cuvsDatasetDestroy(dataset_view)
            else:
                padded = make_device_padded_dataset_handle(res, dataset_dlpack)
                check_cuvs(cuvsCagraBuild(
                    res, params, padded.dataset, idx.index))
                idx.trained = True
                idx.active_index_type = dataset_ai.dtype.name
                _keep_dataset_alive(idx, padded, dataset)

    return idx


@auto_sync_resources
def update_dataset(Index index, dataset, resources=None):
    """
    Update a CAGRA index with a device-padded or device-PQ dataset.

    Arrays are converted to device-padded datasets. A PQ ``Dataset`` is attached directly.
    """
    if not index.trained:
        raise ValueError("Index needs to be built before attaching dataset.")

    cdef Dataset dataset_obj
    source_array = None
    if isinstance(dataset, Dataset):
        dataset_obj = dataset
    else:
        source_array = dataset
        dataset_obj = make_device_padded_dataset(dataset, resources=resources)

    cdef cuvsDataset_t dataset_handle = _cagra_dataset_handle(dataset_obj)
    if dataset_obj.layout not in ("padded", "pq"):
        raise TypeError("dataset must have padded or PQ layout")

    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    with cuda_interruptible():
        check_cuvs(cuvsCagraUpdateDataset(
            res,
            dataset_handle,
            index.index
        ))
    _keep_dataset_alive(index, dataset_obj, source_array)
    return index


def build_index(IndexParams index_params, dataset, resources=None):
    warnings.warn("cagra.build_index is deprecated, use cagra.build instead",
                  FutureWarning)
    return build(index_params, dataset, resources=resources)


cdef class SearchParams:
    """
    CAGRA search parameters

    Parameters
    ----------

    max_queries: int, default = 0
        Maximum number of queries to search at the same time (batch size).
        Auto select when 0.
    itopk_size: int, default = 64
        Number of intermediate search results retained during the search.
        This is the main knob to adjust trade off between accuracy and
        search speed. Higher values improve the search accuracy.
    max_iterations: int, default = 0
        Upper limit of search iterations. Auto select when 0.
    algo: str, default = "auto"
        String denoting the search algorithm to use
        Valid values for algo: ["auto", "single_cta", "multi_cta"], where:

            - auto will automatically select the best value based on query size
            - single_cta is better when query contains larger number of
              vectors (e.g >10)
            - multi_cta is better when query contains only a few vectors

    team_size: int, default = 0
        Number of threads used to calculate a single distance. 4, 8, 16,
        or 32.
    search_width: int, default = 1
        Number of graph nodes to select as the starting point for the
        search in each iteration.
    min_iterations: int, default = 0
        Lower limit of search iterations.
    thread_block_size: int, default = 0
        Thread block size. 0, 64, 128, 256, 512, 1024.
        Auto selection when 0.
    hashmap_mode: str, default = "auto"
        String denoting the type of hash map to use.
        It's usually better to allow the algorithm to select this value,
        Valid values for hashmap_mode: ["auto", "small", "hash"], where:

            - auto will automatically select the best value based on algo
            - small will use the small shared memory hash table with resetting.
            - hash will use a single hash table in global memory.

    hashmap_min_bitlen: int, default = 0
        Upper limit of hashmap fill rate. More than 0.1, less than 0.9.
    hashmap_max_fill_rate: float, default = 0.5
        Upper limit of hashmap fill rate. More than 0.1, less than 0.9.
    num_random_samplings: int, default = 1
        Number of iterations of initial random seed node selection. 1 or
        more.
    rand_xor_mask: int, default = 0x128394
        Bit mask used for initial random seed node selection.
    persistent: bool, default = false
        Whether to use the persistent version of the kernel
    persistent_lifetime: float
        Persistent kernel: time in seconds before the kernel stops if no
        requests are received.
    persistent_device_usage : float
        Sets the fraction of maximum grid size used by persistent kernel.
    filtering_rate: float, optional
        A parameter indicating the rate of nodes to be filtered-out, when
        filtering is used. The value must be greater than 0.0 and less than
        1.0. When not given, the filtering rate is automatically calculated
        when possible. For a bitset filter, each search call then counts
        the bits of the bitset and waits for the result, unless
        filter_expansion is "passing_two_hop", which does not compute the
        rate. "passing_two_hop" uses a rate given here on an index with
        source indices, where its automatic two_hop_bridges takes the
        number of bridges from it. And a search with min_k and the
        algorithm "auto" takes the rate for its choice between walks and a
        scan. If it is not given, the search may count the rows that pass
        the filter (see min_k).
    filter_expansion: str, default = "score_all"
        String denoting how a filtered search traverses the graph.
        Valid values for filter_expansion: ["score_all",
        "passing_two_hop"], where:

            - score_all computes the distance for every neighbor of a
              parent node, whether or not it passes the filter, and a
              filtered-out node can be selected as a parent node.
              Filtered-out nodes are removed from the search results. The
              multi_cta algorithm increases itopk_size according to
              filtering_rate to compensate for the filtered-out nodes in
              the itopk list.
            - passing_two_hop computes the distance only for nodes that pass
              the filter, and only these nodes enter the itopk list and are
              selected as parent nodes, apart from stepping stones. The child
              nodes of a parent node are its neighbors that pass the filter
              and, for neighbors that are filtered out (bridges), the neighbors
              of the bridge that pass the filter, up to the child capacity of
              the result buffer (about graph_degree nodes). two_hop_bridges
              sets how many bridges of a parent node are followed. A step that
              follows the nearest bridges can also put the nearest one into the
              itopk list as a stepping stone, which can be selected as a parent
              node and is never returned (see two_hop_stone_gate; none with
              the default gate). The initial random seed nodes are random
              nodes that pass the filter, each the nearest of up to
              num_random_samplings such nodes. itopk_size is not increased
              according to filtering_rate, and the filtering rate of a bitset
              filter is not computed, except with min_k and the algorithm
              "auto".

        passing_two_hop is intended for filters that pass a small fraction
        of the dataset, where score_all computes most distances for nodes
        that are filtered out. The search only moves between nodes that
        pass the filter and are at most two hops apart in the graph, so
        passing_two_hop is effective when the rows that pass the filter are
        close to each other in the graph. When fewer than roughly one row
        in `graph_degree * graph_degree` passes the filter, the search
        cannot move beyond its initial random seed nodes. When the rows
        that pass are spread uniformly over the dataset at a rate not far
        above that, the search converges slowly and needs a much larger
        itopk_size than score_all for the same recall. Use score_all or an
        exact search (cuvs.neighbors.brute_force.search with a bitset
        prefilter) for such filters.

        passing_two_hop is implemented by both the multi_cta and single_cta
        algorithms (including persistent search). It selects multi_cta when
        algo is "auto", unless persistent is set, or a scan with min_k.
        multi_kernel ignores it and logs a warning. The value has no effect on
        a search without a filter.

    query_bitsets: int or CUDA array interface compliant array, optional
        Per-query filter bitsets for multi_cta search. Either the device
        address of an array with one pointer per query of the search call,
        or a one-dimensional device array of dtype uint64 that holds those
        pointers, for example a cupy array. Each pointer is the device
        address of the uint32 words of the bitset for that query, with one
        bit per row of the index: row `i` passes the filter when bit
        `i % 32` of word `i // 32` is set. A null pointer leaves that query
        unfiltered. The bitset of the filter passed to the search is not
        read, so queries with different filters can share one search call.

        Requirements:

            - The filter passed to the search must be a bitset filter (see
              cuvs.neighbors.filters.from_bitset).
            - algo must be "multi_cta" or "auto". "auto" selects multi_cta
              unless persistent is set. The search fails with any other
              algorithm.
            - With "score_all", filtering_rate must be given, because it is
              not calculated from per-query bitsets. "passing_two_hop" does
              not need it: its automatic two_hop_bridges samples each
              query's bitset, except on an index with source indices, where
              it takes one number for all queries from filtering_rate and
              follows every bridge without it.
            - Tiered index search does not support per-query bitsets and
              fails when they are given.

        The pointer array and the bitsets must reside on the device that
        the search runs on and must remain valid until the search has
        completed: until `search` returns or, when a `resources` object is
        passed to it, until `resources.sync()` has been called. An array
        given here is kept alive by this object. The bitsets it points to,
        and an array given by its address, are not.

    two_hop_bridges: int, default = 0
        With filter_expansion "passing_two_hop": how many bridges of a
        parent node (neighbors that are filtered out) the search follows,
        nearest to the query first. With graph degree d and a share p of
        the rows passing the filter, a step that follows b bridges reaches
        about E(b) = d*p + b*d*p*(1-p) rows that pass.

            - 0: automatic. Each query follows the multiple of 8 nearest to
              (target - d*p) / (d*p*(1-p)) bridges, at least 8 and at most d,
              with target = 6.0 when stepping stones are active
              (two_hop_stone_gate > 0) and 10.5 otherwise, and p the share of
              set bits in up to 512 words of its bitset. On an index with
              source indices, whose bitset is indexed by source index, p is
              1 - filtering_rate instead, one share for all queries, and every
              bridge is followed when filtering_rate is not given. Constants
              and the step of 8 were fitted at graph degree 32.
            - 1 to d - 1: that many bridges.
            - d or more: every bridge, in graph order.

        The bridges are ranked with one thread per graph entry: with a
        thread_block_size below the graph degree, the search follows every
        bridge and logs a warning, once per process.

    two_hop_stone_gate: float, default = 0.0
        With filter_expansion "passing_two_hop": stepping stones, which carry
        the search across rows that are filtered out. When the search follows
        only the bridges nearest to the query (see two_hop_bridges), a step can
        also put the nearest bridge of its parent node into the itopk list as a
        stepping stone, which is sorted with the other nodes, can be selected
        as a parent node, is removed from the itopk list after its expansion,
        and is never returned. A step adds at most one stone, and only while
        the mean number of neighbors that pass the filter per parent node of
        its thread block, this step's parent node included, is below this
        value. A search that follows every bridge adds no stones: at graph
        degree 32 the automatic two_hop_bridges follows every bridge for a
        filter that passes less than about 1.1% of the rows, so a gate above 0
        adds no stones there. To use stepping stones with such filters, set
        two_hop_bridges below the graph degree.

        - 0 (default): automatic. The search currently adds no stepping
          stones for it.
        - Above 0, for example 4: the gate described above; stepping stones.
        - Below 0: never; no stepping stones, whatever an automatic choice
          would be.

        A value that is not a number is rejected by the search. The value is
        used in steps of 1/16.

        Stepping stones help filters whose passing rows are scattered over the
        graph, such as filters that pass a few percent of the rows spread
        uniformly, where the gate is open in nearly every step and the search
        reaches a given recall in fewer iterations. They cost time on filters
        whose passing rows are clustered: such a search adds few stones, and a
        value above 0 runs a kernel with the code of the stepping stones,
        which is slower than the kernel without it. Measured at graph degree
        32 and recall 0.95, a gate of 4 searched about 2.1, 1.4 and 1.2 times
        as many queries per second as without stepping stones, each at its
        best setting, under filters that pass 2%, 4% and 8% of the rows at
        random, and about 3% to 6% fewer under clustered and partly clustered
        filters that pass about 4% of the rows; hence no stepping stones by
        default.

    two_hop_low_latency: bool, default = False
        With filter_expansion "passing_two_hop" and the multi_cta algorithm:
        plan launches of few queries, such as one query per call, for latency.
        False leaves the plan of every search as it is without this parameter.

        A launch is small when its thread blocks, max(search_width,
        ceil(itopk_size / 32)) for each query of a batch (max_queries, or the
        queries of the call when that is 0), are at most two per multiprocessor
        of the GPU. The time of such a launch is set by the number of
        iterations, and most of the GPU is idle. With True, and with
        max_iterations and min_iterations at 0 and no thread_block_size above
        512, it runs m times the thread blocks for about 2 + n / sqrt(m)
        iterations instead of n, as if a larger itopk_size and a smaller
        max_iterations had been given. m is the largest number that keeps the
        launch small, with at most one thread block per 1,024 rows of the
        index. itopk_size remains the knob for recall. The launch also uses at
        least 512 threads per thread block when thread_block_size is 0, and 16
        threads per distance for uncompressed rows of up to 256 dimensions when
        team_size is 0 (not with a given thread_block_size below 512). A given
        max_iterations, min_iterations, thread_block_size or team_size is used
        as it is. Launches that are not small are planned as with False.

        Each small launch is planned as if it had the GPU to itself. With many
        single-query calls in flight at the same time, compare both values, or
        set max_queries to the number of queries in flight.

    min_k: int, default = 0
        Candidate generation: a query returns at least min_k rows near it, in
        any order, instead of the k nearest rows found. This is for a caller
        that scores the rows again, or selects from them by something else, and
        has a use for hundreds to a million of them. 0 is off.

        With a value above 0, the thread blocks of the search are walks over
        the graph that write every row that they score near the query straight
        to the output. No top-k selection follows, and the query ends when its
        walks have written min_k rows. The k of search() is the number of
        result columns: the most rows that a query returns. It must be at least
        min_k. Neither has a fixed upper limit, unlike the 1,024 neighbors of a
        top-k search with multi_cta. What bounds them in practice is the memory
        of the output (8 bytes per column and query), the number of rows that
        pass the filter, and the 32 bits of min_k. The largest measured value
        is 1,000,000 rows per query.

        The rows of a query are unique, all pass the filter, and are in no
        particular order. They are near the query, but those of walks are not
        the min_k nearest rows: a larger min_k holds more of the nearest rows.
        A query has fewer than min_k rows only if the filter passes too few, if
        its walks find no more, which can happen when min_k is close to the
        number of rows that pass or when hardly any row passes, or if a given
        max_iterations ends its walks before.
        The rows are in the first columns. The columns after them are empty:
        they hold the index 4294967295 and the worst distance for the metric.

        itopk_size has no part in this search. The number of walks per query is
        planned for the least time of a launch with max_queries queries on the
        GPU of the search, from what the device reports of itself. When several
        threads search on the same GPU at the same time with few queries each,
        it can help to set max_queries to the number of queries of all of them.
        A search_width above 1 sets the number of walks: with fewer walks the
        rows are nearer to the query, and a call with few queries takes longer.
        A given max_iterations ends every walk after that many steps.

        Instead of a top-K search: for large K with "passing_two_hop", if the
        caller can take unordered candidates, consider min_k at 10 to 30 times
        K. It avoids the top-K selection and can be faster at similar or better
        recall. Measure how many of the exact top K are in the returned rows on
        your own index.

        With the algorithm "auto", the search takes the way that it estimates
        to be faster: walks over the graph, or a scan of all rows that pass the
        filter by matrix products. A scan returns the nearest rows, in a time
        that grows much less with min_k. Of many rows, it can miss some of those
        that are farthest from the query. It is the faster way when many
        queries ask for more than a few percent of the rows that pass. The
        estimate needs the fraction of rows that pass. A given filtering_rate
        tells it: the search then counts these rows, and waits for the result,
        only if it expects to scan. Without one, it does so unless it expects to
        walk for less than about 0.1 ms. To tell, it expects that the
        expected_pass_rate of the index passes or, if the index has none, every
        row.

        It always walks with "multi_cta", with a search_width above 1, with a
        given max_iterations, with query_bitsets, with a filter other than a
        bitset, on compressed rows, and on a GPU that does not report its
        memory bandwidth, unless the queries want every row that passes. With
        "sqeuclidean", use "multi_cta" or subtract the mean from rows and
        queries if the rows are about 100 times farther from the origin than
        from each other: a scan computes their distances from norms and
        products, which is less exact then.

        Only the algorithms "auto" and "multi_cta" support it, without a filter
        or with filter_expansion "passing_two_hop". Every other search fails
        when min_k is not 0.

    """

    def __cinit__(self):
        check_cuvs(cuvsCagraSearchParamsCreate(&self.params))

    def __dealloc__(self):
        if self.params != NULL:
            check_cuvs(cuvsCagraSearchParamsDestroy(self.params))

    def __init__(self, *,
                 max_queries=0,
                 itopk_size=64,
                 max_iterations=0,
                 algo="auto",
                 team_size=0,
                 search_width=1,
                 min_iterations=0,
                 thread_block_size=0,
                 hashmap_mode="auto",
                 hashmap_min_bitlen=0,
                 hashmap_max_fill_rate=0.5,
                 num_random_samplings=1,
                 rand_xor_mask=0x128394,
                 persistent=False,
                 persistent_lifetime=None,
                 persistent_device_usage=None,
                 filtering_rate=None,
                 filter_expansion="score_all",
                 query_bitsets=None,
                 two_hop_bridges=0,
                 two_hop_stone_gate=0.0,
                 two_hop_low_latency=False,
                 min_k=0
                 ):
        self.params.max_queries = max_queries
        self.params.itopk_size = itopk_size
        self.params.max_iterations = max_iterations
        if algo == "single_cta":
            self.params.algo = cuvsCagraSearchAlgo.SINGLE_CTA
        elif algo == "multi_cta":
            self.params.algo = cuvsCagraSearchAlgo.MULTI_CTA
        elif algo == "multi_kernel":
            self.params.algo = cuvsCagraSearchAlgo.MULTI_KERNEL
        elif algo == "auto":
            self.params.algo = cuvsCagraSearchAlgo.AUTO
        else:
            raise ValueError("`algo` value not supported.")

        self.params.team_size = team_size
        self.params.search_width = search_width
        self.params.min_iterations = min_iterations
        self.params.thread_block_size = thread_block_size
        if hashmap_mode == "hash":
            self.params.hashmap_mode = cuvsCagraHashMode.HASH
        elif hashmap_mode == "small":
            self.params.hashmap_mode = cuvsCagraHashMode.SMALL
        elif hashmap_mode == "auto":
            self.params.hashmap_mode = cuvsCagraHashMode.AUTO_HASH
        else:
            raise ValueError("`hashmap_mode` value not supported.")

        self.params.hashmap_min_bitlen = hashmap_min_bitlen
        self.params.hashmap_max_fill_rate = hashmap_max_fill_rate
        self.params.num_random_samplings = num_random_samplings
        self.params.rand_xor_mask = rand_xor_mask
        self.params.persistent = persistent
        if persistent_lifetime is not None:
            self.params.persistent_lifetime = persistent_lifetime
        if persistent_device_usage is not None:
            self.params.persistent_device_usage = persistent_device_usage
        if filtering_rate is not None:
            self.params.filtering_rate = filtering_rate
        if filter_expansion == "score_all":
            self.params.filter_expansion = \
                cuvsCagraFilterExpansion.CUVS_CAGRA_FILTER_SCORE_ALL
        elif filter_expansion == "passing_two_hop":
            self.params.filter_expansion = \
                cuvsCagraFilterExpansion.CUVS_CAGRA_FILTER_PASSING_TWO_HOP
        else:
            raise ValueError("`filter_expansion` value not supported.")
        self.params.two_hop_bridges = two_hop_bridges
        self.params.two_hop_stone_gate = two_hop_stone_gate
        self.params.two_hop_low_latency = two_hop_low_latency
        self.params.min_k = min_k

        if query_bitsets is not None:
            if hasattr(query_bitsets, "__cuda_array_interface__"):
                query_bitsets_cai = cai_wrapper(query_bitsets)
                _check_input_array(query_bitsets_cai, [np.dtype('uint64')])
                if len(query_bitsets_cai.shape) != 1:
                    raise ValueError("`query_bitsets` must be one-dimensional")
                # keep the pointer array alive as long as these parameters
                self._query_bitsets_owner = query_bitsets
                self.params.query_bitsets = <uintptr_t>query_bitsets_cai.data
            else:
                self.params.query_bitsets = <uintptr_t>query_bitsets

    def __repr__(self):
        attr_str = [attr + "=" + str(getattr(self, attr))
                    for attr in [
                        "max_queries", "itopk_size", "max_iterations", "algo",
                        "team_size", "search_width", "min_iterations",
                        "thread_block_size", "hashmap_mode",
                        "hashmap_min_bitlen", "hashmap_max_fill_rate",
                        "num_random_samplings", "rand_xor_mask",
                        "filtering_rate", "filter_expansion",
                        "query_bitsets", "two_hop_bridges",
                        "two_hop_stone_gate", "two_hop_low_latency",
                        "min_k"]]
        return "SearchParams(type=CAGRA, " + (", ".join(attr_str)) + ")"

    def get_handle(self):
        return <size_t> self.params

    @property
    def max_queries(self):
        return self.params.max_queries

    @property
    def itopk_size(self):
        return self.params.itopk_size

    @property
    def max_iterations(self):
        return self.params.max_iterations

    @property
    def algo(self):
        return self.params.algo

    @property
    def team_size(self):
        return self.params.team_size

    @property
    def search_width(self):
        return self.params.search_width

    @property
    def min_iterations(self):
        return self.params.min_iterations

    @property
    def thread_block_size(self):
        return self.params.thread_block_size

    @property
    def hashmap_mode(self):
        return self.params.hashmap_mode

    @property
    def hashmap_min_bitlen(self):
        return self.params.hashmap_min_bitlen

    @property
    def hashmap_max_fill_rate(self):
        return self.params.hashmap_max_fill_rate

    @property
    def num_random_samplings(self):
        return self.params.num_random_samplings

    @property
    def rand_xor_mask(self):
        return self.params.rand_xor_mask

    @property
    def filtering_rate(self):
        return self.params.filtering_rate

    @property
    def filter_expansion(self):
        if self.params.filter_expansion == \
                cuvsCagraFilterExpansion.CUVS_CAGRA_FILTER_SCORE_ALL:
            return "score_all"
        elif self.params.filter_expansion == \
                cuvsCagraFilterExpansion.CUVS_CAGRA_FILTER_PASSING_TWO_HOP:
            return "passing_two_hop"

    @property
    def query_bitsets(self):
        return self.params.query_bitsets

    @property
    def two_hop_bridges(self):
        return self.params.two_hop_bridges

    @property
    def two_hop_stone_gate(self):
        return self.params.two_hop_stone_gate

    @property
    def two_hop_low_latency(self):
        return self.params.two_hop_low_latency

    @property
    def min_k(self):
        return self.params.min_k


@auto_sync_resources
@auto_convert_output
def search(SearchParams search_params,
           Index index,
           queries,
           k,
           neighbors=None,
           distances=None,
           resources=None,
           filter=None):
    """
    Find the k nearest neighbors for each query.

    Parameters
    ----------

    search_params : SearchParams
    index : Index
        Trained CAGRA index.
    queries : CUDA array interface compliant matrix shape (n_samples, dim)
        Supported dtype [float, int8, uint8]
    k : int
        The number of neighbors. With the min_k of search_params above 0, the
        number of result columns: the most rows that a query returns.
    neighbors : Optional CUDA array interface compliant matrix shape
                (n_queries, k), dtype int64_t. If supplied, neighbor
                indices will be written here in-place. (default None)
    distances : Optional CUDA array interface compliant matrix shape
                (n_queries, k) If supplied, the distances to the
                neighbors will be written here in-place. (default None)
    filter:     Optional cuvs.neighbors.cuvsFilter can be used to filter
                neighbors based on a given bitset.
                (default None)
    {resources_docstring}

    Examples
    --------

    >>> import cupy as cp
    >>> from cuvs.neighbors import cagra
    >>> n_samples = 50000
    >>> n_features = 50
    >>> n_queries = 1000
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> # Build index
    >>> index = cagra.build(cagra.IndexParams(), dataset)
    >>> # Search using the built index
    >>> queries = cp.random.random_sample((n_queries, n_features),
    ...                                   dtype=cp.float32)
    >>> k = 10
    >>> search_params = cagra.SearchParams(
    ...     max_queries=100,
    ...     itopk_size=64
    ... )
    >>> # Using a pooling allocator reduces overhead of temporary array
    >>> # creation during search. This is useful if multiple searches
    >>> # are performed with same query size.
    >>> distances, neighbors = cagra.search(search_params, index, queries,
    ...                                     k)
    >>> neighbors = cp.asarray(neighbors)
    >>> distances = cp.asarray(distances)

    """
    if not index.trained:
        raise ValueError("Index needs to be built before calling search.")

    # todo(dgd): we can make the check of dtype a parameter of wrap_array
    # in RAFT to make this a single call
    queries_cai = wrap_array(queries)
    _check_input_array(queries_cai, [np.dtype('float32'),
                                     np.dtype('float16'),
                                     np.dtype('byte'),
                                     np.dtype('ubyte')])

    cdef uint32_t n_queries = queries_cai.shape[0]

    if neighbors is None:
        neighbors = device_ndarray.empty((n_queries, k), dtype='uint32')

    neighbors_cai = wrap_array(neighbors)
    _check_input_array(neighbors_cai, [np.dtype('uint32')],
                       exp_rows=n_queries, exp_cols=k)

    if distances is None:
        distances = device_ndarray.empty((n_queries, k), dtype='float32')

    distances_cai = wrap_array(distances)
    _check_input_array(distances_cai, [np.dtype('float32')],
                       exp_rows=n_queries, exp_cols=k)

    if filter is None:
        filter = no_filter()

    cdef cuvsCagraSearchParams* params = search_params.params
    cdef cydlpack.DLManagedTensor* queries_dlpack = \
        cydlpack.dlpack_c(queries_cai)
    cdef cydlpack.DLManagedTensor* neighbors_dlpack = \
        cydlpack.dlpack_c(neighbors_cai)
    cdef cydlpack.DLManagedTensor* distances_dlpack = \
        cydlpack.dlpack_c(distances_cai)
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()

    with cuda_interruptible():
        check_cuvs(cuvsCagraSearch(
            res,
            params,
            index.index,
            queries_dlpack,
            neighbors_dlpack,
            distances_dlpack,
            filter.prefilter
        ))

    return (distances, neighbors)


@auto_sync_resources
def save(filename, Index index, bool include_dataset=True, resources=None):
    """
    Saves the index to a file.

    Saving / loading the index is experimental. The serialization format is
    subject to change.

    Parameters
    ----------
    filename : string
        Name of the file.
    index : Index
        Trained CAGRA index.
    include_dataset : bool
        Whether or not to write out the dataset along with the index. Including
        the dataset in the serialized index will use extra disk space, and
        might not be desired if you already have a copy of the dataset on
        disk. If this option is set to false, you will have to call
        `cagra.update_dataset(index, dataset)` after loading the index. PQ
        indexes currently require this option to be false.
    {resources_docstring}

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import cagra
    >>> n_samples = 50000
    >>> n_features = 50
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> # Build index
    >>> index = cagra.build(cagra.IndexParams(), dataset)
    >>> # Serialize and deserialize the cagra index built
    >>> cagra.save("my_index.bin", index)
    >>> index_loaded = cagra.Index()
    >>> out_dataset = cagra.Dataset()
    >>> cagra.load(index_loaded, "my_index.bin", out_dataset=out_dataset)
    """
    cdef string c_filename = filename.encode('utf-8')
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    if include_dataset:
        check_cuvs(cuvsCagraSerializeGraphAndDataset(
            res,
            c_filename.c_str(),
            index.index))
    else:
        check_cuvs(cuvsCagraSerializeGraph(
            res,
            c_filename.c_str(),
            index.index))


@auto_sync_resources
def load(index, filename, out_dataset=None, resources=None):
    """
    Deserialize CAGRA index into an existing index handle.

    Saving / loading the index is experimental. The serialization format is
    subject to change, therefore loading an index saved with a previous
    version of cuvs is not guaranteed to work.

    Parameters
    ----------
    index : Index
        Pre-created index object to populate.
    filename : string
        Name of the file.
    out_dataset : Dataset, optional
        Empty dataset populated when the file includes dataset storage.
        If omitted, only the graph is retained.
    {resources_docstring}
    """
    cdef Index idx = index
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef string c_filename = filename.encode('utf-8')
    cdef Dataset dataset_obj

    if out_dataset is None:
        check_cuvs(cuvsCagraDeserializeGraph(
            res,
            c_filename.c_str(),
            idx.index))
    elif isinstance(out_dataset, Dataset):
        dataset_obj = out_dataset
        check_cuvs(cuvsCagraDeserializeGraphAndDataset(
            res,
            c_filename.c_str(),
            idx.index,
            &dataset_obj.dataset))
        idx._dataset_owner = dataset_obj
    else:
        raise TypeError("out_dataset must be a Dataset or None")
    idx.trained = True


@auto_sync_resources
def from_graph(graph, dataset, metric="sqeuclidean", resources=None):
    """
    Construct a cagra index from an existing graph and dataset

    Parameters
    ----------
    graph : Array interface compliant matrix with shape (n_samples,
        graph_degree)
    dataset : Array interface compliant matrix shape (n_samples, dim)
        Supported dtype [float32, float16, int8, uint8]
    metric : str
    {resources_docstring}

    Returns
    -------
    index: cuvs.cagra.Index
    """
    cdef cuvsDistanceType c_metric = <cuvsDistanceType>DISTANCE_TYPES[metric]

    cdef Index idx = Index()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()

    dataset_ai = wrap_array(dataset)
    _check_input_array(dataset_ai, [np.dtype('float32'),
                                    np.dtype('float16'),
                                    np.dtype('byte'),
                                    np.dtype('ubyte')])
    cdef cydlpack.DLManagedTensor* dataset_dlpack = \
        cydlpack.dlpack_c(dataset_ai)

    graph_ai = wrap_array(graph)
    _check_input_array(graph_ai, [np.dtype('uint32')])
    cdef cydlpack.DLManagedTensor* graph_dlpack = \
        cydlpack.dlpack_c(graph_ai)

    check_cuvs(cuvsCagraIndexFromArgs(
        res,
        c_metric,
        graph_dlpack,
        dataset_dlpack,
        idx.index))
    idx.trained = True
    return idx


cdef class ExtendParams:
    """ Supplemental parameters to extend CAGRA Index

    Parameters
    ----------
    max_chunk_size : int
        The additional dataset is divided into chunks and added to the graph.
        This is the knob to adjust the tradeoff between the recall and
        operation throughput. Large chunk sizes can result in high throughput,
        but use more working memory (O(max_chunk_size*degree^2)). This can also
        degrade recall because no edges are added between the nodes in the same
        chunk. Auto select when 0.
    """

    cdef cuvsCagraExtendParams* params

    def __cinit__(self):
        check_cuvs(cuvsCagraExtendParamsCreate(&self.params))

    def __dealloc__(self):
        check_cuvs(cuvsCagraExtendParamsDestroy(self.params))

    def __init__(self, *,
                 max_chunk_size=None):
        if max_chunk_size is not None:
            self.params.max_chunk_size = max_chunk_size

    @property
    def max_chunk_size(self):
        return self.params.max_chunk_size


@auto_sync_resources
def extend(ExtendParams params, Index index, extended_dataset, new_start_row,
           resources=None):
    """
    Extend a CAGRA index with additional vectors

    The caller owns dataset concatenation. Build a single padded device
    dataset of shape ``(n_old + n_new, dim)`` with the original vectors in
    rows ``[0, new_start_row)`` and the additional vectors in rows
    ``[new_start_row, n_rows)``. ``new_start_row`` must equal the current
    index size. This function only extends the graph and rebinds the index
    to ``extended_dataset``; keep that dataset alive for the index lifetime.

    Parameters
    ----------
    params : ExtendParams object
    index: Index
       Existing cagra index to extend
    extended_dataset : Dataset or array
        Padded dataset already containing old || new rows.
    new_start_row : int
        Row index where the additional vectors begin (must equal ``index`` size).
    {resources_docstring}

    """
    cdef Dataset dataset_obj
    source_array = None
    if isinstance(extended_dataset, Dataset):
        dataset_obj = extended_dataset
    else:
        source_array = extended_dataset
        dataset_obj = make_device_padded_dataset(extended_dataset, resources=resources)

    cdef cuvsDataset_t extended_handle = _cagra_dataset_handle(dataset_obj)
    if dataset_obj.layout != "padded":
        raise TypeError("extended_dataset must have padded layout")

    cdef int64_t c_new_start_row = new_start_row
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()

    with cuda_interruptible():
        check_cuvs(cuvsCagraExtend(
            res,
            params.params,
            extended_handle,
            c_new_start_row,
            index.index
        ))

    _keep_dataset_alive(index, dataset_obj, source_array)
    return index
