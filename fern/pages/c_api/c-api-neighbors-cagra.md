---
slug: api-reference/c-api-neighbors-cagra
---

# Cagra

_Source header: `cuvs/neighbors/cagra.h`_

## C API for CUDA ANN Graph-based nearest neighbor search

<a id="cuvscagragraphbuildalgo"></a>
### cuvsCagraGraphBuildAlgo

Enum to denote which ANN algorithm is used to build CAGRA graph

```c
enum cuvsCagraGraphBuildAlgo {
  AUTO_SELECT = 0,
  IVF_PQ = 1,
  NN_DESCENT = 2,
  ITERATIVE_CAGRA_SEARCH = 3,
  ACE = 4
};
```

**Values**

| Name | Value |
| --- | --- |
| `AUTO_SELECT` | `0` |
| `IVF_PQ` | `1` |
| `NN_DESCENT` | `2` |
| `ITERATIVE_CAGRA_SEARCH` | `3` |
| `ACE` | `4` |

<a id="cuvscagrahnswheuristictype"></a>
### cuvsCagraHnswHeuristicType

A strategy for selecting the graph build parameters based on similar HNSW index parameters.

Define how cuvsCagraIndexParamsFromHnswParams should construct a graph to construct a graph that is to be converted to (used by) a CPU HNSW index.

```c
enum cuvsCagraHnswHeuristicType {
  CUVS_CAGRA_HEURISTIC_SIMILAR_SEARCH_PERFORMANCE = 0,
  CUVS_CAGRA_HEURISTIC_SAME_GRAPH_FOOTPRINT = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_CAGRA_HEURISTIC_SIMILAR_SEARCH_PERFORMANCE` | `0` |
| `CUVS_CAGRA_HEURISTIC_SAME_GRAPH_FOOTPRINT` | `1` |

<a id="cuvscagracompressionparams"></a>
### cuvsCagraCompressionParams

Parameters for PQ dataset compression.

The `cuvsCagraCompressionParams` name is retained for ABI compatibility and is planned for removal in the 27.02 ABI-breaking release. Use `cuvsPqParams` in new code.

```c
struct cuvsCagraCompressionParams {
  uint32_t pq_bits;
  uint32_t pq_dim;
  uint32_t vq_n_centers;
  uint32_t kmeans_n_iters;
  double vq_kmeans_trainset_fraction;
  double pq_kmeans_trainset_fraction;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `pq_bits` | `uint32_t` | The bit length of the vector element after compression by PQ.<br /><br />Possible values: [4, 5, 6, 7, 8].<br /><br />Hint: the smaller the `pq_bits`, the smaller the index size and the better the search performance, but the lower the recall. |
| `pq_dim` | `uint32_t` | The dimensionality of the vector after compression by PQ. When zero, an optimal value is selected using a heuristic.<br /><br />TODO: at the moment `dim` must be a multiple `pq_dim`. |
| `vq_n_centers` | `uint32_t` | Vector Quantization (VQ) codebook size - number of "coarse cluster centers". When zero, an optimal value is selected using a heuristic. |
| `kmeans_n_iters` | `uint32_t` | The number of iterations searching for kmeans centers (both VQ & PQ phases). |
| `vq_kmeans_trainset_fraction` | `double` | The fraction of data to use during iterative kmeans building (VQ phase). When zero, an optimal value is selected using a heuristic. |
| `pq_kmeans_trainset_fraction` | `double` | The fraction of data to use during iterative kmeans building (PQ phase). When zero, an optimal value is selected using a heuristic. |

<a id="cuvsaceparams"></a>
### cuvsAceParams

Parameters for ACE (Augmented Core Extraction) graph build.

ACE enables building indexes for datasets too large to fit in GPU memory by:

1. Partitioning the dataset in core (closest) and augmented (second-closest) partitions using balanced k-means.
2. Building sub-indexes for each partition independently
3. Concatenating sub-graphs into a final unified index

```c
struct cuvsAceParams {
  size_t npartitions;
  size_t ef_construction;
  const char* build_dir;
  bool use_disk;
  double max_host_memory_gb;
  double max_gpu_memory_gb;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `npartitions` | `size_t` | Number of partitions for ACE (Augmented Core Extraction) partitioned build.<br /><br />When set to 0 (default), the number of partitions is automatically derived based on available host and GPU memory to maximize partition size while ensuring the build fits in memory.<br /><br />Small values might improve recall but potentially degrade performance and increase memory usage. Partitions should not be too small to prevent issues in KNN graph construction. The partition size is on average 2 * (n_rows / npartitions) * dim * sizeof(T). 2 is because of the core and augmented vectors. Please account for imbalance in the partition sizes (up to 3x in our tests).<br /><br />If the specified number of partitions results in partitions that exceed available memory, the value will be automatically increased to fit memory constraints and a warning will be issued. |
| `ef_construction` | `size_t` | The index quality for the ACE build.<br /><br />Bigger values increase the index quality. At some point, increasing this will no longer improve the quality. |
| `build_dir` | `const char*` | Directory to store ACE build artifacts (e.g., KNN graph, optimized graph).<br /><br />Used when `use_disk` is true or when the graph does not fit in host and GPU memory. This should be the fastest disk in the system and hold enough space for twice the dataset, final graph, and label mapping. The directory may already exist, but ACE's named artifacts must not already exist. Simultaneous builds must use different directories. On failure, ACE removes only artifacts it created and never deletes unrelated directory contents. |
| `use_disk` | `bool` | Whether to use disk-based storage for ACE build.<br /><br />When true, enables disk-based operations for memory-efficient graph construction. |
| `max_host_memory_gb` | `double` | Maximum host memory to use for ACE build in GiB.<br /><br />When set to 0 (default), uses available host memory. When set to a positive value, limits host memory usage to the specified amount. Useful for testing or when running alongside other memory-intensive processes. |
| `max_gpu_memory_gb` | `double` | Maximum GPU memory to use for ACE build in GiB.<br /><br />When set to 0 (default), uses available GPU memory. When set to a positive value, limits GPU memory usage to the specified amount. Useful for testing or when running alongside other memory-intensive processes. |

<a id="cuvscagraindexparams"></a>
### cuvsCagraIndexParams

Supplemental parameters to build CAGRA Index

```c
struct cuvsCagraIndexParams {
  cuvsDistanceType metric;
  size_t intermediate_graph_degree;
  size_t graph_degree;
  enum cuvsCagraGraphBuildAlgo build_algo;
  size_t nn_descent_niter;
  void* graph_build_params;
  double variable_graph_degree_fraction;
  bool guarantee_connectivity;
  float expected_pass_rate;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `metric` | [`cuvsDistanceType`](/api-reference/c-api-distance-distance#cuvsdistancetype) | Distance type. |
| `intermediate_graph_degree` | `size_t` | Degree of input graph for pruning. |
| `graph_degree` | `size_t` | Degree of output graph. |
| `build_algo` | [`enum cuvsCagraGraphBuildAlgo`](/api-reference/c-api-neighbors-cagra#cuvscagragraphbuildalgo) | ANN algorithm to build knn graph. |
| `nn_descent_niter` | `size_t` | Number of Iterations to run if building with NN_DESCENT |
| `graph_build_params` | `void*` | Optional: specify graph build params based on build_algo<br />- IVF_PQ: cuvsIvfPqParams_t<br />- ACE: cuvsAceParams_t<br />- Others: nullptr |
| `variable_graph_degree_fraction` | `double` | Fraction of `graph_degree` to define the minimum output graph degree, allowing variable-degree neighbor graphs.<br /><br />Must be in [0, 1]. The default value of 1.0 disables the variable-degree logic (normal CAGRA behavior). Values &lt; 1.0 enable variable-degree graphs: the optimize step finds the minimum detour threshold that covers at least ceil(graph_degree * fraction) edges per node, then lets reverse edges expand the degree further. Unused slots are filled with an invalid-neighbor sentinel (all bits set, i.e. `UINT32_MAX` for the 32-bit graph indices).<br /><br />This is intended for the CAGRA-to-HNSW conversion pipeline (see `cuvsCagraIndexParamsFromHnswParams`). Do not use this with CAGRA's native GPU search. |
| `guarantee_connectivity` | `bool` | Whether to use MST optimization to guarantee graph connectivity.<br /><br />When true, the optimize step keeps the edges of an approximate, degree-constrained minimum spanning tree of the kNN graph in the output graph. If the kNN graph itself is disconnected, for example for well separated clusters, nodes outside its largest component are also linked to that component. Default: false. |
| `expected_pass_rate` | `float` | The fraction of the rows that the filters of later searches are expected to pass, in (0, 1].<br />Default: 0, which means that it is not given.<br /><br />Set it for an index that serves candidate generation with filters (`min_k` of cuvsCagraSearchParams): the graph degree that serves these searches best depends on how many rows pass the filter. With a value above 0, cuvsCagraBuild and cuvsCagraMerge choose the degrees that still have the values of cuvsCagraIndexParamsCreate:<br /><br />- A `graph_degree` of 64 is replaced by 32 for a pass rate of at least 0.03, and by 48 for one of at least 0.01. Below that it stays 64.<br />- An `intermediate_graph_degree` of 128 is replaced by twice that degree. It stays 128 when `graph_degree` has a value other than 64.<br /><br />Any other degree is used as it is. A 64 or 128 that the caller has set is replaced too, because it cannot be told from the default. To build with exactly these degrees, leave this field at 0.<br /><br />The index keeps the value, also in its file; cuvsCagraIndexGetExpectedPassRate returns it. The index supports every other filter and search too, but its degree is not chosen for them.<br /><br />This field takes space that was tail padding of the struct before the field existed: a cuvsCagraIndexParams that is not made by cuvsCagraIndexParamsCreate must be zeroed (for example with memset) before its fields are set, so that this field is 0 rather than an indeterminate value.<br /><br />See cuvs::neighbors::cagra::index_params::expected_pass_rate for the details. |

<a id="cuvscagramergealgo"></a>
### cuvsCagraMergeAlgo

Algorithm used to merge physical CAGRA indices.

```c
enum cuvsCagraMergeAlgo {
  CUVS_CAGRA_MERGE_AUTO = 0,
  CUVS_CAGRA_MERGE_FASTENER = 1,
  CUVS_CAGRA_MERGE_REBUILD = 2
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_CAGRA_MERGE_AUTO` | `0` |
| `CUVS_CAGRA_MERGE_FASTENER` | `1` |
| `CUVS_CAGRA_MERGE_REBUILD` | `2` |

<a id="cuvscagramergeparams"></a>
### cuvsCagraMergeParams

Parameters controlling how physical CAGRA indices are merged.

```c
struct cuvsCagraMergeParams {
  uint32_t levels;
  uint32_t root_fanout;
  uint32_t lower_fanout;
  double leader_fraction;
  uint32_t max_leaders;
  uint32_t leaf_size;
  uint32_t leaf_degree;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `levels` | `uint32_t` |  |
| `root_fanout` | `uint32_t` |  |
| `lower_fanout` | `uint32_t` |  |
| `leader_fraction` | `double` |  |
| `max_leaders` | `uint32_t` |  |
| `leaf_size` | `uint32_t` |  |
| `leaf_degree` | `uint32_t` |  |

<a id="cuvscagraindexparamscreate"></a>
### cuvsCagraIndexParamsCreate

Allocate CAGRA Index params, and populate with default values

```c
cuvsError_t cuvsCagraIndexParamsCreate(cuvsCagraIndexParams_t* params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraIndexParams_t*`](/api-reference/c-api-neighbors-cagra#cuvscagraindexparams) | cuvsCagraIndexParams_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexparamsdestroy"></a>
### cuvsCagraIndexParamsDestroy

De-allocate CAGRA Index params

```c
cuvsError_t cuvsCagraIndexParamsDestroy(cuvsCagraIndexParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraIndexParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindexparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagramergeparamscreate"></a>
### cuvsCagraMergeParamsCreate

Allocate CAGRA merge params and populate them with AUTO defaults.

```c
cuvsError_t cuvsCagraMergeParamsCreate(cuvsCagraMergeParams_t* params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` |  | [`cuvsCagraMergeParams_t*`](/api-reference/c-api-neighbors-cagra#cuvscagramergeparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagramergeparamsdestroy"></a>
### cuvsCagraMergeParamsDestroy

De-allocate CAGRA merge params.

```c
cuvsError_t cuvsCagraMergeParamsDestroy(cuvsCagraMergeParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` |  | [`cuvsCagraMergeParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagramergeparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagracompressionparamscreate"></a>
### cuvsCagraCompressionParamsCreate

Allocate CAGRA Compression params, and populate with default values.

```c
cuvsError_t cuvsCagraCompressionParamsCreate(cuvsCagraCompressionParams_t* params);
```

Deprecated: Use `cuvsPqParamsCreate`. This compatibility API is planned for removal in the 27.02 ABI-breaking release.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraCompressionParams_t*`](/api-reference/c-api-neighbors-cagra#cuvscagracompressionparams) | cuvsCagraCompressionParams_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagracompressionparamsdestroy"></a>
### cuvsCagraCompressionParamsDestroy

De-allocate CAGRA Compression params.

```c
cuvsError_t cuvsCagraCompressionParamsDestroy(cuvsCagraCompressionParams_t params);
```

Deprecated: Use `cuvsPqParamsDestroy`. This compatibility API is planned for removal in the 27.02 ABI-breaking release.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraCompressionParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagracompressionparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsaceparamscreate"></a>
### cuvsAceParamsCreate

Allocate ACE params, and populate with default values

```c
cuvsError_t cuvsAceParamsCreate(cuvsAceParams_t* params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsAceParams_t*`](/api-reference/c-api-neighbors-cagra#cuvsaceparams) | cuvsAceParams_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsaceparamsdestroy"></a>
### cuvsAceParamsDestroy

De-allocate ACE params

```c
cuvsError_t cuvsAceParamsDestroy(cuvsAceParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsAceParams_t`](/api-reference/c-api-neighbors-cagra#cuvsaceparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexparamsfromhnswparams"></a>
### cuvsCagraIndexParamsFromHnswParams

Create CAGRA index parameters similar to an HNSW index

```c
cuvsError_t cuvsCagraIndexParamsFromHnswParams(cuvsCagraIndexParams_t params,
int64_t n_rows,
int64_t dim,
int M,
int ef_construction,
enum cuvsCagraHnswHeuristicType heuristic,
cuvsDistanceType metric);
```

This factory function creates CAGRA parameters that yield a graph compatible with an HNSW graph with the given parameters.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | out | [`cuvsCagraIndexParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindexparams) | The CAGRA index params to populate |
| `n_rows` | in | `int64_t` | Number of rows in the dataset |
| `dim` | in | `int64_t` | Number of dimensions in the dataset |
| `M` | in | `int` | HNSW index parameter M |
| `ef_construction` | in | `int` | HNSW index parameter ef_construction |
| `heuristic` | in | [`enum cuvsCagraHnswHeuristicType`](/api-reference/c-api-neighbors-cagra#cuvscagrahnswheuristictype) | Strategy for parameter selection |
| `metric` | in | [`cuvsDistanceType`](/api-reference/c-api-distance-distance#cuvsdistancetype) | Distance metric to use |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexparamsfromdataset"></a>
### cuvsCagraIndexParamsFromDataset

Create CAGRA index parameters heuristically tuned for a dataset

```c
cuvsError_t cuvsCagraIndexParamsFromDataset(cuvsCagraIndexParams_t params,
int64_t n_rows,
int64_t dim,
size_t graph_degree,
cuvsDistanceType metric,
size_t build_quality);
```

This factory function selects the graph build algorithm and its parameters based on the shape of the dataset.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | out | [`cuvsCagraIndexParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindexparams) | The CAGRA index params to populate |
| `n_rows` | in | `int64_t` | Number of rows in the dataset |
| `dim` | in | `int64_t` | Number of dimensions in the dataset |
| `graph_degree` | in | `size_t` | Degree of the output graph |
| `metric` | in | [`cuvsDistanceType`](/api-reference/c-api-distance-distance#cuvsdistancetype) | Distance metric to use |
| `build_quality` | in | `size_t` | Higher values increase build quality (and cost) up to a point |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## C API for CUDA ANN Graph-based nearest neighbor search

<a id="cuvscagraextendparams"></a>
### cuvsCagraExtendParams

Supplemental parameters to extend CAGRA Index

```c
struct cuvsCagraExtendParams {
  uint32_t max_chunk_size;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `max_chunk_size` | `uint32_t` | The additional dataset is divided into chunks and added to the graph. This is the knob to adjust the tradeoff between the recall and operation throughput. Large chunk sizes can result in high throughput, but use more working memory (O(max_chunk_size*degree^2)). This can also degrade recall because no edges are added between the nodes in the same chunk. Auto select when 0. |

<a id="cuvscagraextendparamscreate"></a>
### cuvsCagraExtendParamsCreate

Allocate CAGRA Extend params, and populate with default values

```c
cuvsError_t cuvsCagraExtendParamsCreate(cuvsCagraExtendParams_t* params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraExtendParams_t*`](/api-reference/c-api-neighbors-cagra#cuvscagraextendparams) | cuvsCagraExtendParams_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraextendparamsdestroy"></a>
### cuvsCagraExtendParamsDestroy

De-allocate CAGRA Extend params

```c
cuvsError_t cuvsCagraExtendParamsDestroy(cuvsCagraExtendParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraExtendParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagraextendparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraextend"></a>
### cuvsCagraExtend

Extend a CAGRA index with a caller-owned pre-concatenated padded dataset.

```c
cuvsError_t cuvsCagraExtend(cuvsResources_t res,
cuvsCagraExtendParams_t params,
cuvsDataset_t extended_dataset,
int64_t new_start_row,
cuvsCagraIndex_t index);
```

The caller must build `extended_dataset` as `old \|\| new` (size `n_old + n_new`) before calling. Rows `[0, new_start_row)` are the original vectors; rows `[new_start_row, n_rows)` are the additional vectors. `new_start_row` must equal the current index size. The library only extends the graph and rebinds the index to `extended_dataset`; keep that dataset alive for the index lifetime.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsCagraExtendParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagraextendparams) | cuvsCagraExtendParams_t used to extend CAGRA index |
| `extended_dataset` | in | `cuvsDataset_t` | cuvsDataset_t caller-owned device-padded dataset of old \|\| new |
| `new_start_row` | in | `int64_t` | row index where the additional vectors begin |
| `index` | in,out | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | cuvsCagraIndex_t CAGRA index |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## C API for CUDA ANN Graph-based nearest neighbor search

<a id="cuvscagrasearchalgo"></a>
### cuvsCagraSearchAlgo

Enum to denote algorithm used to search CAGRA Index

```c
enum cuvsCagraSearchAlgo {
  SINGLE_CTA = 0,
  MULTI_CTA = 1,
  MULTI_KERNEL = 2,
  AUTO = 100
};
```

**Values**

| Name | Value |
| --- | --- |
| `SINGLE_CTA` | `0` |
| `MULTI_CTA` | `1` |
| `MULTI_KERNEL` | `2` |
| `AUTO` | `100` |

<a id="cuvscagrahashmode"></a>
### cuvsCagraHashMode

Enum to denote Hash Mode used while searching CAGRA index

```c
enum cuvsCagraHashMode {
  HASH = 0,
  SMALL = 1,
  AUTO_HASH = 100
};
```

**Values**

| Name | Value |
| --- | --- |
| `HASH` | `0` |
| `SMALL` | `1` |
| `AUTO_HASH` | `100` |

<a id="cuvscagrafilterexpansion"></a>
### cuvsCagraFilterExpansion

Enum to denote how a filtered CAGRA search traverses the graph

CUVS_CAGRA_FILTER_PASSING_TWO_HOP is intended for filters that pass a small fraction of the dataset, where CUVS_CAGRA_FILTER_SCORE_ALL computes most distances for nodes that are filtered out. The search only moves between nodes that pass the filter and are at most two hops apart in the graph, so CUVS_CAGRA_FILTER_PASSING_TWO_HOP is effective when the rows that pass the filter are close to each other in the graph. When fewer than roughly one row in `graph_degree * graph_degree` passes the filter, the search cannot move beyond its initial random seed nodes. When the rows that pass are spread uniformly over the dataset at a rate not far above that, the search converges slowly and needs a much larger `itopk_size` than CUVS_CAGRA_FILTER_SCORE_ALL for the same recall. Use CUVS_CAGRA_FILTER_SCORE_ALL or an exact search (cuvsBruteForceSearch with a BITSET filter) for such filters.

Both MULTI_CTA and SINGLE_CTA (including persistent search) implement CUVS_CAGRA_FILTER_PASSING_TWO_HOP. cuvsCagraSearchMultiPartition always uses CUVS_CAGRA_FILTER_SCORE_ALL.

```c
enum cuvsCagraFilterExpansion {
  CUVS_CAGRA_FILTER_SCORE_ALL = 0,
  CUVS_CAGRA_FILTER_PASSING_TWO_HOP = 1
};
```

**Values**

| Name | Value | Description |
| --- | --- | --- |
| `CUVS_CAGRA_FILTER_SCORE_ALL` | `0` | The distance is computed for every neighbor of a parent node, whether or not it passes the filter, and a filtered-out node can be selected as a parent node. Filtered-out nodes are removed from the search results. The MULTI_CTA algorithm increases `itopk_size` according to `filtering_rate` to compensate for the filtered-out nodes in the itopk list. |
| `CUVS_CAGRA_FILTER_PASSING_TWO_HOP` | `1` | The distance is computed only for nodes that pass the filter, and only these nodes enter the itopk list and are selected as parent nodes, apart from the stepping stones below. The child nodes of a parent node are its neighbors that pass the filter and, for neighbors that are filtered out (bridges), the neighbors of the bridge that pass the filter, up to the child capacity of the result buffer (about `graph_degree` nodes). `two_hop_bridges` sets how many bridges of a parent node are followed. By default these are the ones nearest to the query, as many as the share of rows that pass the filter calls for, when that share is known: from each query's bitset, or, on an index with source indices, from `filtering_rate`. Otherwise, and with a `thread_block_size` below the graph degree, every bridge is followed (see `two_hop_bridges`). A step that follows the nearest bridges can also put the nearest one into the itopk list as a stepping stone, which can be selected as a parent node and is never returned (see `two_hop_stone_gate`). With the default gate, 0 (automatic), the search adds no stepping stones; they help filters whose passing rows are scattered over the graph and cost time on filters whose passing rows are clustered. The initial random seed nodes are random nodes that pass the filter, each the nearest of up to `num_random_samplings` such nodes. `itopk_size` is not increased according to `filtering_rate`, and the filtering rate of a BITSET filter is not computed, except with `min_k` and `algo` = AUTO. |

<a id="cuvscagrasearchparams"></a>
### cuvsCagraSearchParams

Supplemental parameters to search CAGRA index

```c
struct cuvsCagraSearchParams {
  size_t max_queries;
  size_t itopk_size;
  size_t max_iterations;
  enum cuvsCagraSearchAlgo algo;
  size_t team_size;
  size_t search_width;
  size_t min_iterations;
  size_t thread_block_size;
  enum cuvsCagraHashMode hashmap_mode;
  size_t hashmap_min_bitlen;
  float hashmap_max_fill_rate;
  uint32_t num_random_samplings;
  uint64_t rand_xor_mask;
  bool persistent;
  float persistent_lifetime;
  float persistent_device_usage;
  float filtering_rate;
  enum cuvsCagraFilterExpansion filter_expansion;
  uintptr_t query_bitsets;
  uint32_t traversal;
  uintptr_t traversal_data;
  uintptr_t traversal_row_scales;
  uint32_t traversal_row_bytes;
  float traversal_scale;
  uint32_t traversal_flags;
  uintptr_t traversal_dim_scales;
  uint32_t two_hop_bridges;
  float two_hop_stone_gate;
  bool two_hop_low_latency;
  uint32_t min_k;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `max_queries` | `size_t` | Maximum number of queries to search at the same time (batch size). Auto select when 0.<br /><br />With MULTI_CTA and MULTI_KERNEL, the hash tables of the queries of one batch must not have more than 2^32 entries in total, and neither must their result buffers; the search fails otherwise. In a multi-partition search, a query has one of each per partition. A smaller value splits the call into more batches. |
| `itopk_size` | `size_t` | Number of intermediate search results retained during the search.<br /><br />This is the main knob to adjust trade off between accuracy and search speed. Higher values improve the search accuracy. |
| `max_iterations` | `size_t` | Upper limit of search iterations. Auto select when 0. |
| `algo` | [`enum cuvsCagraSearchAlgo`](/api-reference/c-api-neighbors-cagra#cuvscagrasearchalgo) | Which search implementation to use. |
| `team_size` | `size_t` | Number of threads used to calculate a single distance. 4, 8, 16, or 32. |
| `search_width` | `size_t` | Number of graph nodes to select as the starting point for the search in each iteration. aka search width? |
| `min_iterations` | `size_t` | Lower limit of search iterations. |
| `thread_block_size` | `size_t` | Thread block size. 0, 64, 128, 256, 512, 1024. Auto selection when 0. |
| `hashmap_mode` | [`enum cuvsCagraHashMode`](/api-reference/c-api-neighbors-cagra#cuvscagrahashmode) | Hashmap type. Auto selection when AUTO. |
| `hashmap_min_bitlen` | `size_t` | Lower limit of hashmap bit length. More than 8. |
| `hashmap_max_fill_rate` | `float` | Upper limit of hashmap fill rate. More than 0.1, less than 0.9. |
| `num_random_samplings` | `uint32_t` | Number of iterations of initial random seed node selection. 1 or more. |
| `rand_xor_mask` | `uint64_t` | Bit mask used for initial random seed node selection. |
| `persistent` | `bool` | Whether to use the persistent version of the kernel (only SINGLE_CTA is supported a.t.m.) |
| `persistent_lifetime` | `float` | Persistent kernel: time in seconds before the kernel stops if no requests received. |
| `persistent_device_usage` | `float` | Set the fraction of maximum grid size used by persistent kernel. Value 1.0 means the kernel grid size is maximum possible for the selected device. The value must be greater than 0.0 and not greater than 1.0.<br /><br />One may need to run other kernels alongside this persistent kernel. This parameter can be used to reduce the grid size of the persistent kernel to leave a few SMs idle.<br />Note: running any other work on GPU alongside with the persistent kernel makes the setup fragile.<br />- Running another kernel in another thread usually works, but no progress guaranteed<br />- Any CUDA allocations block the context (this issue may be obscured by using pools)<br />- Memory copies to not-pinned host memory may block the context<br /><br />Even when we know there are no other kernels working at the same time, setting kDeviceUsage to 1.0 surprisingly sometimes hurts performance. Proceed with care. If you suspect this is an issue, you can reduce this number to ~0.9 without a significant impact on the throughput. |
| `filtering_rate` | `float` | A parameter indicating the rate of nodes to be filtered-out, when filtering is used.<br /><br />The value must be greater than 0.0 and less than 1.0. When set to 0 (default), the filtering rate is automatically calculated when possible. For a BITSET filter, each cuvsCagraSearch call then counts the bits of the bitset and waits for the result, unless `filter_expansion` is CUVS_CAGRA_FILTER_PASSING_TWO_HOP, which does not compute the rate. cuvsCagraSearchMultiPartition then counts the bits of the partition bitsets in every call.<br /><br />CUVS_CAGRA_FILTER_PASSING_TWO_HOP uses a rate set here on an index with source indices, where its automatic `two_hop_bridges` takes the number of bridges from it. And a search with `min_k` and `algo` = AUTO takes the rate for its choice between walks and a scan. If the rate is not set, it may count the rows that pass the filter (see `min_k`). |
| `filter_expansion` | [`enum cuvsCagraFilterExpansion`](/api-reference/c-api-neighbors-cagra#cuvscagrafilterexpansion) | How a filtered search traverses the graph (see `cuvsCagraFilterExpansion`).<br />Default: CUVS_CAGRA_FILTER_SCORE_ALL.<br /><br />CUVS_CAGRA_FILTER_PASSING_TWO_HOP is implemented by both MULTI_CTA and SINGLE_CTA (including persistent search). When `algo` is AUTO, it selects MULTI_CTA unless `persistent` is set, or a scan with `min_k`. MULTI_KERNEL ignores it and logs a warning. cuvsCagraSearchParamsCreate leaves `algo` at SINGLE_CTA (0), which runs CUVS_CAGRA_FILTER_PASSING_TWO_HOP directly; set `algo` to MULTI_CTA (or AUTO) for higher throughput at larger `itopk_size` or batch sizes. cuvsCagraSearchMultiPartition always uses CUVS_CAGRA_FILTER_SCORE_ALL. The value has no effect on a search without a filter. |
| `query_bitsets` | `uintptr_t` | Per-query filter bitsets for MULTI_CTA search. Not used when 0 (default).<br /><br />When not 0, this is the device address of an array with one pointer per query of the search call. Each pointer is the device address of the 32-bit words of the bitset for that query, with one bit per row of the index: row `i` passes the filter when bit `i % 32` of word `i / 32` is set. A null pointer leaves that query unfiltered. The bitset of the cuvsFilter passed to the search is not read, so queries with different filters can share one search call.<br /><br />Requirements:<br />- The cuvsFilter passed to the search must be a BITSET filter (standard 32-bit packing).<br />- `algo` must be MULTI_CTA or AUTO (cuvsCagraSearchParamsCreate leaves it at SINGLE_CTA). AUTO selects MULTI_CTA unless `persistent` is set. The search fails with any other algorithm.<br />- With CUVS_CAGRA_FILTER_SCORE_ALL, `filtering_rate` must be greater than 0, because it is not calculated from per-query bitsets. CUVS_CAGRA_FILTER_PASSING_TWO_HOP does not need it: its automatic `two_hop_bridges` samples each query's bitset, except on an index with source indices, where it takes one number for all queries from `filtering_rate` and follows every bridge when `filtering_rate` is 0.<br />- cuvsCagraSearchMultiPartition and cuvsTieredIndexSearch do not support per-query bitsets and fail when this value is not 0.<br /><br />The array and the bitsets must reside on the device that the search runs on and must remain valid until the work that the search submits to the CUDA stream has completed (see cuvsStreamSync). |
| `traversal` | `uint32_t` | Codes the search walks instead of the index's dataset: one of CUVS_CAGRA_TRAVERSAL_*, by default CUVS_CAGRA_TRAVERSAL_DATASET (the dataset). Set with cuvsCagraSearchParamsSetTraversal.<br /><br />The codes need an FP16 index with an L2 metric. Distances are computed, and returned, from the codes. cuvs::neighbors::cagra::search_params::traversal describes the row layouts. The codes and the scales must reside on the device that the search runs on and must remain valid until the work that the search submits to the CUDA stream has completed or, with `persistent`, until the persistent kernel has stopped.<br /><br />cuvsCagraSearchMultiPartition, cuvsTieredIndexSearch, multi-GPU search and VPQ-compressed indexes do not support the codes and fail when this value is not 0. |
| `traversal_data` | `uintptr_t` | Device address of the codes, aligned to 16 bytes. |
| `traversal_row_scales` | `uintptr_t` | Device address of one FP32 scale per row (FP8_E4M3 and INT8), or 0. |
| `traversal_row_bytes` | `uint32_t` | Bytes from one row of the codes to the next. |
| `traversal_scale` | `float` | FP32 scale of all the codes. |
| `traversal_flags` | `uint32_t` | INT8 options (CUVS_CAGRA_TRAVERSAL_INT8_*). Set with cuvsCagraSearchParamsSetTraversalInt8. |
| `traversal_dim_scales` | `uintptr_t` | Device address of one FP32 scale per dimension (INT8), or 0. Requires CUVS_CAGRA_TRAVERSAL_INT8_CONSTANT_NORM in `traversal_flags`. |
| `two_hop_bridges` | `uint32_t` | CUVS_CAGRA_FILTER_PASSING_TWO_HOP: how many bridges of a parent node (neighbors that are filtered out) the search follows, reading their graph rows for neighbors that pass the filter.<br /><br />With graph degree `d` and a share `p` of the rows passing the filter, a step that follows `b` bridges reaches about `E(b) = d * p + b * d * p * (1 - p)` rows that pass.<br /><br />- 0 (default): automatic. A query follows its `b` bridges nearest to the query, where `b` is the multiple of 8 nearest to `(target - d * p) / (d * p * (1 - p))`, at least 8 and at most the graph degree `d` (`target` is `10.5` without stepping stones and `6.0` when stepping stones are active with `two_hop_stone_gate > 0`). `p` is the share of set bits in up to 512 words of the query's bitset (of the BITSET filter, or its entry in `query_bitsets`), except on an index with source indices, whose bitset is indexed by source index: there `p` is `1 - filtering_rate`, one share for all queries, and every bridge is followed when `filtering_rate` is 0. These constants and the step of 8 were fitted at graph degree 32.<br />- 1 to graph_degree - 1: that many bridges, the nearest to the query.<br />- graph_degree or more, for example CUVS_CAGRA_TWO_HOP_EVERY_BRIDGE: every bridge, in graph order.<br /><br />The bridges are ranked with one thread per graph entry: with a `thread_block_size` below the graph degree, the search follows every bridge and logs a warning, once per process.<br /><br />See cuvs::neighbors::cagra::search_params::two_hop_bridges for the cost and the details. |
| `two_hop_stone_gate` | `float` | CUVS_CAGRA_FILTER_PASSING_TWO_HOP: stepping stones, which carry the search across rows that are filtered out. When the search follows only the bridges nearest to the query (see `two_hop_bridges`), a step can also put the nearest bridge of its parent node into the itopk list as a stepping stone, which is sorted with the other nodes, can be selected as a parent node, is removed from the itopk list after its expansion, and is never returned. A step adds at most one stone, and only while the mean number of neighbors that pass the filter per parent node of its thread block, this step's parent node included, is below this value. A search that follows every bridge adds no stones: at graph degree 32 the automatic `two_hop_bridges` follows every bridge for a filter that passes less than about 0.6% of the rows with stepping stones (or ~1.1% without them), so a gate above 0 adds no stones there. To use stepping stones with such filters, set `two_hop_bridges` below the graph degree.<br /><br />- 0 (default of cuvsCagraSearchParamsCreate): automatic. The search currently adds no stepping stones for it.<br />- Above 0, for example 4: the gate described above; stepping stones.<br />- Below 0: never; no stepping stones, whatever an automatic choice would be.<br /><br />A value that is not a number is rejected.<br /><br />This field takes space that was tail padding of the struct before the field existed: a cuvsCagraSearchParams that is not made by cuvsCagraSearchParamsCreate must be zeroed (for example with memset) before its fields are set, so that this field is 0 rather than an indeterminate value.<br /><br />Stepping stones help filters whose passing rows are scattered over the graph, such as filters that pass a few percent of the rows spread uniformly, where the gate is open in nearly every step and the search reaches a given recall in fewer iterations. They cost time on filters whose passing rows are clustered: such a search adds few stones, and a gate above 0 runs a kernel with the code of the stepping stones, which is slower than the kernel without it. Measured at graph degree 32 and recall 0.95, a gate of 4 searched about 2.1, 1.4 and 1.2 times as many queries per second as without stepping stones, each at its best setting, under filters that pass 2%, 4% and 8% of the rows at random, and about 3% to 6% fewer under clustered and partly clustered filters that pass about 4% of the rows; hence no stepping stones by default.<br /><br />The value is used in steps of 1/16. See cuvs::neighbors::cagra::search_params::two_hop_stone_gate for the details. |
| `two_hop_low_latency` | `bool` | CUVS_CAGRA_FILTER_PASSING_TWO_HOP with MULTI_CTA: plan launches of few queries, such as one query per call, for latency. Default: false, which leaves the plan of every search as it is without this field.<br /><br />A launch is small when its thread blocks, `max(search_width, ceil(itopk_size / 32))` for each query of a batch (`max_queries`, or the queries of the call when that is 0), are at most two per multiprocessor of the GPU. The time of such a launch is set by the number of iterations, and most of the GPU is idle. With true, and with `max_iterations` and `min_iterations` at 0 and no `thread_block_size` above 512, it runs `m` times the thread blocks for about `2 + n / sqrt(m)` iterations instead of `n`, as if a larger `itopk_size` and a smaller `max_iterations` had been given. `m` is the largest number that keeps the launch small, with at most one thread block per 1,024 rows of the index. `itopk_size` remains the knob for recall. The launch also uses at least 512 threads per thread block when `thread_block_size` is 0, and 16 threads per distance for uncompressed rows of up to 256 dimensions when `team_size` is 0 (not with a given `thread_block_size` below 512). A given `max_iterations`, `min_iterations`, `thread_block_size` or `team_size` is used as it is. Launches that are not small are planned as with false.<br /><br />Each small launch is planned as if it had the GPU to itself. With many single-query calls in flight at the same time, compare both values, or set `max_queries` to the number of queries in flight.<br /><br />cuvsCagraSearchParamsCreate leaves `algo` at SINGLE_CTA, which ignores this value: set `algo` to MULTI_CTA or AUTO.<br /><br />This field makes the struct larger. A program that makes a cuvsCagraSearchParams without cuvsCagraSearchParamsCreate must be compiled with this header and must zero the struct (for example with memset) before it sets the fields.<br /><br />See cuvs::neighbors::cagra::search_params::two_hop_low_latency for the details. |
| `min_k` | `uint32_t` | Candidate generation: a query returns at least `min_k` rows near it, in any order, instead of the `k` nearest rows found. This is for a caller that scores the rows again, or selects from them by something else, and has a use for hundreds to a million of them. Default: 0, which is off.<br /><br />With a value above 0, the thread blocks of the search are walks over the graph that write every row that they score near the query straight to the output. No top-k selection follows, and the query ends when its walks have written `min_k` rows. The number of columns of `neighbors` and `distances` is the most rows that a query returns and must be at least `min_k`. Neither has a fixed upper limit, unlike the 1,024 neighbors of a top-k MULTI_CTA search. What bounds them in practice is the memory of the output (8 bytes per column and query, with 32-bit indices), the number of rows that pass the filter, and the 32 bits of `min_k`. The largest measured value is 1,000,000 rows per query.<br /><br />The rows of a query are unique, all pass the filter, and are in no particular order. They are near the query, but those of walks are not the `min_k` nearest rows: a larger `min_k` holds more of the nearest rows. A query has fewer than `min_k` rows only if the filter passes too few, if its walks find no more, which can happen when `min_k` is close to the number of rows that pass or when hardly any row passes, or if a given `max_iterations` ends its walks before. The rows are in the first columns. The columns after them are empty: they hold the index 0xFFFFFFFF, also when `neighbors` has a 64-bit type, and the worst distance for the metric.<br /><br />`itopk_size` has no part in this search. The number of walks per query is planned for the least time of a launch with `max_queries` queries on the GPU of the search, from what the device reports of itself. When several threads search on the same GPU at the same time with few queries each, it can help to set `max_queries` to the number of queries of all of them. A `search_width` above 1 sets the number of walks: with fewer walks the rows are nearer to the query, and a call with few queries takes longer. A given `max_iterations` ends every walk after that many steps.<br /><br />Instead of a top-K search: for large K with CUVS_CAGRA_FILTER_PASSING_TWO_HOP, if the caller can take unordered candidates, consider `min_k` at 10 to 30 times K. It avoids the top-K selection and can be faster at similar or better recall. Measure how many of the exact top K are in the returned rows on your own index.<br /><br />With `algo` = AUTO, the search takes the way that it estimates to be faster: walks over the graph, or a scan of all rows that pass the filter by matrix products. A scan returns the nearest rows, in a time that grows much less with `min_k`. Of many rows, it can miss some of those that are farthest from the query. It is the faster way when many queries ask for more than a few percent of the rows that pass. The estimate needs the fraction of rows that pass. A given `filtering_rate` tells it: the search then counts these rows, and waits for the result, only if it expects to scan. Without one, it does so unless it expects to walk for less than about 0.1 ms. To tell, it expects that the `expected_pass_rate` of the index passes or, if the index has none, every row.<br /><br />It always walks with `algo` = MULTI_CTA, with a `search_width` above 1, with a given `max_iterations`, with `query_bitsets` or `traversal` codes, with a filter other than a BITSET, on compressed rows, with a metric other than L2Expanded, InnerProduct and CosineExpanded, and on a GPU that does not report its memory bandwidth, unless the queries want every row that passes. With L2Expanded, set `algo` to MULTI_CTA or subtract the mean from rows and queries if the rows are about 100 times farther from the origin than from each other: a scan computes their distances from norms and products, which is less exact then.<br /><br />Only cuvsCagraSearch supports it, with `algo` = AUTO or MULTI_CTA and, for a search with a filter, with CUVS_CAGRA_FILTER_PASSING_TWO_HOP. Every other search fails when `min_k` is not 0. cuvsCagraSearchParamsCreate leaves `algo` at SINGLE_CTA and `filter_expansion` at CUVS_CAGRA_FILTER_SCORE_ALL: set `algo` to MULTI_CTA or AUTO, and for a search with a filter also `filter_expansion`.<br /><br />A program that makes a cuvsCagraSearchParams without cuvsCagraSearchParamsCreate must be compiled with this header and must zero the struct before it sets the fields.<br /><br />See cuvs::neighbors::cagra::search_params::min_k for the details. |

<a id="cuvscagrasearchparamssettraversal"></a>
### cuvsCagraSearchParamsSetTraversal

Set the codes that a CAGRA search walks instead of the index's dataset

```c
cuvsError_t cuvsCagraSearchParamsSetTraversal(cuvsCagraSearchParams_t params,
uint32_t kind,
const void* data,
uint32_t row_bytes,
float scale,
const float* row_scales);
```

See `cuvsCagraSearchParams::traversal`. This is a function so that a caller can look it up at run time. A `kind` other than CUVS_CAGRA_TRAVERSAL_INT8 also clears the INT8 options.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraSearchParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagrasearchparams) | CAGRA search params to modify |
| `kind` | in | `uint32_t` | CUVS_CAGRA_TRAVERSAL_*; CUVS_CAGRA_TRAVERSAL_DATASET selects the dataset |
| `data` | in | `const void*` | device address of the codes, aligned to 16 bytes |
| `row_bytes` | in | `uint32_t` | bytes from one row of the codes to the next |
| `scale` | in | `float` | FP32 scale of all the codes |
| `row_scales` | in | `const float*` | one FP32 scale per row in device memory (FP8_E4M3 and INT8), or NULL |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagrasearchparamssettraversalint8"></a>
### cuvsCagraSearchParamsSetTraversalInt8

Set the options of CUVS_CAGRA_TRAVERSAL_INT8

```c
cuvsError_t cuvsCagraSearchParamsSetTraversalInt8(cuvsCagraSearchParams_t params,
uint32_t flags,
const float* dim_scales);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraSearchParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagrasearchparams) | CAGRA search params to modify |
| `flags` | in | `uint32_t` | 0 or CUVS_CAGRA_TRAVERSAL_INT8_CONSTANT_NORM |
| `dim_scales` | in | `const float*` | one FP32 scale per dimension in device memory, or NULL. Requires CUVS_CAGRA_TRAVERSAL_INT8_CONSTANT_NORM. |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagrasearchparamscreate"></a>
### cuvsCagraSearchParamsCreate

Allocate CAGRA search params, and populate with default values

```c
cuvsError_t cuvsCagraSearchParamsCreate(cuvsCagraSearchParams_t* params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraSearchParams_t*`](/api-reference/c-api-neighbors-cagra#cuvscagrasearchparams) | cuvsCagraSearchParams_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagrasearchparamsdestroy"></a>
### cuvsCagraSearchParamsDestroy

De-allocate CAGRA search params

```c
cuvsError_t cuvsCagraSearchParamsDestroy(cuvsCagraSearchParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsCagraSearchParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagrasearchparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## C API for CUDA ANN Graph-based nearest neighbor search

<a id="cuvscagraindex"></a>
### cuvsCagraIndex

Struct holding the CAGRA index storage address and vector element dtype (DLPack-style)

Matches the usual cuVS C index pattern (`addr` + `dtype`). `addr` points at implementation-owned storage (not always a bare `cagra::index*`); free only via `cuvsCagraIndexDestroy`. `dtype` describes index vector elements for queries and template dispatch.

```c
typedef struct cuvsCagraIndex {
  uintptr_t addr;
  DLDataType dtype;
} cuvsCagraIndex;
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `addr` | `uintptr_t` |  |
| `dtype` | `DLDataType` |  |

<a id="cuvscagraindexcreate"></a>
### cuvsCagraIndexCreate

Allocate CAGRA index

```c
cuvsError_t cuvsCagraIndexCreate(cuvsCagraIndex_t* index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsCagraIndex_t*`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | cuvsCagraIndex_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexdestroy"></a>
### cuvsCagraIndexDestroy

De-allocate CAGRA index

```c
cuvsError_t cuvsCagraIndexDestroy(cuvsCagraIndex_t index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | cuvsCagraIndex_t to de-allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexgetdims"></a>
### cuvsCagraIndexGetDims

Get dimension of the CAGRA index

```c
cuvsError_t cuvsCagraIndexGetDims(cuvsCagraIndex_t index, int64_t* dim);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index |
| `dim` | out | `int64_t*` | return dimension of the index |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexgetsize"></a>
### cuvsCagraIndexGetSize

Get size of the CAGRA index

```c
cuvsError_t cuvsCagraIndexGetSize(cuvsCagraIndex_t index, int64_t* size);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index |
| `size` | out | `int64_t*` | return number of vectors in the index |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexgetgraphdegree"></a>
### cuvsCagraIndexGetGraphDegree

Get graph degree of the CAGRA index

```c
cuvsError_t cuvsCagraIndexGetGraphDegree(cuvsCagraIndex_t index, int64_t* graph_degree);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index |
| `graph_degree` | out | `int64_t*` | return graph degree |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexgetexpectedpassrate"></a>
### cuvsCagraIndexGetExpectedPassRate

Get the expected pass rate of the CAGRA index

```c
cuvsError_t cuvsCagraIndexGetExpectedPassRate(cuvsCagraIndex_t index,
float* expected_pass_rate);
```

This is the `expected_pass_rate` of the cuvsCagraIndexParams that the index was built or merged with. An index that was merged without one has the lowest rate of the input indices, if all of them have one. The index keeps it when a dataset is attached, when it is extended, and in its file.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index |
| `expected_pass_rate` | out | `float*` | return the fraction of the rows that the filters are expected to pass, or 0 if it was not given |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexgetdataset"></a>
### cuvsCagraIndexGetDataset

Returns a view of the CAGRA dataset

```c
cuvsError_t cuvsCagraIndexGetDataset(cuvsCagraIndex_t index, DLManagedTensor* dataset);
```

This function returns a non-owning view of the CAGRA dataset. The output will be referencing device memory that is directly used in CAGRA, without copying the dataset at all. This means that the output is only valid as long as the CAGRA index is alive, and once cuvsCagraIndexDestroy is called on the cagra index - the returned dataset view will be invalid.

Note that the DLManagedTensor dataset returned will have an associated 'deleter' function that must be called when the dataset is no longer needed. This will free up host memory that stores the shape of the dataset view.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index |
| `dataset` | out | `DLManagedTensor*` | the dataset used in cagra |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexgetgraph"></a>
### cuvsCagraIndexGetGraph

Returns a view of the CAGRA graph

```c
cuvsError_t cuvsCagraIndexGetGraph(cuvsCagraIndex_t index, DLManagedTensor* graph);
```

This function returns a non-owning view of the CAGRA graph. The output will be referencing device memory that is directly used in CAGRA, without copying the graph at all. This means that the output is only valid as long as the CAGRA index is alive, and once cuvsCagraIndexDestroy is called on the cagra index - the returned graph view will be invalid.

Note that the DLManagedTensor graph returned will have an associated 'deleter' function that must be called when the graph is no longer needed. This will free up host memory that stores the metadata for the graph view.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index |
| `graph` | out | `DLManagedTensor*` | the output knn graph. |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraupdatedataset"></a>
### cuvsCagraUpdateDataset

Update a CAGRA index with a device-padded or device-PQ dataset.

```c
cuvsError_t cuvsCagraUpdateDataset(cuvsResources_t res,
cuvsDataset_t dataset,
cuvsCagraIndex_t index);
```

This is the centralized dataset update operation for C callers. The index's opaque handle is rebound to an index over the supplied dataset layout. Device-padded and device-PQ datasets can be attached to any supported index layout. The caller retains ownership of `dataset` and must keep it alive while `index` uses it.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `dataset` | in | `cuvsDataset_t` | owning or non-owning device-padded or device-PQ dataset handle |
| `index` | inout | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## C API for CUDA ANN Graph-based nearest neighbor search

<a id="cuvscagrabuild"></a>
### cuvsCagraBuild

Build a CAGRA index from a dataset handle. Acceptable underlying types are:

1. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32`
2. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 16`
3. `kDLDataType.code == kDLInt` and `kDLDataType.bits = 8`
4. `kDLDataType.code == kDLUInt` and `kDLDataType.bits = 8`

```c
cuvsError_t cuvsCagraBuild(cuvsResources_t res,
cuvsCagraIndexParams_t params,
cuvsDataset_t dataset,
cuvsCagraIndex_t index);
```

The memory space and layout `dataset` was constructed with select the C++ build overload. Build the handle with an owning factory or the matching dataset view factory (`cuvsDatasetMakePaddedView`, `cuvsDatasetMakeStandardView`, or `cuvsDatasetMakeBbqView`).

Note that a dataset residing in host memory produces a host-backed index, which must be made search-ready with `cuvsCagraUpdateDataset` (using a device-padded dataset) before calling `cuvsCagraSearch`.

A `CUVS_DATASET_LAYOUT_PQ` dataset created by `cuvsDatasetMakePQ` builds an iterative CAGRA-Q index. VPQ input requires `L2Expanded` and `ITERATIVE_CAGRA_SEARCH` (or `AUTO_SELECT`), and the VPQ dataset must outlive the index because the index stores a non-owning view. A `CUVS_DATASET_LAYOUT_BBQ` dataset builds a graph-only index; attach a searchable dataset with `cuvsCagraUpdateDataset` before search.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsCagraIndexParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindexparams) | cuvsCagraIndexParams_t used to build CAGRA index |
| `dataset` | in | `cuvsDataset_t` | cuvsDataset_t training dataset or dataset view |
| `index` | inout | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | cuvsCagraIndex_t Newly built CAGRA index. This index needs to be already created with cuvsCagraIndexCreate. |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## C API for CUDA ANN Graph-based nearest neighbor search

<a id="cuvscagrasearch"></a>
### cuvsCagraSearch

Search a CAGRA index with a `DLManagedTensor` which has underlying `DLDeviceType` equal to `kDLCUDA`, `kDLCUDAHost`, `kDLCUDAManaged`. It is also important to note that the CAGRA Index must have been built with the same type of `queries`, such that `index.dtype.code == queries.dl_tensor.dtype.code` Types for input are:

1. `queries`: a. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32` b. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 16` c. `kDLDataType.code == kDLInt` and `kDLDataType.bits = 8` d. `kDLDataType.code == kDLUInt` and `kDLDataType.bits = 8`
2. `neighbors`: `kDLDataType.code == kDLUInt` and `kDLDataType.bits = 32` or `kDLDataType.code == kDLInt`  and `kDLDataType.bits = 64`
3. `distances`: `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32`

```c
cuvsError_t cuvsCagraSearch(cuvsResources_t res,
cuvsCagraSearchParams_t params,
cuvsCagraIndex_t index,
DLManagedTensor* queries,
DLManagedTensor* neighbors,
DLManagedTensor* distances,
cuvsFilter filter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsCagraSearchParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagrasearchparams) | cuvsCagraSearchParams_t used to search CAGRA index |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | cuvsCagraIndex which has been returned by `cuvsCagraBuild` |
| `queries` | in | `DLManagedTensor*` | DLManagedTensor* queries dataset to search |
| `neighbors` | out | `DLManagedTensor*` | DLManagedTensor* output `k` neighbors for queries |
| `distances` | out | `DLManagedTensor*` | DLManagedTensor* output `k` distances for queries |
| `filter` | in | [`cuvsFilter`](/api-reference/c-api-neighbors-common#cuvsfilter) | cuvsFilter input filter that can be used to filter queries and neighbors based on the given bitset. |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagrasearchmultipartition"></a>
### cuvsCagraSearchMultiPartition

Search multiple CAGRA index partitions concurrently and return the global top-k per query.

```c
cuvsError_t cuvsCagraSearchMultiPartition(cuvsResources_t res,
cuvsCagraSearchParams_t params,
uint32_t num_partitions,
cuvsCagraIndex_t* indices,
DLManagedTensor* queries,
DLManagedTensor* partition_ids,
DLManagedTensor* neighbors,
DLManagedTensor* distances,
cuvsFilter* filters);
```

For each query row, the function searches all partitions in parallel into an internal intermediate buffer, applies per-partition distance post-processing, runs a batched top-k merge across partitions, and writes the final outputs to the caller-supplied device tensors. All work is submitted to the CUDA stream associated with `res`; use `cuvsStreamSync` to wait for completion.

The index element type may be float32, float16, int8, or uint8. All partitions must share the same element type, and the queries must use that same type.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsCagraSearchParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagrasearchparams) | search parameters (shared across partitions) |
| `num_partitions` | in | `uint32_t` | number of index partitions |
| `indices` | in | [`cuvsCagraIndex_t*`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | array of num_partitions cuvsCagraIndex_t pointers, all of the same element type |
| `queries` | in | `DLManagedTensor*` | DLManagedTensor* (device, same dtype as the indices, [n_queries, dim]); the queries matrix is searched against every partition |
| `partition_ids` | out | `DLManagedTensor*` | DLManagedTensor* (device, uint32, [n_queries, k]); which partition each returned neighbor came from |
| `neighbors` | out | `DLManagedTensor*` | DLManagedTensor* (device, uint32 or int64, [n_queries, k]); ordinal in the corresponding partition's dataset |
| `distances` | out | `DLManagedTensor*` | DLManagedTensor* (device, float32, [n_queries, k]); post-processed distance for each (query, neighbor) |
| `filters` | in | [`cuvsFilter*`](/api-reference/c-api-neighbors-common#cuvsfilter) | array of `num_partitions` filters, one per partition (or NULL for a fully unfiltered search). `filters[i]` applies to partition `i`: use \{.type=NO_FILTER, .addr=0\} for no filter on that partition, or \{.type=BITSET, .addr=ptr\} where ptr is a uintptr_t-cast DLManagedTensor* holding that partition's own bitset (one bit per vector in that partition; standard 32-bit packing). |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## CAGRA C-API serialize functions

<a id="cuvscagraserializegraph"></a>
### cuvsCagraSerializeGraph

Save the CAGRA graph to file without its dataset.

```c
cuvsError_t cuvsCagraSerializeGraph(cuvsResources_t res,
const char* filename,
cuvsCagraIndex_t index);
```

This supports dense, PQ-backed, and BBQ-built indexes. The serialized file does not contain vector data. After deserialization the index cannot be searched until a compatible dataset is attached with `cuvsCagraUpdateDataset`.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the file name for saving the graph |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraserializegraphanddataset"></a>
### cuvsCagraSerializeGraphAndDataset

Save the CAGRA graph and its attached dataset to file.

```c
cuvsError_t cuvsCagraSerializeGraphAndDataset(cuvsResources_t res,
const char* filename,
cuvsCagraIndex_t index);
```

The index stores a non-owning dataset view. The caller must keep the memory of the dataset backing that view alive while this function runs. Returns CUVS_ERROR without modifying the destination file if the index has no attached dataset. PQ and BBQ datasets are not serialized by this function.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the file name for saving the graph and dataset |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index with an attached host or device dataset |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraserializetohnswlib"></a>
### cuvsCagraSerializeToHnswlib

Save the CAGRA index to file in hnswlib format.

```c
cuvsError_t cuvsCagraSerializeToHnswlib(cuvsResources_t res,
const char* filename,
cuvsCagraIndex_t index);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the file name for saving the index |
| `index` | in | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | CAGRA index |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagradeserializegraph"></a>
### cuvsCagraDeserializeGraph

Load the CAGRA graph from file without retaining a serialized dataset.

```c
cuvsError_t cuvsCagraDeserializeGraph(cuvsResources_t res,
const char* filename,
cuvsCagraIndex_t index);
```

This succeeds whether or not the file contains a dataset. Use cuvsCagraUpdateDataset to attach a caller-owned device-padded or device-PQ dataset before searching the graph-only index.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the name of the file that stores the index |
| `index` | inout | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | pre-created CAGRA index populated on success and unchanged on failure |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagradeserializegraphanddataset"></a>
### cuvsCagraDeserializeGraphAndDataset

Load the CAGRA graph and dataset from file.

```c
cuvsError_t cuvsCagraDeserializeGraphAndDataset(cuvsResources_t res,
const char* filename,
cuvsCagraIndex_t index,
cuvsDataset_t* out_dataset);
```

The returned owning dataset preserves the serialized host/device memory type and standard/padded layout. The index stores a non-owning view into it, so the caller must keep the dataset alive while the index uses it and destroy it separately with cuvsDatasetDestroy. Only a device-padded result is immediately searchable through the C API; attach a caller-owned device-padded view with cuvsCagraUpdateDataset for any other kind. The output pointer must point to a null handle on entry; deserialization acts as a factory and transfers ownership of the allocated dataset handle on success. Returns CUVS_ERROR when the file has no dataset; the index and output handle are unchanged on failure.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the name of the file that stores the graph and dataset |
| `index` | inout | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | pre-created CAGRA index populated on success and unchanged on failure |
| `out_dataset` | out | `cuvsDataset_t*` | receives the allocated owning dataset handle; must point to null on entry |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagraindexfromargs"></a>
### cuvsCagraIndexFromArgs

Load index from a dataset and graph

```c
cuvsError_t cuvsCagraIndexFromArgs(cuvsResources_t res,
cuvsDistanceType metric,
DLManagedTensor* graph,
DLManagedTensor* dataset,
cuvsCagraIndex_t index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `metric` | in | [`cuvsDistanceType`](/api-reference/c-api-distance-distance#cuvsdistancetype) | cuvsDistanceType to use in the index |
| `graph` | in | `DLManagedTensor*` | the knn graph to use, shape (size, graph_degree) |
| `dataset` | in | `DLManagedTensor*` | the dataset to use, shape (size, dim) |
| `index` | inout | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | cuvsCagraIndex_t CAGRA index populated with the graph and dataset. This index needs to be already created with cuvsCagraIndexCreate. |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## CAGRA C-API merge functions

<a id="cuvscagramerge"></a>
### cuvsCagraMerge

Merge multiple CAGRA indices into a single CAGRA index.

```c
cuvsError_t cuvsCagraMerge(cuvsResources_t res,
cuvsCagraIndexParams_t params,
cuvsCagraIndex_t* indices,
size_t num_indices,
cuvsFilter filter,
cuvsDataset_t merged_dataset,
cuvsCagraIndex_t output_index);
```

All input indices must have been built with the same data type (`index.dtype`) and have the same dimensionality (`index.dims`). The merged index uses the output parameters specified in `cuvsCagraIndexParams`. The merge algorithm is selected automatically.

Input indices must have:

- `index.dtype.code` and `index.dtype.bits` matching across all indices.
- Supported data types for indices: a. `kDLFloat` with `bits = 32` b. `kDLFloat` with `bits = 16` c. `kDLInt` with `bits = 8` d. `kDLUInt` with `bits = 8`

The resulting output index will have the same data type as the input indices.

With an `expected_pass_rate` in `params`, the degrees are chosen as for cuvsCagraBuild. Without one, but with one in every input index, the lowest of these counts as given, and a `graph_degree` of 64 becomes the graph degree of the input indices if that is the same for all of them. The merged index keeps the rate.

Example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsCagraIndexParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindexparams) | cuvsCagraIndexParams_t parameters for the output index |
| `indices` | in | [`cuvsCagraIndex_t*`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | Array of input cuvsCagraIndex_t handles to merge |
| `num_indices` | in | `size_t` | Number of input indices |
| `filter` | in | [`cuvsFilter`](/api-reference/c-api-neighbors-common#cuvsfilter) | Filter that can be used to filter out vectors from the merged index |
| `merged_dataset` | out | `cuvsDataset_t` | Empty owning dataset handle. Merge first attempts to allocate and populate device storage with the same layout as the input indices. For an unfiltered merge, if device allocation fails, it falls back to host storage and returns a host-backed output index. Keep this dataset alive while using `output_index`. A host-backed output index must be updated with `cuvsCagraUpdateDataset` before device search. |
| `output_index` | out | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | Output handle that will store the merged index. Must be initialized using `cuvsCagraIndexCreate` before use. |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscagramergewithparams"></a>
### cuvsCagraMergeWithParams

Merge multiple CAGRA indices with explicit merge parameters.

```c
cuvsError_t cuvsCagraMergeWithParams(cuvsResources_t res,
cuvsCagraIndexParams_t params,
cuvsCagraMergeParams_t merge_params,
cuvsCagraIndex_t* indices,
size_t num_indices,
cuvsFilter filter,
cuvsDataset_t merged_dataset,
cuvsCagraIndex_t output_index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsCagraIndexParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindexparams) | cuvsCagraIndexParams_t parameters for the output index |
| `merge_params` | in | [`cuvsCagraMergeParams_t`](/api-reference/c-api-neighbors-cagra#cuvscagramergeparams) | cuvsCagraMergeParams_t parameters controlling the merge algorithm, or NULL to use AUTO defaults |
| `indices` | in | [`cuvsCagraIndex_t*`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | Array of input cuvsCagraIndex_t handles to merge |
| `num_indices` | in | `size_t` | Number of input indices |
| `filter` | in | [`cuvsFilter`](/api-reference/c-api-neighbors-common#cuvsfilter) | Filter that can be used to filter out vectors from the merged index |
| `merged_dataset` | out | `cuvsDataset_t` | Empty owning dataset handle. Merge first attempts to allocate and populate device storage with the same layout as the input indices. For an unfiltered merge, AUTO and REBUILD can fall back to host storage if device allocation fails; explicit FASTENER reports the allocation failure instead. Keep this dataset alive while using `output_index`. A host-backed output index must be updated with `cuvsCagraUpdateDataset` before device search. |
| `output_index` | out | [`cuvsCagraIndex_t`](/api-reference/c-api-neighbors-cagra#cuvscagraindex) | Output handle initialized with `cuvsCagraIndexCreate` |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)
