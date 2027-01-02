---
slug: api-reference/python-api-neighbors-cagra
---

# Cagra

_Python module: `cuvs.neighbors.cagra`_

## AceParams

```python
cdef class AceParams
```

Parameters for ACE (Augmented Core Extraction) graph building algorithm.

ACE enables building indexes for datasets too large to fit in GPU memory by
partitioning the dataset using balanced k-means and building sub-indexes
for each partition independently.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `npartitions` | `int, default = 0` | Number of partitions for ACE partitioned build. When set to 0 (default), the number of partitions is automatically derived based on available host and GPU memory to maximize partition size while ensuring the build fits in memory.<br /><br />Small values might improve recall but potentially degrade performance and increase memory usage. Partitions should not be too small to prevent issues in KNN graph construction. The partition size is on average 2 * (n_rows / npartitions) * dim * sizeof(T). 2 is because of the core and augmented vectors. Please account for imbalance in the partition sizes (up to 3x in our tests).<br /><br />If the specified number of partitions results in partitions that exceed available memory, the value will be automatically increased to fit memory constraints and a warning will be issued. |
| `ef_construction` | `int, default = 120` | The index quality for the ACE build. Bigger values increase the index quality. At some point, increasing this will no longer improve the quality. |
| `build_dir` | `str, default = "/tmp/ace_build"` | Directory to store ACE build artifacts (e.g., KNN graph, optimized graph). Used when `use_disk` is true or when the graph does not fit in host and GPU memory. This should be the fastest disk in the system and hold enough space for twice the dataset, final graph, and label mapping. The directory may already exist, but ACE's named artifacts must not already exist. Simultaneous builds must use different directories. On failure, ACE removes only artifacts it created and never deletes unrelated directory contents. |
| `use_disk` | `bool, default = False` | Whether to use disk-based storage for ACE build. When true, enables disk-based operations for memory-efficient graph construction. |
| `max_host_memory_gb` | `float, default = 0` | Maximum host memory to use for ACE build in GiB. When set to 0 (default), uses available host memory. Useful for testing or when running alongside other memory-intensive processes. |
| `max_gpu_memory_gb` | `float, default = 0` | Maximum GPU memory to use for ACE build in GiB. When set to 0 (default), uses available GPU memory. Useful for testing or when running alongside other memory-intensive processes. |

**Constructor**

```python
def __init__(self, *, npartitions=0, ef_construction=120, build_dir="/tmp/ace_build", use_disk=False, max_host_memory_gb=0, max_gpu_memory_gb=0)
```

**Members**

| Name | Kind |
| --- | --- |
| `npartitions` | property |
| `ef_construction` | property |
| `build_dir` | property |
| `use_disk` | property |
| `max_host_memory_gb` | property |
| `max_gpu_memory_gb` | property |
| `get_handle` | method |

### npartitions

```python
def npartitions(self)
```

### ef_construction

```python
def ef_construction(self)
```

### build_dir

```python
def build_dir(self)
```

### use_disk

```python
def use_disk(self)
```

### max_host_memory_gb

```python
def max_host_memory_gb(self)
```

### max_gpu_memory_gb

```python
def max_gpu_memory_gb(self)
```

### get_handle

```python
def get_handle(self)
```

## ExtendParams

```python
cdef class ExtendParams
```

Supplemental parameters to extend CAGRA Index

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `max_chunk_size` | `int` | The additional dataset is divided into chunks and added to the graph. This is the knob to adjust the tradeoff between the recall and operation throughput. Large chunk sizes can result in high throughput, but use more working memory (O(max_chunk_size*degree^2)). This can also degrade recall because no edges are added between the nodes in the same chunk. Auto select when 0. |

**Constructor**

```python
def __init__(self, *, max_chunk_size=None)
```

**Members**

| Name | Kind |
| --- | --- |
| `max_chunk_size` | property |

### max_chunk_size

```python
def max_chunk_size(self)
```

## Index

```python
cdef class Index
```

**Members**

| Name | Kind |
| --- | --- |
| `trained` | property |
| `dim` | property |
| `graph_degree` | property |
| `expected_pass_rate` | property |
| `dtype` | property |
| `dataset` | property |
| `graph` | property |

### trained

```python
def trained(self)
```

### dim

```python
def dim(self)
```

### graph_degree

```python
def graph_degree(self)
```

### expected_pass_rate

```python
def expected_pass_rate(self)
```

The expected_pass_rate of the IndexParams that the index was built
with, or 0.0 if it was not given.

### dtype

```python
def dtype(self)
```

### dataset

```python
def dataset(self)
```

### graph

```python
def graph(self)
```

## IndexParams

```python
cdef class IndexParams
```

Parameters to build index for CAGRA nearest neighbor search

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `metric` | `str, default = "sqeuclidean"` | String denoting the metric type,<br />valid values for metric are ["sqeuclidean", "inner_product", "cosine"], where:<br /><br />- sqeuclidean is the euclidean distance without the square root operation, i.e.: distance(a,b) = \\sum_i (a_i - b_i)^2<br />- inner_product distance is defined as distance(a, b) = \\sum_i a_i * b_i.<br />- cosine distance is defined as distance(a, b) = 1 - \\sum_i a_i * b_i / ( \|\|a\|\|_2 * \|\|b\|\|_2). |
| `intermediate_graph_degree` | `int, default = 128` |  |
| `graph_degree` | `int, default = 64` |  |
| `build_algo` | `str, default = "ivf_pq"` | string denoting the graph building algorithm to use.<br />Valid values for algo: ["ivf_pq", "nn_descent", "iterative_cagra_search", "ace"], where<br /><br />- ivf_pq will use the IVF-PQ algorithm for building the knn graph<br />- nn_descent (experimental) will use the NN-Descent algorithm for building the knn graph. It is expected to be generally faster than ivf_pq.<br />- iterative_cagra_search will iteratively build the knn graph using CAGRA's search() and optimize()<br />- ace will use ACE (Augmented Core Extraction) for building indices for datasets too large to fit in GPU memory |
| `ivf_pq_build_params` | `cuvs.neighbors.ivf_pq.IndexParams, optional` | Parameters for IVF-PQ algorithm. If provided, it will be used for building the graph. |
| `ivf_pq_search_params` | `cuvs.neighbors.ivf_pq.SearchParams, optional` | Parameters for IVF-PQ search. If provided, it will be used for searching the graph. |
| `ace_params` | `AceParams, optional` | Parameters for ACE algorithm. If provided, it will be used for building the graph with ACE partitioning. |
| `refinement_rate` | `float, default = 1.0` |  |
| `expected_pass_rate` | `float, default = 0.0` | The fraction of the rows that the filters of later searches are expected to pass, in (0, 1]. 0 means that it is not given. Set it for an index that serves candidate generation with filters (min_k of SearchParams): the graph degree that serves these searches best depends on how many rows pass the filter.<br /><br />With a value above 0, the build chooses the degrees that still have their default values: a graph_degree of 64 is replaced by 32 for a rate of at least 0.03 and by 48 for one of at least 0.01, and an intermediate_graph_degree of 128 by twice the chosen degree, unless graph_degree has another value. Any other degree is used as it is. A 64 or 128 that is given explicitly is replaced too, because it cannot be told from the default. The properties of this object keep the given values; the chosen degree is the graph_degree of the index.<br /><br />The index keeps the rate, also in its file. It supports every other filter and search too, but its degree is not chosen for them. |

**Constructor**

```python
def __init__(self, *, metric="sqeuclidean", intermediate_graph_degree=128, graph_degree=64, build_algo="ivf_pq", nn_descent_niter=20, ivf_pq_build_params: ivf_pq.IndexParams = None, ivf_pq_search_params: ivf_pq.SearchParams = None, ace_params: AceParams = None, refinement_rate: float = 1.0, expected_pass_rate=0.0)
```

**Members**

| Name | Kind |
| --- | --- |
| `get_handle` | method |
| `metric` | property |
| `intermediate_graph_degree` | property |
| `graph_degree` | property |
| `build_algo` | property |
| `nn_descent_niter` | property |
| `refinement_rate` | property |
| `expected_pass_rate` | property |

### get_handle

```python
def get_handle(self)
```

### metric

```python
def metric(self)
```

### intermediate_graph_degree

```python
def intermediate_graph_degree(self)
```

### graph_degree

```python
def graph_degree(self)
```

### build_algo

```python
def build_algo(self)
```

### nn_descent_niter

```python
def nn_descent_niter(self)
```

### refinement_rate

```python
def refinement_rate(self)
```

### expected_pass_rate

```python
def expected_pass_rate(self)
```

## SearchParams

```python
cdef class SearchParams
```

CAGRA search parameters

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `max_queries` | `int, default = 0` | Maximum number of queries to search at the same time (batch size). Auto select when 0. |
| `itopk_size` | `int, default = 64` | Number of intermediate search results retained during the search. This is the main knob to adjust trade off between accuracy and search speed. Higher values improve the search accuracy. |
| `max_iterations` | `int, default = 0` | Upper limit of search iterations. Auto select when 0. |
| `algo` | `str, default = "auto"` | String denoting the search algorithm to use<br />Valid values for algo: ["auto", "single_cta", "multi_cta"], where:<br /><br />- auto will automatically select the best value based on query size<br />- single_cta is better when query contains larger number of vectors (e.g &gt;10)<br />- multi_cta is better when query contains only a few vectors |
| `team_size` | `int, default = 0` | Number of threads used to calculate a single distance. 4, 8, 16, or 32. |
| `search_width` | `int, default = 1` | Number of graph nodes to select as the starting point for the search in each iteration. |
| `min_iterations` | `int, default = 0` | Lower limit of search iterations. |
| `thread_block_size` | `int, default = 0` | Thread block size. 0, 64, 128, 256, 512, 1024. Auto selection when 0. |
| `hashmap_mode` | `str, default = "auto"` | String denoting the type of hash map to use. It's usually better to allow the algorithm to select this value,<br />Valid values for hashmap_mode: ["auto", "small", "hash"], where:<br /><br />- auto will automatically select the best value based on algo<br />- small will use the small shared memory hash table with resetting.<br />- hash will use a single hash table in global memory. |
| `hashmap_min_bitlen` | `int, default = 0` | Upper limit of hashmap fill rate. More than 0.1, less than 0.9. |
| `hashmap_max_fill_rate` | `float, default = 0.5` | Upper limit of hashmap fill rate. More than 0.1, less than 0.9. |
| `num_random_samplings` | `int, default = 1` | Number of iterations of initial random seed node selection. 1 or more. |
| `rand_xor_mask` | `int, default = 0x128394` | Bit mask used for initial random seed node selection. |
| `persistent` | `bool, default = false` | Whether to use the persistent version of the kernel |
| `persistent_lifetime` | `float` | Persistent kernel: time in seconds before the kernel stops if no requests are received. |
| `persistent_device_usage` | `float` | Sets the fraction of maximum grid size used by persistent kernel. |
| `filtering_rate` | `float, optional` | A parameter indicating the rate of nodes to be filtered-out, when filtering is used. The value must be greater than 0.0 and less than 1.0. When not given, the filtering rate is automatically calculated when possible. For a bitset filter, each search call then counts the bits of the bitset and waits for the result, unless filter_expansion is "passing_two_hop", which does not compute the rate. "passing_two_hop" uses a rate given here on an index with source indices, where its automatic two_hop_bridges takes the number of bridges from it. And a search with min_k and the algorithm "auto" takes the rate for its choice between walks and a scan. If it is not given, the search may count the rows that pass the filter (see min_k). |
| `filter_expansion` | `str, default = "score_all"` | String denoting how a filtered search traverses the graph.<br />Valid values for filter_expansion: ["score_all", "passing_two_hop"], where:<br /><br />- score_all computes the distance for every neighbor of a parent node, whether or not it passes the filter, and a filtered-out node can be selected as a parent node. Filtered-out nodes are removed from the search results. The multi_cta algorithm increases itopk_size according to filtering_rate to compensate for the filtered-out nodes in the itopk list.<br />- passing_two_hop computes the distance only for nodes that pass the filter, and only these nodes enter the itopk list and are selected as parent nodes, apart from stepping stones. The child nodes of a parent node are its neighbors that pass the filter and, for neighbors that are filtered out (bridges), the neighbors of the bridge that pass the filter, up to the child capacity of the result buffer (about graph_degree nodes). two_hop_bridges sets how many bridges of a parent node are followed. A step that follows the nearest bridges can also put the nearest one into the itopk list as a stepping stone, which can be selected as a parent node and is never returned (see two_hop_stone_gate; none with the default gate). The initial random seed nodes are random nodes that pass the filter, each the nearest of up to num_random_samplings such nodes. itopk_size is not increased according to filtering_rate, and the filtering rate of a bitset filter is not computed, except with min_k and the algorithm "auto".<br /><br />passing_two_hop is intended for filters that pass a small fraction of the dataset, where score_all computes most distances for nodes that are filtered out. The search only moves between nodes that pass the filter and are at most two hops apart in the graph, so passing_two_hop is effective when the rows that pass the filter are close to each other in the graph. When fewer than roughly one row in `graph_degree * graph_degree` passes the filter, the search cannot move beyond its initial random seed nodes. When the rows that pass are spread uniformly over the dataset at a rate not far above that, the search converges slowly and needs a much larger itopk_size than score_all for the same recall. Use score_all or an exact search (cuvs.neighbors.brute_force.search with a bitset prefilter) for such filters.<br /><br />passing_two_hop is implemented by both the multi_cta and single_cta algorithms (including persistent search). It selects multi_cta when algo is "auto", unless persistent is set, or a scan with min_k. multi_kernel ignores it and logs a warning. The value has no effect on a search without a filter. |
| `query_bitsets` | `int or CUDA array interface compliant array, optional` | Per-query filter bitsets for multi_cta search. Either the device address of an array with one pointer per query of the search call, or a one-dimensional device array of dtype uint64 that holds those pointers, for example a cupy array. Each pointer is the device address of the uint32 words of the bitset for that query, with one bit per row of the index: row `i` passes the filter when bit `i % 32` of word `i // 32` is set. A null pointer leaves that query unfiltered. The bitset of the filter passed to the search is not read, so queries with different filters can share one search call.<br /><br />Requirements:<br /><br />- The filter passed to the search must be a bitset filter (see cuvs.neighbors.filters.from_bitset).<br />- algo must be "multi_cta" or "auto". "auto" selects multi_cta unless persistent is set. The search fails with any other algorithm.<br />- With "score_all", filtering_rate must be given, because it is not calculated from per-query bitsets. "passing_two_hop" does not need it: its automatic two_hop_bridges samples each query's bitset, except on an index with source indices, where it takes one number for all queries from filtering_rate and follows every bridge without it.<br />- Tiered index search does not support per-query bitsets and fails when they are given.<br /><br />The pointer array and the bitsets must reside on the device that the search runs on and must remain valid until the search has completed: until `search` returns or, when a `resources` object is passed to it, until `resources.sync()` has been called. An array given here is kept alive by this object. The bitsets it points to, and an array given by its address, are not. |
| `two_hop_bridges` | `int, default = 0` | With filter_expansion "passing_two_hop": how many bridges of a parent node (neighbors that are filtered out) the search follows, nearest to the query first. With graph degree d and a share p of the rows passing the filter, a step that follows b bridges reaches about E(b) = d*p + b*d*p*(1-p) rows that pass.<br /><br />- 0: automatic. Each query follows the multiple of 8 nearest to (target - d*p) / (d*p*(1-p)) bridges, at least 8 and at most d, with target = 6.0 when stepping stones are active (two_hop_stone_gate > 0) and 10.5 otherwise, and p the share of set bits in up to 512 words of its bitset. On an index with source indices, whose bitset is indexed by source index, p is 1 - filtering_rate instead, one share for all queries, and every bridge is followed when filtering_rate is not given. Constants and the step of 8 were fitted at graph degree 32.<br />- 1 to d - 1: that many bridges.<br />- d or more: every bridge, in graph order.<br /><br />The bridges are ranked with one thread per graph entry: with a thread_block_size below the graph degree, the search follows every bridge and logs a warning, once per process. |
| `two_hop_stone_gate` | `float, default = 0.0` | With filter_expansion "passing_two_hop": stepping stones, which carry the search across rows that are filtered out. When the search follows only the bridges nearest to the query (see two_hop_bridges), a step can also put the nearest bridge of its parent node into the itopk list as a stepping stone, which is sorted with the other nodes, can be selected as a parent node, is removed from the itopk list after its expansion, and is never returned. A step adds at most one stone, and only while the mean number of neighbors that pass the filter per parent node of its thread block, this step's parent node included, is below this value. A search that follows every bridge adds no stones: at graph degree 32 the automatic two_hop_bridges follows every bridge for a filter that passes less than about 0.6% of the rows with stepping stones (or ~1.1% without them), so a gate above 0 adds no stones there. To use stepping stones with such filters, set two_hop_bridges below the graph degree.<br /><br />- 0 (default): automatic. The search currently adds no stepping stones for it.<br />- Above 0, for example 4: the gate described above; stepping stones.<br />- Below 0: never; no stepping stones, whatever an automatic choice would be.<br /><br />A value that is not a number is rejected by the search. The value is used in steps of 1/16.<br /><br />Stepping stones help filters whose passing rows are scattered over the graph, such as filters that pass a few percent of the rows spread uniformly, where the gate is open in nearly every step and the search reaches a given recall in fewer iterations. They cost time on filters whose passing rows are clustered: such a search adds few stones, and a value above 0 runs a kernel with the code of the stepping stones, which is slower than the kernel without it. Measured at graph degree 32 and recall 0.95, a gate of 4 searched about 2.1, 1.4 and 1.2 times as many queries per second as without stepping stones, each at its best setting, under filters that pass 2%, 4% and 8% of the rows at random, and about 3% to 6% fewer under clustered and partly clustered filters that pass about 4% of the rows; hence no stepping stones by default. |
| `two_hop_low_latency` | `bool, default = False` | With filter_expansion "passing_two_hop" and the multi_cta algorithm: plan launches of few queries, such as one query per call, for latency. False leaves the plan of every search as it is without this parameter.<br /><br />A launch is small when its thread blocks, max(search_width, ceil(itopk_size / 32)) for each query of a batch (max_queries, or the queries of the call when that is 0), are at most two per multiprocessor of the GPU. The time of such a launch is set by the number of iterations, and most of the GPU is idle. With True, and with max_iterations and min_iterations at 0 and no thread_block_size above 512, it runs m times the thread blocks for about 2 + n / sqrt(m) iterations instead of n, as if a larger itopk_size and a smaller max_iterations had been given. m is the largest number that keeps the launch small, with at most one thread block per 1,024 rows of the index. itopk_size remains the knob for recall. The launch also uses at least 512 threads per thread block when thread_block_size is 0, and 16 threads per distance for uncompressed rows of up to 256 dimensions when team_size is 0 (not with a given thread_block_size below 512). A given max_iterations, min_iterations, thread_block_size or team_size is used as it is. Launches that are not small are planned as with False.<br /><br />Each small launch is planned as if it had the GPU to itself. With many single-query calls in flight at the same time, compare both values, or set max_queries to the number of queries in flight. |
| `min_k` | `int, default = 0` | Candidate generation: a query returns at least min_k rows near it, in any order, instead of the k nearest rows found. This is for a caller that scores the rows again, or selects from them by something else, and has a use for hundreds to a million of them. 0 is off.<br /><br />With a value above 0, the thread blocks of the search are walks over the graph that write every row that they score near the query straight to the output. No top-k selection follows, and the query ends when its walks have written min_k rows. The k of search() is the number of result columns: the most rows that a query returns. It must be at least min_k. Neither has a fixed upper limit, unlike the 1,024 neighbors of a top-k search with multi_cta. What bounds them in practice is the memory of the output (8 bytes per column and query), the number of rows that pass the filter, and the 32 bits of min_k. The largest measured value is 1,000,000 rows per query.<br /><br />The rows of a query are unique, all pass the filter, and are in no particular order. They are near the query, but those of walks are not the min_k nearest rows: a larger min_k holds more of the nearest rows. A query has fewer than min_k rows only if the filter passes too few, if its walks find no more, which can happen when min_k is close to the number of rows that pass or when hardly any row passes, or if a given max_iterations ends its walks before. The rows are in the first columns. The columns after them are empty: they hold the index 4294967295 and the worst distance for the metric.<br /><br />itopk_size has no part in this search. The number of walks per query is planned for the least time of a launch with max_queries queries on the GPU of the search, from what the device reports of itself. When several threads search on the same GPU at the same time with few queries each, it can help to set max_queries to the number of queries of all of them. A search_width above 1 sets the number of walks: with fewer walks the rows are nearer to the query, and a call with few queries takes longer. A given max_iterations ends every walk after that many steps.<br /><br />Instead of a top-K search: for large K with "passing_two_hop", if the caller can take unordered candidates, consider min_k at 10 to 30 times K. It avoids the top-K selection and can be faster at similar or better recall. Measure how many of the exact top K are in the returned rows on your own index.<br /><br />With the algorithm "auto", the search takes the way that it estimates to be faster: walks over the graph, or a scan of all rows that pass the filter by matrix products. A scan returns the nearest rows, in a time that grows much less with min_k. Of many rows, it can miss some of those that are farthest from the query. It is the faster way when many queries ask for more than a few percent of the rows that pass. The estimate needs the fraction of rows that pass. A given filtering_rate tells it: the search then counts these rows, and waits for the result, only if it expects to scan. Without one, it does so unless it expects to walk for less than about 0.1 ms. To tell, it expects that the expected_pass_rate of the index passes or, if the index has none, every row.<br /><br />It always walks with "multi_cta", with a search_width above 1, with a given max_iterations, with query_bitsets, with a filter other than a bitset, on compressed rows, and on a GPU that does not report its memory bandwidth, unless the queries want every row that passes. With "sqeuclidean", use "multi_cta" or subtract the mean from rows and queries if the rows are about 100 times farther from the origin than from each other: a scan computes their distances from norms and products, which is less exact then.<br /><br />Only the algorithms "auto" and "multi_cta" support it, without a filter or with filter_expansion "passing_two_hop". Every other search fails when min_k is not 0. |

**Constructor**

```python
def __init__(self, *, max_queries=0, itopk_size=64, max_iterations=0, algo="auto", team_size=0, search_width=1, min_iterations=0, thread_block_size=0, hashmap_mode="auto", hashmap_min_bitlen=0, hashmap_max_fill_rate=0.5, num_random_samplings=1, rand_xor_mask=0x128394, persistent=False, persistent_lifetime=None, persistent_device_usage=None, filtering_rate=None, filter_expansion="score_all", query_bitsets=None, two_hop_bridges=0, two_hop_stone_gate=0.0, two_hop_low_latency=False, min_k=0 )
```

**Members**

| Name | Kind |
| --- | --- |
| `get_handle` | method |
| `max_queries` | property |
| `itopk_size` | property |
| `max_iterations` | property |
| `algo` | property |
| `team_size` | property |
| `search_width` | property |
| `min_iterations` | property |
| `thread_block_size` | property |
| `hashmap_mode` | property |
| `hashmap_min_bitlen` | property |
| `hashmap_max_fill_rate` | property |
| `num_random_samplings` | property |
| `rand_xor_mask` | property |
| `filtering_rate` | property |
| `filter_expansion` | property |
| `query_bitsets` | property |
| `two_hop_bridges` | property |
| `two_hop_stone_gate` | property |
| `two_hop_low_latency` | property |
| `min_k` | property |

### get_handle

```python
def get_handle(self)
```

### max_queries

```python
def max_queries(self)
```

### itopk_size

```python
def itopk_size(self)
```

### max_iterations

```python
def max_iterations(self)
```

### algo

```python
def algo(self)
```

### team_size

```python
def team_size(self)
```

### search_width

```python
def search_width(self)
```

### min_iterations

```python
def min_iterations(self)
```

### thread_block_size

```python
def thread_block_size(self)
```

### hashmap_mode

```python
def hashmap_mode(self)
```

### hashmap_min_bitlen

```python
def hashmap_min_bitlen(self)
```

### hashmap_max_fill_rate

```python
def hashmap_max_fill_rate(self)
```

### num_random_samplings

```python
def num_random_samplings(self)
```

### rand_xor_mask

```python
def rand_xor_mask(self)
```

### filtering_rate

```python
def filtering_rate(self)
```

### filter_expansion

```python
def filter_expansion(self)
```

### query_bitsets

```python
def query_bitsets(self)
```

### two_hop_bridges

```python
def two_hop_bridges(self)
```

### two_hop_stone_gate

```python
def two_hop_stone_gate(self)
```

### two_hop_low_latency

```python
def two_hop_low_latency(self)
```

### min_k

```python
def min_k(self)
```

## build

`@auto_sync_resources`

```python
def build(IndexParams index_params, dataset, resources=None)
```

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

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index_params` | `IndexParams object` |  |
| `dataset` | `CUDA array interface compliant matrix shape (n_samples, dim), or Dataset` | Supported dtype [float, half, int8, uint8] **Note:** For ACE build algorithm, the dataset MUST be in host memory. Use NumPy arrays or call .get() on CuPy arrays before passing. A ``Dataset`` with ``layout == "pq"`` builds an iterative CAGRA-Q index and requires ``metric="sqeuclidean"`` plus ``build_algo="iterative_cagra_search"``. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.cagra.Index` |  |

**Examples**

```python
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
```

## extend

`@auto_sync_resources`

```python
def extend(ExtendParams params, Index index, extended_dataset, new_start_row, resources=None)
```

Extend a CAGRA index with additional vectors

The caller owns dataset concatenation. Build a single padded device
dataset of shape ``(n_old + n_new, dim)`` with the original vectors in
rows ``[0, new_start_row)`` and the additional vectors in rows
``[new_start_row, n_rows)``. ``new_start_row`` must equal the current
index size. This function only extends the graph and rebinds the index
to ``extended_dataset``; keep that dataset alive for the index lifetime.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `params` | `ExtendParams object` |  |
| `index` | `Index` | Existing cagra index to extend |
| `extended_dataset` | `Dataset or array` | Padded dataset already containing old \|\| new rows. |
| `new_start_row` | `int` | Row index where the additional vectors begin (must equal ``index`` size). |
| `resources` | `cuvs.common.Resources, optional` |  |

## from_graph

`@auto_sync_resources`

```python
def from_graph(graph, dataset, metric="sqeuclidean", resources=None)
```

Construct a cagra index from an existing graph and dataset

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `graph` | `Array interface compliant matrix with shape (n_samples, graph_degree)` |  |
| `dataset` | `Array interface compliant matrix shape (n_samples, dim)` | Supported dtype [float32, float16, int8, uint8] |
| `metric` | `str` |  |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.cagra.Index` |  |

## load

`@auto_sync_resources`

```python
def load(index, filename, out_dataset=None, resources=None)
```

Deserialize CAGRA index into an existing index handle.

Saving / loading the index is experimental. The serialization format is
subject to change, therefore loading an index saved with a previous
version of cuvs is not guaranteed to work.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `Index` | Pre-created index object to populate. |
| `filename` | `string` | Name of the file. |
| `out_dataset` | `Dataset, optional` | Empty dataset populated when the file includes dataset storage. If omitted, only the graph is retained. |
| `resources` | `cuvs.common.Resources, optional` |  |

## save

`@auto_sync_resources`

```python
def save(filename, Index index, bool include_dataset=True, resources=None)
```

Saves the index to a file.

Saving / loading the index is experimental. The serialization format is
subject to change.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `string` | Name of the file. |
| `index` | `Index` | Trained CAGRA index. |
| `include_dataset` | `bool` | Whether or not to write out the dataset along with the index. Including the dataset in the serialized index will use extra disk space, and might not be desired if you already have a copy of the dataset on disk. If this option is set to false, you will have to call `cagra.update_dataset(index, dataset)` after loading the index. PQ indexes currently require this option to be false. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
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
```

## search

`@auto_sync_resources`
`@auto_convert_output`

```python
def search(SearchParams search_params, Index index, queries, k, neighbors=None, distances=None, resources=None, filter=None)
```

Find the k nearest neighbors for each query.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `search_params` | `SearchParams` |  |
| `index` | `Index` | Trained CAGRA index. |
| `queries` | `CUDA array interface compliant matrix shape (n_samples, dim)` | Supported dtype [float, int8, uint8] |
| `k` | `int` | The number of neighbors. With the min_k of search_params above 0, the number of result columns: the most rows that a query returns. |
| `neighbors` | `Optional CUDA array interface compliant matrix shape` | (n_queries, k), dtype int64_t. If supplied, neighbor indices will be written here in-place. (default None) |
| `distances` | `Optional CUDA array interface compliant matrix shape` | (n_queries, k) If supplied, the distances to the neighbors will be written here in-place. (default None) |
| `filter` | `Optional cuvs.neighbors.cuvsFilter can be used to filter` | neighbors based on a given bitset. (default None) |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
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
```

## update_dataset

`@auto_sync_resources`

```python
def update_dataset(Index index, dataset, resources=None)
```

Update a CAGRA index with a device-padded or device-PQ dataset.

Arrays are converted to device-padded datasets. A PQ ``Dataset`` is attached directly.
