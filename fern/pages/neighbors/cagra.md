# CAGRA

CAGRA is a GPU-optimized graph index for approximate nearest-neighbor search. Think of every vector as a point, and think of the graph as a map that connects each point to nearby points. During search, CAGRA follows that map toward better matches instead of checking every vector.

CAGRA works well when you want strong recall, high GPU throughput, and fast graph construction.

## Example API Usage

[C API](/api-reference/c-api-neighbors-cagra) | [C++ API](/api-reference/cpp-api-neighbors-cagra) | [Python API](/api-reference/python-api-neighbors-cagra) | [Java API](/api-reference/java-api-com-nvidia-cuvs-cagraindex) | [Rust API](/api-reference/rust-api-cuvs-neighbors-cagra) | [Go API](/api-reference/go-api-cagra)

### Building an index

<Tabs>
<Tab title="C">

```c
#include <cuvs/neighbors/cagra.h>

cuvsResources_t res;
cuvsCagraIndexParams_t index_params;
cuvsCagraIndex_t index;
DLManagedTensor *dataset;

// populate tensor with data
load_dataset(dataset);

cuvsResourcesCreate(&res);
cuvsCagraIndexParamsCreate(&index_params);
cuvsCagraIndexCreate(&index);

cuvsDataset_t dataset_view;
cuvsDatasetMakeStandardView(res, dataset, &dataset_view);

cuvsCagraBuild(res, index_params, dataset_view, index);

cuvsDatasetDestroy(dataset_view);
cuvsCagraIndexDestroy(index);
cuvsCagraIndexParamsDestroy(index_params);
cuvsResourcesDestroy(res);
```

</Tab>
<Tab title="C++">

```cpp
#include <cuvs/neighbors/cagra.hpp>

using namespace cuvs::neighbors;

raft::device_resources res;
raft::device_matrix_view<float> dataset = load_dataset();
cagra::index_params index_params;

auto index = cagra::build(res, index_params, dataset);
```

</Tab>
<Tab title="Python">

```python
from cuvs.neighbors import cagra

dataset = load_data()
index_params = cagra.IndexParams()

index = cagra.build(index_params, dataset)
```

</Tab>
<Tab title="Java">

```java
try (CuVSResources resources = CuVSResources.create()) {
  // The index takes ownership of the dataset and closes it.
  CuVSMatrix dataset = loadDatasetMatrix();
  CagraIndexParams indexParams =
      new CagraIndexParams.Builder()
          .withCagraGraphBuildAlgo(CagraGraphBuildAlgo.NN_DESCENT)
          .withMetric(CuvsDistanceType.L2Expanded)
          .build();

  try (CagraIndex index =
      CagraIndex.newBuilder(resources)
          .fromDataset(dataset)
          .withIndexParams(indexParams)
          .build()) {
    // Use index for search or serialization.
  }
}
```

</Tab>
<Tab title="Rust">

```rust
use cuvs::cagra::{Index, IndexParams};
use cuvs::{Resources, Result};

fn build_cagra_index(dataset: &ndarray::Array2<f32>) -> Result<Index> {
    let res = Resources::new()?;
    let index_params = IndexParams::new()?;

    Index::build(&res, &index_params, dataset)
}
```

</Tab>
<Tab title="Go">

```go
package main

import (
	cuvs "github.com/nvidia/cuvs/go"
	"github.com/nvidia/cuvs/go/cagra"
)

func buildCagraIndex(dataset cuvs.Tensor[float32]) (*cagra.CagraIndex, error) {
	resource, err := cuvs.NewResource(nil)
	if err != nil {
		return nil, err
	}

	indexParams, err := cagra.CreateIndexParams()
	if err != nil {
		return nil, err
	}

	index, err := cagra.CreateIndex()
	if err != nil {
		return nil, err
	}

	_, err = dataset.ToDevice(&resource)
	if err != nil {
		return nil, err
	}

	err = cagra.BuildIndex(resource, indexParams, &dataset, index)
	return index, err
}
```

</Tab>
</Tabs>

### Extending an index

The caller owns dataset concatenation. Allocate a single padded device
dataset of size `(n_old + n_new)`, place the original vectors in rows
`[0, new_start_row)` and the additional vectors in rows
`[new_start_row, n_rows)`, then pass that view plus `new_start_row`
(= current index size). `extend` only grows the graph and rebinds the
index to that view.

<Tabs>
<Tab title="C">

```c
#include <cuvs/neighbors/cagra.h>

cuvsResources_t res;
cuvsCagraExtendParams_t extend_params;
cuvsCagraIndex_t index;
cuvsDataset_t extended_dataset;      // already = old || new, device-padded
int64_t new_start_row;               // == current index size (n_old)

cuvsResourcesCreate(&res);
cuvsCagraExtendParamsCreate(&extend_params);
cuvsCagraIndexCreate(&index);

// ... build index, concatenate old || new into extended_dataset ...
cuvsCagraExtend(res, extend_params, extended_dataset, new_start_row, index);

cuvsCagraIndexDestroy(index);
cuvsCagraExtendParamsDestroy(extend_params);
cuvsResourcesDestroy(res);
```

</Tab>
<Tab title="C++">

```cpp
#include <cuvs/neighbors/cagra.hpp>

using namespace cuvs::neighbors;

raft::device_resources res;
cagra::index_params index_params;
cagra::extend_params extend_params;
auto dataset = load_dataset();
auto extended = load_extended_dataset();  // old || new, device-padded

auto index = cagra::build(res, index_params, dataset);
int64_t new_start_row = static_cast<int64_t>(index.size());
cagra::extend(res, extend_params, extended, new_start_row, index);
```

</Tab>
<Tab title="Python">

```python
from cuvs.common import make_device_padded_dataset
from cuvs.neighbors import cagra
import numpy as np

dataset = load_data()
additional_dataset = load_additional_data()

index = cagra.build(cagra.IndexParams(), dataset)
# Ensure index is device-padded, then concatenate old || new yourself.
new_start_row = dataset.shape[0]
extended = make_device_padded_dataset(
    np.concatenate((dataset, additional_dataset), axis=0)
)
index = cagra.extend(cagra.ExtendParams(), index, extended, new_start_row)
```

</Tab>
<Tab title="Go">

```go
package main

import (
	cuvs "github.com/nvidia/cuvs/go"
	"github.com/nvidia/cuvs/go/cagra"
)

func extendCagraIndex(
	resource cuvs.Resource,
	index *cagra.CagraIndex,
	extendedDataset *cagra.PaddedDatasetView,
	newStartRow int64,
) error {
	extendParams, err := cagra.CreateExtendParams()
	if err != nil {
		return err
	}
	defer extendParams.Close()

	return cagra.ExtendIndex(resource, extendParams, extendedDataset, newStartRow, index)
}
```

</Tab>
</Tabs>

See the [C](/api-reference/c-api-neighbors-cagra#cuvscagraextend), [C++](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-extend), [Python](/api-reference/python-api-neighbors-cagra#extend), and [Go](/api-reference/go-api-cagra#extendindex) API references for the full signatures.

### Searching an index

<Tabs>
<Tab title="C">

```c
#include <cuvs/neighbors/cagra.h>

cuvsResources_t res;
cuvsCagraSearchParams_t search_params;
cuvsCagraIndex_t index;
DLManagedTensor *queries;
DLManagedTensor *neighbors;
DLManagedTensor *distances;

// populate tensor with data
load_queries(queries);

cuvsResourcesCreate(&res);
cuvsCagraSearchParamsCreate(&search_params);

// ... build or load index ...
cuvsCagraSearch(res, search_params, index, queries, neighbors, distances);

cuvsCagraSearchParamsDestroy(search_params);
cuvsResourcesDestroy(res);
```

</Tab>
<Tab title="C++">

```cpp
#include <cuvs/neighbors/cagra.hpp>

using namespace cuvs::neighbors;

raft::device_resources res;
cagra::index index;
raft::device_matrix_view<float> queries = load_queries();
raft::device_matrix_view<uint32_t> neighbors = make_device_matrix_view<uint32_t>(n_queries, k);
raft::device_matrix_view<float> distances = make_device_matrix_view<float>(n_queries, k);
cagra::search_params search_params;

// ... build or load index ...
cagra::search(res, search_params, index, queries, neighbors, distances);
```

</Tab>
<Tab title="Python">

```python
from cuvs.neighbors import cagra

queries = load_queries()
search_params = cagra.SearchParams()

# ... build or load index ...
neighbors, distances = cagra.search(search_params, index, queries, k)
```

</Tab>
<Tab title="Java">

```java
CagraSearchParams searchParams = new CagraSearchParams.Builder(resources).build();

try (CuVSMatrix queryVectors = loadQueryMatrix()) {
  CagraQuery cuvsQuery =
    new CagraQuery.Builder()
        .withTopK(10)
        .withSearchParams(searchParams)
        .withQueryVectors(queryVectors)
        .build();

  // ... build or load index ...
  SearchResults results = index.search(cuvsQuery);
}
```

</Tab>
<Tab title="Rust">

```rust
use cuvs::cagra::SearchParams;
use cuvs::{ManagedTensor, Resources, Result};

fn search_cagra_index(
    res: &Resources,
    index: &cuvs::cagra::Index,
    queries: &ndarray::ArrayView2<f32>,
    k: usize,
) -> Result<()> {
    let n_queries = queries.shape()[0];
    let queries = ManagedTensor::from(queries).to_device(res)?;

    let mut neighbors_host = ndarray::Array::<u32, _>::zeros((n_queries, k));
    let neighbors = ManagedTensor::from(&neighbors_host).to_device(res)?;

    let mut distances_host = ndarray::Array::<f32, _>::zeros((n_queries, k));
    let distances = ManagedTensor::from(&distances_host).to_device(res)?;

    let search_params = SearchParams::new()?;
    index.search(res, &search_params, &queries, &neighbors, &distances)?;

    distances.to_host(res, &mut distances_host)?;
    neighbors.to_host(res, &mut neighbors_host)?;

    Ok(())
}
```

</Tab>
<Tab title="Go">

```go
searchParams, err := cagra.CreateSearchParams()
if err != nil {
	return err
}
defer searchParams.Close()

_, err = queries.ToDevice(&resource)
if err != nil {
	return err
}

err = cagra.SearchIndex(resource, searchParams, index, &queries, &neighbors, &distances, nil)
if err != nil {
	return err
}

_, err = neighbors.ToHost(&resource)
if err != nil {
	return err
}

_, err = distances.ToHost(&resource)
return err
```

</Tab>
</Tabs>

### Saving and loading an index

Serialize a CAGRA index when you want to reuse the graph without rebuilding it. Including the
dataset preserves whether it is host/device resident and standard/padded. Only a device-padded
result is immediately searchable through the C API; attach a caller-owned device-padded view with
`cuvsCagraUpdateDataset` for any other kind. Omit the dataset when your workflow will attach it
separately.

Go does not currently expose CAGRA save/load wrappers.

<Tabs>
<Tab title="C">

```c
#include <cuvs/neighbors/cagra.h>

cuvsResources_t res;
cuvsCagraIndex_t index;
cuvsCagraIndex_t loaded_index;
cuvsDataset_t loaded_dataset = NULL;

cuvsResourcesCreate(&res);
cuvsCagraIndexCreate(&index);
cuvsCagraIndexCreate(&loaded_index);

// ... build index ...
cuvsCagraSerializeGraphAndDataset(res, "/tmp/cuvs-cagra.bin", index);
cuvsCagraDeserializeGraphAndDataset(
  res, "/tmp/cuvs-cagra.bin", loaded_index, &loaded_dataset);

cuvsCagraIndexDestroy(loaded_index);
cuvsDatasetDestroy(loaded_dataset);
cuvsCagraIndexDestroy(index);
cuvsResourcesDestroy(res);
```

</Tab>
<Tab title="C++">

```cpp
#include <cuvs/neighbors/cagra.hpp>

using namespace cuvs::neighbors;

raft::device_resources res;
auto dataset = load_dataset();
auto index = cagra::build(res, cagra::index_params{}, dataset);

cagra::serialize(res, "/tmp/cuvs-cagra.bin", index, true);

cagra::index<float, uint32_t> loaded_index(res);
cagra::deserialize(res, "/tmp/cuvs-cagra.bin", &loaded_index);
```

</Tab>
<Tab title="Python">

```python
from cuvs.neighbors import cagra

dataset = load_data()
index = cagra.build(cagra.IndexParams(), dataset)

cagra.save("/tmp/cuvs-cagra.bin", index, include_dataset=True)
loaded_index = cagra.load("/tmp/cuvs-cagra.bin")
```

</Tab>
<Tab title="Java">

```java
try (CuVSResources resources = CuVSResources.create()) {
  // The index takes ownership of the dataset and closes it.
  CuVSMatrix dataset = loadDatasetMatrix();
  try (CagraIndex index =
          CagraIndex.newBuilder(resources)
              .fromDataset(dataset)
              .build();
      FileOutputStream output = new FileOutputStream("/tmp/cuvs-cagra.bin")) {
    index.serialize(output);
  }

  try (FileInputStream input = new FileInputStream("/tmp/cuvs-cagra.bin");
      CagraIndex loadedIndex =
          CagraIndex.newBuilder(resources)
              .fromSerialized(input)
              .build()) {
    // Use loadedIndex for search.
  }
}
```

</Tab>
<Tab title="Rust">

```rust
use cuvs::cagra::{Index, IndexParams};
use cuvs::{Resources, Result};

fn save_and_load_cagra(dataset: &ndarray::Array2<f32>) -> Result<Index> {
    let res = Resources::new()?;
    let index_params = IndexParams::new()?;
    let index = Index::build(&res, &index_params, dataset)?;

    index.serialize(&res, "/tmp/cuvs-cagra.bin", true)?;
    Index::deserialize(&res, "/tmp/cuvs-cagra.bin")
}
```

</Tab>
</Tabs>

## How CAGRA works

CAGRA builds and searches a nearest-neighbor graph.

First, CAGRA builds an initial kNN graph. This is the first draft of the map: each vector is connected to vectors that look nearby. An exact brute-force build can create a very accurate initial graph, but it is usually too slow. In practice, the first graph does not need to be perfect because CAGRA improves it later. NVIDIA cuVS can build this initial graph with IVF-PQ or NN-Descent.

Second, CAGRA prunes the initial graph. This removes redundant paths and keeps the links that are most useful for search.

At search time, CAGRA starts from one or more graph vertices, follows links to better candidates, and keeps a working set of the best candidates it has seen so far.

## When to use CAGRA

Use CAGRA when the index fits in GPU memory and you want fast approximate search.

Use CAGRA when build speed matters. CAGRA can build graphs quickly on the GPU.

Use CAGRA in hybrid environments where a GPU-built graph is converted to HNSW for CPU search.

Use brute-force instead when exact results are required or the dataset is small enough that a full scan is already fast enough.

## Interoperability with HNSW

NVIDIA cuVS can convert a CAGRA graph to an HNSW graph. This lets the GPU build the graph while the CPU handles search later. This is useful when GPUs are available for indexing, but production search runs on CPUs.

If the graph is being serialized or converted to HNSW right after build, avoid keeping the dataset attached to the CAGRA index when the binding exposes that option. In C++, for example, set `attach_dataset_on_build` to `false`.

These examples cover the bindings that currently expose CAGRA and HNSW interoperability. Go supports CAGRA build and search, but does not currently expose HNSW conversion.

<Tabs>
<Tab title="C">

```c
#include <cuvs/neighbors/cagra.h>
#include <cuvs/neighbors/hnsw.h>

cuvsResources_t res;
cuvsCagraIndexParams_t cagra_params;
cuvsCagraIndex_t cagra_index;
cuvsHnswIndexParams_t hnsw_params;
cuvsHnswIndex_t hnsw_index;
cuvsHnswSearchParams_t hnsw_search_params;
DLManagedTensor *dataset;
DLManagedTensor *queries;
DLManagedTensor *neighbors;
DLManagedTensor *distances;

int64_t n_rows = 1000000;
int64_t dim = 128;
int M = 32;
int ef_construction = 200;

cuvsResourcesCreate(&res);
cuvsCagraIndexParamsCreate(&cagra_params);
cuvsCagraIndexCreate(&cagra_index);
cuvsHnswIndexParamsCreate(&hnsw_params);
cuvsHnswIndexCreate(&hnsw_index);
cuvsHnswSearchParamsCreate(&hnsw_search_params);

load_dataset(dataset);
load_host_queries(queries);
allocate_hnsw_outputs(neighbors, distances);

cuvsCagraIndexParamsFromHnswParams(
    cagra_params,
    n_rows,
    dim,
    M,
    ef_construction,
    CUVS_CAGRA_HEURISTIC_SIMILAR_SEARCH_PERFORMANCE,
    L2Expanded);

hnsw_params->hierarchy = GPU;
hnsw_search_params->ef = 200;
hnsw_search_params->num_threads = 0;

cuvsDataset_t dataset_view;
cuvsDatasetMakeStandardView(res, dataset, &dataset_view);

cuvsCagraBuild(res, cagra_params, dataset_view, cagra_index);
cuvsHnswFromCagra(res, hnsw_params, cagra_index, hnsw_index);
cuvsHnswSearch(res, hnsw_search_params, hnsw_index, queries, neighbors, distances);

cuvsDatasetDestroy(dataset_view);
cuvsHnswSearchParamsDestroy(hnsw_search_params);
cuvsHnswIndexDestroy(hnsw_index);
cuvsHnswIndexParamsDestroy(hnsw_params);
cuvsCagraIndexDestroy(cagra_index);
cuvsCagraIndexParamsDestroy(cagra_params);
cuvsResourcesDestroy(res);
```

</Tab>
<Tab title="C++">

```cpp
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/hnsw.hpp>

using namespace cuvs::neighbors;

raft::resources res;
auto dataset = load_device_dataset();
auto queries = load_host_queries();

constexpr int M = 32;
constexpr int ef_construction = 200;
constexpr int64_t n_queries = 1000;
constexpr int64_t k = 10;

auto cagra_params =
    cagra::index_params::from_hnsw_params(dataset.extents(), M, ef_construction);
cagra_params.attach_dataset_on_build = false;

auto cagra_index = cagra::build(res, cagra_params, dataset);

hnsw::index_params hnsw_params;
hnsw_params.hierarchy = hnsw::HnswHierarchy::GPU;

auto hnsw_index = hnsw::from_cagra(res, hnsw_params, cagra_index);

hnsw::search_params search_params;
search_params.ef = 200;
search_params.num_threads = 0;

auto neighbors = raft::make_host_matrix<uint64_t, int64_t>(res, n_queries, k);
auto distances = raft::make_host_matrix<float, int64_t>(res, n_queries, k);

hnsw::search(
    res,
    search_params,
    *hnsw_index,
    queries,
    neighbors.view(),
    distances.view());
```

</Tab>
<Tab title="Python">

```python
from cuvs.neighbors import cagra, hnsw

dataset = load_data()
queries = load_host_queries()
k = 10

cagra_index = cagra.build(cagra.IndexParams(), dataset)

hnsw_params = hnsw.IndexParams(hierarchy="gpu")
hnsw_index = hnsw.from_cagra(hnsw_params, cagra_index)

search_params = hnsw.SearchParams(ef=200, num_threads=0)
distances, neighbors = hnsw.search(search_params, hnsw_index, queries, k)
```

</Tab>
<Tab title="Java">

```java
import com.nvidia.cuvs.CagraIndex;
import com.nvidia.cuvs.CagraIndexParams;
import com.nvidia.cuvs.CagraIndexParams.CuvsDistanceType;
import com.nvidia.cuvs.CagraIndexParams.HnswHeuristicType;
import com.nvidia.cuvs.CuVSMatrix;
import com.nvidia.cuvs.CuVSResources;
import com.nvidia.cuvs.HnswIndex;
import com.nvidia.cuvs.HnswIndexParams;
import com.nvidia.cuvs.HnswIndexParams.HnswHierarchy;
import com.nvidia.cuvs.HnswQuery;
import com.nvidia.cuvs.HnswSearchParams;
import com.nvidia.cuvs.SearchResults;

try (CuVSResources resources = CuVSResources.create()) {
  // The index takes ownership of the dataset and closes it.
  CuVSMatrix dataset = loadDatasetMatrix();
  int dim = (int) dataset.columns();
  int M = 32;
  int efConstruction = 200;

  CagraIndexParams cagraParams =
      CagraIndexParams.fromHnswParams(
          (int) dataset.size(),
          dim,
          M,
          efConstruction,
          HnswHeuristicType.SIMILAR_SEARCH_PERFORMANCE,
          CuvsDistanceType.L2Expanded);

  try (CagraIndex cagraIndex =
      CagraIndex.newBuilder(resources)
          .fromDataset(dataset)
          .withIndexParams(cagraParams)
          .build()) {
    HnswIndexParams hnswParams =
        new HnswIndexParams.Builder()
            .withVectorDimension(dim)
            .withHierarchy(HnswHierarchy.GPU)
            .build();

    try (HnswIndex hnswIndex = HnswIndex.fromCagra(hnswParams, cagraIndex)) {
      HnswSearchParams searchParams =
          new HnswSearchParams.Builder()
              .withEF(200)
              .withNumThreads(0)
              .build();
      HnswQuery query =
          new HnswQuery.Builder(resources)
              .withTopK(10)
              .withSearchParams(searchParams)
              .withQueryVectors(queries)
              .build();

      SearchResults results = hnswIndex.search(query);
    }
  }
}
```

</Tab>
<Tab title="Rust">

```rust
use cuvs::cagra::{Index, IndexParams};
use cuvs::{Resources, Result};

fn export_cagra_as_hnswlib(dataset: &ndarray::Array2<f32>) -> Result<()> {
    let res = Resources::new()?;
    let index_params = IndexParams::new()?;
    let index = Index::build(&res, &index_params, dataset)?;

    index.serialize_to_hnswlib(&res, "cagra_graph.hnsw")
}
```

</Tab>
</Tabs>

## Using Filters

CAGRA supports filtered search. A filter hides some vectors from the search result, so CAGRA may need to explore more of the graph to find enough valid neighbors.

CAGRA can adjust `itopk_size` internally based on the filtering rate. To disable this automatic adjustment in C++, set `filtering_rate` to `0.0`. In the C API and the language bindings built on it, `0` is the default and lets NVIDIA cuVS estimate the rate, as negative values do in C++; set `filtering_rate` to the known rate to skip the estimate. When the vectors that pass a filter are a small part of the index and are close to each other in the graph, see [Filter expansion](#filter-expansion) for a search mode that computes distances only to the vectors that pass the filter.

The examples below use a bitset filter. A bit value of `1` means a vector is allowed; a bit value of `0` means it is filtered out.

<Tabs>
<Tab title="C">

```c
#include <cuvs/neighbors/cagra.h>
#include <cuvs/neighbors/common.h>

cuvsResources_t res;
cuvsCagraIndexParams_t index_params;
cuvsCagraSearchParams_t search_params;
cuvsCagraIndex_t index;
DLManagedTensor *dataset;
DLManagedTensor *queries;
DLManagedTensor *neighbors;
DLManagedTensor *distances;

cuvsResourcesCreate(&res);
cuvsCagraIndexParamsCreate(&index_params);
cuvsCagraSearchParamsCreate(&search_params);
cuvsCagraIndexCreate(&index);

// Populate DLPack tensors with dataset, query, and output data.
load_dataset(dataset);
load_queries(queries);
allocate_outputs(neighbors, distances);

cuvsDataset_t dataset_view;
cuvsDatasetMakeStandardView(res, dataset, &dataset_view);

cuvsCagraBuild(res, index_params, dataset_view, index);

cuvsDatasetDestroy(dataset_view);

// Create a device uint32 bitset with one bit per indexed vector. Bit 1 means
// allowed; bit 0 means filtered out.
DLManagedTensor *bitset = make_device_bitset(allowed_indices, n_vectors);

cuvsFilter filter;
filter.type = BITSET;
filter.addr = (uintptr_t)bitset;

cuvsCagraSearch(res, search_params, index, queries, neighbors, distances, filter);

cuvsCagraIndexDestroy(index);
cuvsCagraSearchParamsDestroy(search_params);
cuvsCagraIndexParamsDestroy(index_params);
cuvsResourcesDestroy(res);
```

</Tab>
<Tab title="C++">

```cpp
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/core/bitset.hpp>

using namespace cuvs::neighbors;

raft::device_resources res;
cagra::index index;
cagra::search_params search_params;
raft::device_matrix_view<float> queries = load_queries();
raft::device_matrix_view<uint32_t> neighbors = make_device_matrix_view<uint32_t>(n_queries, k);
raft::device_matrix_view<float> distances = make_device_matrix_view<float>(n_queries, k);

// Load a list of all samples that should be filtered out.
std::vector<uint32_t> removed_indices_host = get_invalid_indices();
auto removed_indices_device =
      raft::make_device_vector<uint32_t, uint32_t>(res, removed_indices_host.size());

raft::copy(removed_indices_device.data_handle(),
           removed_indices_host.data(),
           removed_indices_host.size(),
           raft::resource::get_cuda_stream(res));

// Create a bitset and pass it to CAGRA search.
cuvs::core::bitset<uint32_t, uint32_t> removed_indices_bitset(
    res, removed_indices_device.view(), index.size());
auto bitset_filter =
      cuvs::neighbors::filtering::bitset_filter(removed_indices_bitset.view());

cagra::search(res, search_params, index, queries, neighbors, distances, bitset_filter);
```

</Tab>
<Tab title="Python">

```python
import cupy as cp
import numpy as np
from cuvs.neighbors import cagra, filters

n_vectors = dataset.shape[0]
allowed_indices = np.asarray(get_allowed_indices(), dtype=np.uint32)

bitset_host = np.zeros((n_vectors + 31) // 32, dtype=np.uint32)
for idx in allowed_indices:
    bitset_host[idx // 32] |= np.uint32(1 << (idx % 32))

prefilter = filters.from_bitset(cp.asarray(bitset_host))
search_params = cagra.SearchParams()

# ... build or load index ...
distances, neighbors = cagra.search(
    search_params,
    index,
    queries,
    k,
    filter=prefilter,
)
```

</Tab>
<Tab title="Java">

```java
import java.util.BitSet;

int numDocs = (int) dataset.size();
BitSet prefilter = new BitSet(numDocs);
prefilter.set(0, numDocs);

for (int row : getFilteredRows()) {
  prefilter.clear(row);
}

CagraSearchParams searchParams = new CagraSearchParams.Builder(resources).build();
try (CuVSMatrix queryVectors = loadQueryMatrix()) {
  CagraQuery cuvsQuery =
    new CagraQuery.Builder()
        .withTopK(10)
        .withSearchParams(searchParams)
        .withQueryVectors(queryVectors)
        .withPrefilter(prefilter, numDocs)
        .build();

  // ... build or load index ...
  SearchResults results = index.search(cuvsQuery);
}
```

</Tab>
<Tab title="Rust">

```rust
use cuvs::cagra::SearchParams;
use cuvs::{ManagedTensor, Resources, Result};

fn search_with_filter(
    res: &Resources,
    index: &cuvs::cagra::Index,
    queries: &ManagedTensor,
    neighbors: &ManagedTensor,
    distances: &ManagedTensor,
    n_vectors: usize,
) -> Result<()> {
    let n_words = (n_vectors + 31) / 32;
    let mut bitset_host = ndarray::Array::<u32, _>::zeros(ndarray::Ix1(n_words));

    for idx in get_allowed_indices() {
        bitset_host[idx / 32] |= 1u32 << (idx % 32);
    }

    let bitset = ManagedTensor::from(&bitset_host).to_device(res)?;
    let search_params = SearchParams::new()?;

    index.search_with_filter(res, &search_params, queries, neighbors, distances, &bitset)
}
```

</Tab>
<Tab title="Go">

```go
searchParams, err := cagra.CreateSearchParams()
if err != nil {
	return err
}
defer searchParams.Close()

// The Go CAGRA API accepts an allow list and converts it to a bitset.
allowList := []uint32{0, 2, 4, 6}

err = cagra.SearchIndex(
	resource,
	searchParams,
	index,
	&queries,
	&neighbors,
	&distances,
	allowList,
)
if err != nil {
	return err
}
```

</Tab>
</Tabs>

### Filter expansion

In each iteration, a CAGRA search takes parent nodes from its internal top-k list and examines the neighbors of each parent node to find its child nodes, the vectors it computes distances to. By default, a filtered search computes the distance to every neighbor of a parent node, whether or not that neighbor passes the filter, and removes the filtered-out vectors from the result. With `MULTI_CTA`, `itopk_size` is increased by the filtering rate to make up for the vectors that will be removed. When a filter removes most of the index, most of the distance computations are spent on vectors that cannot be returned.

`filter_expansion` selects how a filtered search traverses the graph (`MULTI_CTA` and `SINGLE_CTA`).

| Value | Behavior |
| --- | --- |
| `SCORE_ALL` (default) | The distance is computed to every neighbor of a parent node, and each of them can become a parent node in turn. Filtered-out vectors are removed from the result. |
| `PASSING_TWO_HOP` | The distance is computed only to vectors that pass the filter, and only those vectors are kept in the internal top-k list and become parent nodes, apart from stepping stones. A filtered-out neighbor is used as a bridge: its own neighbors are examined instead. By default the search computes the distance to each bridge and follows only the bridges nearest to the query, as many as the share of rows that pass the filter calls for (see `two_hop_bridges` below). The child nodes of a parent node are its neighbors that pass the filter and the passing neighbors of the bridges it follows, up to about `graph_degree` child nodes per parent node. A step that follows the nearest bridges can also put the nearest one into the internal top-k list as a stepping stone, which can become a parent node and is never returned (see `two_hop_stone_gate` below; none with the default gate). |
| `AUTO` | For a bitset filter, samples rows that pass the filter and counts their graph neighbors that pass it too. Uses `PASSING_TWO_HOP` when a passing row has at least 8 passing neighbors on average (the passing rows are close to each other in the graph) and `SCORE_ALL` otherwise, including filters whose passing rows are spread uniformly. The estimate costs one small kernel and one stream synchronization per search call. Other filter types use `SCORE_ALL`; `AUTO` cannot be combined with `query_bitsets`. `AUTO` does not depend on `two_hop_stone_gate`: filters whose passing rows are spread uniformly use `SCORE_ALL`, also those that stepping stones help, and a gate above `0` applies only to the clustered filters for which `AUTO` uses `PASSING_TWO_HOP`. |

Both `MULTI_CTA` and `SINGLE_CTA` (including `persistent` search) implement `PASSING_TWO_HOP`:

- When `algo` is `AUTO` and `persistent` is false, `PASSING_TWO_HOP` selects `MULTI_CTA` (because `MULTI_CTA` parallelizes parent expansions across CTAs and stays faster even at large batches) or, with `min_k`, a scan if that is [estimated to be faster](#walks-or-a-scan). Explicit `SINGLE_CTA` and `AUTO` with `persistent = true` run `SINGLE_CTA` `PASSING_TWO_HOP`.
- `MULTI_KERNEL` ignores `PASSING_TWO_HOP`: the search logs a warning and uses `SCORE_ALL`.
- Search parameters created by `cuvsCagraSearchParamsCreate` have `algo` set to `SINGLE_CTA`, which now runs `PASSING_TWO_HOP` directly; in C, Rust, and Go, set `algo` to `MULTI_CTA` (or `AUTO`) for higher throughput at larger `itopk_size` or batch sizes. Python and Java default to `AUTO`.
- Multi-partition search always uses `SCORE_ALL`.

With `PASSING_TWO_HOP`:

- The initial random seed nodes are vectors that pass the filter. Each seed node is the nearest of up to `num_random_samplings` random vectors that pass the filter, so a larger value gives seed nodes that are closer to the query.
- `itopk_size` is not increased by the filtering rate, and the filtering rate of a bitset filter is not computed, except with `min_k` and `algo` = `AUTO`.
- The search is tuned with the same parameters as an unfiltered search (`itopk_size`, `search_width`, `max_iterations`) and with `num_random_samplings`.
- `two_hop_low_latency` plans `MULTI_CTA` launches of few queries, such as one query per call, for latency. It is `false` by default, which leaves every plan as it is without the parameter. The time of a launch with few thread blocks is set by the number of iterations, which run one after the other, and most of the GPU is idle. A launch is small when its thread blocks, `max(search_width, ceil(itopk_size / 32))` for each query of a batch, are at most two per multiprocessor of the GPU; a batch is `max_queries` queries, or the queries of the call when `max_queries` is `0`. Launches that are not small are planned as with `false`. With `true`, a small launch changes as follows:
  - With the automatic `max_iterations`, it runs `m` times the thread blocks for about `2 + n / sqrt(m)` iterations instead of `n`, as if a larger `itopk_size` and a smaller `max_iterations` had been given. `m` is the largest number that keeps the launch small, with at most one thread block per 1,024 vectors of the index. One query with `itopk_size = 256`, on an index of 50 million vectors and a GPU with 148 multiprocessors, runs 296 thread blocks for 7 iterations instead of 8 for 26. With a graph degree below 32 a few iterations are added, because a walk then needs more steps to come near the query. `itopk_size` remains the knob for recall. This does not apply with a given `min_iterations`, with a `thread_block_size` above 512, or with `select_topk = false`, where the thread blocks are the output columns.
  - The automatic `thread_block_size` is 512 or more, and the automatic `team_size` is 16 for uncompressed vectors of up to 256 dimensions (not with a given `thread_block_size` below 512).
  - The table in which the thread blocks of a query record the nodes they have used gets more entries.

  A given `max_iterations`, `min_iterations`, `team_size` or `thread_block_size` is used as it is. The number of iterations was fitted on one index (graph degree 32, `k = 10`) and one GPU model, so compare recall with both values on your own index. Each small launch is planned as if it had the GPU to itself: with many single-query calls in flight at the same time, compare both values, or set `max_queries` to the number of queries in flight. A composite index, which searches its parts at the same time when the resources have a stream pool, is the same case. A small launch can run another kernel than larger launches, which the first such search of a process links, so run one search before the latency of a call matters.
- `two_hop_bridges` sets how many bridges of a parent node the search follows, nearest to the query first. With graph degree `d` and a share `p` of the rows passing the filter, a step that follows `b` bridges reaches about `E(b) = d·p + b·d·p·(1−p)` passing vectors. The default `0` chooses `b` per query: the multiple of 8 nearest to `(target − d·p) / (d·p·(1−p))`, at least 8 and at most `d`, where `target` is `10.5` without stepping stones and `6.0` when stepping stones are active (`two_hop_stone_gate > 0`, giving e.g. 8 bridges at 2% pass rate and 16 at 1% at degree 32), with `p` read from up to 512 words of the query's bitset. On an index with source indices, and for filters without bitset words, the count comes from `filtering_rate` when it is between 0 and 1, and every bridge is followed otherwise. `d` or more (`kTwoHopEveryBridge`, C: `CUVS_CAGRA_TWO_HOP_EVERY_BRIDGE`) follows every bridge in graph order with no distance computed to a bridge. The constants were fitted at graph degree 32.
- Ranking the bridges costs one distance per bridge and `graph_degree * 4 + 4` bytes of shared memory per thread block, and takes one thread per graph entry: an automatic thread block is raised to the graph degree, and with a smaller explicit `thread_block_size` the search follows every bridge and logs a warning.
- `two_hop_stone_gate` adds stepping stones, which carry the search across vectors that do not pass the filter. When the search follows the nearest bridges of a parent node, a step can also put the nearest bridge into the internal top-k list. Such a stone is sorted with the other nodes and can become a parent node, whose passing neighbors and nearest bridges are then followed; it is removed after its expansion and is never returned. A step adds at most one stone, and only while the mean number of neighbors that pass the filter per parent node of its thread block, this step included, is below the gate. Under a filter that passes a share `p` of the rows uniformly, a parent node has about `graph_degree * p` passing neighbors (about 1.3 at 4% and graph degree 32), so a gate of `4` is open for such filters; when the passing vectors are close to each other in the graph, a parent node has more of them and the gate seldom opens. The gate is used in steps of 1/16. `0`, the default, is automatic: with `PASSING_TWO_HOP` the search currently adds no stepping stones for it. A value above `0` is the gate. A negative value means never: no stepping stones, whatever an automatic choice would be. A value that is not a number is rejected. Stepping stones take 8 bytes of shared memory per thread block. A search that follows every bridge adds no stones: at graph degree 32 the automatic `two_hop_bridges` follows every bridge for filters that pass less than about 0.6% of the rows when stepping stones are enabled (or ~1.1% without them), so a gate above `0` adds no stones there. To use stepping stones with such filters, set `two_hop_bridges` below the graph degree.
- Stepping stones help filters whose passing vectors are scattered over the graph, such as filters that pass a few percent of the rows spread uniformly: a parent node has about one passing neighbor or fewer, the gate is open in nearly every step, and the search reaches a given recall in fewer iterations. They cost time on filters whose passing vectors are clustered, or partly clustered: such a search adds few stones, or stones that add little recall, and a gate above `0` runs a kernel with the code of the stepping stones, which is slower than the kernel without it. Measured on one GPU with a graph of degree 32, at recall 0.95: filters passing 2%, 4% and 8% of the rows at random searched about 2.1, 1.4 and 1.2 times as many queries per second with a gate of `4` as without stepping stones, each at its best setting, while clustered and partly clustered filters passing about 4% of the rows searched about 3% to 6% fewer. Set the gate for searches whose filters are known to be scattered, and leave it at `0` otherwise, also with `AUTO`.

`PASSING_TWO_HOP` is an opt-in mode for filters whose passing vectors are close to each other in the graph, such as a filter on an attribute that similar vectors share. A parent node then has vectors that pass the filter among its neighbors and the neighbors of its bridges, and the search moves toward the query through them.

Do not use `PASSING_TWO_HOP` when very few vectors pass the filter and they are spread uniformly over the index. The search reaches a vector only if it passes the filter and is within two hops of a parent node. When fewer than roughly one vector in `graph_degree * graph_degree` passes the filter, or the passing vectors are spread so that few of them are within two hops of each other, a parent node has few or no child nodes, the search cannot move beyond its seed nodes, and recall is low. For the same reason, an isolated vector that passes the filter among filtered-out vectors, such as a false positive of a bloom filter, may not be found. For such filters, use `SCORE_ALL`, which traverses the graph regardless of the filter, or an exact search such as `brute_force::search` with a bitset filter (see [Brute-force](/user-guide/api-guides/indexing-guide/brute-force#using-filters)).

<Tabs>
<Tab title="C">

```c
cuvsCagraSearchParamsCreate(&search_params);
// cuvsCagraSearchParamsCreate leaves algo at SINGLE_CTA (which also runs
// CUVS_CAGRA_FILTER_PASSING_TWO_HOP); set algo to MULTI_CTA (or AUTO) for higher throughput.
search_params->algo = MULTI_CTA;
search_params->filter_expansion = CUVS_CAGRA_FILTER_PASSING_TWO_HOP;

cuvsCagraSearch(res, search_params, index, queries, neighbors, distances, filter);
```

</Tab>
<Tab title="C++">

```cpp
cagra::search_params search_params;
search_params.algo             = cagra::search_algo::MULTI_CTA;
search_params.filter_expansion = cagra::filter_expansion_mode::PASSING_TWO_HOP;

cagra::search(res, search_params, index, queries, neighbors, distances, bitset_filter);
```

</Tab>
<Tab title="Python">

```python
search_params = cagra.SearchParams(
    algo="multi_cta",
    filter_expansion="passing_two_hop",
)

distances, neighbors = cagra.search(
    search_params,
    index,
    queries,
    k,
    filter=prefilter,
)
```

</Tab>
<Tab title="Java">

```java
CagraSearchParams searchParams =
    new CagraSearchParams.Builder()
        .withAlgo(CagraSearchParams.SearchAlgo.MULTI_CTA)
        .withFilterExpansion(CagraSearchParams.FilterExpansion.PASSING_TWO_HOP)
        .build();

try (CuVSMatrix queryVectors = loadQueryMatrix()) {
  CagraQuery cuvsQuery =
      new CagraQuery.Builder(resources)
          .withTopK(10)
          .withSearchParams(searchParams)
          .withQueryVectors(queryVectors)
          .withPrefilter(prefilter, numDocs)
          .build();

  SearchResults results = index.search(cuvsQuery);
}
```

</Tab>
<Tab title="Rust">

```rust
use cuvs::neighbors::cagra::{FilterExpansion, SearchAlgo, SearchParams};

// The builder leaves `algo` at SINGLE_CTA unless it is set.
let search_params = SearchParams::builder()
    .algo(SearchAlgo::MultiCta)
    .filter_expansion(FilterExpansion::PassingTwoHop)
    .build()?;

index.search_filtered(res, &search_params, &queries, &mut neighbors, &mut distances, &filter)?;
```

</Tab>
<Tab title="Go">

```go
searchParams, err := cagra.CreateSearchParams()
if err != nil {
	return err
}
defer searchParams.Close()

// CreateSearchParams leaves the algorithm at SINGLE_CTA unless it is set.
if _, err = searchParams.SetAlgo(cagra.SearchAlgoMultiCta); err != nil {
	return err
}
if _, err = searchParams.SetFilterExpansion(cagra.FilterExpansionPassingTwoHop); err != nil {
	return err
}

err = cagra.SearchIndex(
	resource,
	searchParams,
	index,
	&queries,
	&neighbors,
	&distances,
	allowList,
)
if err != nil {
	return err
}
```

</Tab>
</Tabs>

### One bitset per query

A bitset filter applies the same bitset to every query of a search call. When the queries of a batch have different filters, `query_bitsets` lets them share one `MULTI_CTA` search call. It is a device array with one pointer per query, each to the words of that query's bitset over the indexed vectors. The bitsets use the standard 32-bit packing of a bitset filter: bit `i % 32` of word `i / 32` is set when vector `i` is allowed. Queries may share a bitset, and a null pointer leaves that query unfiltered.

- Pass a bitset filter with standard 32-bit packing to the search call as usual. It selects the filtered search, but its own bitset is not read.
- The array must hold a pointer for every query of the call.
- `algo` must be `MULTI_CTA`, or `AUTO`, which then selects `MULTI_CTA` unless `persistent` is set. The search fails with any other algorithm. Search parameters created by `cuvsCagraSearchParamsCreate` have `algo` set to `SINGLE_CTA`, so in C, Rust, and Go, set `algo` to `MULTI_CTA` (or `AUTO`).
- With `SCORE_ALL`, `filtering_rate` must be set, because the rate is not computed from per-query bitsets. `PASSING_TWO_HOP` does not need it, except on an index with source indices: there its automatic `two_hop_bridges` takes the count from `filtering_rate`, and follows every bridge without it.
- Multi-partition search, tiered-index search, and dynamic batching reject `query_bitsets`.
- The pointer array and every bitset it points to must stay valid until the search has completed its work on the CUDA stream.

Python accepts the device address of the pointer array or a one-dimensional device array of `uint64` addresses, such as a CuPy array. Rust (`SearchParams::set_query_bitsets`), Java (`CagraSearchParams.Builder.withQueryBitsets`), and Go (`SearchParams.SetQueryBitsets`) take the device address of the pointer array.

<Tabs>
<Tab title="C">

```c
// `bitset_pointers` is a device array of n_queries pointers, each to the uint32
// words of one query's bitset on the same device.
// cuvsCagraSearchParamsCreate leaves algo at SINGLE_CTA: set it to MULTI_CTA.
search_params->algo = MULTI_CTA;
search_params->filter_expansion = CUVS_CAGRA_FILTER_PASSING_TWO_HOP;
search_params->query_bitsets = (uintptr_t)bitset_pointers;

// `filter` is a BITSET filter over the index, as for any filtered search.
cuvsCagraSearch(res, search_params, index, queries, neighbors, distances, filter);
```

</Tab>
<Tab title="C++">

```cpp
// One bitset per distinct filter, and for each query the device address of its bitset's words.
std::vector<uintptr_t> pointers_host(n_queries);
for (int64_t i = 0; i < n_queries; i++) {
  pointers_host[i] = reinterpret_cast<uintptr_t>(bitsets[filter_of_query[i]].data());
}
auto pointers = raft::make_device_vector<uintptr_t, int64_t>(res, n_queries);
raft::copy(pointers.data_handle(),
           pointers_host.data(),
           n_queries,
           raft::resource::get_cuda_stream(res));

cagra::search_params search_params;
search_params.algo             = cagra::search_algo::MULTI_CTA;
search_params.filter_expansion = cagra::filter_expansion_mode::PASSING_TWO_HOP;
search_params.query_bitsets    = reinterpret_cast<const uint32_t* const*>(pointers.data_handle());

auto bitset_filter = cuvs::neighbors::filtering::bitset_filter(bitsets[0].view());
cagra::search(res, search_params, index, queries, neighbors, distances, bitset_filter);
```

</Tab>
<Tab title="Python">

```python
import cupy as cp
from cuvs.neighbors import cagra, filters

# `bitsets` holds one CuPy uint32 bitset per distinct filter, and
# `filter_of_query[i]` is the position of the bitset of query i in it.
query_bitsets = cp.array(
    [bitsets[f].data.ptr for f in filter_of_query], dtype=cp.uint64
)

search_params = cagra.SearchParams(
    algo="multi_cta",
    filter_expansion="passing_two_hop",
    query_bitsets=query_bitsets,
)

distances, neighbors = cagra.search(
    search_params,
    index,
    queries,
    k,
    filter=filters.from_bitset(bitsets[0]),
)
```

</Tab>
</Tabs>

### All candidates without a top-k selection

The last step of a `MULTI_CTA` search selects the `k` nearest of its result slots and sorts them. It supports `k` up to 1,024. A retrieval stage that passes 10,000 or more candidates to a later ranking model needs neither the order nor that limit. With `select_topk = false`, a filtered `PASSING_TWO_HOP` search skips the selection and returns all of its result slots as an unordered set of candidates. Use it for the number of results, not for speed: the selection is a small part of the search time. This parameter exists in C++ only: the C API and the Python, Java, Rust, and Go bindings do not have it.

- `neighbors` and `distances` must have exactly `W = 32 * max(search_width, ceil(itopk_size / 32))` columns. The search fails with any other width, and the error states the width it needs. For 10,000 candidates, set `itopk_size` to 10,000 or more: a value of 10,000 gives 10,016 columns, and a larger one finds more of the true nearest vectors.
- The columns are not sorted, and empty slots can be anywhere in a row: each thread block of the search fills its own 32 consecutive columns. Slots can be empty even when more than `W` vectors pass the filter, and most are when few vectors pass.
- An empty slot has the index `4294967295` (`0xffffffff`), also in a 64-bit `neighbors` matrix and with source indices. Its distance is the worst one for the metric, after the scaling of the metric. Test the index, not the distance.
- The indices of a query are unique, all pass its filter, and their distances are the same as those of a search with `select_topk = true`. When `search_params::traversal` selects quantized codes, they are the distances to the codes.
- `max_iterations = 0` does not grow with the number of columns, as it does with `k` when `select_topk` is `true`. It selects 32 iterations, one for each result slot of a thread block, plus the number of hops needed to reach any vector of the index: about 40 for tens of millions of vectors. A smaller value is faster and finds fewer of the true nearest vectors, mostly among the farthest of the candidates. A larger one adds little when `W` is about 10,000 or more. With `W` near 1,000 it still finds more, and a search with `select_topk = true` and a `k` near `W` selects more iterations automatically: set `max_iterations` to get the same depth.
- The hash tables of the queries that are searched at the same time must not have more than 2^32 entries in total. With the default settings a query with `W` = 100,000 typically has 2^18 entries, which allows 16,384 queries. The search fails above the limit. Set `max_queries` to split a larger call into batches.

Any other search fails when `select_topk` is `false`: a search without a filter, with `SCORE_ALL` (also when `AUTO` selects it), with another `algo` or with `persistent`, and multi-partition, multi-GPU, tiered-index and composite-index search, dynamic batching, and the searches of an iterative index build.

```cpp
cagra::search_params search_params;
search_params.algo             = cagra::search_algo::MULTI_CTA;
search_params.filter_expansion = cagra::filter_expansion_mode::PASSING_TWO_HOP;
search_params.itopk_size       = 20000;
search_params.select_topk      = false;

int64_t width  = 32 * raft::ceildiv<int64_t>(search_params.itopk_size, 32);  // search_width is 1
auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, width);
auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, width);
cagra::search(
  res, search_params, index, queries, neighbors.view(), distances.view(), bitset_filter);
```

To drop the empty slots, copy the ones whose index is valid. To keep the `k` nearest candidates, select over `distances`, for example with `cuvs::selection::select_k`, which also takes `k` above 1,024; empty slots have the worst distance and are selected last. The exception is a cosine query whose norm is zero: all of its slots have the same distance, so test the index after the selection too.

The example `examples/cpp/src/cagra_batched_dispatch_example.cu` serves searches from many caller threads this way. A caller puts a query and its own bitset into a shared lock-free queue and gets a ticket back at once. A dispatcher thread takes whatever is queued when one of its CUDA streams is free and sends it as one search call with `query_bitsets`, so several batches are in flight on separate streams. The device memory resource is a pool and each stream has its own handle with a pooled workspace, and the results are copied to pinned host memory, so the search call returns at once and the dispatcher never waits for the GPU. The example checks the batched results against one search per query and against exact answers:

```bash
./CAGRA_BATCHED_DISPATCH_EXAMPLE                                  # 200,000 random rows, 4,096 queries
./CAGRA_BATCHED_DISPATCH_EXAMPLE --callers 16 --batch 128 --streams 2
```

### Candidate generation with `min_k`

A retrieval stage that passes hundreds to a million candidates per query to a later ranking model needs neither their order nor exactly the nearest ones. With `min_k` above `0`, a search with `algo` `AUTO` or `MULTI_CTA` generates such candidates without selecting anything: a query returns at least `min_k` rows near it, in any order. It works without a filter and with `PASSING_TWO_HOP`, in C++, C, and Python.

Without `min_k`, each thread block of a search is a walk over the graph that returns the 32 nearest rows it has seen, and rows that it has scored besides those are lost. Large results then need many walks with many steps each. With `min_k`:

- The walks of a query share a table of the rows that they have scored, and go on only to rows that are not in it.
- A walk that has come near the query writes every row that it scores straight to the next free columns of the output. No walk waits for another, and no top-k selection or sort follows.
- The query ends when its walks have written `min_k` rows.

The number of columns of `neighbors` and `distances` is the most rows that a query returns. It must be at least `min_k`. Neither has a fixed upper limit, unlike the 1,024 neighbors of a top-k `MULTI_CTA` search. What bounds them in practice is the memory of the output (8 bytes per column and query, with 32-bit indices), the number of rows that pass the filter, and the 32 bits of `min_k`. The largest measured value is 1,000,000 rows per query.

- The rows of a query are unique, all pass its filter, and are in no particular order. Their distances are the ones that the search computed.
- A query has fewer than `min_k` rows only if the filter passes too few, if its walks find no more, which can happen when `min_k` is close to the number of rows that pass or when hardly any row passes, or if a given `max_iterations` ends its walks before. Columns beyond `min_k` take the rows of the last steps.
- The rows are in the first columns. The columns after them are empty: index `4294967295` (`0xffffffff`), also in a 64-bit `neighbors` matrix, and the worst distance for the metric.
- The rows are near the query, but those of walks are not the `min_k` nearest rows. To get the nearest ones of them in order, select over `distances`, for example with `cuvs::selection::select_k`. Empty columns come last in that order, except for a cosine query whose norm is zero: all of its columns have the same distance, so test the index after the selection too.

```cpp
cagra::search_params search_params;
search_params.algo             = cagra::search_algo::AUTO;  // walks or a scan, see below
search_params.filter_expansion = cagra::filter_expansion_mode::PASSING_TWO_HOP;
search_params.min_k            = 10000;

auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res, n_queries, 10000);
auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, 10000);
cagra::search(
  res, search_params, index, queries, neighbors.view(), distances.view(), bitset_filter);
```

`itopk_size`, `two_hop_bridges`, `two_hop_stone_gate`, `two_hop_low_latency` and the `hashmap_*` parameters have no part in this search. The number of walks per query is planned for the least time of a batch on the GPU of the search: from its multiprocessors, the threads and registers of each, its memory bandwidth, and the size of a row. Few queries get many walks each, and many queries few. When several threads search at the same time with few queries each, it can help to set `max_queries` to the number of queries in flight: compare both. Leave it at `0` for calls that run one after another, as a call with fewer queries than its launch is planned for takes longer. `search_width` above `1` sets the number of walks per query: with fewer walks each of them writes more rows, so the rows of the query are nearer to it, and a call with few queries takes longer. `max_iterations` above `0` ends every walk after that many steps. The table of scored rows takes a bit per row of the index or, if that is less, 2 to 4 bytes per row that its walks are expected to score. In the smaller table rows share bits, and the walks pass over a few percent of the rows. A scan takes 4 bytes for each row that passes the filter, and buffers that grow with the L2 cache of the GPU: with 64 MB, up to about 65 MB for a few queries and 135 MB for 1,024, and more only with rows wider than 8 KB.

The first search of a process that walks links its kernels, which can take a second or two. Searches with and without a filter have different ones. Run one search with `algo` = `MULTI_CTA` before the latency of a call matters: with `AUTO` it may be a scan, which links none of them. The first scan sets up cuBLAS, which takes up to 0.1 s.

For large K with `PASSING_TWO_HOP`, if the caller can take unordered candidates, consider `min_k` at 10 to 30 times K instead of a top-K search. It avoids the top-K selection and can be faster at similar or better recall. Measure how many of the exact top K are in the returned rows on your own index.

#### Walks or a scan

The walks are the fastest way when `min_k` is a small part of the rows that pass the filter. A scan reads each of those rows once for up to 1,024 queries, and computes the distances as matrix products. Its time grows much less with `min_k`, so it is the faster way when many queries ask for more than a few percent of the rows that pass. For few queries, and most of all for a single one, the walks stay ahead for longer.

With `algo` = `AUTO`, the search estimates the time of both on its GPU and takes the faster one:

- A scan returns exactly `min_k` rows for each query, or all rows that pass if there are fewer. They are the nearest ones, except that a scan of many rows can miss some of those that are farthest from the query: it learns from a sample how far away the last one is. Of the nearest 1,000 of 5 million rows it missed about one in ten, and of the nearest 10,000 one or two in a hundred.
- The distances of a scan come from the norms and the products of rows and queries, in 32-bit floats. With `L2Expanded`, they and the choice of the rows get less exact than those of walks when the rows are much farther from the origin than from each other. From about 100 times as far on, subtract the mean from rows and queries, or set `algo` to `MULTI_CTA`.
- The estimate needs the fraction of the rows that pass the filter. A given `filtering_rate` tells it: the search then counts the rows that pass, and waits for the result, only if it expects to scan. Without one, it does so unless it expects to walk for less than about 0.1 ms, of which the count would be a large part. To tell, it expects that the [`expected_pass_rate`](#graph-degree-for-an-expected-pass-rate) of the index passes or, if the index has none, every row. So give `filtering_rate` for calls with few queries whose filters pass hardly any row.
- A scan takes up to 1,024 queries at a time, whatever `max_queries` is. With a `max_queries` above the number of queries of the call, the estimates are for that many queries at the same time.
- A search always walks with `algo` = `MULTI_CTA`, with a `search_width` above `1`, with a given `max_iterations`, with `query_bitsets` or `traversal` codes, with a filter other than a bitset with standard 32-bit packing, on compressed rows, with a metric other than `L2Expanded`, `InnerProduct` and `CosineExpanded`, and on a GPU that does not report its memory bandwidth, unless the queries want every row that passes.

Any other search fails when `min_k` is not `0`: with `SCORE_ALL` and a filter, with another `algo` or with `persistent`, with `select_topk = false`, and multi-partition, multi-GPU, tiered-index and composite-index search, dynamic batching, and the searches of an iterative index build and of k-means (`use_ann_for_assignment`).

### Graph degree for an expected pass rate

The graph degree that serves candidate generation with a filter best depends on how many rows pass the filter. When you build the index, state the fraction of the rows that you expect the filters to pass, and the library picks the graph degree for it:

```cpp
cagra::index_params index_params;
index_params.expected_pass_rate = 0.05f;  // the filters pass about 5% of the rows
auto index = cagra::build(res, index_params, dataset);

index.graph_degree();        // the degree that the library picked
index.expected_pass_rate();  // 0.05
```

`expected_pass_rate` is in `(0, 1]`, and has the same name in C and in Python. The default, `0`, means that it is not given: every degree is then used as it is.

| Expected pass rate | `graph_degree` | `intermediate_graph_degree` |
| --- | --- | --- |
| from `0.03` | `32` | `64` |
| from `0.01` to below `0.03` | `48` | `96` |
| below `0.01` | `64` | `128` |

A walk on a graph with a smaller degree reads and scores fewer neighbors for each row that it returns, so the search takes less time and the graph less memory. The rows that it returns are farther from the query, the more so the fewer rows pass the filter. Measured on one GPU with 5 million rows of 256 dimensions, filters that pass 4% and 10% of them, and `min_k` of 1,000 and 10,000, searches took 10% to 30% less time with degree 32 than with 48, and 13% to 34% less than with 64. The order of the degrees was the same for every `min_k` from 1,000 to 100,000.

- The library picks only the degrees that still have their default values. A `graph_degree` of `64` becomes the degree for the pass rate, and an `intermediate_graph_degree` of `128` becomes twice that degree.
- Degrees that you give are kept. If you give `graph_degree`, an `intermediate_graph_degree` of `128` is kept as well.
- A `64` or `128` that you give cannot be told from the default, and is replaced too. To build with exactly these degrees, leave `expected_pass_rate` at `0`. In C++, `index.update_expected_pass_rate` can store the pass rate after the build.
- The index keeps the pass rate when you attach a dataset, when you extend it, and in its file. A file without a pass rate loads with `0`.
- A merge picks the degrees in the same way, and the merged index keeps the pass rate. If the index parameters of the merge give no pass rate but every input index has one, the lowest of these counts as given. A `graph_degree` of `64` then becomes the graph degree of the input indexes, if that is the same for all of them.
- A multi-GPU index gets the degrees, but does not remember the pass rate, as its searches do not support `min_k`.
- A search with `min_k` and `algo` = `AUTO` takes the pass rate of the index to tell whether it is worth counting the rows that pass its filter (see [Walks or a scan](#walks-or-a-scan)).
- The index supports every other filter and search too, but its degree is not picked for them.

### Bitset filters from postings lists

When the attributes a filter reads are kept as postings lists (for each value, the rows that hold it), `cuvs::core::postings::evaluate` (`cuvsPostingsEvaluate` in C) builds the filter's bitset on the GPU from the lists, without reading the attribute of every row. A filter is a postfix program: each leaf is the union of runs of a list (the rows of one value, or of a range of values, which are adjacent in the list), optionally complemented and then less the rows of one more run; `AND`, `OR`, `NOT`, `ALL` and `NONE` combine them. The work is proportional to the rows the leaves name plus one pass over the bitset per step, so a filter that names a few thousand rows of a 46-million-row index is built in tens of microseconds. The caller plans the program from its sorted values: a leaf that names most rows of a single-valued attribute is cheaper as the complement of the other values' runs, and a negated comparison that must not pass rows whose value is NULL excludes the NULL value's run.

The bitset can cover a window of rows (`first_row`, and the bitset's size), as for one shard of a partitioned index; rows of the lists outside the window are ignored. Everything runs on the stream of the resources, with no wait, so a bitset built just before the search that reads it costs no synchronization. `workspace_size` gives the scratch a program needs; pass a workspace that outlives several calls to avoid an allocation per call.

```cpp
#include <cuvs/core/postings.hpp>

namespace postings = cuvs::core::postings;
// lists: the postings lists on the device; runs: (list, offset, count) of the values a leaf names.
std::vector<postings::run> runs = {{0, offset_of_3, count_of_3}, {0, offset_of_7, count_of_7}};
std::vector<postings::step> program(1);
program[0] = {postings::step_kind::LEAF, 0, 2};  // value 3 or 7
postings::evaluate(res, raft::make_const_mdspan(host_program), raft::make_const_mdspan(host_runs),
                   raft::make_const_mdspan(host_lists), bitset.view());
cagra::search(res, search_params, index, queries, neighbors, distances,
              cuvs::neighbors::filtering::bitset_filter(bitset.view()));
```

### Building indexes for filtered search

For searches whose filters pass a small part of the rows, and whose passing rows are close to each other in the graph, build an FP16 index with a graph and search it with `filter_expansion = PASSING_TWO_HOP`. See [Filter expansion](#filter-expansion) for the filters this mode suits and the ones it does not. Recall is tuned with `itopk_size`, `search_width`, `max_iterations` and `num_random_samplings`.

Building:

- Build from FP16 rows: the distance computations read half the memory that FP32 rows need.
- `graph_degree = 32` and `intermediate_graph_degree = 64` are a good start for `PASSING_TWO_HOP`: about 1,000 rows are then within two hops of each row. A filter that passes fewer than about one row in `graph_degree * graph_degree` leaves the search at its initial random seed nodes. For candidate generation with `min_k`, the library can pick both degrees: see [Graph degree for an expected pass rate](#graph-degree-for-an-expected-pass-rate).
- Memory per row on the device: the FP16 rows take 2 bytes a padded dimension; the graph takes 4 bytes a neighbor (128 bytes at degree 32).
- Search with queries whose row stride equals the dimension (a pitch view of padded rows works). With any other stride the search runs one launch per query.

The example `examples/cpp/src/cagra_filtered_indexes_example.cu` builds, saves, loads and searches such an index, with exact answers from brute force to measure recall against:

```bash
# synthetic rows: build, save, load and search in the current directory
./CAGRA_FILTERED_INDEXES_EXAMPLE

# from float32 rows (.fbin: uint32 rows, uint32 dimension, then the rows)
./CAGRA_FILTERED_INDEXES_EXAMPLE build data.fbin out/   # graph.cagra, rows.f16
./CAGRA_FILTERED_INDEXES_EXAMPLE search out/            # recall and time at a 1% and a 10% filter
```

`examples/cpp/scripts/build_filtered_indexes.sh DATA_DIR OUT_DIR` builds one index per `.fbin` file of a directory, one per GPU at a time, and then searches each. A build of 46.5 million 65-dimension rows takes about two minutes on a B200.

### C++ filter UDFs

CAGRA C++ search can also use a JIT-LTO filter UDF when the predicate needs device metadata such as per-row tenants, ACLs, timestamps, or query-specific attributes. The UDF is a candidate-validity predicate: it decides whether a logical `source_id` is allowed for a logical `query_id`. It cannot control graph traversal, access PQ/VPQ or graph internals, or change distance computation.

```cpp
struct tenant_filter_context {
  const uint32_t* row_tenants;
  const uint32_t* query_tenants;
};

std::string source = R"cpp(
struct tenant_filter_context {
  const uint32_t* row_tenants;
  const uint32_t* query_tenants;
};

__device__ bool cuvs_filter_udf(uint32_t query_id,
                                source_index_t source_id,
                                void* filter_data)
{
  auto* ctx = static_cast<const tenant_filter_context*>(filter_data);
  return ctx->row_tenants[source_id] == ctx->query_tenants[query_id];
}
)cpp";

tenant_filter_context host_ctx{row_tenants_device, query_tenants_device};
tenant_filter_context* ctx_device = copy_to_device(host_ctx);

auto filter = cuvs::neighbors::filtering::udf_filter(source, ctx_device, 0.75f);

cagra::search(res, search_params, index, queries, neighbors, distances, filter);
```

The `filter_data` pointer is passed through unchanged to the device predicate. If the predicate dereferences it, the pointer and any nested pointers must refer to device-accessible memory and remain valid for the duration of the search. The `query_id` passed to the UDF is the global logical query id, including the batch offset when `max_queries` causes CAGRA to split a search into multiple batches.

If `search_params::filtering_rate` is negative, CAGRA uses `udf_filter::filtering_rate`. If both are negative, CAGRA assumes `0.0` because UDF selectivity cannot be inferred from arbitrary CUDA source. Because CAGRA remains approximate, filtered results are not guaranteed to match exact brute-force filtered search, especially for highly selective predicates without an accurate `filtering_rate`.

## Configuration parameters

### Build parameters

| Name | Default | Description |
| --- | --- | --- |
| `metric` | `L2Expanded` / `sqeuclidean` | Distance metric used to build and search the graph. |
| `metric_arg` | `2.0` | Extra argument for metrics that need one, such as Minkowski distance. |
| `intermediate_graph_degree` | `128` | Number of neighbors kept in the initial graph before pruning. Larger values can improve the final graph, but increase build time and memory use. |
| `graph_degree` | `64` | Number of neighbors kept for each vertex in the final graph. Larger values can improve recall, but use more memory and search work. |
| `compression` | None | Optional vector product quantization parameters. When set, the compressed dataset is attached to the index and `attach_dataset_on_build` is effectively enabled. |
| `graph_build_params` | `std::monostate` | Parameters for the initial graph builder. The default lets NVIDIA cuVS choose a heuristic; explicit options include IVF-PQ, NN-Descent, ACE, and iterative-search graph build parameters. |
| `guarantee_connectivity` | `False` | Uses a degree-constrained minimum spanning tree to guarantee the initial kNN graph is connected. This can improve recall on some datasets. |
| `attach_dataset_on_build` | `True` | Keeps the dataset attached to the index after build. Set to `False` when serializing or converting to another graph format right after build. |
| `expected_pass_rate` | `0` | Fraction of the rows that the filters of later searches are expected to pass, in `(0, 1]`. With it, the library picks the values of `graph_degree` and `intermediate_graph_degree` that are at their defaults. `0` means that it is not given. C++, C, and Python; the Rust, Go and Java bindings use `0`. See [Graph degree for an expected pass rate](#graph-degree-for-an-expected-pass-rate). |

### Merge parameters

CAGRA can physically merge multiple indexes by either rebuilding the graph over the combined dataset or using Fastener to construct cross-index graph edges. Start with `algo = AUTO`. It selects Fastener when the input indexes and parameters pass its preflight checks, and otherwise preserves the existing rebuild behavior. It also rebuilds if Fastener fails, for lack of device memory or because the input indexes have too low a graph degree for `graph_degree`. Use `FASTENER` only when an unsupported configuration or allocation failure should be reported instead of falling back to a rebuild.

The default values are the recommended starting point, chosen to be fast while reducing recall by less than 1% on a set of test datasets relative to rebuilding. Fastener is built around recursively partitioning the combined dataset and spilling points to their top `fanout` partitions at each level: `root_fanout` controls the first level, `lower_fanout` controls later levels, and `levels` controls the number of partitioning levels. The other parameters control how many ways a partition is split at each level (`leader_fraction`/`max_leaders`), the maximum size of the partitions (`leaf_size`) which are then queried for `leaf_degree` intra-partition near neighbors.

| Name | Default | Description |
| --- | --- | --- |
| `algo` | `AUTO` | Merge implementation. `AUTO` uses Fastener when preflight succeeds and otherwise rebuilds; `FASTENER` requires the Fastener path; `REBUILD` always concatenates the datasets and rebuilds the graph. |
| `levels` | `2` | Number of recursive partitioning levels. More levels create finer partitions but multiply the number of leaf occurrences and candidate edges. |
| `root_fanout` | `2` | Number of child partitions created at the first level. Increasing it can improve cross-index coverage, at the cost of additional partition memberships and scaffold work. |
| `lower_fanout` | `3` | Number of child partitions created at each level after the first. Its cost compounds when `levels` is greater than two. |
| `leader_fraction` | `0.02` | Fraction of each parent partition sampled as leaders, before applying the fanout minimum and `max_leaders` cap. More leaders refine the partition assignment but increase temporary memory and GEMM work. |
| `max_leaders` | `1024` | Maximum leaders sampled from one parent partition. Increase this only when large or diverse partitions benefit from finer assignment; larger values increase assignment memory and computation. |
| `leaf_size` | `256` | Maximum rows processed together when constructing cross-index neighbors inside a leaf. Smaller leaves reduce pairwise work and temporary memory, but may provide fewer useful cross-index candidates. |
| `leaf_degree` | `4` | Cross-index neighbors contributed by each leaf occurrence. Larger values provide more candidates to graph optimization, while increasing the intermediate graph width and optimization work. |

Two useful starting configurations:

| Profile | `levels` | `root_fanout` | `lower_fanout` | `leader_fraction` | `max_leaders` | `leaf_size` | `leaf_degree` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Default | `2` | `2` | `3` | `0.02` | `1024` | `256` | `4` |
| Higher-quality | `2` | `4` | `2` | `0.01` | `1024` | `256` | `4` |

The total number of leaf occurrences per row is

```text
root_fanout * lower_fanout^(levels - 1)
```

The product of that value and `leaf_degree` must not exceed `255`. Fanouts must be between `1` and `32`, `leader_fraction` must be in `(0, 1]`, `max_leaders` must be between the configured fanouts and `8192`, `leaf_size` must be between `1` and `256`, and `leaf_degree` must be between `1` and `8`.

### Search parameters

| Name | Default | Description |
| --- | --- | --- |
| `max_queries` | `0` | Maximum number of queries searched concurrently. `0` lets NVIDIA cuVS choose automatically. With `MULTI_CTA` and `MULTI_KERNEL`, a search fails when the hash tables of the queries searched concurrently have more than 2^32 entries in total (a multi-partition search has one table per query and partition); set a smaller value then. |
| `itopk_size` | 64 | Number of intermediate search results kept during search. This must be at least `k` and is the main search tuning knob. |
| `max_iterations` | 0 | Maximum number of search iterations. `0` lets NVIDIA cuVS choose automatically. |
| `algo` | `AUTO` | Search implementation. Options include `SINGLE_CTA`, `MULTI_CTA`, `MULTI_KERNEL`, and `AUTO`. |
| `team_size` | 0 | Number of CUDA threads used to calculate each distance. Valid values are 4, 8, 16, or 32. `0` lets NVIDIA cuVS choose automatically. |
| `search_width` | 1 | Number of vertices selected as starting points for each search iteration. |
| `min_iterations` | 0 | Minimum number of search iterations. |
| `thread_block_size` | `0` | CUDA thread block size. Supported values include 64, 128, 256, 512, and 1024. `0` lets NVIDIA cuVS choose automatically. |
| `hashmap_mode` | `AUTO` | Hash map implementation used during search. Options include `HASH`, `SMALL`, and `AUTO`. |
| `hashmap_min_bitlen` | `0` | Lower limit for the hash map bit length. `0` lets NVIDIA cuVS choose automatically. |
| `hashmap_max_fill_rate` | `0.5` | Maximum hash map fill rate. Valid values are greater than 0.1 and less than 0.9. |
| `num_random_samplings` | `1` | Number of initial random seed-node selection iterations. |
| `rand_xor_mask` | `0x128394` | Bit mask used for initial random seed-node selection. |
| `persistent` | `False` | Uses the persistent search kernel where supported. Currently this applies only to `SINGLE_CTA`. |
| `persistent_lifetime` | `2.0` | Seconds before a persistent kernel stops when no requests are received. |
| `persistent_device_usage` | `1.0` | Fraction of the maximum grid size used by the persistent kernel. Lower values can leave GPU capacity for other work. |
| `filtering_rate` | `-1.0` | Expected fraction of nodes filtered out during filtered search. Negative values let NVIDIA cuVS estimate it automatically. In the C API and the language bindings built on it, the default is `0`, which also means automatic. |
| `filter_expansion` | `SCORE_ALL` | How a filtered search traverses the graph. `SCORE_ALL` computes the distance to every neighbor and removes filtered-out vectors from the result; `PASSING_TWO_HOP` (`MULTI_CTA` and `SINGLE_CTA`, including persistent search) keeps only vectors that pass the filter as results and parent nodes, and by default ranks the filtered-out neighbors of a parent node to follow the nearest ones. See [Filter expansion](#filter-expansion). |
| `two_hop_bridges` | `0` | `PASSING_TWO_HOP` only. How many bridges (filtered-out neighbors of a parent node) the search follows, nearest to the query first. `0` chooses the count per query from the share of rows that pass the filter; the graph degree or more follows every bridge, the traversal before this parameter. C++, C, and Python. See [Filter expansion](#filter-expansion). |
| `two_hop_stone_gate` | `0` | `PASSING_TWO_HOP` only. Stepping stones: while the mean number of passing neighbors per parent node of a thread block is below this value, a step that follows the nearest bridges also puts the nearest one into the internal top-k list, where it can become a parent node; stones are never returned. `0` (automatic) adds none for now, a negative value none ever. A value such as `4` helps filters whose passing rows are scattered (a few percent of the rows spread uniformly) and costs time on clustered filters. C++, C, and Python; the Rust, Go and Java bindings use `0`. See [Filter expansion](#filter-expansion). |
| `two_hop_low_latency` | `false` | `PASSING_TWO_HOP` with `MULTI_CTA` only. Plans launches of few queries, such as one query per call, for latency: more thread blocks for fewer iterations when `max_iterations` is `0`. `false` leaves every plan as it is without the parameter. C++, C, and Python; the Rust, Go and Java bindings use `false`. See [Filter expansion](#filter-expansion). |
| `min_k` | `0` | `AUTO` or `MULTI_CTA` only, without a filter or with `PASSING_TWO_HOP`. Above `0`, a query returns at least this many rows near it, unordered and without a top-k selection, instead of the `k` nearest. `AUTO` scans the rows that pass the filter when it estimates that to be faster. C++, C, and Python; the Rust, Go and Java bindings use `0`. See [Candidate generation with `min_k`](#candidate-generation-with-min_k). |
| `query_bitsets` | `nullptr` | Device array with one bitset pointer per query, for `MULTI_CTA` searches whose queries have different bitset filters. See [One bitset per query](#one-bitset-per-query). |
| `select_topk` | `true` | C++ only. With `false`, a filtered `PASSING_TWO_HOP` search returns all of its result slots, unsorted, instead of the `k` nearest. See [All candidates without a top-k selection](#all-candidates-without-a-top-k-selection). |

## Tuning

The three parameters most often tuned are `itopk_size`, `graph_degree`, and `intermediate_graph_degree`.

Start with `itopk_size`. Increasing it usually improves recall, but lowers throughput because CAGRA keeps more candidates during search.

If search-time tuning is not enough, increase `graph_degree`. This gives each vertex more links to follow, but uses more memory and search work.

If the final graph quality is still too low, increase `intermediate_graph_degree`. This gives pruning more choices, but makes build more expensive.

### Persistent search

Persistent search can improve throughput in services that run many concurrent CAGRA searches. Instead of launching a new search kernel for each request, NVIDIA cuVS can keep a persistent search kernel resident on the GPU and feed it incoming work. This reduces launch overhead and can help high-volume search services keep the GPU busy.

Enable it with the `persistent` search parameter. Persistent search currently applies to the `SINGLE_CTA` search implementation, so set `algo` to `SINGLE_CTA` when you want to force this path instead of relying on `AUTO`.

Use `persistent_lifetime` to control how long the persistent kernel waits for new work before stopping. Use `persistent_device_usage` to reserve less than the full GPU for the persistent kernel when the same GPU also needs to run other kernels. Keeping other GPU work active alongside a persistent kernel can be fragile, so tune this setting carefully and validate it under the same concurrency pattern used in production.

## Memory footprint

CAGRA memory has two main parts: the dataset and the graph. During build, the dataset must be in GPU memory. After build, the dataset can be detached if it is not needed for search, for example when immediately converting the graph to HNSW.

To keep the formulas readable, this section uses short symbols. All estimates are in bytes. The examples convert bytes to MiB by dividing by `1024 * 1024`.

- `N`: Number of database vectors, or rows in the dataset being indexed.
- `D`: Vector dimension, or number of values in each vector.
- `B`: Bytes stored for each vector value. Use `4` for fp32, `2` for fp16, or the byte width of the attached dataset representation.
- `G`: Final graph degree. This is the `graph_degree` build parameter, and each vector keeps `G` neighbor IDs after pruning.
- `I`: Intermediate graph degree. This is the `intermediate_graph_degree` build parameter, and CAGRA uses this larger graph before pruning down to `G`.
- `C`: Number of IVF-PQ coarse clusters/lists. This is the IVF-PQ `n_lists` value used by the graph build parameters.
- `R`: IVF-PQ training-set ratio. This is `train_set_ratio`; `R = 10` means training uses roughly `N / 10` vectors.
- `Q`: Query batch size, or number of query vectors processed together.
- `K`: Search result count, or the requested `k`/`topk` nearest neighbors per query.
- `S_idx`: Bytes per graph neighbor ID. This is `sizeof(IdxT)`, usually `4` for `int32_t` or `uint32_t`.

The named terms in the formulas are also memory sizes:

- `dataset_size`: Device memory used by the attached dataset vectors.
- `graph_size`: Host memory used by the CAGRA graph neighbor IDs.
- `*_peak`: Temporary peak memory for one build phase. Sequential phases are not added together.
- `query_size`: Device memory for the current query batch.
- `result_size`: Device memory for neighbor IDs and distances returned for the current query batch.
- `workspace_size`: Query and result memory used during search.

### Scratch and maximum vectors

Most CAGRA formulas below are linear in `N` once build parameters are fixed. The named temporary peaks are the main scratch terms for build phases, but real runs can also include allocator padding, CUDA library workspaces, memory-resource pools, and small implementation buffers. Reserve a headroom factor `H = 0.20` for IVF-PQ graph builds and `H = 0.30` for NN-Descent or iterative-search graph builds. If you can measure a representative smaller run, use:

$$
H_{\text{measured}}
  =
  \frac{\text{observed\_peak} - \text{formula\_without\_scratch}}
       {\text{formula\_without\_scratch}}
$$

Then set:

$$
M_{\text{usable}}
  = (M_{\text{free}} - M_{\text{other}}) \cdot (1 - H)
$$

The capacity variables in this subsection are:

- `M_free`: Free memory in the relevant memory space before the operation starts. Use device memory for GPU-resident formulas and host memory for formulas explicitly marked as host memory.
- `M_other`: Memory reserved for arrays, memory pools, concurrent work, or application buffers that are not included in the formula.
- `H`: Scratch headroom fraction reserved for temporary buffers and allocator overhead.
- `M_usable`: Memory budget left for the formula after subtracting `M_other` and reserving headroom.
- `observed_peak`: Peak memory observed during a smaller representative run.
- `formula_without_scratch`: Value of the selected peak formula with explicit `scratch` terms removed and without applying headroom.
- `peak_without_scratch(count)`: The selected peak formula rewritten as a function of the count being estimated, excluding scratch and headroom. The count is usually `N` for rows or vectors and `B` for K-selection batch rows.
- `B_per_row` / `B_per_vector`: Bytes added by one more row or vector in the selected formula. For linear formulas, add the coefficients of the count being estimated after fixed values such as `D`, `K`, `Q`, and `L` are substituted.
- `B_fixed`: Bytes in the selected formula that do not change with the estimated count, such as codebooks, centroids, fixed query batches, capped training buffers, or metadata.
- `N_max` / `B_max`: Estimated largest row, vector, or batch-row count that fits in `M_usable`.


Choose the build or search formula that matches the operation, remove the explicit `scratch`/headroom from it, and rewrite it as:

$$
\text{peak\_without\_scratch}(N)
  = N \cdot B_{\text{per\_vector}} + B_{\text{fixed}}
$$

Then estimate:

$$
N_{\max}
  =
  \left\lfloor
    \frac{M_{\text{usable}} - B_{\text{fixed}}}
         {B_{\text{per\_vector}}}
  \right\rfloor
$$

For out-of-core IVF-PQ graph build, `Q`, `C`, and `R` can make several terms fixed or sublinear for a fixed configuration. Solve the full `max(...)` expression if the largest phase changes as `N` changes.

### Baseline memory after build

The baseline memory footprint after index construction is:

$$
\begin{aligned}
\text{dataset\_size (device)}
&= N \times D \times B
\end{aligned}
$$

$$
\begin{aligned}
\text{graph\_size (host)}
&= N \times G \times S_{\text{idx}}
\end{aligned}
$$

The dataset must be in GPU memory during index build, but can be detached afterward if it is not needed for search.

**Example** (1,000,000 vectors, dim = 1024, fp32, `graph_degree = 64`, `IdxT = int32`):

- `dataset_size = 4,096,000,000 B = 3906.25 MB`
- `graph_size = 256,000,000 B = 244.14 MB`

### Build peak memory usage

Index build has two phases: construct an initial kNN graph, then optimize it by pruning redundant paths. These steps run sequentially, so their peak memory use is not additive. The overall peak depends on the configured RMM memory resource.

The initial graph can be built with IVF-PQ, NN-Descent, or the experimental iterative CAGRA-search builder. IVF-PQ can build in batches, which allows CAGRA to train on datasets larger than available GPU memory. The iterative builder requires the aligned dataset to fit in GPU memory because it repeatedly searches the partially built CAGRA graph.

### Initial graph build using IVF-PQ

IVF-PQ builds the initial graph in two stages. First, it trains cluster centroids and PQ codebooks. Then it queries the IVF-PQ index in batches to form approximate nearest-neighbor lists.

**IVF-PQ build peak:**

Here, `N / R` is the IVF-PQ training sample size. The `4` byte factors are fp32 values for training vectors and cluster centroids. The `uint32_t` term stores one 32-bit ID per training vector.

$$
\begin{aligned}
\text{IVFPQ\_build\_peak}
&= \frac{N}{R} \times D \times 4 \\
&\quad + C \times D \times 4 \\
&\quad + \frac{N}{R}
  \times \operatorname{sizeof}(\mathrm{uint32\_t})
\end{aligned}
$$

**Example** (`N = 1e6`, `D = 1024`, `C = 1024`, `R = 10`): 395.01 MB

**IVF-PQ search peak:**

Here, `Q` is the number of vectors in one search batch and `I` is the number of candidates kept per query while building the intermediate graph. The three terms estimate query vectors, candidate IDs, and candidate distances.

$$
\begin{aligned}
\text{IVFPQ\_search\_peak}
&= Q \times D \times 4 \\
&\quad + Q \times I
  \times \operatorname{sizeof}(\mathrm{uint32\_t}) \\
&\quad + Q \times I \times 4
\end{aligned}
$$

**Example** (`Q = 1024`, `D = 1024`, `I = 128`): 5.00 MB

### Initial graph build using NN-Descent

**Peak device memory:**

The constants in the NN-Descent formulas are per-vector workspace estimates from the implementation. They are added to the vector storage terms before multiplying by `N`.

$$
\begin{aligned}
\text{NND\_device\_peak}
&= N \times (D \times 2 + 276)
\end{aligned}
$$

- Data vectors are transferred to device and stored as fp16: `D * 2` bytes per vector.
- The small working graph, locks, and edge counters use 276 bytes per vector.
- L2 metric adds 4 bytes per vector for precomputed norms.

**Peak host memory:**

$$
\begin{aligned}
\text{NND\_host\_peak}
&= N \times (13 \times I + 912)
\end{aligned}
$$

- Full graph with distances: `1.3 * 8 * I` bytes per vector.
- Bloom filter for sampling: `1.3 * 2 * I` bytes per vector.
- 5 sample buffers with degree 32: 640 bytes per vector.
- Graph update buffer with degree 32: 256 bytes per vector.
- Edge counters: 16 bytes per vector.

### Initial graph build using iterative CAGRA search

The iterative builder starts with a small connected graph, then repeatedly uses CAGRA search to find neighbors for a larger prefix of the dataset. After each search pass, it optimizes the graph and doubles the active graph size until all rows are included.

This path is useful when the metric or data type is better served by CAGRA search itself, but it is not an out-of-core builder. The dataset is copied or aligned into GPU memory before the first iteration.

Variables used only in this subsection:

- `D_align`: Aligned device stride used by CAGRA search. Use `D` when no padding is required.
- `Q_iter`: Maximum query chunk size used by the iterative builder. The implementation currently uses `min(N, 8192)`.
- `K_iter`: Number of temporary neighbors kept per query during the last pass. Use `I + 1`.
- `G_iter`: Largest graph degree used by the temporary searchable graph. Use `G`; early iterations use a smaller degree and the final iterations use `G`.
- `D_iter`: Aligned device dataset memory.
- `G_tmp`: Largest temporary device graph memory.
- `Q_tile`: Query tile memory for one search chunk.
- `R_tile`: Result tile memory for one search chunk.
- `W_iter`: Temporary device workspace used by one iterative search pass.
- `H_iter`: Host neighbors-list capacity in bytes after rounding up to a 2 MiB boundary. One MiB is `1024 * 1024` bytes.

The aligned device dataset is:

$$
\begin{aligned}
D_{\text{iter}}
&= N \times D_{\text{align}} \times B
\end{aligned}
$$

The largest temporary device graph used during the search pass is:

$$
\begin{aligned}
G_{\text{tmp}}
&= N \times G_{\text{iter}} \times S_{\text{idx}}
\end{aligned}
$$

Each search chunk needs query storage plus temporary neighbor IDs and distances:

$$
\begin{aligned}
Q_{\text{tile}}
&= Q_{\text{iter}} \times D_{\text{align}} \times B \\
R_{\text{tile}}
&= Q_{\text{iter}} \times K_{\text{iter}}
   \times (S_{\text{idx}} + 4)
\end{aligned}
$$

The host neighbors list stores the temporary neighbor candidates for all rows:

$$
\begin{aligned}
H_{\text{iter}}
&=
\operatorname{round\_up}
\big(
  N \times K_{\text{iter}} \times S_{\text{idx}},
  2\ \text{MiB}
\big)
\end{aligned}
$$

The temporary device workspace for one search pass is:

$$
\begin{aligned}
W_{\text{iter}}
&= G_{\text{tmp}} \\
&\quad + Q_{\text{tile}} \\
&\quad + R_{\text{tile}}
\end{aligned}
$$

The practical device peak for the iterative graph build is:

$$
\begin{aligned}
\text{iterative\_device\_peak}
&\approx
  D_{\text{iter}} \\
&\quad + \max\!\big(
  W_{\text{iter}},
  \text{optimize\_peak}
  \big)
\end{aligned}
$$

The practical host peak is:

$$
\begin{aligned}
\text{iterative\_host\_peak}
&\approx
  H_{\text{iter}}
  + N \times G \times S_{\text{idx}}
\end{aligned}
$$

The final `N * G * S_idx` term is the host graph that remains after build. Check device and host memory separately. The usable `N` is the smaller value allowed by `iterative_device_peak` and `iterative_host_peak`.

### Optimize phase

The optimize phase prunes and reorders the intermediate graph. Its peak memory scales linearly with the intermediate degree:

In this formula, the `4` byte term is per-vector bookkeeping. The `(S_idx + 1) * I` term stores `I` candidate neighbor IDs plus one byte of pruning state per candidate.

$$
\begin{aligned}
\text{optimize\_peak}
&= N \times
  \Big( 4 + (S_{\text{idx}} + 1) \times I \Big)
\end{aligned}
$$

**Example** (`N = 1e6`, `I = 128`, `IdxT = int32`): 614.17 MB

Out-of-core CAGRA build consists of IVF-PQ build, IVF-PQ search, and CAGRA optimization. These steps are sequential, so their temporary memory peaks are not added together.

### Overall build peak memory usage

The overall device peak is the dataset size plus the largest temporary allocation from the sequential build steps.

**Using IVF-PQ:**

$$
\begin{aligned}
\text{build\_peak}
&= \text{dataset\_size} \\
&\quad + \max\!\big(
  \text{IVFPQ\_build\_peak}, \\
&\qquad\qquad
  \text{IVFPQ\_search\_peak}, \\
&\qquad\qquad
  \text{optimize\_peak}
\big)
\end{aligned}
$$

**Example:** `3906.25 + max(395.01, 5.00, 614.17) = 4520.42 MB`

**Using NN-Descent:**

$$
\begin{aligned}
\text{build\_peak}
&= \text{dataset\_size}^{*} \\
&\quad + \max\!\big(
  \text{NND\_device\_peak}, \\
&\qquad\qquad
  \text{optimize\_peak}
\big)
\end{aligned}
$$

`dataset_size*` applies only when the user passes data that is already in device memory. NN-Descent internally copies the dataset to the device as fp16, so host-memory inputs do not add this term.

**Using iterative CAGRA search:**

Use `iterative_device_peak` for device memory and `iterative_host_peak` for host memory. These estimates already include the aligned dataset, temporary search chunks, temporary graph storage, optimization workspace, and final host graph.

## Search peak memory usage

CAGRA search requires the dataset and graph to already be resident in GPU memory. When using CAGRA-Q, the original dataset can reside in host memory instead. Search also needs temporary workspace for query vectors and results.

If multiple batches run concurrently or overlap, each batch needs separate result buffers. The estimate below assumes one query batch at a time and reused buffers.

$$
\begin{aligned}
\text{search\_memory}
&= \text{dataset\_size} \\
&\quad + \text{graph\_size} \\
&\quad + \text{workspace\_size}
\end{aligned}
$$

The workspace contains query vectors and result storage:

In the query formula, `sizeof(float)` is `4` bytes because CAGRA search uses fp32 query storage here. In the result formula, each returned neighbor stores one graph ID of size `S_idx` and one fp32 distance.

$$
\begin{aligned}
\text{query\_size}
&= Q \times D
  \times \operatorname{sizeof}(\mathrm{float})
\end{aligned}
$$

$$
\begin{aligned}
\text{result\_size}
&= Q \times K \\
&\quad \times
  \big(S_{\text{idx}}
  + \operatorname{sizeof}(\mathrm{float})\big)
\end{aligned}
$$

$$
\begin{aligned}
\text{workspace\_size}
&= \text{query\_size}
  + \text{result\_size}
\end{aligned}
$$

**Example** (`D = 1024`, `Q = 100`, `K = 10`, `IdxT = int32`):

- `query_size = 409,600 B = 0.39 MB`
- `result_size = 8,000 B = 0.0076 MB`
- `workspace_size = query_size + result_size = 0.40 MB`
- `total search memory ~= 3906.25 + 244.14 + 0.40 = 4150.79 MB`
