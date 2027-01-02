/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 AND LicenseRef-Proprietary
 * Modified from NVIDIA cuVS; the modifications are proprietary, see LICENSE-PROPRIETARY.md.
 */

//! CAGRA: a graph-based approximate nearest neighbors algorithm with
//! state-of-the-art query throughput for both small and large batch sizes.
//!
//! Build an [`Index`] from a dataset, then [`search`](Index::search) it with
//! device-resident queries and output buffers. Tensors are passed through the
//! `AsDlTensor` / `AsDlTensorMut` traits; see the [`dlpack`](crate::dlpack)
//! module for the tensor model and `examples/cagra.rs` for a complete, runnable
//! example.
//!
//! Parameter types ([`IndexParams`], [`SearchParams`], ...) use the [`bon`]
//! builder pattern: every setter is optional and unset values keep the cuVS C
//! library defaults. Values are validated when the builder's `build()` runs,
//! returning [`CagraError::Validation`] for out-of-range inputs.

mod index;
mod params;

pub use crate::dataset::{CuvsDataset, Dataset, DatasetKind, DatasetView, PaddedDataset};
pub use crate::neighbors::filters::{Bitset, Filter};
pub use index::{DeserializedIndex, Index};
pub use params::{IndexParams, SearchParams};

use crate::dlpack::DLPackError;
use crate::error::LibraryError;

/// Algorithm for building the internal k-NN graph.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum GraphBuildAlgo {
    /// Automatically select the best algorithm.
    Auto,
    /// Build using IVF-PQ.
    IvfPq,
    /// Build using NN-Descent.
    NnDescent,
    /// Build using iterative CAGRA search.
    IterativeCagraSearch,
    /// Build using ACE (Augmented Core Extraction) for large datasets.
    Ace,
}

impl From<GraphBuildAlgo> for ffi::cuvsCagraGraphBuildAlgo {
    fn from(v: GraphBuildAlgo) -> Self {
        match v {
            GraphBuildAlgo::Auto => Self::AUTO_SELECT,
            GraphBuildAlgo::IvfPq => Self::IVF_PQ,
            GraphBuildAlgo::NnDescent => Self::NN_DESCENT,
            GraphBuildAlgo::IterativeCagraSearch => Self::ITERATIVE_CAGRA_SEARCH,
            GraphBuildAlgo::Ace => Self::ACE,
        }
    }
}

impl From<ffi::cuvsCagraGraphBuildAlgo> for GraphBuildAlgo {
    fn from(v: ffi::cuvsCagraGraphBuildAlgo) -> Self {
        match v {
            ffi::cuvsCagraGraphBuildAlgo::AUTO_SELECT => Self::Auto,
            ffi::cuvsCagraGraphBuildAlgo::IVF_PQ => Self::IvfPq,
            ffi::cuvsCagraGraphBuildAlgo::NN_DESCENT => Self::NnDescent,
            ffi::cuvsCagraGraphBuildAlgo::ITERATIVE_CAGRA_SEARCH => Self::IterativeCagraSearch,
            ffi::cuvsCagraGraphBuildAlgo::ACE => Self::Ace,
        }
    }
}

/// Search kernel implementation.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum SearchAlgo {
    /// Single CTA -- best for large batch sizes.
    SingleCta,
    /// Multi CTA -- best for small batch sizes.
    MultiCta,
    /// Multi kernel -- best for small batch sizes.
    MultiKernel,
    /// Automatically select the best kernel.
    Auto,
}

impl From<SearchAlgo> for ffi::cuvsCagraSearchAlgo {
    fn from(v: SearchAlgo) -> Self {
        match v {
            SearchAlgo::SingleCta => Self::SINGLE_CTA,
            SearchAlgo::MultiCta => Self::MULTI_CTA,
            SearchAlgo::MultiKernel => Self::MULTI_KERNEL,
            SearchAlgo::Auto => Self::AUTO,
        }
    }
}

impl From<ffi::cuvsCagraSearchAlgo> for SearchAlgo {
    fn from(v: ffi::cuvsCagraSearchAlgo) -> Self {
        match v {
            ffi::cuvsCagraSearchAlgo::SINGLE_CTA => Self::SingleCta,
            ffi::cuvsCagraSearchAlgo::MULTI_CTA => Self::MultiCta,
            ffi::cuvsCagraSearchAlgo::MULTI_KERNEL => Self::MultiKernel,
            ffi::cuvsCagraSearchAlgo::AUTO => Self::Auto,
        }
    }
}

/// Hash-table mode used during search.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum HashMode {
    /// Standard hash table.
    Hash,
    /// Small hash table optimised for low memory.
    Small,
    /// Automatically select the best mode.
    Auto,
}

impl From<HashMode> for ffi::cuvsCagraHashMode {
    fn from(v: HashMode) -> Self {
        match v {
            HashMode::Hash => Self::HASH,
            HashMode::Small => Self::SMALL,
            HashMode::Auto => Self::AUTO_HASH,
        }
    }
}

impl From<ffi::cuvsCagraHashMode> for HashMode {
    fn from(v: ffi::cuvsCagraHashMode) -> Self {
        match v {
            ffi::cuvsCagraHashMode::HASH => Self::Hash,
            ffi::cuvsCagraHashMode::SMALL => Self::Small,
            ffi::cuvsCagraHashMode::AUTO_HASH => Self::Auto,
        }
    }
}

/// How a filtered CAGRA search traverses the graph.
///
/// [`FilterExpansion::PassingTwoHop`] is intended for filters that pass a small
/// fraction of the dataset, where [`FilterExpansion::ScoreAll`] computes most
/// distances for nodes that are filtered out. The search only moves between
/// nodes that pass the filter and are at most two hops apart in the graph, so
/// [`FilterExpansion::PassingTwoHop`] is effective when the rows that pass the
/// filter are close to each other in the graph. When fewer than roughly one
/// row in `graph_degree * graph_degree` passes the filter, the search cannot
/// move beyond its initial random seed nodes. When the rows that pass are
/// spread uniformly over the dataset at a rate not far above that, the search
/// converges slowly and needs a much larger `itopk_size` than
/// [`FilterExpansion::ScoreAll`] for the same recall. Use
/// [`FilterExpansion::ScoreAll`] or an exact search
/// ([`brute_force`](crate::neighbors::brute_force) with a bitset filter) for
/// such filters.
///
/// Both [`SearchAlgo::MultiCta`] and [`SearchAlgo::SingleCta`] (including
/// persistent search) implement [`FilterExpansion::PassingTwoHop`]. It selects
/// [`SearchAlgo::MultiCta`] when `algo` is [`SearchAlgo::Auto`], unless
/// `persistent` is set. [`SearchAlgo::MultiKernel`] ignores it and logs a
/// warning. `algo` defaults to [`SearchAlgo::SingleCta`]; set it to
/// [`SearchAlgo::MultiCta`] (or [`SearchAlgo::Auto`]) for higher throughput at
/// larger `itopk_size` or batch sizes. The value has no effect on a search
/// without a filter.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum FilterExpansion {
    /// Score all -- the distance is computed for every neighbor of a parent
    /// node, whether or not it passes the filter, and a filtered-out node can
    /// be selected as a parent node. Filtered-out nodes are removed from the
    /// search results. The [`SearchAlgo::MultiCta`] algorithm increases
    /// `itopk_size` according to `filtering_rate` to compensate for the
    /// filtered-out nodes in the itopk list. This is the default.
    ScoreAll,
    /// Passing two-hop -- the distance is computed only for nodes that pass
    /// the filter, and only these nodes enter the itopk list and are selected
    /// as parent nodes. The child nodes of a parent node are its neighbors
    /// that pass the filter and, for neighbors that are filtered out
    /// (bridges), the neighbors of the bridge that pass the filter, up to the
    /// child capacity of the result buffer (about `graph_degree` nodes). The
    /// search follows the bridges nearest to the query, as many as the share
    /// of rows that pass the filter calls for, when that share is known: from
    /// each query's bitset, or, on an index with source indices, from
    /// `filtering_rate`. Otherwise, and with a `thread_block_size` below the
    /// graph degree, it follows every bridge (see `two_hop_bridges` of
    /// `cuvsCagraSearchParams`). `SearchParams` does not expose
    /// `two_hop_bridges` yet, so the search always uses its default, 0
    /// (automatic). A step that follows the nearest bridges can also put the
    /// nearest one into the itopk list as a stepping stone, which can be
    /// selected as a parent node and is never returned (see
    /// `two_hop_stone_gate` of `cuvsCagraSearchParams`). `SearchParams` does
    /// not expose `two_hop_stone_gate` yet either, so the search always uses
    /// the default of `cuvsCagraSearchParamsCreate`, 0 (automatic), which adds
    /// no stepping stones yet. The initial random seed nodes are random nodes
    /// that pass the filter, each the nearest of up to `num_random_samplings`
    /// such nodes. `itopk_size` is not increased according to
    /// `filtering_rate`, and the filtering rate of the filter is not computed.
    PassingTwoHop,
}

impl From<FilterExpansion> for ffi::cuvsCagraFilterExpansion {
    fn from(v: FilterExpansion) -> Self {
        match v {
            FilterExpansion::ScoreAll => Self::CUVS_CAGRA_FILTER_SCORE_ALL,
            FilterExpansion::PassingTwoHop => Self::CUVS_CAGRA_FILTER_PASSING_TWO_HOP,
        }
    }
}

impl From<ffi::cuvsCagraFilterExpansion> for FilterExpansion {
    fn from(v: ffi::cuvsCagraFilterExpansion) -> Self {
        match v {
            ffi::cuvsCagraFilterExpansion::CUVS_CAGRA_FILTER_SCORE_ALL => Self::ScoreAll,
            ffi::cuvsCagraFilterExpansion::CUVS_CAGRA_FILTER_PASSING_TWO_HOP => Self::PassingTwoHop,
        }
    }
}

/// Error type for CAGRA operations.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CagraError {
    /// The cuVS C library reported a failure.
    #[error(transparent)]
    Library(#[from] LibraryError),
    /// Tensor conversion into DLPack metadata failed.
    #[error(transparent)]
    DLPack(#[from] DLPackError),
    /// A file path contained an interior NUL byte.
    #[error("path contains an interior NUL byte")]
    InvalidPath(#[from] std::ffi::NulError),
    /// A parameter value failed validation.
    #[error("invalid parameter: {0}")]
    Validation(String),
}
