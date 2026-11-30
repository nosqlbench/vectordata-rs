// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. A small predicated dataset, for tests.
//!
//! One dataset, built by the dataset pipeline and checked in, that a
//! test in any project can write to a directory and open. It exists so
//! that this crate and the projects that read predicated datasets
//! through it test against **the same copy**, and so that copy's
//! ground truths are computed, not hand-written.
//!
//! Enable the `fixtures` feature, which embeds the files:
//!
//! ```toml
//! [dev-dependencies]
//! vectordata = { version = "…", features = ["fixtures"] }
//! ```
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use vectordata::ground_truth::{GroundTruth, TruthKind};
//! # let tmp = tempfile::tempdir()?;
//! let dataset = vectordata::fixtures::predicated(tmp.path())?;
//! let group = vectordata::TestDataGroup::load(dataset.to_str().unwrap())?;
//! let view = group.profile("default").unwrap();
//! let truth = GroundTruth::open(&*view, TruthKind::Prefiltered)?;
//! // Ten queries at depth five; some predicates admit fewer than five rows.
//! assert_eq!((truth.queries(), truth.width()), (10, 5));
//! assert!(truth.coverage(5, &mut vectordata::NoProgress)?.ceiling() < 1.0);
//! # Ok(()) }
//! ```
//!
//! ## What it holds
//!
//! 190 base vectors and 10 queries, with a metadata record per base
//! vector and a layout facet that types every field and says which are
//! never null. Four profiles:
//!
//! | Profile | Base | Holds |
//! |---|---|---|
//! | `default` | all 190 | a **mixed** predicate set (several shapes, several families and selectivity bands), the rows each predicate admits, and the unfiltered, prefiltered and postfiltered ground truths. Its prefiltered truth has full rows, rows with fewer neighbors than the depth, and a row with none |
//! | `100` | the first 100 | the unfiltered ground truth of the sized base: a size layer |
//! | `100-mixed` | the first 100 | the mixed set against the sized base, with its own admitted rows and filtered truths |
//! | `100-uniform-2-1e-1` | the first 100 | a **uniform** set: one two-condition shape at one selectivity, every row full, so its ceiling is 1 |
//!
//! Depth is 5 throughout ([`PREDICATED_DEPTH`]).
//!
//! ## Where it comes from
//!
//! It is the dataset the pipeline's end-to-end test builds
//! (`crates/veks/tests/e2e_topic_predicates.rs`), copied as built: its
//! `dataset.yaml` and every file a profile names. That test verifies
//! the dataset before it is copied, and regenerates this copy when
//! asked:
//!
//! ```text
//! VEKS_REGENERATE_FIXTURE=1 cargo test -p veks --test e2e_topic_predicates
//! ```
//!
//! Regenerate when a file format or a facet changes. The copy is not
//! byte-reproducible — the pipeline stamps the time into its schema
//! records — so what holds it steady is `tests/fixtures.rs`, which
//! requires the properties above and fails when a regeneration, or a
//! format change without one, loses them.

use std::path::{Path, PathBuf};

/// The depth the fixture's ground truths were computed to.
pub const PREDICATED_DEPTH: usize = 5;

/// The profiles of the predicated fixture.
pub const PREDICATED_PROFILES: [&str; 4] = ["default", "100", "100-mixed", "100-uniform-2-1e-1"];

macro_rules! embedded {
    ($($path:literal),* $(,)?) => {
        &[$(($path, include_bytes!(concat!("../fixtures/predicated/", $path)) as &[u8])),*]
    };
}

/// The fixture's files: each path, relative to the dataset directory,
/// and its bytes. The list `fixtures/predicated/FILES` holds, which a
/// test holds this to.
pub const PREDICATED_FILES: &[(&str, &[u8])] = embedded![
    "dataset.yaml",
    "profiles/100-mixed/metadata_results.slab",
    "profiles/100-mixed/postfiltered_neighbor_distances.fvec",
    "profiles/100-mixed/postfiltered_neighbor_indices.ivec",
    "profiles/100-mixed/prefiltered_neighbor_distances.fvec",
    "profiles/100-mixed/prefiltered_neighbor_indices.ivec",
    "profiles/100-uniform-2-1e-1/metadata_results.slab",
    "profiles/100-uniform-2-1e-1/postfiltered_neighbor_distances.fvec",
    "profiles/100-uniform-2-1e-1/postfiltered_neighbor_indices.ivec",
    "profiles/100-uniform-2-1e-1/prefiltered_neighbor_distances.fvec",
    "profiles/100-uniform-2-1e-1/prefiltered_neighbor_indices.ivec",
    "profiles/100/neighbor_distances.fvecs",
    "profiles/100/neighbor_indices.ivecs",
    "profiles/base/base_vectors.fvecs",
    "profiles/base/metadata_content.slab",
    "profiles/base/metadata_layout.slab",
    "profiles/base/predicates.slab",
    "profiles/base/query_vectors.fvecs",
    "profiles/base/uniform-2-1e-1/predicates.slab",
    "profiles/default/metadata_results.slab",
    "profiles/default/neighbor_distances.fvecs",
    "profiles/default/neighbor_indices.ivecs",
    "profiles/default/postfiltered_neighbor_distances.fvec",
    "profiles/default/postfiltered_neighbor_indices.ivec",
    "profiles/default/prefiltered_neighbor_distances.fvec",
    "profiles/default/prefiltered_neighbor_indices.ivec",
];

/// Write the predicated fixture into `dir` and return the dataset
/// directory — `dir` itself — to hand to
/// [`TestDataGroup::load`](crate::TestDataGroup::load).
///
/// `dir` is created when it is not there, and files already in it are
/// overwritten, so a test may call this on a directory it reuses.
pub fn predicated(dir: &Path) -> std::io::Result<PathBuf> {
    for (path, bytes) in PREDICATED_FILES {
        let to = dir.join(path);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&to, bytes)?;
    }
    Ok(dir.to_path_buf())
}
