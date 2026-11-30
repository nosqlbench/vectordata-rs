// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Built-in pipeline command implementations.
//!
//! Each command wraps an existing veks operation or provides a new Rust-native
//! implementation behind the `CommandOp` trait, extracting options from the
//! pipeline `Options` map and delegating to the underlying logic.

// Removed: barrier, cleanup_cleanfvec, import (ImportFacetOp, never registered)
pub mod catalog_generate;
pub mod vvec_index;
pub mod tag_profiles;
pub mod catalog_stats;
pub mod require;
pub mod source_window;
pub mod analyze_checkendian;
pub mod analyze_compare;
#[cfg(feature = "knnutils")]
pub mod analyze_fvecs_check_knnutils;
// `analyze_explore` (the REPL command engine) migrated to
// `vectordata::explore::repl` so the TUI lives entirely within the
// vectordata crate; the explore code was the only consumer.
pub mod analyze_predicate_forms;
pub mod analyze_predicate_summary;
pub mod analyze_find_duplicates;
pub mod analyze_codebook_recall;
pub mod analyze_find_zeros;
pub mod analyze_find;
pub mod analyze_histogram;
pub mod analyze_modeldiff;
pub mod analyze_select;
pub mod analyze_slice;
pub mod analyze_stats;
pub mod analyze_verifyknn;
pub mod analyze_verifyprofiles;
pub mod analyze_normals;
#[cfg(feature = "knnutils")]
pub mod analyze_normals_knnutils;
pub mod analyze_norms;
pub mod analyze_overlap;
pub mod analyze_zeros;
pub mod cleanup_overlap;
pub mod clean_ordinals;
pub mod compute_dedup;
pub mod compute_topics;
pub mod compute_topic_labels;
pub mod transform_enrich_metadata;
pub mod dataset_json;
pub mod compute_prefiltered_knn;
pub mod compute_postfiltered_knn;
pub mod compute_knn;
pub mod compute_knn_distances;
pub mod compute_partition_profiles;
pub mod knn_segment;
// sgemm KNN: pure-Rust `gemm` by default, the system BLAS with the
// `blas-system` feature (see `pipeline::sgemm`).
pub mod compute_knn_blas;
#[cfg(feature = "faiss")]
pub mod compute_knn_faiss;
#[cfg(feature = "faiss")]
pub mod verify_knn_faiss;
#[cfg(feature = "knnutils")]
pub mod compute_sort_knnutils;
pub mod config;
mod convert;
pub mod compute_knn_stdarch;
mod describe;
pub mod describe_dataset;
pub mod render_docs;
pub mod fetch_bulkdl;
pub mod fetch_dlhf;
pub mod fetch_s2ag;
pub mod gen_dataset;
#[cfg(feature = "embed")]
pub mod gen_embed;
pub mod gen_example_dataset;
pub mod knn_compare;
pub mod gen_derive;
pub mod gen_extract;
pub mod gen_metadata;
pub mod gen_metadata_layout;
pub mod gen_from_model;
pub mod gen_passages;
pub mod gen_predicate_keys;
pub mod inspect_filtered_knn;
pub mod inspect_knn;
pub mod inspect_partition;
pub mod gen_predicates;
pub mod gen_predicates_common;
pub mod gen_predicates_proto;
pub mod gen_predicates_stratified;
pub mod gen_predicates_uniform;
pub mod gen_predicates_wizard;
pub mod gen_simple_predicates;
pub mod gen_shuffle;
#[cfg(feature = "knnutils")]
pub mod gen_shuffle_knnutils;
pub mod gen_sketch;
pub mod gen_dataset_log_jsonl;
pub mod gen_variables_json;
pub mod gen_vectors;
pub mod info_compute;
pub mod info_file;
pub mod inspect_predicate;
pub mod json_jjq;
pub mod json_rjq;
pub mod merkle;
pub mod set_variable;
pub mod slab;
pub mod survey;
pub mod verify_alignment;
pub mod verify_consolidated;
#[cfg(feature = "knnutils")]
pub mod transform_normalize_knnutils;
#[cfg(feature = "knnutils")]
pub mod transform_remove_zeros_knnutils;
#[cfg(feature = "knnutils")]
pub mod verify_dataset_knnutils;
pub mod verify_engine_parity;
pub mod verify_knn;
pub mod verify_partitions;
pub mod verify_predicate_strata;
pub mod verify_predicates;
pub mod verify_predicates_sqlite;

use super::registry::CommandRegistry;

/// Register all built-in commands with the given registry.
///
/// Command paths follow the verb-noun convention established in SRD §1.5:
/// group names are verbs, subcommand names are nouns/noun-phrases.
pub fn register_all(registry: &mut CommandRegistry) {
    // ── analyze ──────────────────────────────────────────────────────
    registry.register("analyze check-endian", analyze_checkendian::factory);
    registry.register("analyze compare-files", analyze_compare::factory);
    #[cfg(feature = "knnutils")]
    registry.register("analyze fvecs-check-knnutils", analyze_fvecs_check_knnutils::factory);
    registry.register("analyze codebook-recall", analyze_codebook_recall::factory);
    registry.register("analyze compute-info", info_compute::factory);
    registry.register("analyze describe", describe::factory);
    registry.register("analyze describe-dataset", describe_dataset::factory);
    registry.register("generate docs-html", render_docs::factory);
    registry.register("analyze file", info_file::factory);
    registry.register("analyze find", analyze_find::factory);
    registry.register("analyze find-duplicates", analyze_find_duplicates::factory);
    registry.register("analyze find-zeros", analyze_find_zeros::factory);
    registry.register("analyze display-histogram", analyze_histogram::factory);
    registry.register("analyze model-diff", analyze_modeldiff::factory);
    registry.register("analyze explain-predicates", inspect_predicate::factory);
    registry.register("analyze predicate-forms", analyze_predicate_forms::factory);
    registry.register("analyze predicate-summary", analyze_predicate_summary::factory);
    registry.register("analyze explain-filtered-knn", inspect_filtered_knn::factory);
    registry.register("analyze explain-knn", inspect_knn::factory);
    registry.register("analyze explain-partitions", inspect_partition::factory);
    registry.register("analyze select", analyze_select::factory);
    registry.register("analyze slice", analyze_slice::factory);
    registry.register("analyze stats", analyze_stats::factory);
    registry.register("analyze survey", survey::factory);
    registry.register("analyze verify-knn", analyze_verifyknn::factory);
    registry.register("analyze verify-profiles", analyze_verifyprofiles::factory);
    registry.register("analyze measure-normals", analyze_normals::factory);
    #[cfg(feature = "knnutils")]
    registry.register("analyze check-normalization-knnutils", analyze_normals_knnutils::factory);
    registry.register("analyze display-norms", analyze_norms::factory);
    registry.register("analyze overlap", analyze_overlap::factory);
    registry.register("analyze zeros", analyze_zeros::factory);

    // ── cleanup ─────────────────────────────────────────────────────
    registry.register("cleanup overlap", cleanup_overlap::factory);

    // ── compute ──────────────────────────────────────────────────────
    registry.register("compute evaluate-predicates", gen_predicate_keys::factory);
    // E facet (pre-filter, ACORN G_K). The legacy command name
    // `compute filtered-knn` is retained as an alias so existing
    // pipeline.yaml files keep running.
    registry.register("compute prefiltered-knn", compute_prefiltered_knn::factory);
    registry.register("compute filtered-knn", compute_prefiltered_knn::factory);
    // F facet (post-filter, G ∩ R).
    registry.register("compute postfiltered-knn", compute_postfiltered_knn::factory);
    registry.register("compute knn-metal", compute_knn::factory);
    registry.register("compute knn-stdarch", compute_knn_stdarch::factory);
    registry.register("compute partition-profiles", compute_partition_profiles::factory);
    registry.register("compute knn-blas", compute_knn_blas::factory);
    // "compute knn" → metal (SimSIMD). SimSIMD's hand-tuned kernels
    // unroll their FMA accumulator chains so they hit a much higher
    // fraction of FMA peak than our pure-`std::arch` `compute
    // knn-stdarch` (which uses a single accumulator and is
    // latency-bound on a serial dep chain). On a representative
    // 100k×10k×dim=384 fixture metal hits ~1.2B dist/s vs stdarch's
    // ~0.9B; on production-shape workloads with cache-friendly
    // streams the gap is bigger. SimSIMD ships with the `simsimd`
    // crate and is unconditionally compiled in (no feature gate).
    //
    // Older builds (≤ 0.21) routed `compute knn` to metal; a recent
    // refactor briefly pointed it at stdarch and that regressed
    // throughput on existing pipelines whose `dataset.yaml` says
    // `run: compute knn`. Restoring metal as the default fixes that.
    // Users who specifically want the no-deps stdarch path can ask
    // for `compute knn-stdarch` explicitly.
    registry.register("compute knn", compute_knn::factory);
    registry.register("compute knn-distances", compute_knn_distances::factory);
    #[cfg(feature = "faiss")]
    registry.register("compute knn-faiss", compute_knn_faiss::factory);
    registry.register("compute sort", compute_dedup::factory);
    registry.register("compute topics", compute_topics::factory);
    registry.register("compute topic-labels", compute_topic_labels::factory);
    registry.register("transform enrich-metadata", transform_enrich_metadata::factory);
    #[cfg(feature = "knnutils")]
    registry.register("compute sort-knnutils", compute_sort_knnutils::factory);

    // ── download ─────────────────────────────────────────────────────
    registry.register("download bulk", fetch_bulkdl::factory);
    registry.register("download huggingface", fetch_dlhf::factory);
    registry.register("download s2ag", fetch_s2ag::factory);

    // ── generate ─────────────────────────────────────────────────────
    registry.register("generate dataset", gen_dataset::factory);
    registry.register("generate dataset-json", dataset_json::factory);
    registry.register("generate example-dataset", gen_example_dataset::factory);
    registry.register("generate derive", gen_derive::factory);
    #[cfg(feature = "embed")]
    registry.register("generate embed", gen_embed::factory);
    registry.register("generate from-model", gen_from_model::factory);
    registry.register("generate metadata", gen_metadata::factory);
    registry.register("generate metadata-layout", gen_metadata_layout::factory);
    registry.register("generate passages", gen_passages::factory);
    registry.register("generate predicates", gen_predicates::factory);
    registry.register("generate simple-predicates", gen_simple_predicates::factory);
    registry.register("generate shuffle", gen_shuffle::factory);
    #[cfg(feature = "knnutils")]
    registry.register("generate shuffle-knnutils", gen_shuffle_knnutils::factory);
    registry.register("generate sketch", gen_sketch::factory);
    registry.register("generate dataset-log-jsonl", gen_dataset_log_jsonl::factory);
    registry.register("generate variables-json", gen_variables_json::factory);
    registry.register("generate vectors", gen_vectors::factory);
    registry.register("generate vvec-index", vvec_index::factory);

    // ── merkle ───────────────────────────────────────────────────────
    registry.register("merkle compare", merkle::compare_factory);
    registry.register("merkle create", merkle::create_factory);
    registry.register("merkle diff", merkle::diff_factory);
    registry.register("merkle path", merkle::path_factory);
    registry.register("merkle spoilbits", merkle::spoilbits_factory);
    registry.register("merkle spoilchunks", merkle::spoilchunks_factory);
    registry.register("merkle summary", merkle::summary_factory);
    registry.register("merkle treeview", merkle::treeview_factory);
    registry.register("merkle verify", merkle::verify_factory);

    // ── query ────────────────────────────────────────────────────────
    registry.register("query json", json_jjq::factory);
    registry.register("query records", json_rjq::factory);

    // ── slab ─────────────────────────────────────────────────────────
    // Primary interactive surface for inspecting / manipulating slab
    // records — `slab inspect`, `slab get`, `slab analyze`, etc. Also
    // valid in pipelines (e.g. `slab import` to materialise a slab
    // from external metadata).
    registry.register("slab analyze", slab::analyze_factory);
    registry.register("slab append", slab::append_factory);
    registry.register("slab check", slab::check_factory);
    registry.register("slab explain", slab::explain_factory);
    registry.register("slab export", slab::export_factory);
    registry.register("slab get", slab::get_factory);
    registry.register("slab import", slab::import_factory);
    registry.register("slab inspect", slab::inspect_factory);
    registry.register("slab namespaces", slab::namespaces_factory);
    registry.register("slab rewrite", slab::rewrite_factory);

    // ── state ────────────────────────────────────────────────────────
    registry.register("state set", set_variable::factory);
    registry.register("state clear", set_variable::clear_factory);

    // ── transform ────────────────────────────────────────────────────
    registry.register("transform convert", convert::factory);
    registry.register("transform extract", gen_extract::extract_factory);
    registry.register("transform ordinals", clean_ordinals::factory);
    #[cfg(feature = "knnutils")]
    registry.register("transform normalize-knnutils", transform_normalize_knnutils::factory);
    #[cfg(feature = "knnutils")]
    registry.register("transform remove-zeros-knnutils", transform_remove_zeros_knnutils::factory);

    // ── verify ───────────────────────────────────────────────────────
    registry.register("verify alignment", verify_alignment::factory);
    #[cfg(feature = "knnutils")]
    registry.register("verify dataset-knnutils", verify_dataset_knnutils::factory);
    // verify knn-groundtruth: per-profile, native batch kernels (as metal)
    registry.register("verify engine-parity", verify_engine_parity::factory);
    registry.register("verify knn-groundtruth", verify_knn::factory);
    registry.register("verify predicate-results", verify_predicates::factory);
    // verify knn-consolidated: uses the sgemm scan (same as compute
    // knn-blas, on the same backend) so distances are bit-identical.
    registry.register("verify knn-consolidated", verify_consolidated::knn_consolidated_factory);
    // FAISS verify: explicit opt-in, safe-sampled to avoid BLAS ABI bug
    #[cfg(feature = "faiss")]
    registry.register("verify knn-faiss", verify_knn_faiss::factory);
    #[cfg(feature = "faiss")]
    registry.register("verify knn-faiss-consolidated", verify_knn_faiss::consolidated_factory);
    // F facet (pre-filter) verifier. Legacy `verify filtered-knn-
    // consolidated` is kept as an alias under the same factory so
    // pre-E/F-split pipelines keep working; new pipelines should use
    // `verify prefiltered-knn-consolidated`.
    registry.register("verify prefiltered-knn-consolidated", verify_consolidated::filtered_knn_consolidated_factory);
    registry.register("verify filtered-knn-consolidated",   verify_consolidated::filtered_knn_consolidated_factory);
    // E facet (post-filter) verifier — derives G ∩ R and byte-compares.
    registry.register("verify postfiltered-knn-consolidated", verify_consolidated::postfiltered_knn_consolidated_factory);
    registry.register("verify predicates-consolidated", verify_consolidated::predicates_consolidated_factory);
    registry.register("verify partition-profiles", verify_partitions::factory);
    registry.register("verify predicate-strata", verify_predicate_strata::factory);
    registry.register("verify predicates-sqlite", verify_predicates_sqlite::factory);

    // ── catalog ──────────────────────────────────────────────────────
    registry.register("catalog generate", catalog_generate::factory);
    registry.register("config tag-profiles", tag_profiles::factory);
    registry.register("catalog stats", catalog_stats::factory);

    // ── pipeline orchestration ─────────────────────────────────────
    registry.register("pipeline require", require::factory);
}
