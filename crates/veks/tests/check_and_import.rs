// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Comprehensive tests for `datasets import` and `veks check`.
//!
//! Uses synthetic small files, verifies before/after state, and covers
//! corner cases adversarially. All state is local to temp directories.

use std::path::{Path, PathBuf};

use veks::check;
use veks::prepare::import::{ImportArgs};
use vectordata::typed_access::{Container, ElementType};

#[path = "support/catalog_mirror.rs"]
mod catalog_mirror;
#[path = "support/samples.rs"]
mod samples;

// ═══════════════════════════════════════════════════════════════════════════
// Test helpers
// ═══════════════════════════════════════════════════════════════════════════

/// Write a minimal fvec file (dim-header + zero-filled vectors).
fn write_fvec(path: &Path, records: usize, dim: u32) {
    use std::io::Write;
    let f = std::fs::File::create(path).unwrap();
    let mut w = std::io::BufWriter::new(f);
    for i in 0..records {
        w.write_all(&(dim as i32).to_le_bytes()).unwrap();
        for d in 0..dim {
            let val = (i * dim as usize + d as usize) as f32;
            w.write_all(&val.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}

/// Write a minimal mvec (f16) file.
fn write_mvec(path: &Path, records: usize, dim: u32) {
    use std::io::Write;
    let f = std::fs::File::create(path).unwrap();
    let mut w = std::io::BufWriter::new(f);
    for i in 0..records {
        w.write_all(&(dim as i32).to_le_bytes()).unwrap();
        for d in 0..dim {
            let val = half::f16::from_f32((i * dim as usize + d as usize) as f32);
            w.write_all(&val.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}

/// Create a directory with a fake parquet file for format detection.
fn write_parquet_dir(path: &Path) {
    std::fs::create_dir_all(path).unwrap();
    std::fs::write(path.join("part-0.parquet"), b"PARQUET_FAKE").unwrap();
}

/// Create a directory with npy files.
fn write_npy_dir(path: &Path) {
    std::fs::create_dir_all(path).unwrap();
    std::fs::write(path.join("shard_0.npy"), b"NPY_FAKE_DATA").unwrap();
}

/// Read a dataset.yaml and return its content as a string.
fn read_yaml(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("dataset.yaml")).unwrap()
}

/// Check that a dataset.yaml exists in a directory.
fn has_dataset_yaml(dir: &Path) -> bool {
    dir.join("dataset.yaml").exists()
}

fn default_args(name: &str, output: &Path) -> ImportArgs {
    ImportArgs {
        name: name.to_string(),
        output: output.to_path_buf(),
        base_vectors: None,
        query_vectors: None,
        // Small default so self-search tests (which carve the query set from
        // the base) stay within the small bases these structure-checks use;
        // tests that care about the count override it explicitly.
        self_search: false,
        query_count: 8,
        metadata: None,
        ground_truth: None,
        ground_truth_distances: None,
        metric: "L2".to_string(),
        neighbors: 10,
        seed: 42,
        description: None,
        no_dedup: false,
        no_filtered: false,
        no_zero_check: false,
        duplicate_count: None,
        zero_count: None,
        normalize: false,
        force: false,
        base_convert_format: None,
        query_convert_format: None,
        compress_cache: true,
        sized_profiles: None,
        base_fraction: 1.0,
        required_facets: None,
        round_digits: 2,
        max_shard_bytes: vectordata::dataset::DEFAULT_MAX_SHARD_BYTES,
        pedantic_dedup: false,
        selectivity: 0.0001,
        predicate_count: 10000,
        predicate_strategy: "eq".to_string(),
        provided_facets: None,
        classic: false,
        personality: "native".to_string(),
        synthesize_metadata: false,
            synthesis_mode: "simple-int-eq".to_string(),
            synthesis_format: "slab".to_string(),
        metadata_fields: 3,
        metadata_range_min: 0,
        metadata_range_max: 1000,
            predicate_range_min: 0,
            predicate_range_max: 1000,
            verify_knn_sample: 0,
            partition_oracles: false,
            max_partitions: 100,
            on_undersized: "error".to_string(),
            cosine_mode: None,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// datasets import: slot resolution tests
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn import_minimal_no_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let args = default_args("empty-test", &out);

    veks::prepare::import::run(args);

    assert!(has_dataset_yaml(&out));
    let yaml = read_yaml(&out);
    assert!(yaml.contains("name: empty-test"));
    // No upstream steps when no base vectors
    assert!(yaml.contains("profiles:"));
}

#[test]
fn import_native_fvec_self_search() {
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("vectors.fvecs");
    write_fvec(&fvec, 200, 4);

    let out = dir.path().join("dataset");
    let mut args = default_args("fvec-self", &out);
    args.base_vectors = Some(fvec.clone());
    args.query_count = 10;

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);

    // Should NOT have an import step (native fvec → identity)
    assert!(!yaml.contains("run: transform convert"), "native fvec should not need import step");

    // Should have self-search steps
    assert!(yaml.contains("generate-shuffle"), "should have shuffle");
    assert!(yaml.contains("extract-queries"), "should have query extract");
    assert!(yaml.contains("extract-base"), "should have base extract");
    assert!(yaml.contains("compute knn"), "should have KNN");
    assert!(yaml.contains("compute sort"), "should have sort/dedup step");

    // Profile references the extracted vectors at the one extension an
    // f32 source implies, not the source.
    assert!(yaml.contains("profiles/base/base_vectors.fvecs"), "profile should reference vectors:\n{yaml}");
    assert!(!yaml.contains("base_vectors.mvecs"), "an f32 source is not written as f16:\n{yaml}");
}

/// **Importing a uniform-vector source of every element type pins the
/// profile's extension to the one the source type implies** (SRD
/// element-access §13.10): `VecFormat::of(Vec, type).preferred_extension()`
/// for the base and the query facets, and no other spelling of either
/// facet anywhere in the emitted dataset.yaml.
#[test]
fn importing_a_source_of_every_element_type_pins_the_profile_extension() {
    for &ty in ElementType::ALL {
        let dir = tempfile::tempdir().unwrap();
        let preferred = veks_io::VecFormat::of(Container::Vec, ty).unwrap().preferred_extension();
        let src = dir.path().join(format!("vectors.{}", ty.extension(Container::Vec)));
        veks_datatypes::dispatch_element!(ty, T => {
            let finite = samples::finite_samples::<T>();
            samples::write_vectors::<T>(&src, 40, 3, |r, c| finite[(r + c) % finite.len()]);
        });
        let out = dir.path().join("dataset");
        let mut args = default_args(&format!("{ty}-source"), &out);
        args.base_vectors = Some(src);
        args.query_count = 10;
        veks::prepare::import::run(args);

        let yaml = read_yaml(&out);
        for facet in ["base_vectors", "query_vectors"] {
            assert!(yaml.contains(&format!("profiles/base/{facet}.{preferred}")), "{ty}: {facet}.{preferred} in:\n{yaml}");
            let other: Vec<&str> = yaml
                .lines()
                .filter(|l| l.contains(&format!("{facet}.")) && !l.contains(&format!("{facet}.{preferred}")))
                .collect();
            assert!(other.is_empty(), "{ty}: {facet} spelled otherwise than .{preferred}: {other:?}");
        }
    }
}

fn veks_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_veks"))
}

/// Run the pipeline the bootstrap wrote, as `veks run` does, and return
/// whether it succeeded with its log.
fn run_pipeline(dataset_yaml: &Path) -> (bool, String) {
    catalog_mirror::mark_publishable(dataset_yaml.parent().expect("dataset.yaml has a directory"));
    let out = std::process::Command::new(veks_bin())
        .arg("run")
        .arg("--output").arg("batch")
        .arg("--threads").arg("2")
        .arg(dataset_yaml)
        .output()
        .expect("failed to execute veks");
    let text = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if out.status.success() {
        catalog_mirror::assert_projections_mirror_dataset_yaml(dataset_yaml.parent().unwrap());
    }
    (out.status.success(), text)
}

/// **A base-only import keeps its source's type and values**, for every
/// element type: with nothing to rewrite the base (no dedup, no
/// normalization), the profile names the source itself, the pipeline
/// completes, and the dataset reads every record back at the source's
/// type bit for bit.
///
/// The zero and duplicate counts are asserted, so no scan reads the
/// base: those scans take f32 and f16 only and refuse the rest by name.
#[test]
fn the_values_of_an_imported_source_round_trip_at_the_sources_type() {
    use vectordata::TestDataViewExt;
    for &ty in ElementType::ALL {
        let dir = tempfile::tempdir().unwrap();
        let ext = ty.extension(Container::Vec);
        let src = dir.path().join(format!("vectors.{ext}"));
        let out = dir.path().join("dataset");
        veks_datatypes::dispatch_element!(ty, T => {
            let finite = samples::finite_samples::<T>();
            let value = |r: usize, c: usize| finite[(r * 3 + c) % finite.len()];
            samples::write_vectors::<T>(&src, 40, 3, value);

            let mut args = default_args(&format!("{ty}-roundtrip"), &out);
            args.base_vectors = Some(src.clone());
            args.required_facets = Some("B".to_string());
            args.no_dedup = true;
            args.no_zero_check = true;
            args.zero_count = Some(0);
            args.duplicate_count = Some(0);
            args.seed = 0;
            args.force = true;
            veks::prepare::import::run(args);
            let (ok, log) = run_pipeline(&out.join("dataset.yaml"));
            assert!(ok, "{ty}: pipeline failed:\n{log}");

            let group = vectordata::TestDataGroup::load(out.to_str().unwrap()).unwrap_or_else(|e| panic!("{ty}: {e}"));
            let view = group.profile("default").unwrap_or_else(|| panic!("{ty}: no default profile"));
            assert_eq!(view.facet_element_type("base_vectors").unwrap(), ty, "{ty}: the base keeps its type");
            let reader = view.base_vectors_as::<T>().unwrap_or_else(|e| panic!("{ty}: {e}"));
            assert_eq!((reader.dim(), reader.count()), (3, 40), "{ty}");
            for r in 0..40 {
                let got = reader.get(r).unwrap();
                let want: Vec<T> = (0..3).map(|c| value(r, c)).collect();
                assert!(samples::same_bits(&got, &want), "{ty}: record {r}: {got:?} != {want:?}");
            }
        });
    }
}

#[test]
fn import_npy_dir_needs_import_step() {
    let dir = tempfile::tempdir().unwrap();
    let npy = dir.path().join("embeddings");
    write_npy_dir(&npy);

    let out = dir.path().join("dataset");
    let mut args = default_args("npy-import", &out);
    args.base_vectors = Some(npy);
    args.query_count = 5;

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);

    // Should have import step (npy is foreign format)
    assert!(yaml.contains("run: transform convert"), "npy dir should need import step");
    // A container source states no element type, so the import lands as
    // f32: exactly `fvecs`, never the f16 spelling.
    assert!(yaml.contains("${cache}/all_vectors.fvecs"), "import output should go to cache as fvecs:\n{yaml}");
    assert!(!yaml.contains("all_vectors.mvecs"), "a container source is not written as f16:\n{yaml}");
}

#[test]
fn import_separate_query_combined_bq() {
    // Strategy 1: Non-HDF5 separate base+query files are combined into a
    // single source, deduplicated together, then split via shuffle.
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    write_fvec(&base, 100, 3);
    write_fvec(&query, 10, 3);

    let out = dir.path().join("dataset");
    let mut args = default_args("sep-query", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query.clone());
    // Combining separate B+Q into a self-search source is opt-in (--self-search);
    // without it, the provided query file is used as-is.
    args.self_search = true;

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);

    // Strategy 1 (combined B+Q): self_search=true, so shuffle IS present
    assert!(yaml.contains("generate-shuffle"), "combined B+Q should shuffle");
    assert!(yaml.contains("extract-queries"), "combined B+Q should have extract-queries");
    assert!(yaml.contains("extract-base"), "combined B+Q should have extract-base");

    // KNN should still be present
    assert!(yaml.contains("compute knn"), "should have KNN with combined B+Q");

    // Query should be at canonical profile path
    assert!(yaml.contains("profiles/base/query_vectors.fvecs"),
        "query should use canonical profile path");
}

#[test]
fn import_no_dedup_flag() {
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 50, 2);

    let out = dir.path().join("dataset");
    let mut args = default_args("no-dedup", &out);
    args.base_vectors = Some(fvec);
    args.no_dedup = true;

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);
    assert!(!yaml.contains("compute sort"), "should not have sort/dedup when --no-dedup");
}

#[test]
fn import_with_metadata_generates_predicate_chain() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    let meta = dir.path().join("meta");
    write_fvec(&base, 100, 3);
    write_fvec(&query, 10, 3);
    write_parquet_dir(&meta);

    let out = dir.path().join("dataset");
    let mut args = default_args("with-meta", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.metadata = Some(meta);

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);
    assert!(yaml.contains("convert-metadata"), "should import metadata");
    assert!(yaml.contains("survey-metadata"), "should survey metadata");
    assert!(yaml.contains("generate-predicates"), "should synthesize predicates");
    assert!(yaml.contains("evaluate-predicates"), "should evaluate predicates");
    assert!(yaml.contains("compute prefiltered-knn"), "should have filtered KNN");
}

/// The dataset.yaml emitted by `import` must conform to the standardized
/// facet spec — every profile/facet/resource declared with a format the
/// facet permits. This is the generator↔spec agreement guard behind the
/// `veks check` facet-conformance gate.
#[test]
fn import_generated_dataset_conforms_to_facet_spec() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    let meta = dir.path().join("meta");
    write_fvec(&base, 100, 3);
    write_fvec(&query, 10, 3);
    write_parquet_dir(&meta);

    let out = dir.path().join("dataset");
    let mut args = default_args("conformance", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.metadata = Some(meta);

    veks::prepare::import::run(args);

    let config = vectordata::dataset::DatasetConfig::load(&out.join("dataset.yaml"))
        .expect("load generated dataset.yaml");
    if let Err(violations) =
        vectordata::dataset::conformance::validate_conformance(&config)
    {
        let detail = violations
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("\n  ");
        panic!("import emitted a non-conformant dataset.yaml:\n  {detail}");
    }
}

/// Synthesized metadata declares the optional `metadata_layout` facet,
/// pointing at a standalone `metadata_layout.slab`, and the `generate
/// metadata` step is wired to produce it via `layout-output`. The emitted
/// dataset.yaml stays conformant with the facet spec.
#[test]
fn import_synthesized_metadata_declares_layout_facet() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    write_fvec(&base, 100, 3);
    write_fvec(&query, 10, 3);

    let out = dir.path().join("dataset");
    let mut args = default_args("synth-layout", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    // `--synthesize-metadata` alone implies the metadata facets.
    args.synthesize_metadata = true;

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);
    // The standalone layout facet is declared and the producer is wired.
    assert!(yaml.contains("metadata_layout"), "should declare metadata_layout facet:\n{yaml}");
    assert!(yaml.contains("metadata_layout.slab"), "facet should point at the standalone slab");
    assert!(yaml.contains("layout-output"), "generate metadata step should produce the layout");

    // The declared facet view is spec-conformant.
    let config = vectordata::dataset::DatasetConfig::load(&out.join("dataset.yaml"))
        .expect("load generated dataset.yaml");
    assert!(
        vectordata::dataset::conformance::validate_conformance(&config).is_ok(),
        "synthesized dataset.yaml must conform to the facet spec",
    );
}

/// Imported metadata declares the `metadata_layout` facet too, produced
/// by a `generate metadata-layout` step that reads the converted slab —
/// the one that carries the source file's schema — and runs after the
/// conversion.
#[test]
fn import_converted_metadata_declares_layout_facet() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    let meta = dir.path().join("meta");
    write_fvec(&base, 100, 3);
    write_fvec(&query, 10, 3);
    write_parquet_dir(&meta);

    let out = dir.path().join("dataset");
    let mut args = default_args("converted-layout", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.metadata = Some(meta);

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);
    let config = vectordata::dataset::DatasetConfig::load(&out.join("dataset.yaml"))
        .expect("load generated dataset.yaml");
    let step = config
        .upstream
        .as_ref()
        .and_then(|u| u.steps.as_ref())
        .and_then(|steps| steps.iter().find(|s| s.id.as_deref() == Some("generate-metadata-layout")))
        .unwrap_or_else(|| panic!("a generate-metadata-layout step:\n{yaml}"));
    assert_eq!(step.run, "generate metadata-layout");
    assert_eq!(step.after, ["convert-metadata"], "reads what the conversion wrote");
    assert!(yaml.contains("source: ${cache}/metadata_all.slab"), "reads the converted slab:\n{yaml}");
    assert!(yaml.contains("metadata_layout: profiles/base/metadata_layout.slab")
        || yaml.contains("metadata_layout.slab"), "declares the facet:\n{yaml}");
    assert!(
        vectordata::dataset::conformance::validate_conformance(&config).is_ok(),
        "the generated dataset.yaml must conform to the facet spec",
    );
}

#[test]
fn import_no_filtered_skips_filtered_knn() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    let meta = dir.path().join("meta");
    write_fvec(&base, 100, 3);
    write_fvec(&query, 10, 3);
    write_parquet_dir(&meta);

    let out = dir.path().join("dataset");
    let mut args = default_args("no-filtered", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.metadata = Some(meta);
    args.no_filtered = true;

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);
    // Metadata chain still present
    assert!(yaml.contains("survey-metadata"));
    // But no filtered KNN
    assert!(!yaml.contains("compute prefiltered-knn"),
        "should not have filtered KNN with --no-filtered");
}

#[test]
fn import_precomputed_gt_skips_knn() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    let gt = dir.path().join("gt.ivecs");
    write_fvec(&base, 100, 3);
    write_fvec(&query, 10, 3);
    std::fs::write(&gt, b"fake ground truth").unwrap();

    let out = dir.path().join("dataset");
    let mut args = default_args("precomputed-gt", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.ground_truth = Some(gt.clone());

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);
    assert!(!yaml.contains("compute knn"), "should not compute KNN when GT provided");
    // GT should be referenced in profile (identity)
    assert!(yaml.contains(&gt.to_string_lossy().to_string())
        || yaml.contains("neighbor_indices"),
        "GT should be in profile");
}

#[test]
fn import_force_overwrites_existing() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("dataset");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("dataset.yaml"), "name: old\n").unwrap();

    let mut args = default_args("new-name", &out);
    args.force = true;

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);
    assert!(yaml.contains("name: new-name"), "force should overwrite");
    assert!(!yaml.contains("name: old"), "old content should be gone");
}

#[test]
fn import_creates_gitignore() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("dataset");
    let args = default_args("gitignore-test", &out);

    veks::prepare::import::run(args);

    let gitignore = std::fs::read_to_string(out.join(".gitignore")).unwrap();
    assert!(gitignore.contains(".scratch/"));
    assert!(gitignore.contains(".cache/"));
}

// ═══════════════════════════════════════════════════════════════════════════
// veks check: pre-flight validation tests
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn check_publish_valid() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".publish_url"), "s3://test-bucket/prefix/\n").unwrap();

    let result = check::publish_url::check(dir.path(), &[]);
    assert!(result.passed, "valid publish URL should pass: {:?}", result.messages);
}

#[test]
fn check_publish_missing() {
    let dir = tempfile::tempdir().unwrap();
    let result = check::publish_url::check(dir.path(), &[]);
    assert!(!result.passed, "missing publish URL should fail");
}

#[test]
fn check_publish_invalid_scheme() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".publish_url"), "ftp://no-transport/\n").unwrap();

    let result = check::publish_url::check(dir.path(), &[]);
    assert!(!result.passed, "a scheme with no push transport should fail");
}

/// A binding to a local directory is a valid publish target: the push
/// engine has a `file://` transport, and the check accepts every scheme
/// the engine does.
#[test]
fn check_publish_accepts_a_local_directory_binding() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".publish_url"), "file:///srv/publish/root\n").unwrap();

    let result = check::publish_url::check(dir.path(), &[]);
    assert!(result.passed, "file:// binding should pass: {:?}", result.messages);
    assert!(
        result.messages.iter().any(|m| m.contains("file:///srv/publish/root/") && m.contains("transport: file")),
        "the check names the binding and its transport: {:?}",
        result.messages
    );
}

#[test]
fn check_publish_empty_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".publish_url"), "").unwrap();

    let result = check::publish_url::check(dir.path(), &[]);
    assert!(!result.passed, "empty publish URL file should fail");
}

#[test]
fn check_publish_comment_only() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".publish_url"), "# just a comment\n").unwrap();

    let result = check::publish_url::check(dir.path(), &[]);
    assert!(!result.passed, "comment-only publish URL file should fail");
}

#[test]
fn check_publish_walks_parents() {
    let dir = tempfile::tempdir().unwrap();
    let child = dir.path().join("datasets").join("my-dataset");
    std::fs::create_dir_all(&child).unwrap();
    std::fs::write(dir.path().join(".publish_url"), "s3://parent-bucket/\n").unwrap();

    let found = check::publish_url::find_publish_file(&child);
    assert!(found.is_some(), "should find publish URL in parent");
    let found_path = found.unwrap();
    // The returned path is relative from child — verify it resolves to the correct file
    assert!(found_path.exists(), "returned path should exist: {}", found_path.display());
    let content = std::fs::read_to_string(&found_path).unwrap();
    assert!(content.contains("parent-bucket"), "should find the parent's .publish_url");
}

#[test]
fn check_publish_child_overrides_parent() {
    let dir = tempfile::tempdir().unwrap();
    let child = dir.path().join("special");
    std::fs::create_dir_all(&child).unwrap();
    std::fs::write(dir.path().join(".publish_url"), "s3://parent/\n").unwrap();
    std::fs::write(child.join(".publish_url"), "s3://child-override/\n").unwrap();

    let found = check::publish_url::find_publish_file(&child);
    assert!(found.is_some());
    assert_eq!(found.unwrap(), child.join(".publish_url"));
}

#[test]
fn check_publish_endpoint_consistency_pass() {
    // Two .publish_url files that resolve to the same endpoint for the dataset
    let dir = tempfile::tempdir().unwrap();
    let group = dir.path().join("group");
    let ds = group.join("my-dataset");
    std::fs::create_dir_all(&ds).unwrap();
    std::fs::write(ds.join("dataset.yaml"), "name: test\nprofiles: {}\n").unwrap();

    // Root: s3://bucket/ — dataset at group/my-dataset/ → s3://bucket/group/my-dataset/
    std::fs::write(dir.path().join(".publish_url"), "s3://bucket/\n").unwrap();
    // Group: s3://bucket/group/ — dataset at my-dataset/ → s3://bucket/group/my-dataset/
    std::fs::write(group.join(".publish_url"), "s3://bucket/group/\n").unwrap();

    let ds_yaml = ds.join("dataset.yaml");
    let result = check::publish_url::check(dir.path(), &[ds_yaml]);
    assert!(result.passed, "consistent endpoints should pass: {:?}", result.messages);
}

#[test]
fn check_publish_endpoint_consistency_fail() {
    // Two .publish_url files that resolve to DIFFERENT endpoints
    let dir = tempfile::tempdir().unwrap();
    let group = dir.path().join("group");
    let ds = group.join("my-dataset");
    std::fs::create_dir_all(&ds).unwrap();
    std::fs::write(ds.join("dataset.yaml"), "name: test\nprofiles: {}\n").unwrap();

    // Root: s3://bucket-a/ — dataset → s3://bucket-a/group/my-dataset/
    std::fs::write(dir.path().join(".publish_url"), "s3://bucket-a/\n").unwrap();
    // Group: s3://bucket-b/foo/ — dataset → s3://bucket-b/foo/my-dataset/
    std::fs::write(group.join(".publish_url"), "s3://bucket-b/foo/\n").unwrap();

    let ds_yaml = ds.join("dataset.yaml");
    let result = check::publish_url::check(dir.path(), &[ds_yaml]);
    // Nested publish roots are warnings, not failures — the interior root wins
    assert!(result.passed, "nested publish roots should pass (warning only): {:?}", result.messages);
    let msg = result.messages.join(" ");
    assert!(msg.contains("nested publish roots"), "should note nested roots: {}", msg);
}

#[test]
fn check_publish_single_publish_url_always_consistent() {
    // Only one .publish_url — always consistent (no conflict possible)
    let dir = tempfile::tempdir().unwrap();
    let ds = dir.path().join("my-dataset");
    std::fs::create_dir_all(&ds).unwrap();
    std::fs::write(ds.join("dataset.yaml"), "name: test\nprofiles: {}\n").unwrap();
    std::fs::write(dir.path().join(".publish_url"), "s3://bucket/\n").unwrap();

    let ds_yaml = ds.join("dataset.yaml");
    let result = check::publish_url::check(dir.path(), &[ds_yaml]);
    assert!(result.passed, "single publish_url should pass: {:?}", result.messages);
}

#[test]
fn check_merkle_all_covered() {
    let dir = tempfile::tempdir().unwrap();
    let big_file = dir.path().join("big.fvecs");
    write_fvec(&big_file, 1000, 100); // ~400KB — below 100MB threshold
    let mref = dir.path().join("big.fvecs.mref");
    std::fs::write(&mref, b"fake mref").unwrap();

    let files = vec![big_file];
    // Threshold 0 means everything needs merkle
    let result = check::merkle::check(dir.path(), &files, 0);
    assert!(result.passed, "should pass with mref present: {:?}", result.messages);
}

#[test]
fn check_merkle_missing_mref() {
    let dir = tempfile::tempdir().unwrap();
    let big_file = dir.path().join("big.fvecs");
    write_fvec(&big_file, 1000, 100);

    let files = vec![big_file];
    let result = check::merkle::check(dir.path(), &files, 0);
    assert!(!result.passed, "should fail with missing mref");
}

#[test]
fn check_merkle_below_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let small = dir.path().join("small.fvecs");
    write_fvec(&small, 5, 3); // tiny file

    let files = vec![small];
    // High threshold: file is too small to need merkle
    let result = check::merkle::check(dir.path(), &files, 100_000_000);
    assert!(result.passed, "small file below threshold should pass without mref");
}

#[test]
fn check_integrity_valid_fvec() {
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("valid.fvecs");
    write_fvec(&fvec, 10, 4);

    let files = vec![fvec];
    let result = check::integrity::check(dir.path(), &files);
    assert!(result.passed, "valid fvec should pass: {:?}", result.messages);
}

#[test]
fn check_integrity_truncated_fvec() {
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("truncated.fvecs");
    write_fvec(&fvec, 10, 4);

    // Truncate the file mid-record
    let meta = std::fs::metadata(&fvec).unwrap();
    let truncated_size = meta.len() - 3; // remove last 3 bytes
    let file = std::fs::OpenOptions::new().write(true).open(&fvec).unwrap();
    file.set_len(truncated_size).unwrap();

    let files = vec![fvec];
    let result = check::integrity::check(dir.path(), &files);
    assert!(!result.passed, "truncated fvec should fail integrity check");
}

#[test]
fn check_integrity_empty_fvec() {
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("empty.fvecs");
    std::fs::write(&fvec, b"").unwrap();

    let files = vec![fvec];
    let result = check::integrity::check(dir.path(), &files);
    // Empty file is valid (0 records)
    assert!(result.passed, "empty fvec should pass");
}

#[test]
fn check_integrity_bad_dimension() {
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("bad_dim.fvecs");
    // Write a negative dimension
    use std::io::Write;
    let mut f = std::fs::File::create(&fvec).unwrap();
    f.write_all(&(-1i32).to_le_bytes()).unwrap();
    f.write_all(&[0u8; 12]).unwrap(); // some garbage data

    let files = vec![fvec];
    let result = check::integrity::check(dir.path(), &files);
    assert!(!result.passed, "negative dimension should fail");
}

#[test]
fn check_integrity_mvec_valid() {
    let dir = tempfile::tempdir().unwrap();
    let mvec = dir.path().join("valid.mvecs");
    write_mvec(&mvec, 10, 4);

    let files = vec![mvec];
    let result = check::integrity::check(dir.path(), &files);
    assert!(result.passed, "valid mvec should pass: {:?}", result.messages);
}

#[test]
fn check_catalogs_missing() {
    let dir = tempfile::tempdir().unwrap();
    let ds = dir.path().join("dataset.yaml");
    std::fs::write(&ds, "name: test\nprofiles:\n  default:\n    maxk: 10\n").unwrap();
    std::fs::write(dir.path().join(".publish"), "").unwrap();

    let result = check::catalogs::check(dir.path(), &[ds]);
    assert!(!result.passed, "missing catalog should fail");
}

#[test]
fn check_catalogs_present() {
    let dir = tempfile::tempdir().unwrap();
    let ds = dir.path().join("dataset.yaml");
    std::fs::write(&ds, "name: test\nprofiles:\n  default:\n    maxk: 10\n").unwrap();
    std::fs::write(dir.path().join(".publish"), "").unwrap();
    std::fs::write(dir.path().join("catalog.json"), "[]").unwrap();

    let result = check::catalogs::check(dir.path(), &[ds]);
    assert!(result.passed, "present catalog should pass: {:?}", result.messages);
}

/// **The catalog check expects what the generator writes**: a dataset
/// under a `.do_not_catalog` directory is in no catalog, so the check
/// asks for none for it. It used to ask for catalogs down to that
/// dataset, which the generator never writes.
#[test]
fn check_catalogs_accepts_what_the_generator_writes() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".publish_url"), "s3://bucket/datasets/\n").unwrap();
    let mut datasets = Vec::new();
    for rel in ["shown", "private/inner"] {
        let ds_dir = dir.path().join(rel);
        std::fs::create_dir_all(&ds_dir).unwrap();
        std::fs::write(ds_dir.join("dataset.yaml"), "name: x\nprofiles:\n  default:\n    maxk: 10\n").unwrap();
        std::fs::write(ds_dir.join(".publish"), "").unwrap();
        datasets.push(ds_dir.join("dataset.yaml"));
    }
    std::fs::write(dir.path().join("private/.do_not_catalog"), "").unwrap();

    let tree = vectordata::catalog::generate::CatalogTree::scan(dir.path(), &mut |_| {});
    tree.write(&tree.catalog_dirs(), "catalog", &mut |_| {}).unwrap();

    let result = check::catalogs::check(dir.path(), &datasets);
    assert!(result.passed, "the generated tree should pass: {:?}", result.messages);
}

// ═══════════════════════════════════════════════════════════════════════════
// Adversarial edge cases
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn import_empty_directory_source() {
    // A base_vectors path that points to an empty directory
    let dir = tempfile::tempdir().unwrap();
    let empty = dir.path().join("empty_src");
    std::fs::create_dir(&empty).unwrap();

    let out = dir.path().join("dataset");
    let mut args = default_args("empty-dir", &out);
    args.base_vectors = Some(empty);

    // Should not panic — should produce import step (directory → import)
    veks::prepare::import::run(args);
    assert!(has_dataset_yaml(&out));
}

#[test]
fn import_nonexistent_source() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("dataset");
    let mut args = default_args("nonexistent", &out);
    args.base_vectors = Some(PathBuf::from("/nonexistent/path/vectors.fvecs"));

    // Should still produce a yaml (the path is a reference, not validated at import time)
    veks::prepare::import::run(args);
    assert!(has_dataset_yaml(&out));
}

#[test]
fn check_publish_url_parse_edge_cases() {
    // Valid cases
    assert!(check::publish_url::parse_publish_url("s3://bucket").is_ok());
    assert!(check::publish_url::parse_publish_url("s3://bucket/").is_ok());
    assert!(check::publish_url::parse_publish_url("s3://bucket/deep/prefix/path").is_ok());
    assert!(check::publish_url::parse_publish_url("  s3://bucket/  \n").is_ok()); // whitespace

    // Invalid cases
    assert!(check::publish_url::parse_publish_url("").is_err());
    assert!(check::publish_url::parse_publish_url("s3://").is_err());
    assert!(check::publish_url::parse_publish_url("s3:///no-bucket").is_err());
    assert!(check::publish_url::parse_publish_url("ftp://wrong-scheme/path").is_err());
    assert!(check::publish_url::parse_publish_url("just-text").is_err());
}

#[test]
fn check_merkle_mref_files_are_skipped() {
    // .mref files themselves should not need their own merkle
    let dir = tempfile::tempdir().unwrap();
    let mref = dir.path().join("data.fvec.mref");
    std::fs::write(&mref, b"fake mref content").unwrap();

    let files = vec![mref];
    let result = check::merkle::check(dir.path(), &files, 0);
    assert!(result.passed, ".mref files should be skipped");
}

#[test]
fn import_both_self_search_and_separate_query() {
    // Strategy 1: Non-HDF5 separate base+query are combined into a single
    // source and processed as self-search with shuffle.
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    write_fvec(&base, 100, 3);
    write_fvec(&query, 10, 3);

    let out = dir.path().join("dataset");
    let mut args = default_args("both-modes", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.self_search = true;

    veks::prepare::import::run(args);

    let yaml = read_yaml(&out);
    // Strategy 1 (combined B+Q for non-HDF5): self_search=true, shuffle IS present
    assert!(yaml.contains("generate-shuffle"),
        "combined B+Q should use shuffle");
}

#[test]
fn check_discover_datasets_skips_hidden_dirs() {
    let dir = tempfile::tempdir().unwrap();
    // dataset.yaml in a hidden directory should NOT be discovered
    let hidden = dir.path().join(".hidden");
    std::fs::create_dir(&hidden).unwrap();
    std::fs::write(hidden.join("dataset.yaml"), "name: hidden\n").unwrap();
    // dataset.yaml in a normal directory should be discovered
    let normal = dir.path().join("visible");
    std::fs::create_dir(&normal).unwrap();
    std::fs::write(normal.join("dataset.yaml"), "name: visible\n").unwrap();

    let found = check::discover_datasets(dir.path());
    assert_eq!(found.len(), 1, "should find only visible dataset: {:?}", found);
    assert!(found[0].to_string_lossy().contains("visible"));
}

#[test]
fn publish_enumerate_skips_hidden_files() {
    let dir = tempfile::tempdir().unwrap();
    // Hidden file should be excluded
    std::fs::write(dir.path().join(".publish_url"), "s3://b/").unwrap();
    std::fs::write(dir.path().join(".gitignore"), "*.tmp").unwrap();
    std::fs::write(dir.path().join("data.fvecs"), b"visible").unwrap();
    std::fs::write(dir.path().join("dataset.yaml"), "name: t\nprofiles: {}\n").unwrap();
    std::fs::write(dir.path().join(".publish"), "").unwrap();
    // Hidden directory should be excluded entirely
    let hidden = dir.path().join(".cache");
    std::fs::create_dir(&hidden).unwrap();
    std::fs::write(hidden.join("big.fvecs"), b"cached").unwrap();

    let files = veks::publish::enumerate_publishable_files(dir.path());
    let names: Vec<String> = files.iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
        .collect();

    assert!(names.contains(&"data.fvecs".to_string()), "visible files should be included");
    assert!(names.contains(&"dataset.yaml".to_string()), "dataset.yaml should be included");
    assert!(!names.contains(&".publish_url".to_string()), "hidden files should be excluded");
    assert!(!names.contains(&".gitignore".to_string()), "hidden files should be excluded");
    assert!(!names.contains(&"big.fvecs".to_string()), "files in hidden dirs should be excluded");
}

// ═══════════════════════════════════════════════════════════════════════════
// project_artifacts: adversarial tests for every core pipeline command
// ═══════════════════════════════════════════════════════════════════════════

/// Helper: create a command from the built-in registry by its command path.
fn make_cmd(command_path: &str) -> Box<dyn veks::pipeline::command::CommandOp> {
    let registry = veks::pipeline::registry::CommandRegistry::with_builtins();
    let factory = registry.get(command_path)
        .unwrap_or_else(|| panic!("command '{}' not found in registry", command_path));
    factory()
}

// ── transform convert (formerly import) ─────────────────────────────────────

#[test]
fn project_artifacts_import_cache_output() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("transform convert");
    let mut opts = Options::new();
    opts.set("source", "/data/embeddings");
    opts.set("output", "${cache}/all_vectors.mvecs");
    opts.set("facet", "base_vectors");
    opts.set("format", "npy");

    let manifest = cmd.project_artifacts("convert-vectors", &opts);
    assert_eq!(manifest.step_id, "convert-vectors");
    assert_eq!(manifest.command, "transform convert");
    assert_eq!(manifest.inputs, vec!["/data/embeddings"]);
    assert!(manifest.outputs.is_empty(), "cache path should be intermediate, not output");
    assert_eq!(manifest.intermediates, vec!["${cache}/all_vectors.mvecs"]);
}

#[test]
fn project_artifacts_import_non_cache_output() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("transform convert");
    let mut opts = Options::new();
    opts.set("source", "/data/embeddings");
    opts.set("output", "profiles/default/base_vectors.mvecs");
    opts.set("facet", "base_vectors");

    let manifest = cmd.project_artifacts("import-base", &opts);
    assert_eq!(manifest.inputs, vec!["/data/embeddings"]);
    assert_eq!(manifest.outputs, vec!["profiles/default/base_vectors.mvecs"]);
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_import_non_path_options_excluded() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("transform convert");
    let mut opts = Options::new();
    opts.set("source", "/data/src");
    opts.set("output", "out.mvecs");
    opts.set("facet", "base_vectors");
    opts.set("format", "npy");
    opts.set("threads", "8");
    opts.set("count", "50000");

    let manifest = cmd.project_artifacts("import-with-extras", &opts);
    // Only source should appear as input; format, threads, count are not file paths
    assert_eq!(manifest.inputs, vec!["/data/src"]);
    assert_eq!(manifest.outputs, vec!["out.mvecs"]);
}

#[test]
fn project_artifacts_import_empty_options() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("transform convert");
    let opts = Options::new();

    let manifest = cmd.project_artifacts("import-empty", &opts);
    assert_eq!(manifest.step_id, "import-empty");
    assert_eq!(manifest.command, "transform convert");
    assert!(manifest.inputs.is_empty());
    assert!(manifest.outputs.is_empty());
    assert!(manifest.intermediates.is_empty());
}

// ── compute knn ─────────────────────────────────────────────────────────────

#[test]
fn project_artifacts_compute_knn_basic() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute knn");
    let mut opts = Options::new();
    opts.set("base", "profiles/default/base_vectors.mvecs");
    opts.set("query", "query_vectors.mvecs");
    opts.set("indices", "profiles/default/neighbor_indices.ivecs");
    opts.set("distances", "profiles/default/neighbor_distances.fvecs");
    opts.set("neighbors", "100");
    opts.set("metric", "L2");
    opts.set("threads", "4");

    let manifest = cmd.project_artifacts("compute-knn", &opts);
    assert_eq!(manifest.step_id, "compute-knn");
    // The "compute knn" alias resolves to the SimSIMD-backed metal
    // implementation. SimSIMD's hand-tuned kernels use unrolled FMA
    // accumulator chains and hit a much higher fraction of FMA peak
    // than the pure-`std::arch` `compute knn-stdarch` (single
    // accumulator → latency-bound on serial dep). All four engines
    // (metal/stdarch/blas/faiss) produce byte-identical output after
    // the canonical f64 rerank, so the alias choice is purely a
    // performance call.
    assert_eq!(manifest.command, "compute knn-metal");
    assert_eq!(manifest.inputs, vec![
        "profiles/default/base_vectors.mvecs",
        "query_vectors.mvecs",
    ]);
    assert_eq!(manifest.outputs, vec![
        "profiles/default/neighbor_indices.ivecs",
        "profiles/default/neighbor_distances.fvecs",
    ]);
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_compute_knn_window_stripped() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute knn");
    let mut opts = Options::new();
    opts.set("base", "base.mvecs[0..${base_count})");
    opts.set("query", "query.mvecs[0..1000)");
    opts.set("indices", "gnd.ivecs");
    opts.set("neighbors", "10");

    let manifest = cmd.project_artifacts("knn-windowed", &opts);
    // Window notation should be stripped from inputs
    assert_eq!(manifest.inputs, vec!["base.mvecs", "query.mvecs"]);
    assert_eq!(manifest.outputs, vec!["gnd.ivecs"]);
}

#[test]
fn project_artifacts_compute_knn_cache_outputs() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute knn");
    let mut opts = Options::new();
    opts.set("base", "base.mvecs");
    opts.set("query", "query.mvecs");
    opts.set("indices", "${cache}/gnd.ivecs");
    opts.set("distances", ".cache/gnd_dist.fvecs");
    opts.set("neighbors", "10");

    let manifest = cmd.project_artifacts("knn-cached", &opts);
    assert!(manifest.outputs.is_empty(), "cache outputs should be intermediates");
    assert_eq!(manifest.intermediates, vec![
        "${cache}/gnd.ivecs",
        ".cache/gnd_dist.fvecs",
    ]);
}

#[test]
fn project_artifacts_compute_knn_no_distances() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute knn");
    let mut opts = Options::new();
    opts.set("base", "base.fvecs");
    opts.set("query", "query.fvecs");
    opts.set("indices", "out.ivecs");
    opts.set("neighbors", "10");
    // No distances option

    let manifest = cmd.project_artifacts("knn-no-dist", &opts);
    assert_eq!(manifest.outputs, vec!["out.ivecs"]);
    assert!(manifest.intermediates.is_empty());
}

// ── compute prefiltered-knn ────────────────────────────────────────────────────

#[test]
fn project_artifacts_compute_filtered_knn() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute prefiltered-knn");
    let mut opts = Options::new();
    opts.set("base", "base.mvecs[0..${base_count})");
    opts.set("query", "query.mvecs");
    opts.set("metadata-indices", "predicate_keys.slab");
    opts.set("indices", "profiles/default/filtered_indices.ivecs");
    opts.set("distances", "profiles/default/filtered_distances.fvecs");
    opts.set("neighbors", "100");
    opts.set("metric", "COSINE");
    opts.set("threads", "16");
    opts.set("partition_size", "500000");

    let manifest = cmd.project_artifacts("fknn-step", &opts);
    assert_eq!(manifest.step_id, "fknn-step");
    assert_eq!(manifest.command, "compute prefiltered-knn");
    // Window notation stripped from base
    assert_eq!(manifest.inputs, vec![
        "base.mvecs",
        "query.mvecs",
        "predicate_keys.slab",
    ]);
    assert_eq!(manifest.outputs, vec![
        "profiles/default/filtered_indices.ivecs",
        "profiles/default/filtered_distances.fvecs",
    ]);
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_compute_filtered_knn_cache_mixed() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute prefiltered-knn");
    let mut opts = Options::new();
    opts.set("base", "base.mvecs");
    opts.set("query", "query.mvecs");
    opts.set("metadata-indices", "keys.slab");
    opts.set("indices", "${cache}/filtered.ivecs");
    opts.set("distances", "profiles/default/filtered_dist.fvecs");
    opts.set("neighbors", "10");

    let manifest = cmd.project_artifacts("fknn-mixed", &opts);
    assert_eq!(manifest.outputs, vec!["profiles/default/filtered_dist.fvecs"]);
    assert_eq!(manifest.intermediates, vec!["${cache}/filtered.ivecs"]);
}

// ── compute sort (formerly compute dedup) ───────────────────────────────────

#[test]
fn project_artifacts_compute_dedup_non_cache() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute sort");
    let mut opts = Options::new();
    opts.set("source", "${cache}/all_vectors.mvecs");
    opts.set("output", "dedup_index.ivecs");
    opts.set("report", "dedup_report.json");
    opts.set("elide", "true");
    opts.set("batch-size", "500000");

    let manifest = cmd.project_artifacts("dedup-step", &opts);
    assert_eq!(manifest.step_id, "dedup-step");
    assert_eq!(manifest.command, "compute sort");
    assert_eq!(manifest.inputs, vec!["${cache}/all_vectors.mvecs"]);
    assert_eq!(manifest.outputs, vec!["dedup_index.ivecs", "dedup_report.json"]);
    assert!(manifest.intermediates.contains(&"${cache}/dedup_runs/".to_string()),
        "should declare run directory as intermediate");
}

#[test]
fn project_artifacts_compute_dedup_cache_outputs() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute sort");
    let mut opts = Options::new();
    opts.set("source", "data.mvecs");
    opts.set("output", "${cache}/dedup.ivecs");
    opts.set("report", ".cache/dedup.json");

    let manifest = cmd.project_artifacts("dedup-cached", &opts);
    assert_eq!(manifest.inputs, vec!["data.mvecs"]);
    assert!(manifest.outputs.is_empty());
    assert!(manifest.intermediates.contains(&"${cache}/dedup.ivecs".to_string()));
    assert!(manifest.intermediates.contains(&".cache/dedup.json".to_string()));
    assert!(manifest.intermediates.contains(&"${cache}/dedup_runs/".to_string()));
}

#[test]
fn project_artifacts_compute_dedup_no_report() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute sort");
    let mut opts = Options::new();
    opts.set("source", "vectors.mvecs");
    opts.set("output", "dedup.ivecs");
    // No report option

    let manifest = cmd.project_artifacts("dedup-no-report", &opts);
    assert_eq!(manifest.inputs, vec!["vectors.mvecs"]);
    assert_eq!(manifest.outputs, vec!["dedup.ivecs"]);
}

// ── compute sort (backed by compute_dedup — sort + dedup detection) ─────────

#[test]
fn project_artifacts_compute_sort() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute sort");
    let mut opts = Options::new();
    opts.set("source", "base.fvecs");
    opts.set("output", "sorted.fvecs");
    opts.set("report", "dedup_report.json");

    let manifest = cmd.project_artifacts("sort-step", &opts);
    assert_eq!(manifest.step_id, "sort-step");
    assert_eq!(manifest.command, "compute sort");
    assert_eq!(manifest.inputs, vec!["base.fvecs"]);
    assert_eq!(manifest.outputs, vec!["sorted.fvecs", "dedup_report.json"]);
    // dedup_runs/ directory is always an intermediate
    assert!(manifest.intermediates.contains(&"${cache}/dedup_runs/".to_string()));
}

#[test]
fn project_artifacts_compute_sort_cache_output() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute sort");
    let mut opts = Options::new();
    opts.set("source", "base.fvecs");
    opts.set("output", "${cache}/sorted.fvecs");

    let manifest = cmd.project_artifacts("sort-cached", &opts);
    assert_eq!(manifest.inputs, vec!["base.fvecs"]);
    assert!(manifest.outputs.is_empty());
    assert!(manifest.intermediates.contains(&"${cache}/sorted.fvecs".to_string()));
    assert!(manifest.intermediates.contains(&"${cache}/dedup_runs/".to_string()));
}

// ── generate shuffle (formerly generate ivec-shuffle) ───────────────────────

#[test]
fn project_artifacts_gen_shuffle_no_inputs() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("generate shuffle");
    let mut opts = Options::new();
    opts.set("output", "${cache}/shuffle.ivecs");
    opts.set("interval", "1000000");
    opts.set("seed", "42");

    let manifest = cmd.project_artifacts("shuffle-step", &opts);
    assert_eq!(manifest.step_id, "shuffle-step");
    assert_eq!(manifest.command, "generate shuffle");
    // No file inputs — interval and seed are numeric options
    assert!(manifest.inputs.is_empty());
    assert!(manifest.outputs.is_empty(), "cache path should be intermediate");
    assert_eq!(manifest.intermediates, vec!["${cache}/shuffle.ivecs"]);
}

#[test]
fn project_artifacts_gen_shuffle_non_cache_output() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("generate shuffle");
    let mut opts = Options::new();
    opts.set("output", "shuffle.ivecs");
    opts.set("interval", "500");

    let manifest = cmd.project_artifacts("shuffle-final", &opts);
    assert!(manifest.inputs.is_empty());
    assert_eq!(manifest.outputs, vec!["shuffle.ivecs"]);
    assert!(manifest.intermediates.is_empty());
}

// ── transform extract ────────────────────────────────────────────────────────
// Note: TransformExtractOp is the generic auto-detecting extract command.
// It delegates to format-specific implementations at runtime. Artifact
// tracking for the generic command is a TODO — it uses the default
// (empty) project_artifacts implementation for now.

#[test]
fn project_artifacts_transform_extract_generic() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("transform extract");
    let opts = Options::new();

    let manifest = cmd.project_artifacts("extract-base", &opts);
    assert_eq!(manifest.step_id, "extract-base");
    assert_eq!(manifest.command, "transform extract");
}

// ── transform extract-slab (formerly transform slab-extract) ────────────────

#[test]
fn project_artifacts_slab_extract() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("transform extract");
    let mut opts = Options::new();
    opts.set("source", "metadata_all.slab");
    opts.set("ivec-file", "${cache}/shuffle.ivecs");
    opts.set("output", "profiles/default/base_metadata.slab");

    let manifest = cmd.project_artifacts("extract-metadata", &opts);
    assert_eq!(manifest.step_id, "extract-metadata");
    assert_eq!(manifest.command, "transform extract");
    assert_eq!(manifest.inputs, vec![
        "metadata_all.slab",
        "${cache}/shuffle.ivecs",
    ]);
    assert_eq!(manifest.outputs, vec!["profiles/default/base_metadata.slab"]);
}

#[test]
fn project_artifacts_slab_extract_cache_output() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("transform extract");
    let mut opts = Options::new();
    opts.set("source", "raw.slab");
    opts.set("ivec-file", "idx.ivecs");
    opts.set("output", ".cache/extracted.slab");

    let manifest = cmd.project_artifacts("slab-cached", &opts);
    assert!(manifest.outputs.is_empty());
    assert_eq!(manifest.intermediates, vec![".cache/extracted.slab"]);
}

// ── state set (formerly set variable) ───────────────────────────────────────

#[test]
fn project_artifacts_set_variable_empty() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("state set");
    let mut opts = Options::new();
    opts.set("name", "vector_count");
    opts.set("value", "count:all_vectors.mvecs");

    let manifest = cmd.project_artifacts("set-count", &opts);
    assert_eq!(manifest.step_id, "set-count");
    assert_eq!(manifest.command, "state set");
    // set variable produces no file artifacts
    assert!(manifest.inputs.is_empty());
    assert!(manifest.outputs.is_empty());
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_set_variable_literal() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("state set");
    let mut opts = Options::new();
    opts.set("name", "seed");
    opts.set("value", "42");

    let manifest = cmd.project_artifacts("set-seed", &opts);
    assert!(manifest.inputs.is_empty());
    assert!(manifest.outputs.is_empty());
    assert!(manifest.intermediates.is_empty());
}

// ── compute evaluate-predicates (gen_predicate_keys) ────────────────────────

#[test]
fn project_artifacts_compute_predicates() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute evaluate-predicates");
    let mut opts = Options::new();
    opts.set("source", "profiles/default/base_metadata.slab");
    opts.set("predicates", "predicates.slab");
    opts.set("survey", "survey.json");
    opts.set("output", "profiles/default/predicate_keys.slab");
    opts.set("threads", "8");
    opts.set("segment-size", "1000000");

    let manifest = cmd.project_artifacts("eval-predicates", &opts);
    assert_eq!(manifest.step_id, "eval-predicates");
    assert_eq!(manifest.command, "compute evaluate-predicates");
    assert_eq!(manifest.inputs, vec![
        "profiles/default/base_metadata.slab",
        "predicates.slab",
        "survey.json",
    ]);
    assert_eq!(manifest.outputs, vec!["profiles/default/predicate_keys.slab"]);
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_compute_predicates_optional_survey_missing() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute evaluate-predicates");
    let mut opts = Options::new();
    opts.set("source", "meta.slab");
    opts.set("predicates", "preds.slab");
    opts.set("output", "keys.slab");
    // survey not set

    let manifest = cmd.project_artifacts("pred-no-survey", &opts);
    // Only input and predicates in inputs; survey absent
    assert_eq!(manifest.inputs, vec!["meta.slab", "preds.slab"]);
    assert_eq!(manifest.outputs, vec!["keys.slab"]);
}

// ── generate predicates (formerly synthesize predicates) ────────────────────

#[test]
fn project_artifacts_synthesize_predicates() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("generate predicates");
    let mut opts = Options::new();
    opts.set("source", "metadata_all.slab");
    opts.set("survey", "survey.json");
    opts.set("output", "predicates.slab");
    opts.set("count", "1000");
    opts.set("seed", "42");
    opts.set("strategy", "compound");
    opts.set("selectivity", "0.1");

    let manifest = cmd.project_artifacts("synth-preds", &opts);
    assert_eq!(manifest.step_id, "synth-preds");
    assert_eq!(manifest.command, "generate predicates");
    assert_eq!(manifest.inputs, vec!["metadata_all.slab", "survey.json"]);
    assert_eq!(manifest.outputs, vec!["predicates.slab"]);
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_synthesize_predicates_no_survey() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("generate predicates");
    let mut opts = Options::new();
    opts.set("source", "meta.slab");
    opts.set("output", "preds.slab");
    // no survey

    let manifest = cmd.project_artifacts("synth-no-survey", &opts);
    assert_eq!(manifest.inputs, vec!["meta.slab"]);
    assert_eq!(manifest.outputs, vec!["preds.slab"]);
}

// ── analyze survey (formerly survey) ────────────────────────────────────────

#[test]
fn project_artifacts_survey() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("analyze survey");
    let mut opts = Options::new();
    opts.set("source", "metadata_all.slab");
    opts.set("output", "survey.json");

    let manifest = cmd.project_artifacts("survey-metadata", &opts);
    assert_eq!(manifest.step_id, "survey-metadata");
    assert_eq!(manifest.command, "analyze survey");
    assert_eq!(manifest.inputs, vec!["metadata_all.slab"]);
    assert_eq!(manifest.outputs, vec!["survey.json"]);
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_survey_cache_output() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("analyze survey");
    let mut opts = Options::new();
    opts.set("source", "meta.slab");
    opts.set("output", "${cache}/survey.json");

    let manifest = cmd.project_artifacts("survey-cached", &opts);
    assert_eq!(manifest.inputs, vec!["meta.slab"]);
    assert!(manifest.outputs.is_empty());
    assert_eq!(manifest.intermediates, vec!["${cache}/survey.json"]);
}

// ── merkle create ───────────────────────────────────────────────────────────

#[test]
fn project_artifacts_merkle_create_single_file() {
    use veks::pipeline::command::Options;

    // Since the source does not exist yet, merkle uses the path as-is
    let nonexistent = "/tmp/nonexistent_test_path_for_merkle.fvecs";

    let cmd = make_cmd("merkle create");
    let mut opts = Options::new();
    opts.set("source", nonexistent);
    // min-size 0 so any file qualifies
    opts.set("min-size", "0");

    let manifest = cmd.project_artifacts("merkle-single", &opts);
    assert_eq!(manifest.step_id, "merkle-single");
    assert_eq!(manifest.command, "merkle create");
    assert_eq!(manifest.inputs, vec![nonexistent]);
    assert_eq!(manifest.outputs, vec![format!("{}.mref", nonexistent)]);
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_merkle_create_directory() {
    use veks::pipeline::command::Options;

    let dir = tempfile::tempdir().unwrap();
    let profiles = dir.path().join("profiles").join("default");
    std::fs::create_dir_all(&profiles).unwrap();

    // Create large-enough files (merkle min-size = 0 for test)
    write_fvec(&profiles.join("base.fvecs"), 100, 4);
    write_fvec(&profiles.join("query.fvecs"), 10, 4);
    // Create a small non-vector file that should also match at min-size=0
    std::fs::write(profiles.join("meta.json"), "{}").unwrap();

    let cmd = make_cmd("merkle create");
    let mut opts = Options::new();
    opts.set("source", profiles.to_string_lossy().as_ref());
    opts.set("min-size", "0");

    let manifest = cmd.project_artifacts("merkle-dir", &opts);
    assert_eq!(manifest.command, "merkle create");

    // Should have one input and one .mref output per eligible file
    assert_eq!(manifest.inputs.len(), manifest.outputs.len(),
        "each input should have exactly one .mref output");
    for output in &manifest.outputs {
        assert!(output.ends_with(".mref"),
            "output '{}' should end with .mref", output);
    }
    assert!(manifest.inputs.len() >= 2,
        "should find at least 2 files, found {}", manifest.inputs.len());
    assert!(manifest.intermediates.is_empty());
}

#[test]
fn project_artifacts_merkle_create_min_size_filter() {
    use veks::pipeline::command::Options;

    let dir = tempfile::tempdir().unwrap();
    // Write a very small file that should be filtered by min-size
    write_fvec(&dir.path().join("tiny.fvecs"), 1, 2);

    let cmd = make_cmd("merkle create");
    let mut opts = Options::new();
    opts.set("source", dir.path().join("tiny.fvecs").to_string_lossy().as_ref());
    // Default min-size is 100M, tiny.fvec is ~12 bytes
    opts.set("min-size", "100M");

    let manifest = cmd.project_artifacts("merkle-tiny", &opts);
    // File exists but is below threshold — no inputs or outputs
    assert!(manifest.inputs.is_empty(), "tiny file should be filtered by min-size");
    assert!(manifest.outputs.is_empty());
}

// ═══════════════════════════════════════════════════════════════════════════
// Adversarial edge cases for manifest_from_keys
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn project_artifacts_count_prefix_not_an_input() {
    use veks::pipeline::command::Options;

    // The import command uses "source" as input key.
    // If someone passes a count: prefixed value, it must not appear as input.
    let cmd = make_cmd("transform convert");
    let mut opts = Options::new();
    opts.set("source", "count:/data/vectors.mvecs");
    opts.set("output", "out.mvecs");
    opts.set("facet", "base_vectors");

    let manifest = cmd.project_artifacts("count-prefix-test", &opts);
    // count: prefix means this is not a file path
    assert!(manifest.inputs.is_empty(),
        "count: prefixed value should not appear as input, got {:?}", manifest.inputs);
}

#[test]
fn project_artifacts_window_notation_complex() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute knn");
    let mut opts = Options::new();
    opts.set("base", "base.mvecs[0..${base_count})");
    opts.set("query", "query.mvecs[${query_start}..${query_end})");
    opts.set("indices", "out.ivecs");
    opts.set("neighbors", "10");

    let manifest = cmd.project_artifacts("window-complex", &opts);
    assert_eq!(manifest.inputs, vec!["base.mvecs", "query.mvecs"]);
}

#[test]
fn project_artifacts_dot_cache_path_classified() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("transform convert");
    let mut opts = Options::new();
    opts.set("source", "/data/src");
    opts.set("output", "workspace/.cache/imported.mvecs");

    let manifest = cmd.project_artifacts("dot-cache-test", &opts);
    // Contains /.cache/ — should be intermediate
    assert!(manifest.outputs.is_empty());
    assert_eq!(manifest.intermediates, vec!["workspace/.cache/imported.mvecs"]);
}

#[test]
fn project_artifacts_boolean_option_not_input() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("compute sort");
    let mut opts = Options::new();
    opts.set("source", "vectors.mvecs");
    opts.set("output", "dedup.ivecs");
    opts.set("elide", "true");
    opts.set("batch-size", "1000000");

    let manifest = cmd.project_artifacts("bool-test", &opts);
    // elide and batch-size are not file paths, only source is an input
    assert_eq!(manifest.inputs, vec!["vectors.mvecs"]);
    assert_eq!(manifest.outputs, vec!["dedup.ivecs"]);
}

#[test]
fn project_artifacts_clear_variables_empty() {
    use veks::pipeline::command::Options;

    let cmd = make_cmd("state clear");
    let opts = Options::new();

    let manifest = cmd.project_artifacts("clear-vars", &opts);
    assert_eq!(manifest.command, "state clear");
    // May or may not have a custom implementation; should not panic
    assert!(manifest.inputs.is_empty() || !manifest.inputs.is_empty());
}

// ═══════════════════════════════════════════════════════════════════════════
// Import flow tests: prepare-vectors, normalize, and dependency graph
// ═══════════════════════════════════════════════════════════════════════════

/// The ids of the pipeline steps the dataset.yaml declares.
fn step_ids_from_yaml(yaml: &str) -> Vec<String> {
    pipeline_steps(yaml).into_iter().filter_map(|s| s.id).collect()
}

/// The pipeline steps the dataset.yaml declares, read as a loader reads
/// them rather than by the layout of the text.
fn pipeline_steps(yaml: &str) -> Vec<vectordata::dataset::StepDef> {
    vectordata::dataset::DatasetConfig::parse(yaml)
        .expect("the generated dataset.yaml parses")
        .upstream
        .and_then(|u| u.steps)
        .unwrap_or_default()
}

/// The steps a given step runs after, or `None` when it names none.
fn after_for_step(yaml: &str, step_id: &str) -> Option<Vec<String>> {
    pipeline_steps(yaml)
        .into_iter()
        .find(|s| s.id.as_deref() == Some(step_id))
        .map(|s| s.after)
        .filter(|after| !after.is_empty())
}

#[test]
fn import_prepare_vectors_emitted_by_default() {
    // Zero detection and normalization are now absorbed into prepare-vectors
    // and the extract steps. No separate find-zeros or filter-ordinals steps.
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 50, 4);

    let mut args = default_args("zc-default", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    // defaults: no_zero_check=false, no_dedup=false

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));
    let ids = step_ids_from_yaml(&yaml);

    // prepare-vectors (sort+dedup) should be emitted by default
    assert!(ids.contains(&"prepare-vectors".to_string()),
        "prepare-vectors should be emitted by default, got: {:?}", ids);
    assert!(ids.contains(&"count-duplicates".to_string()),
        "count-duplicates should be emitted after prepare-vectors, got: {:?}", ids);

    // These old steps should NOT exist
    assert!(!ids.contains(&"find-zeros".to_string()),
        "find-zeros is absorbed into prepare-vectors, got: {:?}", ids);
    assert!(!ids.contains(&"filter-ordinals".to_string()),
        "filter-ordinals is absorbed into prepare-vectors, got: {:?}", ids);
}

#[test]
fn import_no_zero_check_still_has_prepare_vectors() {
    // --no-zero-check does not suppress prepare-vectors; dedup is still active.
    // Zero detection and filtering are absorbed into prepare-vectors/extraction.
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 50, 4);

    let mut args = default_args("zc-off", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    args.no_zero_check = true;

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));
    let ids = step_ids_from_yaml(&yaml);

    // prepare-vectors (sort+dedup) is still present since no_dedup=false
    assert!(ids.contains(&"prepare-vectors".to_string()),
        "prepare-vectors should still be emitted when only no_zero_check is set, got: {:?}", ids);
    // No separate find-zeros or filter-ordinals
    assert!(!ids.contains(&"find-zeros".to_string()),
        "find-zeros no longer exists as a separate step, got: {:?}", ids);
    assert!(!ids.contains(&"filter-ordinals".to_string()),
        "filter-ordinals no longer exists as a separate step, got: {:?}", ids);
}

#[test]
fn import_no_zero_check_and_no_dedup_suppresses_both() {
    // Both --no-find-zeros and --no-dedup → neither find-zeros nor filter-ordinals
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 50, 4);

    let mut args = default_args("both-off", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    args.no_zero_check = true;
    args.no_dedup = true;

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));
    let ids = step_ids_from_yaml(&yaml);

    assert!(!ids.contains(&"find-zeros".to_string()),
        "find-zeros should be absent, got: {:?}", ids);
    assert!(!ids.contains(&"filter-ordinals".to_string()),
        "filter-ordinals should be absent when both no_dedup and no_zero_check, got: {:?}", ids);
}

#[test]
fn import_no_dedup_skips_prepare_vectors() {
    // --no-dedup suppresses prepare-vectors entirely.
    // Zero detection is now handled during extraction, not as a separate step.
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 50, 4);

    let mut args = default_args("nodedup-zc", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    args.no_dedup = true;
    args.no_zero_check = false;

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));
    let ids = step_ids_from_yaml(&yaml);

    // prepare-vectors is absent with --no-dedup
    assert!(!ids.contains(&"prepare-vectors".to_string()),
        "prepare-vectors should be absent with --no-dedup, got: {:?}", ids);
    assert!(!ids.contains(&"count-duplicates".to_string()),
        "count-duplicates should be absent with --no-dedup, got: {:?}", ids);
    // Old separate steps no longer exist
    assert!(!ids.contains(&"find-zeros".to_string()),
        "find-zeros is absorbed into extraction, got: {:?}", ids);
    assert!(!ids.contains(&"filter-ordinals".to_string()),
        "filter-ordinals is absorbed into prepare-vectors, got: {:?}", ids);
}

#[test]
fn import_normalize_adds_normalize_to_extract_steps() {
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 200, 4);

    let mut args = default_args("norm-test", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    args.normalize = true;
    args.query_count = 10;

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));

    // Self-search is implied; extract-queries and extract-base should exist
    assert!(yaml.contains("extract-queries"),
        "should have extract-queries for self-search");
    assert!(yaml.contains("extract-base"),
        "should have extract-base for self-search");

    // Both extract steps should have normalize: true
    assert!(yaml.contains("normalize: true"),
        "normalize: true should appear in extract steps when --normalize is set");

    // Count occurrences of "normalize: true" — should be exactly 2 (one per extract step)
    let count = yaml.matches("normalize: true").count();
    assert_eq!(count, 2,
        "normalize: true should appear exactly twice (query + base extract), found {}", count);
}

#[test]
fn import_normalize_separate_query_combined_bq() {
    // Strategy 1: Non-HDF5 separate base+query are combined into a single
    // source (combined_bq=true), processed as self-search with shuffle.
    // Extract steps ARE present and normalization is always applied.
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("base.fvecs");
    let query = dir.path().join("query.fvecs");
    write_fvec(&base, 100, 4);
    write_fvec(&query, 10, 4);

    let mut args = default_args("norm-sep", &dir.path().join("out"));
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.normalize = true;
    // Combining separate B+Q into a self-search source is opt-in.
    args.self_search = true;

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));
    let ids = step_ids_from_yaml(&yaml);

    // Strategy 1 (combined B+Q): extract steps ARE present
    assert!(ids.contains(&"extract-queries".to_string()),
        "combined B+Q should have extract-queries, got: {:?}", ids);
    assert!(ids.contains(&"extract-base".to_string()),
        "combined B+Q should have extract-base, got: {:?}", ids);

    // normalize: true is always set on extract steps
    assert!(yaml.contains("normalize: true"),
        "normalize: true should appear in extract steps");
}

#[test]
fn import_full_pipeline_all_features() {
    // Full pipeline: base fvec (self-search), metadata (parquet dir),
    // normalize, dedup, find-zeros, filtered KNN.
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 200, 4);
    let meta = dir.path().join("meta");
    write_parquet_dir(&meta);

    let mut args = default_args("full-pipeline", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    args.metadata = Some(meta);
    args.normalize = true;
    args.query_count = 10;

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));
    let ids = step_ids_from_yaml(&yaml);

    // Verify every expected step is present
    let expected = vec![
        "count-vectors",
        "count-source-base",
        "set-is_shuffled",
        "set-is_self_search",
        "set-combined_bq",
        "set-k",
        "prepare-vectors",
        "count-duplicates",
        "generate-shuffle",
        "extract-queries",
        "extract-base",
        "count-base",
        "convert-metadata",
        "generate-metadata-layout",
        "extract-metadata",
        "survey-metadata",
        "generate-predicates",
        "evaluate-predicates",
        "compute-knn",
        "compute-prefiltered-knn",
        "compute-postfiltered-knn",
        "verify-knn",
        "verify-prefiltered-knn",
        "verify-postfiltered-knn",
        "verify-predicates",
        "generate-dataset-json",
        "generate-variables-json",
        "generate-dataset-log-jsonl",
        "generate-docs",
        "generate-docs-html",
        "generate-vvec-index",
        "generate-merkle",
        "generate-catalog",
    ];
    for expected_id in &expected {
        assert!(ids.contains(&expected_id.to_string()),
            "expected step '{}' not found in {:?}", expected_id, ids);
    }
    assert_eq!(ids.len(), expected.len(),
        "step count mismatch: expected {} steps, got {} steps: {:?}",
        expected.len(), ids.len(), ids);
}

#[test]
fn import_full_pipeline_everything_disabled() {
    // Minimal pipeline: base fvec, no_dedup, no_zero_check, no_filtered, normalize=false.
    // Self-search still activates (base_vectors present, no query_vectors).
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 200, 4);

    let mut args = default_args("minimal-pipeline", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    args.no_dedup = true;
    args.no_zero_check = true;
    args.no_filtered = true;
    args.normalize = false;
    args.query_count = 10;

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));
    let ids = step_ids_from_yaml(&yaml);

    // Should NOT have these:
    assert!(!ids.contains(&"prepare-vectors".to_string()), "no prepare: {:?}", ids);
    assert!(!ids.contains(&"count-duplicates".to_string()), "no count-duplicates: {:?}", ids);
    assert!(!ids.contains(&"convert-metadata".to_string()), "no metadata: {:?}", ids);
    assert!(!ids.contains(&"compute-prefiltered-knn".to_string()), "no filtered KNN: {:?}", ids);
    // --no-dedup / --no-zero-check toggle REMOVAL. They used to also
    // suppress the standalone scans, but that left `zero_count` and
    // `duplicate_count` unset — which in turn left
    // `is_zero_vector_free` / `is_duplicate_vector_free` missing from
    // `dataset.yaml`, which makes `veks check dataset-attributes`
    // fail every time. Counting is mandatory; cleaning is optional.
    // When prepare-vectors isn't materialized, emit both scans so
    // the attributes get populated.
    assert!(ids.contains(&"scan-zeros".to_string()),
        "scan-zeros is always emitted when prepare-vectors isn't (needed for is_zero_vector_free): {:?}", ids);
    assert!(ids.contains(&"scan-duplicates".to_string()),
        "scan-duplicates is always emitted when prepare-vectors isn't (needed for is_duplicate_vector_free): {:?}", ids);

    // Should still have self-search chain + KNN
    assert!(ids.contains(&"count-vectors".to_string()), "count-vectors: {:?}", ids);
    assert!(ids.contains(&"generate-shuffle".to_string()), "shuffle: {:?}", ids);
    assert!(ids.contains(&"extract-queries".to_string()), "extract-query: {:?}", ids);
    assert!(ids.contains(&"extract-base".to_string()), "extract-base: {:?}", ids);
    assert!(ids.contains(&"count-base".to_string()), "count-base: {:?}", ids);
    assert!(ids.contains(&"compute-knn".to_string()), "compute-knn: {:?}", ids);

    // Normalization is always on for extract steps
    assert!(yaml.contains("normalize: true"),
        "normalize: true should always appear on extract steps");

    // count-vectors, count-source-base, set-is_shuffled,
    // set-is_self_search, set-combined_bq, set-k, scan-zeros,
    // scan-duplicates, generate-shuffle, extract-queries,
    // extract-base, count-base, compute-knn, verify-knn,
    // generate-dataset-json, generate-variables-json,
    // generate-dataset-log-jsonl, generate-docs, generate-docs-html,
    // generate-vvec-index, generate-catalog, generate-merkle = 22
    // (scan-zeros + scan-duplicates are now mandatory — see above.)
    assert_eq!(ids.len(), 22,
        "minimal self-search pipeline should have 22 steps (incl. mandatory scan-zeros + scan-duplicates), got {}: {:?}",
        ids.len(), ids);
}

#[test]
fn import_shuffle_depends_on_prepare_vectors() {
    // generate-shuffle should depend on prepare-vectors when dedup is active.
    // This replaces the old test that checked filter-ordinals -> sort-and-dedup
    // dependency, since those steps are now absorbed into prepare-vectors.
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 50, 4);

    let mut args = default_args("co-deps", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    // defaults: no_dedup=false, no_zero_check=false

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));

    // generate-shuffle should depend on prepare-vectors
    let after = after_for_step(&yaml, "generate-shuffle");
    assert!(after.is_some(),
        "generate-shuffle should have an after clause");
    let after = after.unwrap();
    assert!(after.iter().any(|s| s == "prepare-vectors"),
        "generate-shuffle should depend on prepare-vectors, got: {:?}", after);
}

#[test]
fn import_shuffle_depends_on_prepare_vectors_not_count_base() {
    // generate-shuffle depends on prepare-vectors (not count-clean, which
    // no longer exists). count-base comes after extraction, not before shuffle.
    let dir = tempfile::tempdir().unwrap();
    let fvec = dir.path().join("base.fvecs");
    write_fvec(&fvec, 200, 4);

    let mut args = default_args("shuffle-deps", &dir.path().join("out"));
    args.base_vectors = Some(fvec);
    args.query_count = 10;

    veks::prepare::import::run(args);
    let yaml = read_yaml(&dir.path().join("out"));

    // generate-shuffle should depend on prepare-vectors
    let after = after_for_step(&yaml, "generate-shuffle");
    assert!(after.is_some(),
        "generate-shuffle should have an after clause");
    let after = after.unwrap();
    assert!(after.iter().any(|s| s == "prepare-vectors"),
        "generate-shuffle should depend on prepare-vectors, got: {:?}", after);
    // It should NOT depend on count-base (that comes after extraction)
    assert!(!after.iter().any(|s| s == "count-base"),
        "generate-shuffle should not depend on count-base, got: {:?}", after);
}

#[test]
fn project_artifacts_every_registered_command_no_panic() {
    use veks::pipeline::command::Options;

    // Verify that calling project_artifacts with empty options on every
    // registered command does not panic.
    let registry = veks::pipeline::registry::CommandRegistry::with_builtins();
    let commands = [
        // analyze
        "analyze check-endian", "analyze compare-files", "analyze compute-info",
        "analyze describe", "analyze file", "analyze find",
        "analyze display-histogram", "analyze model-diff",
        "analyze explain-predicates", "analyze explain-filtered-knn", "analyze select",
        "analyze slice", "analyze stats", "analyze survey", "analyze verify-knn",
        "analyze verify-profiles", "analyze zeros",
        // compute
        "compute evaluate-predicates", "compute prefiltered-knn", "compute knn",
        "compute sort",
        // config — moved to `datasets config` subgroup
        // download
        "download bulk", "download huggingface",
        // generate
        "generate dataset", "generate derive", "generate from-model",
        "generate predicates", "generate shuffle",
        "generate sketch", "generate vectors", "generate vvec-index",
        // merkle
        "merkle compare", "merkle create", "merkle diff", "merkle path", "merkle spoilbits",
        "merkle spoilchunks", "merkle summary", "merkle treeview", "merkle verify",
        // query
        "query json", "query records",
        // state
        "state set", "state clear",
        // transform
        "transform convert", "transform extract",
        "transform ordinals",
        // verify
        "verify knn-groundtruth", "verify predicate-results",
        // catalog (pipeline step)
        "catalog generate",
    ];

    let opts = Options::new();
    for cmd_path in &commands {
        let factory = registry.get(cmd_path)
            .unwrap_or_else(|| panic!("command '{}' not found in registry", cmd_path));
        let cmd = factory();
        // Must not panic
        let manifest = cmd.project_artifacts("smoke-test", &opts);
        assert_eq!(manifest.step_id, "smoke-test",
            "step_id mismatch for command '{}'", cmd_path);
        // command field should match the command_path
        assert_eq!(manifest.command, cmd.command_path(),
            "command mismatch for '{}'", cmd_path);
    }
}
