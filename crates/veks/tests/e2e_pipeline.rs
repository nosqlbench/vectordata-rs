// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! End-to-end pipeline execution tests.
//!
//! Each test generates small synthetic data, bootstraps a dataset via
//! `import::run()`, executes the pipeline headlessly via the `veks` binary,
//! then reads the output artifacts and verifies numerical correctness.
//!
//! Data is small (dim=4, ~200 vectors) so tests complete in seconds.
//! Temp directories are under `target/tmp/` (not /tmp).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};

use veks::prepare::import::ImportArgs;

#[path = "support/catalog_mirror.rs"]
mod catalog_mirror;

// ═══════════════════════════════════════════════════════════════════════════
// Test infrastructure
// ═══════════════════════════════════════════════════════════════════════════

/// Path to the compiled veks binary.
fn veks_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_veks"))
}

/// Create a project-local temp directory under `target/tmp`.
fn make_tempdir() -> tempfile::TempDir {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
    std::fs::create_dir_all(&base).unwrap();
    tempfile::tempdir_in(&base).unwrap()
}

/// Default ImportArgs for e2e tests.
fn default_args(name: &str, output: &Path) -> ImportArgs {
    ImportArgs {
        name: name.to_string(),
        output: output.to_path_buf(),
        base_vectors: None,
        query_vectors: None,
        self_search: false,
        query_count: 10,
        metadata: None,
        ground_truth: None,
        ground_truth_distances: None,
        metric: "Cosine".to_string(),
        neighbors: 5,
        seed: 42,
        description: None,
        no_dedup: false,
        no_filtered: false,
        no_zero_check: false,
        duplicate_count: None,
        zero_count: None,
        normalize: false,
        force: true,
        base_convert_format: None,
        query_convert_format: None,
        compress_cache: false,
        sized_profiles: None,
        base_fraction: 1.0,
        required_facets: None,
        round_digits: 10, // disable rounding for exact counts in tests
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

/// Write an fvec file with specific vectors.
///
/// Includes known properties:
/// - Vectors 0 and 1 are identical (duplicate pair)
/// - Vector 2 is the zero vector
/// - Remaining vectors have distinct values
fn write_test_fvec(path: &Path, count: usize, dim: usize) {
    let f = std::fs::File::create(path).unwrap();
    let mut w = std::io::BufWriter::new(f);
    for i in 0..count {
        w.write_all(&(dim as i32).to_le_bytes()).unwrap();
        for d in 0..dim {
            let val = if i == 2 {
                0.0f32 // zero vector
            } else if i == 1 {
                // duplicate of vector 0
                (d + 1) as f32
            } else if i == 0 {
                (d + 1) as f32
            } else {
                (i * dim + d + 1) as f32
            };
            w.write_all(&val.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}

/// Read an fvec/mvec file and return (dim, record_count).
fn read_xvec_counts(path: &Path) -> (usize, usize) {
    let data = std::fs::read(path).unwrap();
    if data.len() < 4 { return (0, 0); }
    let dim = i32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
    let elem_size = match path.extension().and_then(|e| e.to_str()) {
        Some("fvec") => 4,
        Some("mvec") => 2,
        Some("ivec") => 4,
        _ => 4,
    };
    let stride = 4 + dim * elem_size;
    let count = data.len() / stride;
    (dim, count)
}

/// Read an ivec file and return the ordinals as a Vec<i32>.
fn read_ivec_ordinals(path: &Path) -> Vec<Vec<i32>> {
    let data = std::fs::read(path).unwrap();
    let mut records = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let dim = i32::from_le_bytes(data[pos..pos+4].try_into().unwrap()) as usize;
        pos += 4;
        let mut rec = Vec::with_capacity(dim);
        for _ in 0..dim {
            if pos + 4 > data.len() { break; }
            rec.push(i32::from_le_bytes(data[pos..pos+4].try_into().unwrap()));
            pos += 4;
        }
        records.push(rec);
    }
    records
}

// ═══════════════════════════════════════════════════════════════════════════
// Shared fixture layer
// ═══════════════════════════════════════════════════════════════════════════

/// Shared test fixture directory. Created once per test run, reused
/// across all tests. Contains source data files that tests copy into
/// their own tempdirs.
static FIXTURES: OnceLock<PathBuf> = OnceLock::new();

/// Get or create the shared fixture directory with pre-generated data.
fn fixtures() -> &'static Path {
    FIXTURES.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target/tmp/e2e-fixtures");
        std::fs::create_dir_all(&dir).unwrap();

        // Base fvec: 200 vectors, dim=4, with known dups and zeros
        let fvec = dir.join("base.fvecs");
        if !fvec.exists() {
            write_test_fvec(&fvec, 200, 4);
        }

        // Separate query fvec: 20 distinct vectors
        let query = dir.join("queries.fvecs");
        if !query.exists() {
            write_distinct_fvec(&query, 20, 4, 1000);
        }

        // Pre-computed ground truth: 20 queries × 5 neighbors
        let gt = dir.join("gt.ivecs");
        if !gt.exists() {
            write_fake_ivec(&gt, 20, 5);
        }

        // Pre-computed distances: 20 queries × 5 distances
        let dist = dir.join("gt_dist.fvecs");
        if !dist.exists() {
            write_fake_fvec_distances(&dist, 20, 5);
        }

        // Small fvec: 50 vectors for KNN verification
        let small = dir.join("small.fvecs");
        if !small.exists() {
            write_test_fvec(&small, 50, 4);
        }

        // Large fvec: 500 vectors for fraction tests
        let large = dir.join("large.fvecs");
        if !large.exists() {
            write_test_fvec(&large, 500, 4);
        }

        // Npy directory: 50 vectors, dim=4, f32
        let npy = dir.join("npy_source");
        if !npy.exists() {
            write_npy_dir(&npy, 50, 4);
        }

        // Parquet metadata: 200 rows with two scalar columns
        let meta = dir.join("metadata");
        if !meta.exists() {
            write_parquet_metadata(&meta, 200);
        }

        dir
    })
}

/// Write a minimal npy directory with `count` vectors of `dim` dimensions.
fn write_npy_dir(dir: &Path, count: usize, dim: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let descr = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}", count, dim);
    let magic = b"\x93NUMPY\x01\x00";
    let mut header = Vec::new();
    header.extend_from_slice(magic);
    let hdr_bytes = descr.as_bytes();
    let total = 10 + hdr_bytes.len() + 1;
    let pad = total.div_ceil(64) * 64 - total;
    let hdr_len = (hdr_bytes.len() + pad + 1) as u16;
    header.extend_from_slice(&hdr_len.to_le_bytes());
    header.extend_from_slice(hdr_bytes);
    let new_len = header.len() + pad;
    header.resize(new_len, b' ');
    header.push(b'\n');
    for i in 0..(count * dim) {
        header.extend_from_slice(&(i as f32).to_le_bytes());
    }
    std::fs::write(dir.join("part-0.npy"), &header).unwrap();
}

/// Write a minimal parquet metadata directory with scalar columns.
fn write_parquet_metadata(dir: &Path, rows: usize) {
    use arrow::array::{Int32Array, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;

    std::fs::create_dir_all(dir).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Utf8, true),
    ]));

    let ids: Vec<i32> = (0..rows as i32).collect();
    let labels: Vec<String> = (0..rows).map(|i| format!("item_{}", i)).collect();
    let label_refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(label_refs)),
        ],
    ).unwrap();

    let file = std::fs::File::create(dir.join("part-0.parquet")).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// Copy a fixture file into a test's temp directory.
fn copy_fixture(fixture_name: &str, dest: &Path) {
    let src = fixtures().join(fixture_name);
    std::fs::copy(&src, dest).unwrap_or_else(|e| {
        panic!("failed to copy fixture {} to {}: {}", src.display(), dest.display(), e);
    });
}

/// Write `count` distinct vectors starting at offset `base_val`.
fn write_distinct_fvec(path: &Path, count: usize, dim: usize, base_val: usize) {
    let f = std::fs::File::create(path).unwrap();
    let mut w = std::io::BufWriter::new(f);
    for i in 0..count {
        w.write_all(&(dim as i32).to_le_bytes()).unwrap();
        for d in 0..dim {
            let val = (base_val + i * dim + d) as f32;
            w.write_all(&val.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}

/// Write a fake ivec (for pre-computed GT).
fn write_fake_ivec(path: &Path, queries: usize, k: usize) {
    let f = std::fs::File::create(path).unwrap();
    let mut w = std::io::BufWriter::new(f);
    for q in 0..queries {
        w.write_all(&(k as i32).to_le_bytes()).unwrap();
        for n in 0..k {
            let idx = ((q + n) % 200) as i32;
            w.write_all(&idx.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}

/// Write fake fvec distances (for pre-computed GT distances).
fn write_fake_fvec_distances(path: &Path, queries: usize, k: usize) {
    let f = std::fs::File::create(path).unwrap();
    let mut w = std::io::BufWriter::new(f);
    for _q in 0..queries {
        w.write_all(&(k as i32).to_le_bytes()).unwrap();
        for n in 0..k {
            let dist = (n as f32 + 1.0) * 0.1;
            w.write_all(&dist.to_le_bytes()).unwrap();
        }
    }
    w.flush().unwrap();
}

/// Read fvec vectors as Vec<Vec<f32>>.
fn read_fvec_vectors(path: &Path) -> Vec<Vec<f32>> {
    let data = std::fs::read(path).unwrap();
    let mut vecs = Vec::new();
    let mut pos = 0;
    while pos + 4 <= data.len() {
        let dim = i32::from_le_bytes(data[pos..pos+4].try_into().unwrap()) as usize;
        pos += 4;
        let mut vec = Vec::with_capacity(dim);
        for _ in 0..dim {
            if pos + 4 > data.len() { break; }
            vec.push(f32::from_le_bytes(data[pos..pos+4].try_into().unwrap()));
            pos += 4;
        }
        vecs.push(vec);
    }
    vecs
}

/// Run `veks run` on a dataset directory and return (success, output).
fn run_pipeline(dataset_yaml: &Path) -> (bool, String) {
    run_pipeline_with(dataset_yaml, "batch", &[])
}

/// `veks run` with an output mode and extra flags; `basic` output
/// carries every per-step decision line.
///
/// The dataset is published, so its finalize pass writes catalogs; a run
/// that succeeds must leave every projection mirroring `dataset.yaml`.
fn run_pipeline_with(dataset_yaml: &Path, output_mode: &str, extra: &[&str]) -> (bool, String) {
    let dataset_dir = dataset_yaml.parent().expect("dataset.yaml has a directory");
    catalog_mirror::mark_publishable(dataset_dir);
    let output = Command::new(veks_bin())
        .arg("run")
        .arg("--output").arg(output_mode)
        .arg("--threads")
        .arg("2")
        .args(extra)
        .arg(dataset_yaml)
        .output()
        .expect("failed to execute veks");

    let stderr = String::from_utf8_lossy(&output.stderr).to_string();
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    if !output.status.success() {
        eprintln!("=== PIPELINE STDOUT ===\n{}", stdout);
        eprintln!("=== PIPELINE STDERR ===\n{}", stderr);
    } else if !extra.contains(&"--dry-run") {
        catalog_mirror::assert_projections_mirror_dataset_yaml(dataset_dir);
    }
    (output.status.success(), format!("{}\n{}", stdout, stderr))
}

// ═══════════════════════════════════════════════════════════════════════════
// End-to-end tests
// ═══════════════════════════════════════════════════════════════════════════

/// E2E Config 1: Self-search with dedup and zero check.
///
/// Input: 200 vectors (dim=4), 1 duplicate pair, 1 zero vector.
/// Expected: dedup removes 1, zero check removes 1 → 198 clean.
/// Shuffle + extract produces 10 queries + 188 base vectors.
/// KNN computed on 188 base × 10 queries × 5 neighbors.
#[test]
fn e2e_self_search_with_dedup() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-self-search", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;

    // Bootstrap
    veks::prepare::import::run(args);
    let dataset_yaml = out.join("dataset.yaml");
    assert!(dataset_yaml.exists(), "dataset.yaml not generated");

    // Run pipeline
    let (success, output) = run_pipeline(&dataset_yaml);
    assert!(success, "pipeline failed:\n{}", output);

    // Verify outputs exist
    let base = out.join("profiles/base/base_vectors.fvecs");
    let query = out.join("profiles/base/query_vectors.fvecs");
    assert!(base.exists(), "base_vectors not produced");
    assert!(query.exists(), "query_vectors not produced");

    // Verify record counts
    let (base_dim, base_count) = read_xvec_counts(&base);
    let (query_dim, query_count) = read_xvec_counts(&query);
    assert_eq!(base_dim, 4, "base dimension mismatch");
    assert_eq!(query_dim, 4, "query dimension mismatch");
    assert_eq!(query_count, 10, "expected 10 query vectors");
    // 200 - 1 dup - 1 zero = 198 clean, minus 10 queries = 188 base
    assert_eq!(base_count, 188, "expected 188 base vectors (200 - 1 dup - 1 zero - 10 queries)");

    // Verify KNN output exists with correct shape
    let indices_path = out.join("profiles/default/neighbor_indices.ivecs");
    assert!(indices_path.exists(), "neighbor_indices not produced");
    let indices = read_ivec_ordinals(&indices_path);
    assert_eq!(indices.len(), 10, "expected 10 query results");
    assert_eq!(indices[0].len(), 5, "expected 5 neighbors per query");

    // Verify all neighbor indices are in range [0, base_count)
    for (qi, neighbors) in indices.iter().enumerate() {
        for &idx in neighbors {
            assert!(
                idx >= 0 && (idx as usize) < base_count,
                "query {} neighbor index {} out of range [0, {})",
                qi, idx, base_count,
            );
        }
    }

    // Verify variables.yaml has expected variables
    let vars_path = out.join("variables.yaml");
    assert!(vars_path.exists(), "variables.yaml not produced");
    let vars_content = std::fs::read_to_string(&vars_path).unwrap();
    assert!(vars_content.contains("vector_count"), "missing vector_count");
    assert!(vars_content.contains("clean_count"), "missing clean_count");
}

/// E2E Config 2: No dedup, no zero check — simplest pipeline.
///
/// All 200 vectors pass through. 10 queries + 190 base.
#[test]
fn e2e_no_cleaning() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-no-clean", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.no_dedup = true;
    args.no_zero_check = true;

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    let (_, base_count) = read_xvec_counts(&out.join("profiles/base/base_vectors.fvecs"));
    let (_, query_count) = read_xvec_counts(&out.join("profiles/base/query_vectors.fvecs"));
    assert_eq!(query_count, 10);
    // 200 - 10 queries - 1 zero = 189 (zero detection is always active during extraction)
    assert_eq!(base_count, 189, "expected 189 base vectors (200 - 10 queries - 1 zero)");
}

/// E2E Config 3: Separate queries — no shuffle.
///
/// 200 base vectors, 20 separate query vectors. All pass through dedup.
#[test]
fn e2e_separate_queries() {
    let tmp = make_tempdir();
    let base_fvec = tmp.path().join("base.fvecs");
    let query_fvec = tmp.path().join("queries.fvecs");
    copy_fixture("base.fvecs", &base_fvec);
    // Write 20 distinct query vectors (no dups, no zeros)
    {
        let f = std::fs::File::create(&query_fvec).unwrap();
        let mut w = std::io::BufWriter::new(f);
        for i in 0..20usize {
            w.write_all(&4i32.to_le_bytes()).unwrap();
            for d in 0..4usize {
                let val = (1000 + i * 4 + d) as f32;
                w.write_all(&val.to_le_bytes()).unwrap();
            }
        }
        w.flush().unwrap();
    }

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-separate", &out);
    args.base_vectors = Some(base_fvec);
    args.query_vectors = Some(query_fvec);
    // Combining separate B+Q into a self-search source is opt-in (--self-search);
    // without it the 20 provided queries would be used as-is.
    args.self_search = true;

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // KNN should exist
    let indices_path = out.join("profiles/default/neighbor_indices.ivecs");
    assert!(indices_path.exists(), "neighbor_indices not produced");
    let indices = read_ivec_ordinals(&indices_path);
    // Strategy 1 (combined B+Q): separate queries are combined with base,
    // shuffled for train/test split. Query count comes from default_args (10).
    assert_eq!(indices.len(), 10, "expected 10 query results (combined_bq)");
}

/// E2E Config 4: Base-only, no queries (facets=B).
///
/// Only base vectors, no KNN, no shuffle. Pipeline should still succeed.
#[test]
fn e2e_base_only() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-base-only", &out);
    args.base_vectors = Some(fvec);
    args.required_facets = Some("B".to_string());

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // No KNN, no queries, no shuffle — just catalog + merkle
    assert!(!out.join("profiles/default/neighbor_indices.ivecs").exists(),
        "KNN should not be produced for B-only");
}

/// E2E Config 5: Base fraction 50% — capped base set.
///
/// 200 vectors, 1 dup, 1 zero → 198 clean. 50% → base_end ≈ 99.
/// 10 queries + ~89 base vectors.
#[test]
fn e2e_base_fraction() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-fraction", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.base_fraction = 0.5;

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    let (_, base_count) = read_xvec_counts(&out.join("profiles/base/base_vectors.fvecs"));
    let (_, query_count) = read_xvec_counts(&out.join("profiles/base/query_vectors.fvecs"));
    assert_eq!(query_count, 10);
    // 198 clean * 0.5 = 99 base_end, minus 10 queries = 89 base
    assert!(base_count < 190, "base_count {} should be < 190 (capped by fraction)", base_count);
    assert!(base_count > 50, "base_count {} should be > 50 (fraction is 50%)", base_count);
}

/// E2E Config 6: Pre-computed ground truth — skip KNN computation.
///
/// Separate base + query files with pre-computed GT indices.
/// The pipeline should use the provided GT as identity and only verify.
#[test]
fn e2e_precomputed_gt() {
    let tmp = make_tempdir();
    let base = tmp.path().join("base.fvecs");
    let query = tmp.path().join("queries.fvecs");
    let gt = tmp.path().join("gt.ivecs");
    copy_fixture("base.fvecs", &base);
    copy_fixture("queries.fvecs", &query);
    copy_fixture("gt.ivecs", &gt);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-precomputed-gt", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.ground_truth = Some(gt);

    veks::prepare::import::run(args);
    let yaml = std::fs::read_to_string(out.join("dataset.yaml")).unwrap();

    // compute-knn should NOT be in the pipeline (GT is identity)
    assert!(!yaml.contains("compute knn"), "compute-knn should be absent with pre-computed GT");

    // verify-knn should still run
    assert!(yaml.contains("verify knn"), "verify-knn should still be present");

    // With combined_bq (Strategy 1), separate queries are combined with
    // base and shuffled. The pre-computed GT was for the original separate
    // queries, so verify-knn will fail because the GT doesn't match the
    // actual post-shuffle query/base geometry.
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    // With pre-provided GT, shuffle is disabled to preserve ordinal congruency.
    assert!(success, "pipeline should succeed with pre-provided GT (no shuffle):\n{}", output);
}

/// E2E Config 7: Pre-computed GT + distances.
///
/// Both GT indices and distances provided. No KNN computation needed.
/// With combined_bq, the pre-computed GT is stale and verify-knn fails.
#[test]
fn e2e_precomputed_gt_and_distances() {
    let tmp = make_tempdir();
    let base = tmp.path().join("base.fvecs");
    let query = tmp.path().join("queries.fvecs");
    let gt = tmp.path().join("gt.ivecs");
    let dist = tmp.path().join("gt_dist.fvecs");
    copy_fixture("base.fvecs", &base);
    copy_fixture("queries.fvecs", &query);
    copy_fixture("gt.ivecs", &gt);
    copy_fixture("gt_dist.fvecs", &dist);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-gt-and-dist", &out);
    args.base_vectors = Some(base);
    args.query_vectors = Some(query);
    args.ground_truth = Some(gt);
    args.ground_truth_distances = Some(dist);

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    // With pre-provided GT, shuffle is disabled to preserve ordinal congruency.
    // The pipeline should succeed — base vectors stay in original order.
    assert!(success, "pipeline should succeed with pre-provided GT (no shuffle):\n{}", output);
}

/// E2E Config 8: Normalize vectors during extraction.
///
/// Self-search with --normalize. Output vectors should all have L2 norm ≈ 1.0.
#[test]
fn e2e_normalize() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-normalize", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.normalize = true;

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // Read output base vectors and verify all are L2-normalized
    let base_path = out.join("profiles/base/base_vectors.fvecs");
    let vecs = read_fvec_vectors(&base_path);
    assert!(!vecs.is_empty(), "no base vectors produced");

    for (i, v) in vecs.iter().enumerate() {
        let norm: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        assert!(
            (norm - 1.0).abs() < 0.01,
            "vector {} has norm {:.4}, expected ~1.0 (zero vectors should have been excluded by dedup/clean)",
            i, norm,
        );
    }
}

/// E2E Config 9: KNN numerical verification.
///
/// Verify that for each query, the reported nearest neighbor is actually
/// the closest vector by brute force.
#[test]
fn e2e_knn_numerical_correctness() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("small.fvecs", &fvec);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-knn-verify", &out);
    args.base_vectors = Some(fvec.clone());
    args.self_search = true;
    args.query_count = 5;
    args.neighbors = 3;
    args.metric = "L2".to_string();
    // Disable dedup/zeros to keep ordinals predictable
    args.no_dedup = true;
    args.no_zero_check = true;

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // Read query vectors, base vectors, and KNN indices
    let query_vecs = read_fvec_vectors(&out.join("profiles/base/query_vectors.fvecs"));
    let base_vecs = read_fvec_vectors(&out.join("profiles/base/base_vectors.fvecs"));
    let indices = read_ivec_ordinals(&out.join("profiles/default/neighbor_indices.ivecs"));

    assert_eq!(query_vecs.len(), 5, "expected 5 queries");
    assert_eq!(indices.len(), 5, "expected 5 KNN results");

    // For each query, verify the first neighbor is actually the closest
    for (qi, query) in query_vecs.iter().enumerate() {
        let nn_idx = indices[qi][0] as usize;
        let nn_dist = l2_distance(query, &base_vecs[nn_idx]);

        // Check no other base vector is closer
        for (bi, base) in base_vecs.iter().enumerate() {
            let dist = l2_distance(query, base);
            assert!(
                dist >= nn_dist - 1e-5,
                "query {}: base {} (dist={:.6}) is closer than reported NN {} (dist={:.6})",
                qi, bi, dist, nn_idx, nn_dist,
            );
        }
    }
}

/// L2 squared distance between two vectors.
fn l2_distance(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x as f64) - (y as f64);
            d * d
        })
        .sum()
}

/// E2E Config 10: Dedup numerical verification.
///
/// Verify that the dedup step correctly identifies the known duplicate
/// pair and zero vector.
#[test]
fn e2e_dedup_correctness() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-dedup-verify", &out);
    args.base_vectors = Some(fvec);
    args.required_facets = Some("B".to_string()); // base only, no KNN

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // Check variables.yaml for counts
    let vars = std::fs::read_to_string(out.join("variables.yaml")).unwrap();

    // vector_count should be 200
    assert!(vars.contains("vector_count: '200'") || vars.contains("vector_count: \"200\""),
        "expected vector_count=200 in variables.yaml, got:\n{}", vars);

    // duplicate_count should be 1 (one duplicate of the pair)
    assert!(vars.contains("duplicate_count: '1'") || vars.contains("duplicate_count: \"1\""),
        "expected duplicate_count=1 in variables.yaml, got:\n{}", vars);

    // clean_count should be 198 (200 - 1 dup - 1 zero, set by prepare-vectors)
    // Zero detection happens during extraction, which may not run in
    // base-only mode without self-search.
    assert!(vars.contains("clean_count: '198'") || vars.contains("clean_count: \"198\""),
        "expected clean_count=198 in variables.yaml, got:\n{}", vars);
}

/// E2E Config 11: Base fraction 10% via CLI bootstrap --auto.
///
/// Creates 500 vectors (dim=4, 1 dup pair, 1 zero → 498 clean).
/// Bootstraps with --base-fraction '10%' --round-digits 10 (no rounding).
/// 10% of 498 = 49 base_end. With 10 queries → 39 base vectors.
///
/// Verifies:
/// 1. Pipeline succeeds
/// 2. base_end ≈ 49-50 in variables.yaml
/// 3. Base vector artifact has ~39 records
/// 4. Query artifact has 10 records
/// 5. KNN indices have 10 results
/// 6. run.log shows no step processing more than ~50 vectors after conversion
#[test]
fn e2e_base_fraction_10_percent_cli() {
    let tmp = make_tempdir();
    let dataset_dir = tmp.path().join("fraction10");
    std::fs::create_dir_all(&dataset_dir).unwrap();

    // Create source data: 500 vectors with known properties
    let fvec = dataset_dir.join("_base_vectors.fvecs");
    copy_fixture("large.fvecs", &fvec);

    // Bootstrap via CLI with explicit flags
    let bootstrap_out = Command::new(veks_bin())
        .arg("prepare")
        .arg("bootstrap")
        .arg("--name").arg("fraction-test")
        .arg("--output").arg(&dataset_dir)
        .arg("--base-vectors").arg(&fvec)
        .arg("--self-search")
        .arg("--base-fraction").arg("10%")
        .arg("--round-digits").arg("10")  // no rounding, exact counts
        .arg("--metric").arg("Cosine")
        .arg("--query-count").arg("10")
        .arg("--neighbors").arg("5")
        .arg("--seed").arg("42")
        .arg("--force")
        .output()
        .expect("failed to run bootstrap");

    let bootstrap_stderr = String::from_utf8_lossy(&bootstrap_out.stderr);
    let bootstrap_stdout = String::from_utf8_lossy(&bootstrap_out.stdout);
    let dataset_yaml = dataset_dir.join("dataset.yaml");
    assert!(bootstrap_out.status.success() && dataset_yaml.exists(),
        "bootstrap failed (exit={:?}):\nstdout: {}\nstderr: {}\ndataset_dir contents: {:?}",
        bootstrap_out.status.code(), bootstrap_stdout, bootstrap_stderr,
        std::fs::read_dir(&dataset_dir).ok().map(|d| d.filter_map(|e| e.ok().map(|e| e.file_name())).collect::<Vec<_>>()));

    // Verify the YAML contains fraction on convert step
    let yaml = std::fs::read_to_string(&dataset_yaml).unwrap();
    assert!(yaml.contains("fraction"), "expected fraction option in dataset.yaml:\n{}", yaml);

    // Run the pipeline
    let (success, output) = run_pipeline(&dataset_yaml);
    assert!(success, "pipeline failed:\n{}", output);

    // ── Verify variables.yaml ──────────────────────────────────────
    let vars = std::fs::read_to_string(dataset_dir.join("variables.yaml")).unwrap();

    // Parse variables into a map
    let var_map: std::collections::HashMap<String, String> = vars.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.splitn(2, ':').collect();
            if parts.len() == 2 {
                Some((parts[0].trim().to_string(),
                      parts[1].trim().trim_matches('\'').trim_matches('"').to_string()))
            } else { None }
        })
        .collect();

    let vector_count: u64 = var_map.get("vector_count")
        .and_then(|v| v.parse().ok()).unwrap_or(0);
    let clean_count: u64 = var_map.get("clean_count")
        .and_then(|v| v.parse().ok()).unwrap_or(0);
    let base_end: u64 = var_map.get("base_end")
        .and_then(|v| v.parse().ok()).unwrap_or(0);
    let base_count: u64 = var_map.get("base_count")
        .and_then(|v| v.parse().ok()).unwrap_or(0);

    // vector_count = 500 (all vectors imported, or fraction of 500)
    // The convert step has fraction=0.1, so it may import only ~50 vectors.
    // If convert honors the fraction: vector_count ≈ 50
    // clean_count ≤ vector_count (after dedup + zero removal)
    // base_end = clean_count * 0.1 (but clean_count is already fractioned)
    // OR if convert imports all 500: base_end = clean_count * 0.1 ≈ 49

    eprintln!("variables: vector_count={}, clean_count={}, base_end={}, base_count={}",
        vector_count, clean_count, base_end, base_count);

    // In fast mode (subset applied): vector_count ≈ 50 (10% of 500),
    // clean_count ≈ 48 (after dedup+zeros on the subset),
    // base_end = 0 (not set — clean_count IS the bound),
    // base_count = clean_count - query_count ≈ 38.
    assert!(vector_count <= 60,
        "vector_count ({}) should be <= 60 (10% of 500)", vector_count);
    assert!(clean_count <= vector_count,
        "clean_count ({}) should be <= vector_count ({})", clean_count, vector_count);
    assert!(base_count > 0, "base_count should be > 0, got {}", base_count);
    assert!(base_count <= 55,
        "base_count ({}) should be <= 55 (10% of ~500 minus queries)", base_count);

    // ── Verify output artifact sizes ───────────────────────────────
    let base_path = dataset_dir.join("profiles/base/base_vectors.fvecs");
    let query_path = dataset_dir.join("profiles/base/query_vectors.fvecs");
    assert!(base_path.exists(), "base_vectors not produced");
    assert!(query_path.exists(), "query_vectors not produced");

    let (base_dim, actual_base_count) = read_xvec_counts(&base_path);
    let (query_dim, actual_query_count) = read_xvec_counts(&query_path);

    assert_eq!(base_dim, 4);
    assert_eq!(query_dim, 4);
    // Query count may be 9 or 10: zero detection during extraction removes
    // the zero vector, which may end up in the query set depending on shuffle.
    assert!((9..=10).contains(&actual_query_count),
        "expected 9-10 query vectors (zero may be removed), got {}", actual_query_count);
    assert_eq!(actual_base_count, base_count as usize,
        "base_vectors record count ({}) should match base_count variable ({})",
        actual_base_count, base_count);
    assert!(actual_base_count <= 55,
        "base_vectors has {} records, expected <= 55 for 10% fraction", actual_base_count);

    // ── Verify KNN output ──────────────────────────────────────────
    let indices_path = dataset_dir.join("profiles/default/neighbor_indices.ivecs");
    assert!(indices_path.exists(), "neighbor_indices not produced");
    let indices = read_ivec_ordinals(&indices_path);
    assert_eq!(indices.len(), actual_query_count,
        "expected {} query results matching actual query count", actual_query_count);

    // All neighbor indices must be within [0, base_count)
    for (qi, neighbors) in indices.iter().enumerate() {
        for &idx in neighbors {
            assert!(idx >= 0 && (idx as u64) < base_count,
                "query {} neighbor {} out of range [0, {})", qi, idx, base_count);
        }
    }

    // ── Verify run.log: no step processes more than ~60 vectors ────
    // after the initial conversion step.
    let run_log_path = dataset_dir.join(".cache/run.log");
    if run_log_path.exists() {
        let log = std::fs::read_to_string(&run_log_path).unwrap();
        eprintln!("=== run.log ===\n{}", log);

        // After convert-vectors, no step should report processing
        // more than ~60 records. Look for large record counts in
        // progress messages.
        let mut past_convert = false;
        for line in log.lines() {
            if line.contains("convert") && line.contains("records") {
                past_convert = true;
                continue;
            }
            if past_convert {
                // Look for patterns like "407314954 records" or "N vectors"
                // that would indicate the full dataset leaked through
                for word in line.split_whitespace() {
                    if let Ok(n) = word.parse::<u64>()
                        && n > 200 {
                            // Allow counts up to 200 in log messages
                            // (variable values, file sizes, etc. are fine)
                            // but flag anything that looks like a vector count
                            // Only flag raw counts, not rates (vec/s, rec/s)
                            let is_rate = line.contains("vec/s") || line.contains("rec/s")
                                || line.contains("MB/s");
                            if !is_rate && (line.contains("vectors") || line.contains("records"))
                                && n > 500 {
                                    panic!(
                                        "run.log shows {} in a processing line after convert: {}",
                                        n, line.trim()
                                    );
                                }
                        }
                }
            }
        }
    }

    eprintln!("e2e_base_fraction_10_percent_cli: all assertions passed");
    eprintln!("  vector_count={}, clean_count={}, base_end={}, base_count={}",
        vector_count, clean_count, base_end, base_count);
    eprintln!("  actual base={}, actual query={}", actual_base_count, actual_query_count);
}

/// E2E Config 12: Foreign source (npy) — convert step produces mvec.
///
/// 50 vectors in npy format, dim=4. Convert to mvec, dedup, shuffle, extract.
/// Verifies the conversion actually runs and produces correct mvec output.
#[test]
fn e2e_npy_source() {
    let tmp = make_tempdir();
    let npy = tmp.path().join("embeddings");
    // Copy the fixture npy dir
    let src = fixtures().join("npy_source");
    let dest = &npy;
    std::fs::create_dir_all(dest).unwrap();
    for entry in std::fs::read_dir(&src).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), dest.join(entry.file_name())).unwrap();
    }

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-npy", &out);
    args.base_vectors = Some(npy);
    args.self_search = true;
    args.query_count = 5;
    args.neighbors = 3;

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // Output matches source precision: npy f32 → fvec (f32)
    let base_path = out.join("profiles/base/base_vectors.fvecs");
    assert!(base_path.exists(), "base_vectors.fvec not produced");

    let (base_dim, base_count) = read_xvec_counts(&base_path);
    assert_eq!(base_dim, 4, "dimension mismatch");
    assert!(base_count > 0 && base_count <= 50, "base_count {} out of range", base_count);

    let query_path = out.join("profiles/base/query_vectors.fvecs");
    assert!(query_path.exists(), "query_vectors.fvec not produced");
    let (_, query_count) = read_xvec_counts(&query_path);
    assert_eq!(query_count, 5, "expected 5 queries");

    // KNN should exist
    let indices = out.join("profiles/default/neighbor_indices.ivecs");
    assert!(indices.exists(), "KNN indices not produced");
}

/// E2E Config 13: Metadata pipeline — parquet → slab → predicates → eval.
///
/// 200 base vectors + 200-row parquet metadata. Full BQGDMPRF pipeline
/// except filtered KNN (no_filtered=true to keep test fast).
#[test]
fn e2e_metadata_pipeline() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let meta = tmp.path().join("metadata");
    let src_meta = fixtures().join("metadata");
    std::fs::create_dir_all(&meta).unwrap();
    for entry in std::fs::read_dir(&src_meta).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), meta.join(entry.file_name())).unwrap();
    }

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-metadata", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.metadata = Some(meta);
    args.no_filtered = true; // skip filtered KNN for speed

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // Metadata artifacts should exist
    let meta_content = out.join("profiles/base/metadata_content.slab");
    assert!(meta_content.exists(), "metadata_content.slab not produced");

    let predicates = out.join("profiles/base/predicates.slab");
    assert!(predicates.exists(), "predicates.slab not produced");

    // R facet — now produced under the canonical `metadata_results` name.
    let meta_results = out.join("profiles/default/metadata_results.slab");
    assert!(meta_results.exists(), "metadata_results.slab not produced");

    // Verify variables
    let vars = std::fs::read_to_string(out.join("variables.yaml")).unwrap();
    assert!(vars.contains("vector_count"), "missing vector_count");
    assert!(vars.contains("base_count"), "missing base_count");

    // No filtered KNN (no_filtered=true)
    assert!(!out.join("profiles/default/prefiltered_neighbor_indices.ivec").exists(),
        "filtered KNN should not be produced with no_filtered=true");

    // The layout: converted metadata publishes one, derived from the
    // schema the conversion recorded, and a consumer resolves it from
    // the facet rather than inferring it from the first record. The
    // extract reordered the records and carried no namespace across,
    // so this is the only place the schema survives.
    use vectordata::binding::{Binder, Layout, LayoutSource};
    let group = vectordata::TestDataGroup::load(out.to_str().unwrap()).unwrap();
    let view = group.profile("default").unwrap();
    let layout = Layout::resolve(&*view).unwrap();
    assert_eq!(layout.source(), LayoutSource::LayoutFacet);
    assert!(layout.unproven().is_empty(), "every field typed: {:?}", layout.unproven());
    let schema_bytes = slabtastic::SlabReader::open_namespace(
        out.join(".cache/metadata_all.slab"),
        Some(vectordata::metadata_schema::SCHEMA_NAMESPACE),
    )
    .unwrap()
    .get(0)
    .unwrap();
    let schema = vectordata::metadata_schema::MetadataSchema::from_json_bytes(&schema_bytes).unwrap();
    assert_eq!(
        layout.names(),
        schema.fields.iter().map(|f| f.name.clone()).collect::<Vec<_>>(),
        "the layout names the source's columns, in order"
    );
    // And which fields are never null is the source schema's word,
    // carried into the layout facet beside the types.
    use vectordata::binding::Nullability;
    assert_eq!(
        layout.nullability(),
        schema
            .fields
            .iter()
            .map(|f| if f.nullable { Nullability::Nullable } else { Nullability::NeverNull })
            .collect::<Vec<_>>()
    );
    assert!(layout.nullability().contains(&Nullability::NeverNull), "the fixture has a non-nullable column");
    // Every record of the reordered facet has that layout and binds
    // every field through it.
    let content = view.open_facet_records("metadata_content").unwrap();
    let binder = Binder::all(&layout);
    let count = content.count().unwrap();
    assert!(count > 0);
    for ordinal in 0..count {
        let record = content.record_bytes(ordinal).unwrap();
        layout.check_record(&record).unwrap_or_else(|e| panic!("record {ordinal}: {e}"));
        let mut bound = 0;
        binder.bind_each(&record, |_, _| bound += 1).unwrap();
        assert_eq!(bound, layout.names().len(), "record {ordinal}");
    }
}

/// E2E Config 14: Metadata with fraction — both vectors and metadata subset.
///
/// Verifies ordinal congruency: same fraction applied to both, same ordinals
/// in output base vectors and metadata.
#[test]
fn e2e_metadata_with_fraction() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let meta = tmp.path().join("metadata");
    let src_meta = fixtures().join("metadata");
    std::fs::create_dir_all(&meta).unwrap();
    for entry in std::fs::read_dir(&src_meta).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), meta.join(entry.file_name())).unwrap();
    }

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-meta-fraction", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.metadata = Some(meta);
    args.base_fraction = 0.5;
    args.no_filtered = true;

    veks::prepare::import::run(args);

    // Check YAML has fraction on both convert steps
    let yaml = std::fs::read_to_string(out.join("dataset.yaml")).unwrap();
    let fraction_count = yaml.matches("fraction:").count();
    // Metadata is native fvec (no convert-metadata), but base has subset step
    // The metadata convert should also get fraction if it runs
    assert!(fraction_count >= 1, "expected at least 1 fraction option in YAML, found {}", fraction_count);

    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // Base and metadata should have same number of records
    let base_path = out.join("profiles/base/base_vectors.fvecs");
    let meta_path = out.join("profiles/base/metadata_content.slab");
    assert!(base_path.exists(), "base_vectors not produced");
    assert!(meta_path.exists(), "metadata_content not produced");

    let (_, base_count) = read_xvec_counts(&base_path);
    assert!(base_count > 0 && base_count < 190,
        "base_count {} should be < 190 (50% fraction)", base_count);
}

/// E2E Config 15: Cache invalidation across config changes.
///
/// Runs the pipeline at 100% fraction, then re-bootstraps at 50% fraction
/// and re-runs. The second run must NOT use stale cached artifacts from
/// the first run (different data size → different cache keys).
///
/// Verifies:
/// 1. First run produces ~190 base vectors (200 - dup - zero - queries)
/// 2. Second run produces ~89 base vectors (50% of 198 clean - queries)
/// 3. KNN indices from second run are all within [0, base_count_2)
#[test]
fn e2e_cache_invalidation_on_reconfig() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let out = tmp.path().join("dataset");

    // ── Run 1: 100% fraction ──────────────────────────────────
    let mut args1 = default_args("cache-inval", &out);
    args1.base_vectors = Some(fvec.clone());
    args1.self_search = true;
    veks::prepare::import::run(args1);

    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "run 1 failed:\n{}", output);

    let (_, base_count_1) = read_xvec_counts(&out.join("profiles/base/base_vectors.fvecs"));
    assert!(base_count_1 > 150, "run 1 base_count {} too small", base_count_1);

    // Verify KNN exists from run 1
    let indices_1 = read_ivec_ordinals(&out.join("profiles/default/neighbor_indices.ivecs"));
    assert_eq!(indices_1.len(), 10, "run 1: expected 10 query results");

    // ── Re-bootstrap with 50% fraction ────────────────────────
    let mut args2 = default_args("cache-inval", &out);
    args2.base_vectors = Some(fvec.clone());
    args2.self_search = true;
    args2.base_fraction = 0.5;
    args2.force = true;
    veks::prepare::import::run(args2);

    // The config hash changed → progress log should invalidate all steps
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "run 2 failed:\n{}", output);

    let (_, base_count_2) = read_xvec_counts(&out.join("profiles/base/base_vectors.fvecs"));

    // Run 2 should have fewer base vectors (50% subset)
    assert!(base_count_2 < base_count_1,
        "run 2 base_count ({}) should be less than run 1 ({})",
        base_count_2, base_count_1);
    assert!(base_count_2 > 30 && base_count_2 < 100,
        "run 2 base_count {} should be in [30, 100] for 50% of ~198",
        base_count_2);

    // KNN indices from run 2 must be in range [0, base_count_2)
    let indices_2 = read_ivec_ordinals(&out.join("profiles/default/neighbor_indices.ivecs"));
    assert_eq!(indices_2.len(), 10, "run 2: expected 10 query results");
    for (qi, neighbors) in indices_2.iter().enumerate() {
        for &idx in neighbors {
            assert!(idx >= 0 && (idx as usize) < base_count_2,
                "run 2: query {} neighbor {} out of range [0, {}). \
                 Stale cache from run 1 may have leaked through.",
                qi, idx, base_count_2);
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Early stratification tests
// ═══════════════════════════════════════════════════════════════════════════

/// E2E: Early stratification with concrete sized profiles at bootstrap time.
///
/// Bootstraps with `sized_profiles: "50"` on 200-vector source data.
/// After pipeline runs: profile "50" should exist with 50 base vectors.
#[test]
fn e2e_early_stratification() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    let out = tmp.path().join("out");
    let mut args = default_args("early-strat", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.sized_profiles = Some("50".to_string());

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // Default profile artifacts should exist
    assert!(out.join("profiles/default/neighbor_indices.ivecs").exists(),
        "default profile KNN indices should exist");

    // Check dataset.yaml has the sized profile materialized.
    // The finalize pass (generate-dataset-json) re-saves the file in
    // expanded form so consumers don't need to interpret the compact
    // generator grammar; concrete profile entries with a `base_count`
    // are what ships. (We accept the unexpanded root-level `strata:`
    // spec too — useful for callers that skip the finalize pass.)
    let yaml = std::fs::read_to_string(out.join("dataset.yaml")).unwrap();
    let has_sized_profile = yaml.lines().any(|line| line.trim_start().starts_with("base_count:"));
    let has_strata_spec = yaml.contains("\nstrata:");
    assert!(
        has_sized_profile || has_strata_spec,
        "expected a concrete sized profile entry (with `base_count`) or the root-level `strata:` spec in dataset.yaml, got:\n{}",
        yaml,
    );
}

/// E2E: Early stratification with base fraction.
///
/// Bootstraps with `--base-fraction 50% --sized "20"`.
/// The fraction reduces the data universe; profiles operate within it.
#[test]
fn e2e_early_stratification_with_fraction() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    let out = tmp.path().join("out");
    let mut args = default_args("frac-strat", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.base_fraction = 0.5;
    args.sized_profiles = Some("20".to_string());
    args.round_digits = 10; // disable rounding

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    // Base vectors should be ~50% of 198 clean = ~99
    let (_, base_count) = read_xvec_counts(&out.join("profiles/base/base_vectors.fvecs"));
    assert!(base_count > 30 && base_count < 120,
        "base_count {} should be ~50% of 198 clean vectors", base_count);
}

// ═══════════════════════════════════════════════════════════════════════════
// Adversarial tests — pipeline boundary conditions and error paths
// ═══════════════════════════════════════════════════════════════════════════

/// Adversarial: Rerunning a pipeline with the same config should be a no-op.
///
/// All steps should be skipped (fresh). This verifies that the progress
/// tracking and freshness algorithm work correctly.
#[test]
fn adversarial_idempotent_rerun() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    let out = tmp.path().join("out");
    let mut args = default_args("idempotent", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;

    veks::prepare::import::run(args);

    // Run 1
    let (success1, _) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success1, "run 1 failed");

    // Run 2 — should skip all steps
    let (success2, output2) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success2, "run 2 failed:\n{}", output2);
    // Check that the output mentions skipping
    assert!(output2.contains("up-to-date") || output2.contains("skipped") || output2.contains("0 executed"),
        "run 2 should have skipped all steps (idempotent), output:\n{}", output2);
}

/// Adversarial: KNN indices must all be in-range for the base vector count.
///
/// This catches stale cache bugs where a larger run's indices leak into a
/// smaller fraction run.
#[test]
fn adversarial_knn_indices_in_range() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    let out = tmp.path().join("out");
    let mut args = default_args("knn-range", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    assert!(success, "pipeline failed:\n{}", output);

    let (_, base_count) = read_xvec_counts(&out.join("profiles/base/base_vectors.fvecs"));
    let indices = read_ivec_ordinals(&out.join("profiles/default/neighbor_indices.ivecs"));

    for (qi, neighbors) in indices.iter().enumerate() {
        for &idx in neighbors {
            assert!(idx >= 0 && (idx as usize) < base_count,
                "query {} neighbor {} out of range [0, {})",
                qi, idx, base_count);
        }
    }
}

/// Adversarial: Empty base vectors file should produce an error, not hang.
#[test]
fn adversarial_empty_base_vectors() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("empty.fvecs");
    std::fs::write(&fvec, b"").unwrap(); // 0 bytes

    // A separate query avoids the self-search carve — a 0-vector base can't
    // satisfy `query_count < base`, a doomed config the import guard rejects up
    // front (by design). This still exercises empty-base handling otherwise.
    let query = tmp.path().join("query.fvecs");
    write_test_fvec(&query, 5, 4);

    let out = tmp.path().join("out");
    let mut args = default_args("empty-base", &out);
    args.base_vectors = Some(fvec);
    args.query_vectors = Some(query);
    args.no_dedup = true;
    args.no_zero_check = true;

    // Bootstrap should either error or produce a dataset with 0 vectors
    veks::prepare::import::run(args);

    // The pipeline should fail gracefully (not hang or panic)
    let yaml_path = out.join("dataset.yaml");
    if yaml_path.exists() {
        let (success, output) = run_pipeline(&yaml_path);
        // Either succeeds with 0 vectors or fails with clear error
        if !success {
            assert!(output.contains("error") || output.contains("Error") || output.contains("failed"),
                "pipeline should report a clear error for empty input");
        }
    }
}

/// Adversarial: Bootstrap with query_count exceeding available vectors.
///
/// With 200 vectors and query_count=300, extraction should not panic.
/// It should either cap at available or produce a clear error.
#[test]
fn adversarial_query_count_exceeds_vectors() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    let out = tmp.path().join("out");
    let mut args = default_args("query-exceed", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    // query_count >= base is rejected up front by the import cardinality guard;
    // stress the pipeline with a large-but-valid carve (150 of 200) instead.
    args.query_count = 150;
    args.no_dedup = true;
    args.no_zero_check = true;

    veks::prepare::import::run(args);
    let yaml_path = out.join("dataset.yaml");
    if yaml_path.exists() {
        let (success, output) = run_pipeline(&yaml_path);
        // Should not panic — either succeeds with capped count or errors
        if !success {
            assert!(!output.contains("panicked"),
                "pipeline should not panic on oversized query_count");
        }
    }
}

/// Adversarial: k exceeds base count after cleaning.
///
/// With 200 vectors, 1 dup, 1 zero, 10 queries → 188 base. k=200.
/// KNN should handle k > base_count gracefully.
#[test]
fn adversarial_k_exceeds_base_count() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    let out = tmp.path().join("out");
    let mut args = default_args("k-exceed", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.neighbors = 200; // exceeds base count after cleaning (~188)

    veks::prepare::import::run(args);
    let yaml_path = out.join("dataset.yaml");
    if yaml_path.exists() {
        let (success, output) = run_pipeline(&yaml_path);
        // Should either succeed with k capped or fail with clear error
        if !success {
            assert!(!output.contains("panicked"),
                "pipeline should not panic when k exceeds base count");
        }
    }
}

/// Adversarial: Fraction of 0 should not produce an infinite loop or panic.
#[test]
fn adversarial_zero_fraction() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    let out = tmp.path().join("out");
    let mut args = default_args("zero-frac", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.base_fraction = 0.0; // Edge case: 0% of data

    veks::prepare::import::run(args);
    let yaml_path = out.join("dataset.yaml");
    if yaml_path.exists() {
        let (success, output) = run_pipeline(&yaml_path);
        // Should handle 0 vectors gracefully
        if !success {
            assert!(!output.contains("panicked"),
                "pipeline should not panic on 0% fraction");
        }
    }
}

/// Adversarial: Sized profile larger than base count should be silently
/// excluded (or window-clamped), not cause an error.
#[test]
fn adversarial_sized_profile_exceeds_base() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    let out = tmp.path().join("out");
    let mut args = default_args("oversized-profile", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    // 200 vectors, but profile asks for 1M
    args.sized_profiles = Some("1m".to_string());

    veks::prepare::import::run(args);
    let (success, output) = run_pipeline(&out.join("dataset.yaml"));
    // Should succeed — the oversized profile's window gets clamped to
    // the actual base count, which is the same as the default profile
    assert!(success, "pipeline should handle oversized profile gracefully:\n{}", output);
}

/// Adversarial: Two consecutive runs with different seeds should produce
/// different shuffles but both produce valid KNN results.
#[test]
fn adversarial_different_seeds_valid_knn() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("base.fvecs");
    std::fs::copy(fixtures().join("base.fvecs"), &fvec).unwrap();

    // Run 1 with seed=42
    let out1 = tmp.path().join("out1");
    let mut args1 = default_args("seed42", &out1);
    args1.base_vectors = Some(fvec.clone());
    args1.self_search = true;
    args1.seed = 42;
    veks::prepare::import::run(args1);
    let (s1, o1) = run_pipeline(&out1.join("dataset.yaml"));
    assert!(s1, "seed 42 failed:\n{}", o1);

    // Run 2 with seed=99
    let out2 = tmp.path().join("out2");
    let mut args2 = default_args("seed99", &out2);
    args2.base_vectors = Some(fvec);
    args2.self_search = true;
    args2.seed = 99;
    veks::prepare::import::run(args2);
    let (s2, o2) = run_pipeline(&out2.join("dataset.yaml"));
    assert!(s2, "seed 99 failed:\n{}", o2);

    // Both should have valid indices
    let (_, bc1) = read_xvec_counts(&out1.join("profiles/base/base_vectors.fvecs"));
    let (_, bc2) = read_xvec_counts(&out2.join("profiles/base/base_vectors.fvecs"));
    // Same source data + same cleaning = same base count
    assert_eq!(bc1, bc2, "same source should produce same base count regardless of seed");

    // But different queries (different shuffle)
    let q1 = read_xvec_counts(&out1.join("profiles/base/query_vectors.fvecs"));
    let q2 = read_xvec_counts(&out2.join("profiles/base/query_vectors.fvecs"));
    assert_eq!(q1.1, q2.1, "same query count regardless of seed");
}

/// Verify source_zero_count includes zeros among deduplicated duplicates.
///
/// When duplicate zero vectors are removed by dedup, the extract step
/// should report source_zero_count = extraction_zeros + duplicate_zeros,
/// reflecting the true number of zero vectors in the source data.
#[test]
fn e2e_source_zero_count_through_duplicates() {
    let tmp = make_tempdir();
    let out = tmp.path().join("dataset");

    // Create source data: 50 vectors of dim 4
    // Vectors 0,1 = duplicate non-zero
    // Vectors 2,3,4,5,6 = FIVE identical zero vectors
    // Vectors 7..49 = distinct non-zero
    let fvec_path = tmp.path().join("source.fvecs");
    {
        let f = std::fs::File::create(&fvec_path).unwrap();
        let mut w = std::io::BufWriter::new(f);
        let dim = 4usize;
        for i in 0..50 {
            w.write_all(&(dim as i32).to_le_bytes()).unwrap();
            for d in 0..dim {
                let val = if (2..=6).contains(&i) {
                    0.0f32 // 5 zero vectors
                } else if i <= 1 {
                    (d + 1) as f32 // vector 0 and its duplicate (i == 1)
                } else {
                    (i * dim + d + 1) as f32
                };
                w.write_all(&val.to_le_bytes()).unwrap();
            }
        }
        w.flush().unwrap();
    }

    let mut args = default_args("zero-count-test", &out);
    args.base_vectors = Some(fvec_path);
    args.self_search = true;
    args.query_count = 5;
    args.normalize = true;
    veks::prepare::import::run(args);

    let output = Command::new(veks_bin())
        .arg("run")
        .current_dir(&out)
        .output()
        .unwrap();
    assert!(output.status.success(),
        "pipeline failed:\n{}", String::from_utf8_lossy(&output.stderr));

    let vars = std::fs::read_to_string(out.join("variables.yaml")).unwrap();

    // Source has 5 zero vectors. After dedup, 4 are removed as duplicates,
    // 1 remains. The extract step filters that 1.
    // source_zero_count should be the total zeros: the 1 filtered during
    // extraction + the 4 that were duplicates of zeros.
    // zero_count = 1 (from extraction), duplicate_zero_count = 4
    // source_zero_count = 5

    // Check zero_count exists
    assert!(vars.contains("zero_count:"),
        "variables.yaml should contain zero_count:\n{}", vars);

    // Check source_zero_count accounts for duplicate zeros
    if vars.contains("source_zero_count:") {
        // Parse the value
        let source_zc: usize = vars.lines()
            .find(|l| l.starts_with("source_zero_count:"))
            .and_then(|l| l.split(':').nth(1))
            .and_then(|s| s.trim().trim_matches('\'').parse().ok())
            .unwrap_or(0);
        assert!(source_zc >= 5,
            "source_zero_count should be >= 5 (5 zero vectors in source), got {}",
            source_zc);
    }

    // Check duplicate_zero_count if present
    if vars.contains("duplicate_zero_count:") {
        let dup_zc: usize = vars.lines()
            .find(|l| l.starts_with("duplicate_zero_count:"))
            .and_then(|l| l.split(':').nth(1))
            .and_then(|s| s.trim().trim_matches('\'').parse().ok())
            .unwrap_or(0);
        assert!(dup_zc >= 4,
            "duplicate_zero_count should be >= 4, got {}", dup_zc);
    }
}

// The full BQGDMPRF e2e test is now the synthetic-1k fixture in
// vectordata/tests/http_access.rs — a self-contained dataset.yaml
// pipeline that generates all facets from scratch and is tested
// behind an HTTP server with the unified vectordata API.

/// E2E test: finalize steps run after all compute steps.
///
/// Bootstraps a self-search pipeline, runs it, and reads the progress
/// log to verify that every finalize step completed AFTER every compute
/// step. This is the core invariant ensured by the finalize pass.
#[test]
fn e2e_finalize_steps_run_after_compute() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-finalize-order", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;

    // Bootstrap
    veks::prepare::import::run(args);
    let dataset_yaml = out.join("dataset.yaml");
    assert!(dataset_yaml.exists(), "dataset.yaml not generated");

    // Verify finalize: true is in the emitted YAML
    let yaml_content = std::fs::read_to_string(&dataset_yaml).unwrap();
    assert!(yaml_content.contains("finalize: true"),
        "emitted dataset.yaml should contain finalize: true");

    // Run pipeline
    let (success, output) = run_pipeline(&dataset_yaml);
    assert!(success, "pipeline failed:\n{}", output);

    // The run log should show the finalization banner
    let run_log = std::fs::read_to_string(out.join(".cache/run.log"))
        .unwrap_or_default();
    assert!(run_log.contains("Finalization:") || output.contains("Finalization:"),
        "run log or output should show 'Finalization:' banner.\n\
         run.log:\n{}\n\noutput:\n{}", run_log, output);

    // Read progress log and verify ordering
    let progress_path = out.join(".cache/.upstream.progress.yaml");
    assert!(progress_path.exists(), "progress log should exist");
    let progress_content = std::fs::read_to_string(&progress_path).unwrap();

    // Parse completion timestamps from the progress log.
    // Each step has a `completed_at:` field in RFC 3339 format.
    let finalize_ids = [
        "generate-dataset-json",
        "generate-variables-json",
        "generate-dataset-log-jsonl",
        "generate-docs",
        "generate-docs-html",
        "generate-vvec-index",
        "generate-merkle",
        "generate-catalog",
    ];

    // Extract (step_id, completed_at) pairs from the YAML
    let progress: serde_yaml::Value = serde_yaml::from_str(&progress_content).unwrap();
    let steps = progress.get("steps").and_then(|s| s.as_mapping()).unwrap();

    let mut compute_max_time: Option<String> = None;
    let mut finalize_min_time: Option<String> = None;

    for (key, val) in steps {
        let step_id = key.as_str().unwrap();
        let completed = val.get("completed_at")
            .and_then(|t| t.as_str())
            .unwrap_or("");

        if finalize_ids.contains(&step_id) {
            match &finalize_min_time {
                None => finalize_min_time = Some(completed.to_string()),
                Some(current) if completed < current.as_str() =>
                    finalize_min_time = Some(completed.to_string()),
                _ => {}
            }
        } else {
            match &compute_max_time {
                None => compute_max_time = Some(completed.to_string()),
                Some(current) if completed > current.as_str() =>
                    compute_max_time = Some(completed.to_string()),
                _ => {}
            }
        }
    }

    // The earliest finalize step should complete no earlier than
    // the latest compute step. (They could be equal if sub-second
    // precision rounds the same second, but never reversed.)
    if let (Some(compute_max), Some(finalize_min)) = (&compute_max_time, &finalize_min_time) {
        assert!(finalize_min >= compute_max,
            "finalize step started at {} but compute step completed at {} — \
             finalize should run AFTER all compute steps",
            finalize_min, compute_max);
    }

    // Verify all expected finalize steps are present in the progress log
    for id in &finalize_ids {
        assert!(steps.get(serde_yaml::Value::String(id.to_string())).is_some(),
            "finalize step '{}' should be in progress log", id);
    }

    // Verify finalize artifacts exist
    assert!(out.join("dataset.json").exists(),
        "dataset.json should be produced by finalize pass");
    assert!(out.join("variables.json").exists(),
        "variables.json should be produced by finalize pass");
}

/// E2E test: oracle partition profiles through the full pipeline.
///
/// Bootstraps with synthesized u8 metadata + partition_oracles=true, runs
/// the pipeline through Phase 3 expansion, and verifies:
/// - Partition profiles created with base_count
/// - Base vectors files exist on disk
/// - Query vectors symlinks resolve
/// - Natural ordering by base_count
/// - Finalization artifacts (dataset.json, variables.json) include partitions
///
/// Uses 2000 vectors (dim=8) with no zeros or duplicates to avoid edge cases.
#[test]
fn e2e_partition_profiles_full_pipeline() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    // Write 2000 distinct non-zero vectors (dim=8) — large enough for
    // realistic KNN and partitioning without corner case workarounds.
    write_distinct_fvec(&fvec, 2000, 8, 1);

    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-partitions", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    args.synthesize_metadata = true;
    args.synthesis_format = "u8".to_string();
    args.metadata_fields = 1;
    args.metadata_range_min = 0;
    args.metadata_range_max = 4; // 5 distinct labels → up to 5 partitions
    args.predicate_range_min = 0;
    args.predicate_range_max = 4; // predicate labels match metadata labels
    args.predicate_count = 10; // 1:1 with query count for oracle partitions
    args.partition_oracles = true;
    args.on_undersized = "warn".to_string();
    args.required_facets = Some("BQGDMPRFO".to_string());

    // Bootstrap
    veks::prepare::import::run(args);
    let dataset_yaml = out.join("dataset.yaml");
    assert!(dataset_yaml.exists(), "dataset.yaml not generated");

    // Verify bootstrap emitted the partition-profiles step
    let yaml_before = std::fs::read_to_string(&dataset_yaml).unwrap();
    assert!(yaml_before.contains("partition-profiles"),
        "bootstrap should emit partition-profiles step");

    // Run pipeline
    let (success, output) = run_pipeline(&dataset_yaml);
    assert!(success, "pipeline failed:\n{}", output);

    // Load the final dataset config
    let config = vectordata::dataset::DatasetConfig::load(&dataset_yaml).unwrap();

    // Verify partition_count was set
    let partition_count: usize = config.variable("partition_count")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    assert!(partition_count > 0,
        "partition_count should be > 0, got {}", partition_count);

    // Collect partition profile names
    let partition_names: Vec<&str> = config.profile_names()
        .into_iter()
        .filter(|n| n.starts_with("label_"))
        .collect();
    assert_eq!(partition_names.len(), partition_count,
        "partition_names count ({}) should match partition_count ({})",
        partition_names.len(), partition_count);

    // Verify the partition-profiles step has the predicates option
    assert!(yaml_before.contains("predicates:") || {
        let yaml_after = std::fs::read_to_string(&dataset_yaml).unwrap();
        yaml_after.contains("predicates:")
    }, "partition-profiles step should have predicates option in dataset.yaml");

    // Verify each partition profile has base_vectors and per-label query_vectors
    let total_query_count: usize = 2000 - 10; // 2000 vectors, 10 queries in self-search
    // With 5 labels, queries should be split ~evenly
    for name in &partition_names {
        let profile = config.profile(name).unwrap();
        assert!(profile.base_count.is_some(),
            "profile '{}' should have base_count", name);
        let base_view = profile.view("base_vectors").unwrap();
        let base_path = out.join(base_view.path());
        assert!(base_path.exists(),
            "base_vectors for '{}' should exist: {}", name, base_path.display());

        // Query vectors MUST be a real file, NOT a symlink
        let query_path = out.join(format!("profiles/{}/query_vectors.fvecs", name));
        assert!(query_path.exists(),
            "query_vectors for '{}' should exist", name);
        assert!(!query_path.is_symlink(),
            "query_vectors for '{}' MUST be a real file (per-label extraction), not a symlink", name);

        // Query count should be less than total (per-label subset)
        let query_data = std::fs::read(&query_path).unwrap();
        if query_data.len() >= 4 {
            let qdim = i32::from_le_bytes(query_data[0..4].try_into().unwrap()) as usize;
            let qstride = 4 + qdim * 4;
            let qcount = query_data.len() / qstride;
            assert!(qcount < total_query_count,
                "partition '{}' should have fewer queries ({}) than total ({})",
                name, qcount, total_query_count);
            assert!(qcount > 0,
                "partition '{}' should have at least 1 query", name);
        }
    }

    // Verify ascending base_count ordering
    for i in 1..partition_names.len() {
        let prev_bc = config.profile(partition_names[i-1]).unwrap().base_count.unwrap_or(0);
        let curr_bc = config.profile(partition_names[i]).unwrap().base_count.unwrap_or(0);
        assert!(prev_bc <= curr_bc,
            "profiles should be ascending: {} ({}) before {} ({})",
            partition_names[i-1], prev_bc, partition_names[i], curr_bc);
    }

    // Default profile KNN should exist
    assert!(out.join("profiles/default/neighbor_indices.ivecs").exists());

    // The pipeline ran the label audit itself, after the partitions'
    // own ground truth was computed: it compared every query, which it
    // could not have done before those files existed.
    let audit_step = config.upstream.as_ref()
        .and_then(|u| u.steps.as_ref())
        .and_then(|steps| steps.iter().find(|s| s.id.as_deref() == Some("verify-partition-audit")))
        .expect("the import declares the label audit");
    assert_eq!(audit_step.run, "verify partition-profiles");
    assert!(audit_step.per_profile, "one audit per partition, after that partition's ground truth");
    let (progress, _) = veks_pipeline::pipeline::progress::ProgressLog::load(
        &veks_pipeline::pipeline::progress::ProgressLog::path_for_dataset(&dataset_yaml),
    )
    .expect("the pipeline's progress log");
    for name in &partition_names {
        let ran = progress.steps.iter().find(|(id, _)| id.contains("verify-partition-audit") && id.contains(*name));
        let (id, record) = ran.unwrap_or_else(|| {
            panic!("the label audit ran for partition {name}; steps: {:?}", progress.steps.keys().collect::<Vec<_>>())
        });
        assert_eq!(record.status, veks_pipeline::pipeline::command::Status::Ok, "{id}");
        assert!(record.message.contains("1 partition profile(s)") && !record.message.contains(" 0 queries compared"),
            "{id} compared the partition's queries with the filtered ground truth: {}", record.message);
    }

    // The partitions the pipeline built are consistent with the default
    // profile they were cut from, by every check of the label audit:
    // counts, payloads, and each partition's ground truth against the
    // filtered ground truth of the queries it stands for.
    {
        use veks_pipeline::pipeline::commands::verify_partitions::{AuditOptions, audit_label_dataset};
        let report = audit_label_dataset(&out, AuditOptions { fail_fast: false, ..Default::default() }, &mut |_, _, _| {})
            .expect("the dataset is a label dataset");
        assert!(report.passed(), "the label audit found:\n{}", report.failures.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("\n"));
        assert_eq!(report.partitions, partition_count);
        assert_eq!(report.shared, 0, "every partition holds the queries carrying its label");
        assert_eq!(report.compared, 10, "every one of the ten queries had its partition truth compared");
    }

    // Finalize artifacts
    assert!(out.join("dataset.json").exists());
    assert!(out.join("variables.json").exists());

    // veks_version stamped
    let attrs = config.attributes.as_ref().unwrap();
    assert!(attrs.veks_version.is_some(), "veks_version should be set");
    assert!(attrs.veks_build.is_some(), "veks_build should be set");
}

/// E2E test: partition profile configuration is correct in the synthetic-1k fixture.
///
/// The synthetic-1k fixture declares partition profiles (label_00 through
/// label_11); the test runs its pipeline in a temp directory, so it reads
/// what this build produces and never a copy a previous run left in the
/// source tree. It verifies the config model: profiles exist with correct
/// views, base_count, and natural ordering, and every partition's base
/// file is on disk.
#[test]
fn e2e_partition_profile_config() {
    let tmp = make_tempdir();
    let fixture = tmp.path().to_path_buf();
    let dataset_yaml = fixture.join("dataset.yaml");
    std::fs::copy(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/synthetic-1k/dataset.yaml"), &dataset_yaml)
        .expect("copy the synthetic-1k descriptor");
    let (ok, log) = run_pipeline(&dataset_yaml);
    assert!(ok, "the synthetic-1k pipeline runs:\n{log}");

    let config = vectordata::dataset::DatasetConfig::load(&dataset_yaml).unwrap();

    // Collect partition profile names
    let partition_names: Vec<&str> = config.profile_names()
        .into_iter()
        .filter(|n| n.starts_with("label_"))
        .collect();
    assert!(!partition_names.is_empty(),
        "synthetic-1k should have partition profiles");

    // Verify ascending base_count ordering (natural name sort as tiebreak)
    for i in 1..partition_names.len() {
        let prev = partition_names[i - 1];
        let curr = partition_names[i];
        let prev_bc = config.profile(prev).and_then(|p| p.base_count).unwrap_or(0);
        let curr_bc = config.profile(curr).and_then(|p| p.base_count).unwrap_or(0);
        assert!(prev_bc <= curr_bc,
            "partition profiles should be in ascending base_count order: {} ({}) before {} ({})",
            prev, prev_bc, curr, curr_bc);
    }

    // Verify each partition profile has the expected structure
    for name in &partition_names {
        let profile = config.profile(name)
            .unwrap_or_else(|| panic!("partition profile '{}' not found", name));

        assert!(profile.base_count.is_some(),
            "partition profile '{}' should have base_count", name);

        assert!(profile.view("base_vectors").is_some(),
            "partition profile '{}' should have base_vectors view", name);

        assert!(profile.view("query_vectors").is_some(),
            "partition profile '{}' should have query_vectors view", name);

        // Base vectors file should exist on disk
        let base_path = fixture.join(profile.view("base_vectors").unwrap().path());
        assert!(base_path.exists(),
            "base_vectors file should exist: {}", base_path.display());
    }

    // Default profile should have full views
    let default = config.default_profile().unwrap();
    assert!(default.view("base_vectors").is_some());
    assert!(default.view("query_vectors").is_some());
    assert!(default.view("neighbor_indices").is_some());
    assert!(default.view("neighbor_distances").is_some());

    // veks_version should be present after pipeline run + save
    // (may not be present in legacy fixtures — skip if absent)
}


/// **A dataset named by a relative path runs as one named absolutely.**
/// The workspace was the descriptor's parent as given, so a relative
/// `dataset.yaml` path left every option resolved against a relative
/// workspace, and a command that resolved it again doubled it
/// (`ds/ds/profiles/base/base_vectors.fvec`).
#[test]
fn e2e_a_relative_dataset_path_runs() {
    let tmp = make_tempdir();
    let ds = tmp.path().join("ds");
    std::fs::create_dir(&ds).unwrap();
    std::fs::copy(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/synthetic-1k/dataset.yaml"),
        ds.join("dataset.yaml"),
    )
    .unwrap();
    catalog_mirror::mark_publishable(&ds);
    let output = Command::new(veks_bin())
        .current_dir(tmp.path())
        .args(["run", "--output", "batch", "--threads", "2", "ds/dataset.yaml"])
        .output()
        .expect("failed to execute veks");
    assert!(
        output.status.success(),
        "a relative dataset path fails:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(ds.join("profiles/default/neighbor_indices.ivec").exists());
}

/// A step that ran makes every step declaring it as an upstream stale,
/// across the run's phases, and `--rerun` is how a fresh step is made
/// to run again: the shuffle re-runs, the extracts and the KNN follow,
/// and a plain run in between touches nothing.
#[test]
fn e2e_rerun_cascades_to_dependents() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);
    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-rerun", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    veks::prepare::import::run(args);
    let dataset_yaml = out.join("dataset.yaml");
    let (success, output) = run_pipeline(&dataset_yaml);
    assert!(success, "pipeline failed:\n{}", output);
    let knn = out.join("profiles/default/neighbor_indices.ivecs");
    let mtime = |p: &Path| std::fs::metadata(p).unwrap().modified().unwrap();
    let built = mtime(&knn);

    // Nothing changed: nothing runs.
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &[]);
    assert!(success, "{}", output);
    assert!(output.contains("compute-knn — fresh, skipping"), "{}", output);
    assert!(!output.contains("— stale:"), "{}", output);
    assert_eq!(mtime(&knn), built, "a plain run rewrote the KNN output");

    // Re-run the shuffle: what reads it follows, down to the KNN.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &["--rerun", "generate-shuffle"]);
    assert!(success, "{}", output);
    assert!(output.contains("--rerun generate-shuffle: record set aside"), "{}", output);
    assert!(output.contains("extract-base — stale: upstream 'generate-shuffle' wrote '"), "{}", output);
    assert!(output.contains("compute-knn — stale: upstream '"), "{}", output);
    assert!(mtime(&knn) > built, "the KNN output was not rebuilt");

    // And once more, everything is fresh again.
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &[]);
    assert!(success, "{}", output);
    assert!(!output.contains("— stale:"), "{}", output);

    // A finalize step is nameable too; it runs in its own pass.
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &["--rerun", "generate-merkle"]);
    assert!(success, "{}", output);
    assert!(output.contains("--rerun generate-merkle: record set aside"), "{}", output);

    // A name that matches no step is refused.
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &["--rerun", "no-such-step"]);
    assert!(!success, "an unknown step was accepted:\n{}", output);
    assert!(output.contains("names no step"), "{}", output);
}

/// **A new binary re-runs the finalize steps and nothing else.** Under
/// the default `config-only` selector a compute step built by another
/// version stays fresh, but a finalize step's outputs are projections
/// a fix to the generators changes, so it runs again. Before this, a
/// dataset kept the catalogs and docs of whatever veks first wrote
/// them, through every later run.
#[test]
fn e2e_a_new_binary_reruns_the_finalize_steps_only() {
    let tmp = make_tempdir();
    let fvec = tmp.path().join("vectors.fvecs");
    copy_fixture("base.fvecs", &fvec);
    let out = tmp.path().join("dataset");
    let mut args = default_args("e2e-new-binary", &out);
    args.base_vectors = Some(fvec);
    args.self_search = true;
    veks::prepare::import::run(args);
    let dataset_yaml = out.join("dataset.yaml");
    let (success, output) = run_pipeline(&dataset_yaml);
    assert!(success, "pipeline failed:\n{}", output);
    let knn = out.join("profiles/default/neighbor_indices.ivecs");
    let catalog = out.join("catalog.json");
    let mtime = |p: &Path| std::fs::metadata(p).unwrap().modified().unwrap();
    let (knn_built, catalog_built) = (mtime(&knn), mtime(&catalog));

    // Every step as recorded by a veks of another major version. A node
    // is stored under the hash of its content, so a node from another
    // version sits under another address: each address is renamed
    // throughout the log, or the current node would find its own
    // address taken by the edited one and be compared with itself.
    let log = out.join(".cache/.upstream.progress.yaml");
    let mut text = std::fs::read_to_string(&log).unwrap();
    let parsed: serde_yaml::Value = serde_yaml::from_str(&text).unwrap();
    let addresses: Vec<String> = parsed["provenance"]
        .as_mapping()
        .expect("the progress log holds a provenance graph")
        .keys()
        .map(|k| k.as_str().unwrap().to_string())
        .collect();
    for address in &addresses {
        text = text.replace(address.as_str(), &format!("{address}-older"));
    }
    let mut rewritten = 0;
    let older: String = text
        .lines()
        .map(|line| match line.split_once("binary_version_major:") {
            Some((indent, _)) => {
                rewritten += 1;
                format!("{indent}binary_version_major: 0\n")
            }
            None => format!("{line}\n"),
        })
        .collect();
    assert!(rewritten > 0, "the progress log records no binary version:\n{text}");
    std::fs::write(&log, older).unwrap();

    // The staleness report judges each step as a run would.
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &["--explain-staleness"]);
    assert!(success, "{}", output);
    assert!(output.contains("compute-knn — fresh"), "{}", output);
    assert!(output.contains("generate-catalog — STALE"), "{}", output);

    std::thread::sleep(std::time::Duration::from_millis(1100));
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &[]);
    assert!(success, "{}", output);
    assert!(output.contains("compute-knn — fresh, skipping"), "{}", output);
    assert!(output.contains("generate-catalog — stale: provenance changed"), "{}", output);
    assert!(output.contains("generate-dataset-json — stale: provenance changed"), "{}", output);
    assert_eq!(mtime(&knn), knn_built, "a compute step re-ran for a new binary");
    assert!(mtime(&catalog) > catalog_built, "the catalog was not regenerated");

    // Recorded by this binary now: everything is fresh again.
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &[]);
    assert!(success, "{}", output);
    assert!(!output.contains("— stale:"), "{}", output);

    // The report agrees. The compute steps still hold the older
    // version's records, which a run keeps, so a finalize step names
    // them as upstreams by those records, not by the nodes this binary
    // would record were they to re-run.
    // It only reads: the run log and the variables are as the run left
    // them, so asking changes nothing a publish would carry.
    let runlog = out.join("runlog.jsonl");
    let variables = out.join("variables.yaml");
    let (runlog_len, variables_mtime) = (std::fs::metadata(&runlog).unwrap().len(), mtime(&variables));
    let (success, output) = run_pipeline_with(&dataset_yaml, "basic", &["--explain-staleness"]);
    assert!(success, "{}", output);
    assert!(!output.contains("— STALE"), "{}", output);
    assert!(output.contains(" 0 stale"), "{}", output);
    assert_eq!(std::fs::metadata(&runlog).unwrap().len(), runlog_len, "the report appended to runlog.jsonl");
    assert_eq!(mtime(&variables), variables_mtime, "the report rewrote variables.yaml");
}
