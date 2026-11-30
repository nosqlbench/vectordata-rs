// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The predicated fixture (`vectordata::fixtures`) is what its
//! documentation says it is.
//!
//! Other projects test against this copy. These tests hold it to the
//! properties they rely on, so a regeneration that loses one — or a
//! format change made without regenerating — fails here and not in
//! someone else's test suite.

use std::collections::BTreeSet;
use std::path::PathBuf;

use vectordata::binding::{Binder, Layout, LayoutSource, Nullability};
use vectordata::predicate_forms::FormCensus;
use vectordata::fixtures::{PREDICATED_DEPTH, PREDICATED_FILES, PREDICATED_PROFILES, predicated};
use vectordata::ground_truth::{AdmittedRows, GroundTruth, TruthKind};
use vectordata::verify::{Check, FilteredRows, VerifyOptions};
use vectordata::{NoProgress, TestDataGroup, TestDataView};

fn open() -> (tempfile::TempDir, TestDataGroup) {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = predicated(tmp.path()).unwrap();
    let group = TestDataGroup::load(dataset.to_str().unwrap()).unwrap();
    (tmp, group)
}

fn view(group: &TestDataGroup, profile: &str) -> std::sync::Arc<dyn TestDataView> {
    group.profile(profile).unwrap_or_else(|| panic!("profile {profile}"))
}

/// **What is embedded is what is checked in.** The accessor's list,
/// the `FILES` list the regeneration writes, and the files on disk are
/// one set, and each embedded file is its file's bytes.
#[test]
fn the_embedded_files_are_the_checked_in_files() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/predicated");
    let listed: BTreeSet<String> =
        std::fs::read_to_string(dir.join("FILES")).unwrap().lines().map(str::to_string).collect();
    let embedded: BTreeSet<String> = PREDICATED_FILES.iter().map(|(path, _)| path.to_string()).collect();
    assert_eq!(embedded, listed, "update the list in src/fixtures.rs to match fixtures/predicated/FILES");
    for (path, bytes) in PREDICATED_FILES {
        assert_eq!(&std::fs::read(dir.join(path)).unwrap()[..], *bytes, "{path}");
    }
}

/// The accessor writes a dataset that opens, with the profiles it
/// names, and may be called again on the same directory.
#[test]
fn the_fixture_opens_with_its_profiles() {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = predicated(tmp.path()).unwrap();
    assert_eq!(dataset, tmp.path());
    predicated(tmp.path()).unwrap();
    let group = TestDataGroup::load(dataset.to_str().unwrap()).unwrap();
    let names: BTreeSet<String> = group.profile_names().into_iter().collect();
    for profile in PREDICATED_PROFILES {
        assert!(names.contains(profile), "{profile} in {names:?}");
    }
}

/// **Every profile passes verification with every admitted row read.**
/// The fixture is a dataset that meets the publishing guarantees its
/// consumers rely on without re-checking.
#[test]
fn every_profile_passes_exhaustive_verification() {
    let (_tmp, group) = open();
    let options = VerifyOptions { filtered_rows: FilteredRows::Every, ..Default::default() };
    for profile in PREDICATED_PROFILES {
        let report = view(&group, profile).verify_report(&options, &mut NoProgress);
        assert!(report.passed(), "{profile}: {:?}", report.failures);
        assert!(report.checked.contains(&Check::V5TruthIndices), "{profile} holds a ground truth");
        if profile != "100" {
            assert!(report.checked.contains(&Check::V10FilteredCoherence), "{profile} holds filtered truths");
        }
    }
}

/// **The mixed set has rows of every kind**: full, shorter than the
/// depth, and empty — which is what a consumer's handling of short
/// results is tested against — and so a ceiling below one. The uniform
/// set's every row is full.
#[test]
fn the_mixed_truth_has_full_short_and_empty_rows() {
    let (_tmp, group) = open();
    let default = view(&group, "default");
    let truth = GroundTruth::open(&*default, TruthKind::Prefiltered).unwrap();
    assert_eq!((truth.queries(), truth.width()), (10, PREDICATED_DEPTH));
    let depths: Vec<usize> = (0..truth.queries()).map(|q| truth.depth(q).unwrap()).collect();
    assert!(depths.contains(&PREDICATED_DEPTH), "a full row: {depths:?}");
    assert!(depths.contains(&0), "a row with no neighbor: {depths:?}");
    assert!(depths.iter().any(|d| (1..PREDICATED_DEPTH).contains(d)), "a short row: {depths:?}");

    let coverage = truth.coverage(PREDICATED_DEPTH, &mut NoProgress).unwrap();
    assert_eq!(coverage.rows, 10);
    assert_eq!(coverage.full as usize, depths.iter().filter(|d| **d == PREDICATED_DEPTH).count());
    assert_eq!(coverage.empty as usize, depths.iter().filter(|d| **d == 0).count());
    assert!(coverage.ceiling() > 0.0 && coverage.ceiling() < 1.0, "{coverage:?}");

    // The postfiltered truth is never deeper than the prefiltered one.
    let post = GroundTruth::open(&*default, TruthKind::Postfiltered).unwrap();
    for (query, depth) in depths.iter().enumerate() {
        assert!(post.depth(query).unwrap() <= *depth, "query {query}");
    }

    let uniform = view(&group, "100-uniform-2-1e-1");
    let truth = GroundTruth::open(&*uniform, TruthKind::Prefiltered).unwrap();
    let coverage = truth.coverage(PREDICATED_DEPTH, &mut NoProgress).unwrap();
    assert_eq!((coverage.full, coverage.empty, coverage.ceiling()), (10, 0, 1.0));
}

/// **The admitted rows agree with the truths computed from them**, on
/// every profile that has them: the prefiltered depth is the lesser of
/// the depth and the admitted count, and every neighbor is admitted.
#[test]
fn the_admitted_rows_agree_with_the_filtered_truths() {
    let (_tmp, group) = open();
    for profile in ["default", "100-mixed", "100-uniform-2-1e-1"] {
        let view = view(&group, profile);
        let admitted = AdmittedRows::open(&*view).unwrap();
        let truth = GroundTruth::open(&*view, TruthKind::Prefiltered).unwrap();
        assert_eq!(admitted.queries(), truth.queries(), "{profile}");
        for query in 0..truth.queries() {
            let set = admitted.get(query).unwrap();
            let neighbors = truth.neighbors(query).unwrap();
            assert_eq!(neighbors.len(), PREDICATED_DEPTH.min(set.len()), "{profile} query {query}");
            assert!(neighbors.iter().all(|n| set.contains(*n)), "{profile} query {query}");
        }
    }
}

/// **The layout is declared**: from the layout facet, every field
/// typed and its nullability stated, and every record binds through it.
#[test]
fn the_layout_is_declared_and_every_record_binds() {
    let (_tmp, group) = open();
    let default = view(&group, "default");
    let layout = Layout::resolve(&*default).unwrap();
    assert_eq!(layout.source(), LayoutSource::LayoutFacet);
    assert!(layout.unproven().is_empty(), "{:?}", layout.unproven());
    assert!(!layout.nullability().contains(&Nullability::Unknown));
    assert!(layout.nullability().contains(&Nullability::NeverNull));
    assert!(layout.names().len() > 3, "several fields: {:?}", layout.names());

    let content = default.open_facet_records("metadata_content").unwrap();
    assert_eq!(content.count().unwrap(), 190);
    let binder = Binder::all(&layout);
    for ordinal in 0..content.count().unwrap() {
        let record = content.record_bytes(ordinal).unwrap();
        layout.check_record(&record).unwrap_or_else(|e| panic!("record {ordinal}: {e}"));
        binder
            .bind_each(&record, |slot, field| {
                assert!(!(field.is_null() && layout.nullability()[slot] == Nullability::NeverNull), "record {ordinal}");
            })
            .unwrap();
    }
}

/// **The mixed set has several forms and publishes strata; the
/// uniform set has one form, whose key is the profile's `form`
/// attribute.** Every predicate of both binds into its form.
#[test]
fn the_predicate_sets_have_the_forms_and_strata_they_claim() {
    let (_tmp, group) = open();
    let census_of = |profile: &str| {
        let view = view(&group, profile);
        let layout = Layout::resolve(&*view).unwrap();
        let predicates = view.open_facet_records("metadata_predicates").unwrap();
        let census = FormCensus::of_facet(&predicates, &mut NoProgress).unwrap();
        let binders: Vec<_> = census
            .forms()
            .iter()
            .map(|f| f.binder(&layout).unwrap_or_else(|e| panic!("{profile} form {}: {e}", f.form())))
            .collect();
        for ordinal in 0..census.count() {
            let binder = &binders[census.form_at(ordinal).unwrap()];
            let mut bound = 0usize;
            binder.bind_each(&predicates.record_bytes(ordinal).unwrap(), |_, comparands| bound += comparands.len()).unwrap();
            assert_eq!(bound, binder.conditions().iter().map(|c| c.arity).sum::<usize>(), "{profile} predicate {ordinal}");
        }
        census
    };

    let mixed = census_of("default");
    assert_eq!(mixed.count(), 10);
    assert!(mixed.forms().len() >= 3, "several forms: {:?}", mixed.forms().iter().map(|f| f.form()).collect::<Vec<_>>());
    assert!(mixed.forms().iter().any(|f| f.parts() >= 2), "a multi-condition form");
    let strata = mixed.strata().expect("the mixed set publishes strata");
    assert!(strata.families().len() >= 2, "{:?}", strata.families());
    assert!(strata.bands().len() >= 2, "{:?}", strata.bands());
    for ordinal in 0..10 {
        assert!(strata.family_at(ordinal).is_some() && strata.band_at(ordinal).is_some(), "predicate {ordinal}");
    }

    let uniform = census_of("100-uniform-2-1e-1");
    assert_eq!(uniform.forms().len(), 1);
    let key = uniform.forms()[0].key().expect("a uniform form is a flat conjunction").to_string();
    // The profile's own `form` and `form_shape` attributes, read from its descriptor.
    let yaml = String::from_utf8(PREDICATED_FILES.iter().find(|(p, _)| *p == "dataset.yaml").unwrap().1.to_vec()).unwrap();
    assert!(yaml.contains(&format!("form: {key}")), "the uniform form's key {key} is the published form attribute");
    assert!(yaml.contains(uniform.forms()[0].form()), "the rendered form is the published form_shape");
    let strata = uniform.strata().unwrap();
    assert_eq!((strata.families(), strata.bands()), (&["uniform".to_string()][..], &["1e-1".to_string()][..]));
}
