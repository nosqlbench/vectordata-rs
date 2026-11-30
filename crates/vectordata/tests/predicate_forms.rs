// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! The predicate form census over a facet: every form with its key,
//! template and typed conditions; each predicate's form; binding one
//! predicate's comparands into its form's conditions; and the strata.
//!
//! `docs/design/srd-profile-selectors.md` (PS-11, PS-23) and
//! `docs/design/srd-record-binding-and-forms.md` (OT-14).

use vectordata::binding::{BindError, BindType, Layout};
use vectordata::formats::anode::{self, ANode};
use vectordata::formats::mnode::{MNode, MValue};
use vectordata::formats::pnode::{Comparand, ConjugateNode, ConjugateType, FieldRef, OpType, PNode, PredicateNode};
use vectordata::metadata_schema::FAMILIES_NAMESPACE;
use vectordata::predicate_forms::{Access, FormCensus};
use vectordata::{NoProgress, TestDataView};

fn leaf(field: &str, op: OpType, comparands: Vec<Comparand>) -> PNode {
    PNode::Predicate(PredicateNode { field: FieldRef::Named(field.into()), op, comparands })
}

fn all(children: Vec<PNode>) -> PNode {
    PNode::Conjugate(ConjugateNode { conjugate_type: ConjugateType::And, children })
}

fn int(v: i64) -> Vec<Comparand> {
    vec![Comparand::Int(v)]
}

fn text(s: &str) -> Vec<Comparand> {
    vec![Comparand::Text(s.into())]
}

/// One metadata record: a text topic, a 32-bit year, a 64-bit count, a
/// float score and a flag — enough types for projection to matter.
fn metadata() -> MNode {
    let mut n = MNode::new();
    n.insert("topic".into(), MValue::Text("graphs".into()));
    n.insert("year".into(), MValue::Int32(2020));
    n.insert("citations".into(), MValue::Int(7));
    n.insert("score".into(), MValue::Float32(0.5));
    n.insert("open".into(), MValue::Bool(true));
    n
}

fn write_slab(path: &std::path::Path, records: &[Vec<u8>], namespaces: &[(&str, Vec<Vec<u8>>)]) {
    let cfg = slabtastic::WriterConfig::new(4096, 4096, 1 << 20, false).unwrap();
    let mut w = slabtastic::SlabWriter::new(path, cfg).unwrap();
    for r in records {
        w.add_record(r).unwrap();
    }
    for (name, records) in namespaces {
        w.start_namespace(name).unwrap();
        for r in records {
            w.add_record(r).unwrap();
        }
    }
    w.finish().unwrap();
}

/// A dataset of one metadata record (`fields`) and `predicates`, with
/// `families` records beside the predicates when given.
fn dataset(
    dir: &std::path::Path,
    fields: &MNode,
    predicates: &[PNode],
    families: Option<Vec<(&str, f64)>>,
) -> std::sync::Arc<dyn TestDataView> {
    write_slab(&dir.join("metadata_content.slab"), &[fields.to_bytes()], &[]);
    let namespaces: Vec<(&str, Vec<Vec<u8>>)> = match families {
        None => vec![],
        Some(rows) => vec![(
            FAMILIES_NAMESPACE,
            rows.iter()
                .map(|(family, selectivity)| {
                    let mut n = MNode::new();
                    n.insert("family".into(), MValue::Text((*family).into()));
                    n.insert("selectivity".into(), MValue::Float(*selectivity));
                    anode::encode(&ANode::MNode(n))
                })
                .collect(),
        )],
    };
    write_slab(
        &dir.join("predicates.slab"),
        &predicates.iter().map(|p| p.to_bytes_named()).collect::<Vec<_>>(),
        &namespaces,
    );
    std::fs::write(
        dir.join("dataset.yaml"),
        "name: s\nprofiles:\n  default:\n    metadata_content: metadata_content.slab\n    metadata_predicates: predicates.slab\n",
    )
    .unwrap();
    vectordata::TestDataGroup::load(dir.to_str().unwrap()).unwrap().profile("default").unwrap()
}

fn census(view: &dyn TestDataView) -> FormCensus {
    let predicates = view.open_facet_records("metadata_predicates").unwrap();
    FormCensus::of_facet(&predicates, &mut NoProgress).unwrap()
}

/// A mixed set of three shapes over five predicates, two of them the
/// same shape written in opposite orders.
fn mixed() -> Vec<PNode> {
    vec![
        all(vec![leaf("topic", OpType::Eq, text("graphs")), leaf("year", OpType::Ge, int(2001))]),
        leaf("citations", OpType::Le, int(40)),
        all(vec![leaf("year", OpType::Ge, int(1990)), leaf("topic", OpType::Eq, text("trees"))]),
        all(vec![leaf("year", OpType::Le, int(2010)), leaf("year", OpType::Ge, int(2000))]),
        leaf("citations", OpType::Le, int(3)),
    ]
}

/// **The forms**: each distinct form once, in the order of its
/// rendered text, with its key, its template, its typed conditions and
/// how many predicates take it.
#[test]
fn the_census_holds_every_form_with_typed_conditions_and_counts() {
    let tmp = tempfile::tempdir().unwrap();
    let view = dataset(tmp.path(), &metadata(), &mixed(), None);
    let layout = Layout::resolve(&*view).unwrap();
    let c = census(&*view);

    assert_eq!(c.count(), 5);
    let forms: Vec<(&str, Option<&str>, u64)> = c.forms().iter().map(|f| (f.form(), f.key(), f.count())).collect();
    assert_eq!(
        forms,
        [
            ("(topic = ? AND year >= ?)", Some("topic.eq_year.range"), 2),
            ("(year <= ? AND year >= ?)", Some("year.le_year.range"), 1),
            ("citations <= ?", Some("citations.le"), 2),
        ]
    );
    // Each predicate's form, whatever order it wrote its conditions in.
    assert_eq!((0..6).map(|o| c.form_at(o)).collect::<Vec<_>>(), [Some(0), Some(2), Some(0), Some(1), Some(2), None]);
    assert_eq!(c.fields().into_iter().collect::<Vec<_>>(), ["citations", "topic", "year"]);
    assert_eq!(c.index_needs()[&("year".to_string(), Access::Range)], 3);

    // The template is what a statement's text is rendered from; the
    // binder types each of its conditions as the field is.
    let both = &c.forms()[0];
    assert_eq!(both.template().to_string(), "(topic = ? AND year >= ?)");
    let binder = both.binder(&layout).unwrap();
    let typed: Vec<(&str, OpType, &BindType)> =
        binder.conditions().iter().map(|c| (c.field.as_str(), c.op, &c.bind_type)).collect();
    assert_eq!(typed, [("topic", OpType::Eq, &BindType::Text), ("year", OpType::Ge, &BindType::Int32)]);
}

/// **Binding one predicate** hands its comparands to its form's
/// conditions, in the form's order, however the predicate was written.
#[test]
fn a_predicate_binds_into_its_forms_conditions_in_canonical_order() {
    let tmp = tempfile::tempdir().unwrap();
    let view = dataset(tmp.path(), &metadata(), &mixed(), None);
    let layout = Layout::resolve(&*view).unwrap();
    let predicates = view.open_facet_records("metadata_predicates").unwrap();
    let c = census(&*view);
    let binders: Vec<_> = c.forms().iter().map(|f| f.binder(&layout).unwrap()).collect();

    let bound = |ordinal: u64| {
        let mut out: Vec<(String, Comparand)> = Vec::new();
        binders[c.form_at(ordinal).unwrap()]
            .bind_each(&predicates.record_bytes(ordinal).unwrap(), |condition, comparands| {
                out.extend(comparands.iter().map(|c| (condition.field.clone(), c.clone())));
            })
            .unwrap();
        out
    };
    // Predicates 0 and 2 are one form written in opposite orders.
    assert_eq!(bound(0), [("topic".into(), Comparand::Text("graphs".into())), ("year".into(), Comparand::Int(2001))]);
    assert_eq!(bound(2), [("topic".into(), Comparand::Text("trees".into())), ("year".into(), Comparand::Int(1990))]);
    assert_eq!(bound(3), [("year".into(), Comparand::Int(2010)), ("year".into(), Comparand::Int(2000))]);

    // A predicate of another form is refused by a form's binder.
    let msg = binders[0].bind_each(&predicates.record_bytes(1).unwrap(), |_, _| {}).unwrap_err().to_string();
    assert!(msg.contains("differs from the one this binder was compiled against"), "{msg}");
}

/// A membership condition has one comparand per member, and its arity
/// is part of the form.
#[test]
fn a_membership_condition_carries_every_member() {
    let tmp = tempfile::tempdir().unwrap();
    let members = vec![Comparand::Int(1990), Comparand::Int(1991), Comparand::Int(1992)];
    let view = dataset(tmp.path(), &metadata(), &[leaf("year", OpType::In, members.clone())], None);
    let c = census(&*view);
    let form = &c.forms()[0];
    assert_eq!((form.form(), form.key()), ("year in (?×3)", Some("year.in3")));
    assert_eq!(form.template().to_string(), "year IN (?, ?, ?)");
    let binder = form.binder(&Layout::resolve(&*view).unwrap()).unwrap();
    assert_eq!(binder.conditions()[0].arity, 3);
    let predicates = view.open_facet_records("metadata_predicates").unwrap();
    binder.bind_each(&predicates.record_bytes(0).unwrap(), |_, comparands| assert_eq!(comparands, members)).unwrap();
}

/// **A form that cannot be bound says so when its binder is asked
/// for**, with the number of predicates behind the refusal: a field the
/// metadata does not have, and a form that is not a flat conjunction.
#[test]
fn forms_that_cannot_be_bound_are_refused_by_their_binder() {
    let tmp = tempfile::tempdir().unwrap();
    let or = PNode::Conjugate(ConjugateNode {
        conjugate_type: ConjugateType::Or,
        children: vec![leaf("year", OpType::Eq, int(1)), leaf("year", OpType::Eq, int(2))],
    });
    let predicates = vec![leaf("absent", OpType::Eq, int(1)), or, leaf("absent", OpType::Eq, int(2))];
    let view = dataset(tmp.path(), &metadata(), &predicates, None);
    let layout = Layout::resolve(&*view).unwrap();
    let c = census(&*view);

    let disjunction = &c.forms()[0];
    assert_eq!((disjunction.form(), disjunction.key(), disjunction.count()), ("(year = ? OR year = ?)", None, 1));
    assert!(disjunction.unkeyed().unwrap().contains("disjunction"));
    let msg = disjunction.binder(&layout).unwrap_err().to_string();
    assert!(msg.contains("flat conjunction"), "{msg}");

    let absent = &c.forms()[1];
    assert_eq!((absent.form(), absent.count()), ("absent = ?", 2));
    match absent.binder(&layout) {
        Err(BindError::NoSuchField { field, available }) => {
            assert_eq!(field, "absent");
            assert!(available.contains(&"year".to_string()));
        }
        other => panic!("expected a refusal naming the field, got {other:?}"),
    }
}

/// A record that is not a predicate fails the census, naming its
/// ordinal: the leader byte is the authority on what a record is.
#[test]
fn a_metadata_record_among_the_predicates_fails_the_census() {
    let tmp = tempfile::tempdir().unwrap();
    let view = dataset(tmp.path(), &metadata(), &mixed(), None);
    let content = view.open_facet_records("metadata_content").unwrap();
    let msg = FormCensus::of_facet(&content, &mut NoProgress).unwrap_err().to_string();
    assert!(msg.contains("predicate 0") && msg.contains("not a predicate"), "{msg}");
}

/// **Strata**: where the facet publishes a family and a selectivity
/// per predicate, the census holds the distinct families and bands and
/// each predicate's own. The band is the decade of the selectivity.
#[test]
fn strata_are_read_from_the_families_namespace() {
    let tmp = tempfile::tempdir().unwrap();
    let families = vec![
        ("topical", 0.012),
        ("control", 0.1),
        ("topical", 0.0009),
        ("bibliographic", 0.0031),
        ("control", 0.0),
    ];
    let view = dataset(tmp.path(), &metadata(), &mixed(), Some(families));
    let c = census(&*view);
    let strata = c.strata().expect("the facet publishes strata");

    assert_eq!(strata.families(), ["bibliographic", "control", "topical"]);
    assert_eq!(strata.bands(), ["1e-1", "1e-2", "1e-3"], "widest first");
    assert_eq!(
        (0..5).map(|o| strata.family_at(o)).collect::<Vec<_>>(),
        [Some("topical"), Some("control"), Some("topical"), Some("bibliographic"), Some("control")]
    );
    // 0.0031 is inside the half-decade around 1e-3 (it ends at 0.00316).
    assert_eq!(
        (0..5).map(|o| strata.band_at(o)).collect::<Vec<_>>(),
        [Some("1e-2"), Some("1e-1"), Some("1e-3"), Some("1e-3"), None],
        "a selectivity of zero has no band"
    );
    assert_eq!(strata.family_at(5), None);
}

/// Strata that describe a different number of predicates than the
/// facet holds are refused: a per-predicate label that is off by one
/// would mislabel every measurement after it.
#[test]
fn strata_that_do_not_line_up_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let view = dataset(tmp.path(), &metadata(), &mixed(), Some(vec![("topical", 0.01)]));
    let predicates = view.open_facet_records("metadata_predicates").unwrap();
    match FormCensus::of_facet(&predicates, &mut NoProgress) {
        Err(BindError::Facet(msg)) => {
            assert!(msg.contains("describes 1 predicates and the facet holds 5"), "{msg}")
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// **The census reports progress**: at the start, as it reads, and at
/// the end — it fetches the whole facet when the facet is remote.
#[test]
fn the_census_reports_progress() {
    let tmp = tempfile::tempdir().unwrap();
    let predicates: Vec<PNode> = (0..2_500).map(|i| leaf("year", OpType::Eq, int(1990 + i % 30))).collect();
    let view = dataset(tmp.path(), &metadata(), &predicates, None);
    let facet = view.open_facet_records("metadata_predicates").unwrap();
    let mut heard: Vec<(String, u64, u64)> = Vec::new();
    let mut sink = |label: &str, done: u64, total: u64| heard.push((label.to_string(), done, total));
    FormCensus::of_facet(&facet, &mut sink).unwrap();
    assert!(heard.iter().all(|(label, _, total)| label == "censusing predicate forms" && *total == 2_500));
    assert_eq!(heard.iter().map(|h| h.1).collect::<Vec<_>>(), [0, 1_000, 2_000, 2_500]);
}
