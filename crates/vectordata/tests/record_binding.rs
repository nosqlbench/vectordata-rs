// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Binding records to operation parameters.
//!
//! Numbered as the acceptance cases in
//! `docs/design/srd-record-binding-and-forms.md` §10.

use std::collections::HashMap;

use vectordata::binding::{BindType, Binder, Form, Layout, forms_of, form_by_name};
use vectordata::formats::mnode::{MNode, MValue, TypeTag};
#[allow(unused_imports)]
use vectordata::formats::mnode::vernacular as render;

fn slab(path: &std::path::Path, records: &[MNode]) {
    let cfg = slabtastic::WriterConfig::new(4096, 4096, 1 << 20, false).unwrap();
    let mut w = slabtastic::SlabWriter::new(path, cfg).unwrap();
    for r in records {
        w.add_record(&r.to_bytes()).unwrap();
    }
    w.finish().unwrap();
}

fn slab_with_forms(path: &std::path::Path, records: &[MNode], forms: &[&str]) {
    let cfg = slabtastic::WriterConfig::new(4096, 4096, 1 << 20, false).unwrap();
    let mut w = slabtastic::SlabWriter::new(path, cfg).unwrap();
    for r in records {
        w.add_record(&r.to_bytes()).unwrap();
    }
    w.start_namespace("forms").unwrap();
    for f in forms {
        w.add_record(f.as_bytes()).unwrap();
    }
    w.finish().unwrap();
}

fn row(id: i64, tag: &str, score: f64) -> MNode {
    let mut n = MNode::new();
    n.insert("id".into(), MValue::Int(id));
    n.insert("tag".into(), MValue::Text(tag.into()));
    n.insert("score".into(), MValue::Float(score));
    n
}

fn dataset(dir: &std::path::Path, build: impl Fn(&std::path::Path)) {
    std::fs::create_dir_all(dir).unwrap();
    build(&dir.join("metadata_content.slab"));
    std::fs::write(dir.join("b.fvec"), [4u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    std::fs::write(
        dir.join("dataset.yaml"),
        "name: b\nprofiles:\n  default:\n    base_vectors: b.fvec\n    \
         metadata_content: metadata_content.slab\n",
    )
    .unwrap();
}

fn open(dir: &std::path::Path) -> vectordata::records::RecordFacet {
    let g = vectordata::TestDataGroup::load(dir.to_str().unwrap()).unwrap();
    let view = g.profile("default").unwrap();
    view.open_facet_records("metadata_content").unwrap()
}

// ── cases 5, 6: the binding contract ───────────────────────────────

/// **Case 5** — a bound record is names and typed values, in declared
/// order. **Case 6** — the schema is obtained once, before any record.
#[test]
fn a_bound_record_is_named_typed_values_in_declared_order() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| slab(p, &[row(1, "a", 1.5), row(2, "b", 2.5)]));
    let facet = open(tmp.path());

    // Once, before any record.
    let layout = Layout::discover(&facet).unwrap();
    assert_eq!(layout.names(), ["id", "tag", "score"]);
    assert_eq!(
        layout.types(),
        [BindType::Int64, BindType::Text, BindType::Float64]
    );

    let binder = Binder::all(&layout);
    assert_eq!(binder.parameters(), ["id", "tag", "score"]);

    // Per record, into the caller's buffer.
    let mut out = Vec::new();
    let bytes = facet.record_bytes(1).unwrap();
    binder.bind(&bytes, &mut out).unwrap();
    assert_eq!(out.len(), 3);
    assert_eq!(out[0].as_i64(), Some(2));
    assert_eq!(out[1].as_str(), Some("b"));
    assert_eq!(out[2].as_f64(), Some(2.5));
}

/// A template may name fields in any order, and bind order follows the
/// template rather than the record.
#[test]
fn bind_order_follows_the_template_not_the_record() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| slab(p, &[row(7, "z", 9.0)]));
    let facet = open(tmp.path());
    let layout = Layout::discover(&facet).unwrap();

    let binder = Binder::select(&layout, &["score", "id"]).unwrap();
    assert_eq!(binder.parameters(), ["score", "id"]);

    let mut out = Vec::new();
    let bytes = facet.record_bytes(0).unwrap();
    binder.bind(&bytes, &mut out).unwrap();
    assert_eq!(out[0].as_f64(), Some(9.0));
    assert_eq!(out[1].as_i64(), Some(7));
}

/// A field the facet does not have is refused when the binder is
/// built, naming what the facet does have — not on the first cycle.
#[test]
fn an_unknown_field_is_refused_at_compile_time() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| slab(p, &[row(1, "a", 1.0)]));
    let facet = open(tmp.path());
    let layout = Layout::discover(&facet).unwrap();

    let err = Binder::select(&layout, &["id", "nope"]).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("nope"), "{msg}");
    assert!(msg.contains("id, tag, score"), "names what it does have: {msg}");
}

/// **Names are the metadata names**, and a runtime may override one for
/// substitution — applied at compile time, leaving the facet's own name
/// untouched.
#[test]
fn a_parameter_may_be_renamed_without_touching_the_field() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| slab(p, &[row(3, "c", 3.5)]));
    let facet = open(tmp.path());
    let layout = Layout::discover(&facet).unwrap();

    let mut overrides = HashMap::new();
    overrides.insert("id".to_string(), "pk".to_string());
    let binder = Binder::all(&layout).with_overrides(&overrides);

    assert_eq!(binder.parameters(), ["pk", "tag", "score"]);
    // The facet still calls it `id`.
    assert_eq!(layout.names()[0], "id");

    let mut out = Vec::new();
    let bytes = facet.record_bytes(0).unwrap();
    binder.bind(&bytes, &mut out).unwrap();
    assert_eq!(out[0].as_i64(), Some(3), "the rename moved no data");
}

// ── cases 1–4: forms ───────────────────────────────────────────────

/// **Case 1 / case 10 — the gate.** A facet with no `forms` namespace
/// offers exactly one form and binds unchanged. That is every dataset
/// in existence; absence is not an empty set.
#[test]
fn a_facet_without_forms_offers_one_implicit_form() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| slab(p, &[row(1, "a", 1.0)]));
    let facet = open(tmp.path());

    let forms = forms_of(&facet).unwrap();
    assert_eq!(forms.len(), 1, "one implicit form, not none");
    assert_eq!(forms[0].name, Form::IMPLICIT);

    // And it binds every field under its own name.
    let layout = Layout::discover(&facet).unwrap();
    let binder = forms[0].binder(&layout).unwrap();
    assert_eq!(binder.parameters(), ["id", "tag", "score"]);
}

/// **Case 2** — declared forms are enumerable by name, and each
/// compiles to its own binder.
#[test]
fn declared_forms_are_enumerable_and_compile_independently() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| {
        slab_with_forms(
            p,
            &[row(1, "a", 1.0)],
            &[
                r#"{"name":"row","operation":"insert","fields":["id","tag","score"]}"#,
                r#"{"name":"key","operation":"get","fields":["id"],"parameters":{"id":"pk"}}"#,
            ],
        )
    });
    let facet = open(tmp.path());
    let layout = Layout::discover(&facet).unwrap();

    let forms = forms_of(&facet).unwrap();
    let names: Vec<&str> = forms.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["row", "key"]);

    let row_binder = form_by_name(&facet, "row").unwrap().binder(&layout).unwrap();
    assert_eq!(row_binder.parameters(), ["id", "tag", "score"]);

    // A second form of the same records, binding a subset under a
    // different parameter name.
    let key_binder = form_by_name(&facet, "key").unwrap().binder(&layout).unwrap();
    assert_eq!(key_binder.parameters(), ["pk"]);
    assert_eq!(key_binder.types(), [BindType::Int64]);

    let mut out = Vec::new();
    let bytes = facet.record_bytes(0).unwrap();
    key_binder.bind(&bytes, &mut out).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].as_i64(), Some(1));
}

/// **Case 3** — a form the facet does not offer is refused, naming the
/// ones it does.
#[test]
fn an_unknown_form_is_refused_naming_what_is_offered() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| {
        slab_with_forms(p, &[row(1, "a", 1.0)], &[r#"{"name":"row"}"#])
    });
    let facet = open(tmp.path());

    let msg = form_by_name(&facet, "document").unwrap_err().to_string();
    assert!(msg.contains("document"), "{msg}");
    assert!(msg.contains("row"), "names what is offered: {msg}");
}

/// **Case 4** — a form carrying keys this build does not know is
/// preserved, not rejected. A writer recording a capability this build
/// lacks is recording, not misbehaving.
#[test]
fn an_unrecognised_form_key_is_preserved() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| {
        slab_with_forms(
            p,
            &[row(1, "a", 1.0)],
            &[r#"{"name":"row","consistency":"quorum","ttl_seconds":600}"#],
        )
    });
    let facet = open(tmp.path());

    let form = form_by_name(&facet, "row").unwrap();
    assert_eq!(form.extra.get("consistency").and_then(|v| v.as_str()), Some("quorum"));
    assert_eq!(form.extra.get("ttl_seconds").and_then(|v| v.as_u64()), Some(600));
    // And it still compiles — an unknown key is not a broken form.
    let layout = Layout::discover(&facet).unwrap();
    assert_eq!(form.binder(&layout).unwrap().parameters(), ["id", "tag", "score"]);
}

// ── cases 13, 14, 16: the type asymmetry (OT-A) ────────────────────

/// **Case 13** — a `Half` binds as a float, not as a smallint.
///
/// The rendering mapping calls it `smallint`, which is right in a
/// `CREATE TABLE` and would send the bit pattern as an integer in a
/// bind. Binding needs its own mapping, and this is the case that says
/// so.
#[test]
fn a_half_binds_as_a_float_not_an_integer() {
    assert_eq!(BindType::of_tag(TypeTag::Half), BindType::Float16);
    assert_ne!(BindType::of_tag(TypeTag::Half), BindType::Int16);
    // The rendering mapping still says smallint, and is still right
    // about DDL — the two answers coexist rather than one being wrong.
    //
    // The hazard is concrete: `MValue::Half` holds the binary16 *bit
    // pattern* as a u16. 0x3C00 is 1.0. A binder that took the
    // rendering type would send 15360 to a smallint column and nothing
    // downstream would notice.
    let mut n = MNode::new();
    n.insert("h".into(), MValue::Half(0x3C00));
    assert!(render::to_cql_schema(&n).contains("smallint"));
}

/// **Case 14** — a container's element type is not collapsed to text.
///
/// The tag alone does not determine it, and the honest answer is to
/// say so rather than guess. A caller preparing a statement against an
/// underdetermined type needs a form or a sample.
#[test]
fn container_element_types_are_undetermined_rather_than_guessed() {
    for tag in [TypeTag::List, TypeTag::Array] {
        assert_eq!(BindType::of_tag(tag), BindType::List(None));
        assert!(BindType::of_tag(tag).is_underdetermined());
    }
    assert_eq!(BindType::of_tag(TypeTag::Set), BindType::Set(None));
    assert_eq!(BindType::of_tag(TypeTag::Map), BindType::Map(None, None));
    assert!(BindType::of_tag(TypeTag::TypedMap).is_underdetermined());

    // A scalar is fully determined.
    assert!(!BindType::of_tag(TypeTag::Int).is_underdetermined());
    assert!(!BindType::of_tag(TypeTag::UuidV7).is_underdetermined());
}

/// **Case 16** — the mapping is exhaustive.
///
/// Not a property a test can prove — an unhandled tag fails to compile,
/// which is the real guarantee. What this pins is that every tag
/// currently defined has an answer, and that null carries no type of
/// its own.
#[test]
fn every_tag_has_a_bind_type() {
    let all = [
        TypeTag::Text, TypeTag::Int, TypeTag::Float, TypeTag::Bool, TypeTag::Bytes,
        TypeTag::Null, TypeTag::EnumStr, TypeTag::EnumOrd, TypeTag::List, TypeTag::Map,
        TypeTag::TextValidated, TypeTag::Ascii, TypeTag::Int32, TypeTag::Short,
        TypeTag::Decimal, TypeTag::Varint, TypeTag::Float32, TypeTag::Half,
        TypeTag::Millis, TypeTag::Nanos, TypeTag::Date, TypeTag::Time, TypeTag::DateTime,
        TypeTag::UuidV1, TypeTag::UuidV7, TypeTag::Ulid, TypeTag::Array, TypeTag::Set,
        TypeTag::TypedMap,
    ];
    assert_eq!(all.len(), 29, "the tag set is a cross-language contract");
    for tag in all {
        let _ = BindType::of_tag(tag);
    }
    // Null has no type of its own; the parameter's type comes from the
    // schema, not from the absence.
    assert_eq!(BindType::of_tag(TypeTag::Null), BindType::Null);
    // The temporals and identifiers stay distinguishable, which is what
    // the rendering mapping cannot preserve.
    assert_ne!(
        BindType::of_tag(TypeTag::UuidV1),
        BindType::of_tag(TypeTag::UuidV7)
    );
    assert_ne!(
        BindType::of_tag(TypeTag::Millis),
        BindType::of_tag(TypeTag::Nanos)
    );
    // The three temporals differ in encoding as well as meaning, and
    // the bind type has to say so: `Date`, `Time` and `DateTime` are
    // strings on the wire while `Millis` and `Nanos` are numbers. A
    // parameter typed as a number and bound from a string is the kind
    // of mistake nothing downstream reports.
    assert_eq!(BindType::of_tag(TypeTag::DateTime), BindType::TimestampText);
    assert_ne!(
        BindType::of_tag(TypeTag::DateTime),
        BindType::of_tag(TypeTag::Nanos)
    );
}

// ── cases 11, 12: series and remote ────────────────────────────────

/// **Case 11** — forms and schema are read from the series, not from
/// shard 0. A sharded facet's layout is the facet's.
#[test]
fn a_sharded_facet_binds_across_its_shards() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path();
    std::fs::create_dir_all(ds).unwrap();
    for sh in 0..2i64 {
        slab(
            &ds.join(format!("meta__{sh:04}.slab")),
            &(0..5)
                .map(|i| row(sh * 5 + i, "x", (sh * 5 + i) as f64))
                .collect::<Vec<_>>(),
        );
    }
    std::fs::write(ds.join("b.fvec"), [4u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    std::fs::write(
        ds.join("dataset.yaml"),
        "format_version: 2\nname: sh\nprofiles:\n  default:\n    base_vectors: b.fvec\n    \
         metadata_content:\n      source: meta__NNNN.slab\n      shard_stride: 5\n      \
         shard_count: 2\n      record_count: 10\n",
    )
    .unwrap();

    let facet = open(ds);
    assert_eq!(facet.count().unwrap(), 10);

    // One implicit form for the whole series, not one per shard.
    assert_eq!(forms_of(&facet).unwrap().len(), 1);

    let layout = Layout::discover(&facet).unwrap();
    let binder = Binder::all(&layout);
    // Across the seam, in the facet's ordinals. The callback form is
    // the loop form: no buffer outlives a record.
    for o in [0u64, 4, 5, 9] {
        let bytes = facet.record_bytes(o).unwrap();
        let mut id = None;
        binder
            .bind_each(&bytes, |slot, f| if slot == 0 { id = f.as_i64() })
            .unwrap();
        assert_eq!(id, Some(o as i64), "facet ordinal {o}");
    }
}

/// **Case 12** — binding stays incremental. A record costs its page,
/// not the facet, so a generator touching a scattered fraction of a
/// large facet fetches a fraction of it.
#[test]
fn binding_a_remote_facet_does_not_download_it() {
    let tmp = tempfile::tempdir().unwrap();
    let ds = tmp.path();
    std::fs::create_dir_all(ds).unwrap();
    let rows: Vec<MNode> = (0..2000).map(|i| row(i, "x", i as f64)).collect();
    slab(&ds.join("metadata_content.slab"), &rows);
    std::fs::write(ds.join("b.fvec"), [4u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    std::fs::write(
        ds.join("dataset.yaml"),
        "name: r\nprofiles:\n  default:\n    base_vectors: b.fvec\n    \
         metadata_content: metadata_content.slab\n",
    )
    .unwrap();

    let g = vectordata::TestDataGroup::load(ds.to_str().unwrap()).unwrap();
    let view = g.profile("default").unwrap();
    let facet = view.open_facet_records("metadata_content").unwrap();

    let layout = Layout::discover(&facet).unwrap();
    let binder = Binder::select(&layout, &["id"]).unwrap();
    for o in [0u64, 900, 1999] {
        let bytes = facet.record_bytes(o).unwrap();
        let mut id = None;
        binder.bind_each(&bytes, |_, f| id = f.as_i64()).unwrap();
        assert_eq!(id, Some(o as i64));
    }
    // The local case proves the addressing; the remote incrementality
    // itself is pinned in `http_storage.rs`, against a served facet.
}

// ── cases 7, 8, 15: predicate binding ──────────────────────────────

use vectordata::binding::PredicateBinder;
use vectordata::formats::pnode::template::PredicateTemplate;
use vectordata::formats::pnode::{Comparand, FieldRef, OpType, PNode, PredicateNode, ConjugateNode, ConjugateType};

fn pred(field: &str, op: OpType, c: Comparand) -> PNode {
    PNode::Predicate(PredicateNode {
        field: FieldRef::Named(field.into()),
        op,
        comparands: vec![c],
    })
}

fn and(children: Vec<PNode>) -> PNode {
    PNode::Conjugate(ConjugateNode {
        conjugate_type: ConjugateType::And,
        children,
    })
}

/// A metadata layout with a temporal and a uuid field, so the typing
/// question in case 15 is answerable.
fn typed_layout(dir: &std::path::Path) -> Layout {
    let mut n = MNode::new();
    n.insert("id".into(), MValue::Int(1));
    n.insert("created".into(), MValue::Millis(1_700_000_000_000));
    n.insert("owner".into(), MValue::UuidV7([0u8; 16]));
    n.insert("tag".into(), MValue::Text("a".into()));
    dataset(dir, |p| slab(p, &[n.clone()]));
    Layout::discover(&open(dir)).unwrap()
}

/// **Case 7** — a predicate binds parameters, not an inlined fragment.
///
/// The rendered form puts comparands in the text; the bound form keeps
/// the statement fixed and moves only the values.
#[test]
fn a_predicate_binds_parameters_rather_than_inlining_them() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = typed_layout(tmp.path());

    let template = and(vec![
        pred("created", OpType::Ge, Comparand::Int(0)),
        pred("tag", OpType::Eq, Comparand::Text(String::new())),
    ]);
    let binder = PredicateBinder::compile(&PredicateTemplate::of(&template), &layout).unwrap();

    // The shape, prepared once.
    let c = binder.conditions();
    assert_eq!(c.len(), 2);
    assert_eq!((c[0].field.as_str(), c[0].op), ("created", OpType::Ge));
    assert_eq!((c[1].field.as_str(), c[1].op), ("tag", OpType::Eq));

    // The values, per record — and the statement text never changes.
    let actual = and(vec![
        pred("created", OpType::Ge, Comparand::Int(1_700_000_000_000)),
        pred("tag", OpType::Eq, Comparand::Text("blue".into())),
    ]);
    let bytes = actual.to_bytes_named();
    let mut bound: Vec<(String, Comparand)> = Vec::new();
    binder
        .bind_each(&bytes, |cond, cs| {
            bound.push((cond.parameter.clone(), cs[0].clone()))
        })
        .unwrap();

    assert_eq!(bound[0].0, "created");
    assert_eq!(bound[0].1, Comparand::Int(1_700_000_000_000));
    assert_eq!(bound[1].1, Comparand::Text("blue".into()));

    // Contrast: the rendered form inlines them into the text.
    let rendered = vectordata::formats::anode_vernacular::render(
        &vectordata::formats::anode::ANode::PNode(actual),
        vectordata::formats::anode_vernacular::Vernacular::Cql,
    );
    assert!(rendered.contains("blue"), "rendering inlines: {rendered}");
}

/// **Case 15** — a parameter's type comes from the **field's** tag, not
/// the comparand's variant.
///
/// A predicate over a `Millis` field carries a `Comparand::Int`, and a
/// predicate over a `UuidV7` field carries `Bytes`. Typing parameters
/// from the comparand would make both of those a bigint and a blob,
/// collapsing every temporal and identifier column.
#[test]
fn a_parameter_is_typed_from_the_field_not_the_comparand() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = typed_layout(tmp.path());

    let template = and(vec![
        pred("created", OpType::Ge, Comparand::Int(0)),
        pred("owner", OpType::Eq, Comparand::Bytes(vec![0u8; 16])),
        pred("id", OpType::Eq, Comparand::Int(0)),
    ]);
    let binder = PredicateBinder::compile(&PredicateTemplate::of(&template), &layout).unwrap();
    let c = binder.conditions();

    // Conditions come in canonical order, whatever the template's.
    assert_eq!(c.iter().map(|c| c.field.as_str()).collect::<Vec<_>>(), ["created", "id", "owner"]);
    assert_eq!(c[0].bind_type, BindType::TimestampMillis, "not Int64");
    assert_eq!(c[2].bind_type, BindType::Uuid, "not Blob");
    assert_eq!(c[1].bind_type, BindType::Int64);

    // The comparands really are the narrower set — this is what makes
    // the distinction load-bearing rather than theoretical.
    assert_eq!(
        BindType::of_tag(TypeTag::Millis),
        BindType::TimestampMillis
    );
    assert_ne!(c[0].bind_type, BindType::of_tag(TypeTag::Int));
}

/// **Case 8** — the dialect leader byte is the authority. A metadata
/// record handed to a predicate binder is refused by what it says it
/// is, not accepted because a template expected otherwise.
#[test]
fn a_form_cannot_override_the_dialect_leader_byte() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = typed_layout(tmp.path());
    let template = and(vec![pred("id", OpType::Eq, Comparand::Int(0))]);
    let binder = PredicateBinder::compile(&PredicateTemplate::of(&template), &layout).unwrap();

    let mut m = MNode::new();
    m.insert("id".into(), MValue::Int(5));
    let msg = binder
        .bind_each(&m.to_bytes(), |_, _| {})
        .unwrap_err()
        .to_string();
    assert!(msg.contains("dialect"), "{msg}");
    assert!(msg.contains("not a predicate"), "{msg}");
}

/// A predicate of a different shape is refused rather than bound into
/// the wrong conditions — the congruence check `fingerprint` exists
/// for.
#[test]
fn a_predicate_of_another_shape_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = typed_layout(tmp.path());
    let template = and(vec![
        pred("created", OpType::Ge, Comparand::Int(0)),
        pred("tag", OpType::Eq, Comparand::Text(String::new())),
    ]);
    let binder = PredicateBinder::compile(&PredicateTemplate::of(&template), &layout).unwrap();

    // Same fields, different operator — a different filter.
    let other = and(vec![
        pred("created", OpType::Lt, Comparand::Int(1)),
        pred("tag", OpType::Eq, Comparand::Text("x".into())),
    ]);
    let msg = binder
        .bind_each(&other.to_bytes_named(), |_, _| {})
        .unwrap_err()
        .to_string();
    assert!(msg.contains("differs from the one this binder was compiled against"), "{msg}");
}

/// One binder serves every predicate of a form: a predicate that wrote
/// its conditions in another order binds into the same conditions, and
/// the binder's template is what the filter's text is rendered from.
#[test]
fn a_binder_binds_a_predicate_written_in_any_order() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = typed_layout(tmp.path());
    let template = and(vec![
        pred("tag", OpType::Eq, Comparand::Text(String::new())),
        pred("created", OpType::Ge, Comparand::Int(0)),
    ]);
    let binder = PredicateBinder::compile(&PredicateTemplate::of(&template), &layout).unwrap();
    assert_eq!(binder.template().to_string(), "(created >= ? AND tag = ?)");

    for written in [
        and(vec![pred("created", OpType::Ge, Comparand::Int(7)), pred("tag", OpType::Eq, Comparand::Text("x".into()))]),
        and(vec![pred("tag", OpType::Eq, Comparand::Text("x".into())), pred("created", OpType::Ge, Comparand::Int(7))]),
    ] {
        let mut bound = Vec::new();
        binder.bind_each(&written.to_bytes_named(), |c, cs| bound.push((c.field.clone(), cs[0].clone()))).unwrap();
        assert_eq!(bound, [("created".to_string(), Comparand::Int(7)), ("tag".to_string(), Comparand::Text("x".into()))]);
    }
}

/// A predicate that is not a flat conjunction has no parameter list,
/// and is refused saying so rather than partially flattened.
#[test]
fn a_disjunctive_predicate_is_refused_at_compile_time() {
    let tmp = tempfile::tempdir().unwrap();
    let layout = typed_layout(tmp.path());
    let or = PNode::Conjugate(ConjugateNode {
        conjugate_type: ConjugateType::Or,
        children: vec![
            pred("id", OpType::Eq, Comparand::Int(1)),
            pred("id", OpType::Eq, Comparand::Int(2)),
        ],
    });
    let msg = PredicateBinder::compile(&PredicateTemplate::of(&or), &layout).unwrap_err().to_string();
    assert!(msg.contains("flat conjunction"), "{msg}");
}

// ── case 9: the allocation claim ───────────────────────────────────

/// **Case 9** — binding N records allocates nothing per field name.
///
/// Asserted by counting allocations rather than by reasoning about the
/// code, because the claim is the whole point of resolving names to
/// positions once and it would regress silently. A global allocator
/// shim counts every allocation the binding loop makes.
#[test]
fn binding_allocates_nothing_per_record() {
    use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
    use std::cell::Cell;

    // Counted **per thread**. The allocator is process-wide and the
    // suite runs in parallel, so a global counter would tally other
    // tests' allocations during the measured window and fail this one
    // for someone else's work.
    thread_local! {
        static COUNT: Cell<usize> = const { Cell::new(0) };
        static ARMED: Cell<bool> = const { Cell::new(false) };
    }

    struct Counting;
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: AllocLayout) -> *mut u8 {
            // `try_with` because a thread tearing down has no locals
            // left, and counting is not worth a panic in an allocator.
            let _ = ARMED.try_with(|a| {
                if a.get() {
                    let _ = COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
            unsafe { System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: AllocLayout) {
            unsafe { System.dealloc(p, l) }
        }
    }

    #[global_allocator]
    static A: Counting = Counting;

    let tmp = tempfile::tempdir().unwrap();
    let rows: Vec<MNode> = (0..64).map(|i| row(i, "steady", i as f64)).collect();
    dataset(tmp.path(), |p| slab(p, &rows));
    let facet = open(tmp.path());

    let layout = Layout::discover(&facet).unwrap();
    let binder = Binder::select(&layout, &["id", "tag"]).unwrap();

    // Pull every record's bytes first, so the measured region contains
    // only the binding, not the container reads.
    let records: Vec<_> = (0..64u64)
        .map(|o| facet.record_bytes(o).unwrap().into_owned())
        .collect();

    let mut id_total = 0i64;
    let mut tag_len = 0usize;

    COUNT.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    for bytes in &records {
        binder
            .bind_each(bytes, |slot, f| match slot {
                0 => id_total += f.as_i64().unwrap_or(0),
                _ => tag_len += f.as_str().map(str::len).unwrap_or(0),
            })
            .unwrap();
    }
    ARMED.with(|a| a.set(false));
    let allocations = COUNT.with(|c| c.get());

    // The work really happened.
    assert_eq!(id_total, (0..64i64).sum::<i64>());
    assert_eq!(tag_len, 64 * "steady".len());

    assert_eq!(
        allocations, 0,
        "binding 64 records allocated {allocations} times; names are resolved \
         to positions once and values are read in place, so the per-record \
         path should allocate nothing"
    );
}

// ── error paths and the small surface ──────────────────────────────

use vectordata::binding::{BindError, FORMS_NAMESPACE};

/// A facet with no records has no layout to learn, and says so rather
/// than producing an empty one that binds nothing.
#[test]
fn an_empty_facet_has_no_layout() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| slab(p, &[]));
    let facet = open(tmp.path());
    assert_eq!(facet.count().unwrap(), 0);

    match Layout::discover(&facet) {
        Err(BindError::NoLayout(what)) => assert!(what.contains("metadata_content"), "{what}"),
        other => panic!("expected NoLayout, got {other:?}"),
    }
}

/// The error variants carry what a caller needs to act, not only text
/// to print.
#[test]
fn bind_errors_are_matchable_not_only_readable() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| {
        slab_with_forms(p, &[row(1, "a", 1.0)], &[r#"{"name":"row"}"#])
    });
    let facet = open(tmp.path());
    let layout = Layout::discover(&facet).unwrap();

    match Binder::select(&layout, &["absent"]) {
        Err(BindError::NoSuchField { field, available }) => {
            assert_eq!(field, "absent");
            assert_eq!(available, ["id", "tag", "score"]);
        }
        other => panic!("expected NoSuchField, got {other:?}"),
    }

    match form_by_name(&facet, "nope") {
        Err(BindError::NoSuchForm { form, available }) => {
            assert_eq!(form, "nope");
            assert_eq!(available, ["row"]);
        }
        other => panic!("expected NoSuchForm, got {other:?}"),
    }
}

/// A facet with no declared forms reports none *available* while still
/// offering its implicit one — the distinction a caller needs to tell
/// "undeclared" from "declared and unmatched".
#[test]
fn an_implicit_form_is_offered_but_not_listed_as_a_choice() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| slab(p, &[row(1, "a", 1.0)]));
    let facet = open(tmp.path());

    assert_eq!(forms_of(&facet).unwrap().len(), 1);
    match form_by_name(&facet, "row") {
        Err(BindError::NoSuchForm { available, .. }) => {
            assert!(available.is_empty(), "the implicit form is not a named choice");
        }
        other => panic!("expected NoSuchForm, got {other:?}"),
    }
    // But the implicit form is reachable by its own name.
    assert!(form_by_name(&facet, Form::IMPLICIT).is_ok());
}

/// The layout answers where a field sits, which is the identity every
/// compiled binder is built on.
#[test]
fn a_layout_reports_field_positions() {
    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| slab(p, &[row(1, "a", 1.0)]));
    let layout = Layout::discover(&open(tmp.path())).unwrap();

    assert_eq!(layout.position_of("id"), Some(0));
    assert_eq!(layout.position_of("tag"), Some(1));
    assert_eq!(layout.position_of("score"), Some(2));
    assert_eq!(layout.position_of("absent"), None);
    // Positions index the type list too.
    assert_eq!(layout.types()[layout.position_of("score").unwrap()], BindType::Float64);
}

/// The namespace is named by a constant, and the fixtures write the
/// name that constant holds — otherwise renaming it would leave the
/// tests passing against a namespace nothing reads.
#[test]
fn the_forms_namespace_constant_is_the_name_written() {
    assert_eq!(FORMS_NAMESPACE, "forms");

    let tmp = tempfile::tempdir().unwrap();
    dataset(tmp.path(), |p| {
        slab_with_forms(p, &[row(1, "a", 1.0)], &[r#"{"name":"row"}"#])
    });
    let facet = open(tmp.path());
    // Read through the constant rather than the literal.
    assert_eq!(facet.namespace(FORMS_NAMESPACE).count().unwrap(), 1);
    assert_eq!(forms_of(&facet).unwrap()[0].name, "row");
}

// ── the layout, from what the dataset declares ─────────────────────

use vectordata::binding::LayoutSource;

/// The layout record of a record: its fingerprint.
fn exemplar_of(record: &[u8]) -> Option<Vec<u8>> {
    Some(MNode::from_bytes(record).ok()?.fingerprint().to_bytes())
}

/// The layout record a schema of `(name, type)` fields states.
fn exemplar_record<S: AsRef<str>>(fields: &[(S, TypeTag)]) -> Vec<u8> {
    let mut n = MNode::new();
    for (name, tag) in fields {
        n.insert(name.as_ref().to_string(), MValue::default_for(*tag));
    }
    n.to_bytes()
}
use vectordata::metadata_schema::{MetadataSchema, SCHEMA_NAMESPACE, SchemaField};

/// A slab of `records`, then each `(namespace, records)` after it.
fn slab_with(path: &std::path::Path, records: &[Vec<u8>], namespaces: &[(&str, Vec<Vec<u8>>)]) {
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

/// A dataset whose `default` profile declares `facets` (`key: locator`).
fn declare(dir: &std::path::Path, facets: &[(&str, &str)]) -> std::sync::Arc<dyn vectordata::TestDataView> {
    let mut yaml = String::from("name: l\nprofiles:\n  default:\n");
    for (k, v) in facets {
        yaml.push_str(&format!("    {k}: {v}\n"));
    }
    std::fs::write(dir.join("dataset.yaml"), yaml).unwrap();
    vectordata::TestDataGroup::load(dir.to_str().unwrap()).unwrap().profile("default").unwrap()
}

/// A record whose first appearance says little: `note` is null and
/// `tags` is empty. What a first-record layout cannot type.
fn sparse_first() -> MNode {
    let mut n = MNode::new();
    n.insert("id".into(), MValue::Int(1));
    n.insert("note".into(), MValue::Null);
    n.insert("tags".into(), MValue::List(vec![]));
    n
}

/// A later record of the same facet, with everything present.
fn full_later() -> MNode {
    let mut n = MNode::new();
    n.insert("id".into(), MValue::Int(2));
    n.insert("note".into(), MValue::Text("seen".into()));
    n.insert("tags".into(), MValue::List(vec![MValue::Text("a".into()), MValue::Text("b".into())]));
    n
}

const CONTENT: (&str, &str) = ("metadata_content", "metadata_content.slab");

/// **The `metadata_layout` facet types every field**, including the
/// ones the first record cannot: a field null there and a container
/// empty there. This is the case a construction-time type proof rests
/// on.
#[test]
fn the_layout_facet_types_what_the_first_record_cannot() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(&dir.join("metadata_content.slab"), &[sparse_first().to_bytes(), full_later().to_bytes()], &[]);
    slab_with(&dir.join("metadata_layout.slab"), &[exemplar_of(&full_later().to_bytes()).unwrap()], &[]);
    let view = declare(dir, &[CONTENT, ("metadata_layout", "metadata_layout.slab")]);

    let layout = Layout::resolve(&*view).unwrap();
    assert_eq!(layout.source(), LayoutSource::LayoutFacet);
    assert!(layout.source().is_declared());
    assert_eq!(layout.names(), ["id", "note", "tags"]);
    assert_eq!(
        layout.types(),
        [BindType::Int64, BindType::Text, BindType::List(Some(Box::new(BindType::Text)))]
    );
    assert!(layout.unproven().is_empty(), "{:?}", layout.unproven());

    // The same facet without a declared layout: the first record is all
    // there is, and the layout says which fields that leaves open.
    let inferred = Layout::discover(&view.open_facet_records("metadata_content").unwrap()).unwrap();
    assert_eq!(inferred.source(), LayoutSource::FirstRecord);
    assert_eq!(inferred.types(), [BindType::Int64, BindType::Null, BindType::List(None)]);
    assert_eq!(inferred.unproven(), ["note", "tags"]);
}

/// The layout facet may be a namespace of the content slab, declared
/// with the namespace in the locator.
#[test]
fn the_layout_facet_may_be_a_namespace_of_the_content_slab() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(
        &dir.join("metadata_content.slab"),
        &[sparse_first().to_bytes()],
        &[("layout", vec![exemplar_of(&full_later().to_bytes()).unwrap()])],
    );
    let view = declare(dir, &[CONTENT, ("metadata_layout", "metadata_content.slab:layout")]);
    let layout = Layout::resolve(&*view).unwrap();
    assert_eq!(layout.source(), LayoutSource::LayoutFacet);
    assert_eq!(layout.types()[1], BindType::Text);
}

/// With no layout facet declared, the content slab's own `layout`
/// namespace is used, and says so.
#[test]
fn an_undeclared_layout_namespace_is_still_found() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(
        &dir.join("metadata_content.slab"),
        &[sparse_first().to_bytes()],
        &[("layout", vec![exemplar_of(&full_later().to_bytes()).unwrap()])],
    );
    let view = declare(dir, &[CONTENT]);
    let layout = Layout::resolve(&*view).unwrap();
    assert_eq!(layout.source(), LayoutSource::LayoutNamespace);
    assert_eq!(layout.types()[1], BindType::Text);
    assert!(layout.unproven().is_empty());
}

/// A converter's `schema` namespace names every column's type, so a
/// field null in the first record is typed. It does not say what a
/// container holds, and the layout reports that rather than guessing.
#[test]
fn a_schema_namespace_types_fields_and_leaves_containers_open() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let field = |name: &str, ty: TypeTag| SchemaField { name: name.into(), type_name: ty.name().into(), nullable: true };
    let schema = MetadataSchema::new(
        "parquet:/somewhere",
        vec![field("id", TypeTag::Int), field("note", TypeTag::Text), field("tags", TypeTag::List)],
    );
    slab_with(
        &dir.join("metadata_content.slab"),
        &[sparse_first().to_bytes()],
        &[(SCHEMA_NAMESPACE, vec![schema.to_json_bytes().unwrap()])],
    );
    let view = declare(dir, &[CONTENT]);
    let layout = Layout::resolve(&*view).unwrap();
    assert_eq!(layout.source(), LayoutSource::SchemaNamespace);
    assert_eq!(layout.types(), [BindType::Int64, BindType::Text, BindType::List(None)]);
    assert_eq!(layout.unproven(), ["tags"]);
}

/// A schema naming a type no record has is refused naming the field —
/// not turned into a layout with a guess in it.
#[test]
fn a_schema_with_an_unknown_type_name_is_refused() {
    let schema = MetadataSchema::new(
        "parquet:/somewhere",
        vec![SchemaField { name: "when".into(), type_name: "timestamptz".into(), nullable: false }],
    );
    let msg = Layout::from_schema(&schema).unwrap_err().to_string();
    assert!(msg.contains("when") && msg.contains("timestamptz"), "{msg}");
}

/// With nothing declared the first record is the layout, which is every
/// dataset written before layouts were published.
#[test]
fn nothing_declared_falls_back_to_the_first_record() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(&dir.join("metadata_content.slab"), &[row(1, "a", 1.5).to_bytes()], &[]);
    let view = declare(dir, &[CONTENT]);
    let layout = Layout::resolve(&*view).unwrap();
    assert_eq!(layout.source(), LayoutSource::FirstRecord);
    assert!(!layout.source().is_declared());
    assert_eq!(layout.types(), [BindType::Int64, BindType::Text, BindType::Float64]);
    assert!(layout.unproven().is_empty(), "a first record with every field present types them all");
}

/// **A layout that does not describe the records beside it is refused
/// when it is resolved**, naming the field — a renamed field, a field
/// of another type, a missing field and an extra one.
#[test]
fn a_layout_that_does_not_describe_the_records_is_refused() {
    let cases: [(&[(&str, TypeTag)], &str); 4] = [
        (&[("id", TypeTag::Int), ("label", TypeTag::Text), ("score", TypeTag::Float)], "'label' in the layout and 'tag' in the record"),
        (&[("id", TypeTag::Int), ("tag", TypeTag::Int32), ("score", TypeTag::Float)], "field 'tag' is Int32 in the layout and Text in the record"),
        (&[("id", TypeTag::Int), ("tag", TypeTag::Text), ("score", TypeTag::Float), ("more", TypeTag::Bool)], "it lacks 'more'"),
        (&[("id", TypeTag::Int), ("tag", TypeTag::Text)], "a field 'score' at position 2, past the layout's 2 fields"),
    ];
    for (fields, expect) in cases {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        slab_with(&dir.join("metadata_content.slab"), &[row(1, "a", 1.5).to_bytes()], &[]);
        slab_with(&dir.join("metadata_layout.slab"), &[exemplar_record(fields)], &[]);
        let view = declare(dir, &[CONTENT, ("metadata_layout", "metadata_layout.slab")]);
        match Layout::resolve(&*view) {
            Err(BindError::LayoutMismatch { source, detail }) => {
                assert_eq!(source, LayoutSource::LayoutFacet);
                assert!(detail.contains(expect), "{detail}");
            }
            other => panic!("expected a mismatch for {expect}, got {other:?}"),
        }
    }
}

/// A layout facet that is declared and empty is an error naming the
/// facet. Falling through to the first record would hide that the
/// dataset's declaration is broken.
#[test]
fn a_declared_layout_with_no_record_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(&dir.join("metadata_content.slab"), &[row(1, "a", 1.5).to_bytes()], &[]);
    slab_with(&dir.join("metadata_layout.slab"), &[], &[]);
    let view = declare(dir, &[CONTENT, ("metadata_layout", "metadata_layout.slab")]);
    match Layout::resolve(&*view) {
        Err(BindError::NoLayout(what)) => assert!(what.contains("metadata_layout"), "{what}"),
        other => panic!("expected NoLayout, got {other:?}"),
    }
}

/// **Every record type survives a layout**, at the type it is: the
/// layout is read from the wire, so the three tags that decode to
/// another tag's value keep their own bind type.
#[test]
fn a_layout_keeps_every_tag_at_its_own_bind_type() {
    let fields: Vec<(String, TypeTag)> = TypeTag::ALL.iter().map(|t| (t.name().to_string(), *t)).collect();
    let layout = Layout::from_exemplar(&exemplar_record(&fields), LayoutSource::LayoutFacet).unwrap();
    for (i, tag) in TypeTag::ALL.into_iter().enumerate() {
        assert_eq!(layout.names()[i], tag.name());
        // A nested record's keys are field names, which the value
        // knows and the tag alone does not.
        let expected = match tag {
            TypeTag::Map => BindType::Map(Some(Box::new(BindType::Text)), None),
            other => BindType::of_tag(other),
        };
        assert_eq!(layout.types()[i], expected, "{tag}");
    }
    assert_eq!(layout.types()[TypeTag::Decimal as usize], BindType::Decimal);
    assert_eq!(layout.types()[TypeTag::Varint as usize], BindType::Varint);
    // Named only by tag, the containers are the fields left open; a
    // declared null is a statement and is not.
    assert_eq!(layout.unproven(), ["list", "map", "array", "set", "typed_map"]);
}

/// A container's element type comes from the exemplar, for every
/// container kind.
#[test]
fn an_exemplar_states_what_each_container_holds() {
    let mut inner = MNode::new();
    inner.insert("x".into(), MValue::Float(1.0));
    inner.insert("y".into(), MValue::Float(2.0));
    let mut n = MNode::new();
    n.insert("list".into(), MValue::List(vec![MValue::Int32(1)]));
    n.insert("set".into(), MValue::Set(vec![MValue::UuidV7([1; 16])]));
    n.insert("array".into(), MValue::Array(TypeTag::Half, vec![]));
    n.insert("map".into(), MValue::Map(inner));
    n.insert("typed".into(), MValue::TypedMap(vec![(MValue::Int(1), MValue::Bool(true))]));
    n.insert("mixed".into(), MValue::List(vec![MValue::Int(1), MValue::Text("a".into())]));
    let layout = Layout::from_exemplar(&exemplar_of(&n.to_bytes()).unwrap(), LayoutSource::LayoutFacet).unwrap();
    let b = |t: BindType| Some(Box::new(t));
    assert_eq!(
        layout.types(),
        [
            BindType::List(b(BindType::Int32)),
            BindType::Set(b(BindType::Uuid)),
            BindType::List(b(BindType::Float16)),
            BindType::Map(b(BindType::Text), b(BindType::Float64)),
            BindType::Map(b(BindType::Int64), b(BindType::Bool)),
            BindType::List(None),
        ]
    );
    assert_eq!(layout.unproven(), ["mixed"]);
}

// ── nullability, as the dataset declares it ────────────────────────

use vectordata::binding::Nullability;

fn schema_record(fields: &[(&str, TypeTag, bool)]) -> Vec<u8> {
    MetadataSchema::new(
        "parquet:/somewhere",
        fields
            .iter()
            .map(|(name, ty, nullable)| SchemaField { name: (*name).into(), type_name: ty.name().into(), nullable: *nullable })
            .collect(),
    )
    .to_json_bytes()
    .unwrap()
}

/// **A layout says which fields are never null, where the dataset
/// declares it**: from the schema record published beside the layout
/// facet's exemplar. That is what lets a consumer read a field at its
/// type with no null test, and refuse a field that does not promise it.
#[test]
fn a_layout_declares_which_fields_are_never_null() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(&dir.join("metadata_content.slab"), &[sparse_first().to_bytes(), full_later().to_bytes()], &[]);
    slab_with(
        &dir.join("metadata_layout.slab"),
        &[exemplar_of(&full_later().to_bytes()).unwrap()],
        &[(
            SCHEMA_NAMESPACE,
            vec![schema_record(&[("id", TypeTag::Int, false), ("note", TypeTag::Text, true), ("tags", TypeTag::List, true)])],
        )],
    );
    let view = declare(dir, &[CONTENT, ("metadata_layout", "metadata_layout.slab")]);
    let layout = Layout::resolve(&*view).unwrap();
    assert_eq!(layout.source(), LayoutSource::LayoutFacet);
    assert_eq!(
        layout.nullability(),
        [Nullability::NeverNull, Nullability::Nullable, Nullability::Nullable]
    );
    // The exemplar still types the fields, the list's elements included.
    assert_eq!(layout.types()[2], BindType::List(Some(Box::new(BindType::Text))));
}

/// A layout facet with no schema beside it, and a layout learned from
/// a record, say nothing about nulls — unknown, not "never".
#[test]
fn nullability_is_unknown_where_nothing_declares_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(&dir.join("metadata_content.slab"), &[row(1, "a", 1.5).to_bytes()], &[]);
    let inferred = Layout::resolve(&*declare(dir, &[CONTENT])).unwrap();
    assert_eq!(inferred.nullability(), [Nullability::Unknown; 3]);

    slab_with(&dir.join("metadata_layout.slab"), &[exemplar_of(&row(0, "", 0.0).to_bytes()).unwrap()], &[]);
    let declared = Layout::resolve(&*declare(dir, &[CONTENT, ("metadata_layout", "metadata_layout.slab")])).unwrap();
    assert_eq!(declared.source(), LayoutSource::LayoutFacet);
    assert_eq!(declared.nullability(), [Nullability::Unknown; 3]);
}

/// The content slab's own schema namespace declares nullability too,
/// whether it is the layout's source or sits beside a layout namespace.
#[test]
fn a_schema_namespace_declares_nullability() {
    let schema = schema_record(&[("id", TypeTag::Int, false), ("tag", TypeTag::Text, false), ("score", TypeTag::Float, true)]);
    let expected = [Nullability::NeverNull, Nullability::NeverNull, Nullability::Nullable];

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(&dir.join("metadata_content.slab"), &[row(1, "a", 1.5).to_bytes()], &[(SCHEMA_NAMESPACE, vec![schema.clone()])]);
    let layout = Layout::resolve(&*declare(dir, &[CONTENT])).unwrap();
    assert_eq!((layout.source(), layout.nullability()), (LayoutSource::SchemaNamespace, &expected[..]));

    slab_with(
        &dir.join("metadata_content.slab"),
        &[row(1, "a", 1.5).to_bytes()],
        &[("layout", vec![exemplar_of(&row(0, "", 0.0).to_bytes()).unwrap()]), (SCHEMA_NAMESPACE, vec![schema])],
    );
    let layout = Layout::resolve(&*declare(dir, &[CONTENT])).unwrap();
    assert_eq!((layout.source(), layout.nullability()), (LayoutSource::LayoutNamespace, &expected[..]));
}

/// **A declaration the records contradict is refused when the layout
/// is resolved**: a field declared never null that is null in the
/// facet's first record, and a schema that names other fields than the
/// layout it is published beside.
#[test]
fn a_nullability_declaration_the_records_contradict_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    slab_with(&dir.join("metadata_content.slab"), &[sparse_first().to_bytes()], &[]);
    let exemplar = exemplar_of(&full_later().to_bytes()).unwrap();
    let with_schema = |fields: &[(&str, TypeTag, bool)]| {
        slab_with(&dir.join("metadata_layout.slab"), std::slice::from_ref(&exemplar), &[(SCHEMA_NAMESPACE, vec![schema_record(fields)])]);
        Layout::resolve(&*declare(dir, &[CONTENT, ("metadata_layout", "metadata_layout.slab")]))
    };

    match with_schema(&[("id", TypeTag::Int, false), ("note", TypeTag::Text, false), ("tags", TypeTag::List, true)]) {
        Err(BindError::LayoutMismatch { detail, .. }) => {
            assert!(detail.contains("field 'note' is declared never null and is null in the record"), "{detail}")
        }
        other => panic!("expected a mismatch, got {other:?}"),
    }
    match with_schema(&[("id", TypeTag::Int, false), ("label", TypeTag::Text, true), ("tags", TypeTag::List, true)]) {
        Err(BindError::LayoutMismatch { detail, .. }) => {
            assert!(detail.contains("names the fields [id, label, tags] and the layout names [id, note, tags]"), "{detail}")
        }
        other => panic!("expected a mismatch, got {other:?}"),
    }
}

/// What a host shares across threads for the life of a run — a layout,
/// its binders and the form census — holds no borrow and no facet.
#[test]
fn layouts_binders_and_the_census_are_shareable() {
    fn shareable<T: Clone + Send + Sync + 'static>() {}
    shareable::<Layout>();
    shareable::<Binder>();
    shareable::<PredicateBinder>();
    shareable::<vectordata::predicate_forms::FormCensus>();
    shareable::<vectordata::records::SharedBytes>();
}
