// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Statements with parameters, as an adopter builds them: text once
//! per shape from the shape's template, typed values per record from
//! the codec stage, on the shipped fixture.
//!
//! This is the case a downstream system with a dialect of its own is
//! in. Its dialect is its own code — a walk over a `PredicateTemplate`
//! for a predicate, a `RecordCodec` for a record — and everything else
//! comes from here: the shapes and their templates, the values per
//! record, and the packaged renderers by name.
//!
//! `docs/sysref/10-anode-codec.md` §10.7–10.8.

use vectordata::binding::{Binder, Layout};
use vectordata::formats::anode::{self, ANode};
use vectordata::formats::anode_vernacular::Vernacular;
use vectordata::formats::pnode::template::{PredicateTemplate, parse_template};
use vectordata::formats::pnode::OpType;
use vectordata::predicate_forms::FormCensus;
use vectordata::records::{RecordCodec, RecordError, Text, codec_by_name};
use vectordata::{NoProgress, TestDataGroup};

/// An adopter's dialect for a predicate: a conjunction with `:p` where
/// a slot is open. It has no `<=`, and refuses a template that needs
/// one.
fn prepared(template: &PredicateTemplate) -> Result<String, String> {
    match template {
        PredicateTemplate::Predicate { field, op: OpType::Le, .. } => {
            Err(format!("prepared: no `<=` for `{field}`"))
        }
        PredicateTemplate::Predicate { field, op, comparands } => {
            let slots: Vec<String> =
                comparands.iter().map(|slot| slot.as_ref().map_or(":p".to_string(), |c| c.to_string())).collect();
            Ok(match op {
                OpType::In => format!("{field} IN ({})", slots.join(", ")),
                op => format!("{field} {op} {}", slots.join(", ")),
            })
        }
        PredicateTemplate::Conjugate { children, .. } => {
            Ok(children.iter().map(prepared).collect::<Result<Vec<_>, _>>()?.join(" AND "))
        }
    }
}

/// The same adopter's codec over records: a predicate record as its
/// prepared text, a metadata record as a tuple of markers. A codec of
/// one's own is the existing contract, `RecordCodec`.
struct Prepared;

impl RecordCodec for Prepared {
    type Out = String;

    fn decode(&self, bytes: &[u8]) -> Result<String, RecordError> {
        // Stage 1 is not this codec's work: it asks for the node.
        match anode::decode(bytes).map_err(RecordError::Decode)? {
            ANode::PNode(p) => prepared(&PredicateTemplate::of(&p)).map_err(RecordError::Decode),
            ANode::MNode(m) => Ok(vec![":p"; m.fields.len()].join(", ")),
        }
    }
}

fn fixture() -> (tempfile::TempDir, TestDataGroup) {
    let tmp = tempfile::tempdir().unwrap();
    let dataset = vectordata::fixtures::predicated(tmp.path()).unwrap();
    let group = TestDataGroup::load(dataset.to_str().unwrap()).unwrap();
    (tmp, group)
}

/// **Text once per form, values per query.** Before any query: one
/// statement text per form, rendered from the form's template, with
/// the form's typed conditions beside it; a form the dialect cannot
/// say is refused there, with the number of predicates behind it. Per
/// query: the form's index, and the predicate's comparands handed to
/// the form's conditions in the template's order — never new text.
#[test]
fn one_text_per_form_from_its_template() {
    let (_tmp, group) = fixture();
    let view = group.profile("default").unwrap();
    let layout = Layout::resolve(&*view).unwrap();
    let predicates = view.open_facet_records("metadata_predicates").unwrap();
    let census = FormCensus::of_facet(&predicates, &mut NoProgress).unwrap();

    // Construction: render every form once, and compile its binder.
    let mut texts: Vec<Option<String>> = Vec::new();
    let mut binders = Vec::new();
    let mut refused = 0u64;
    for form in census.forms() {
        let template = form.template();
        let binder = form.binder(&layout).unwrap();
        let parameters: usize = binder.conditions().iter().map(|c| c.arity).sum();
        // Every slot is open, one per parameter, and the template's own
        // text form reads back as the same template.
        assert_eq!(template.open_slots(), parameters, "{}", form.form());
        assert_eq!(&parse_template(&template.to_string()).unwrap(), template);
        match prepared(template) {
            Ok(text) => {
                assert_eq!(text.matches(":p").count(), parameters, "{}: {text}", form.form());
                for condition in binder.conditions() {
                    assert!(text.contains(&condition.field), "{}: {text}", form.form());
                }
                texts.push(Some(text));
            }
            Err(e) => {
                assert!(binder.conditions().iter().any(|c| c.op == OpType::Le), "{}: {e}", form.form());
                refused += form.count();
                texts.push(None);
            }
        }
        binders.push(binder);
    }
    assert!(texts.iter().flatten().count() >= 2, "several forms prepared: {texts:?}");
    let distinct: std::collections::BTreeSet<&String> = texts.iter().flatten().collect();
    assert_eq!(distinct.len(), texts.iter().flatten().count(), "one text per form");

    // Per query: the form's index, and the comparands for its markers.
    let mut served = 0u64;
    for query in 0..census.count() {
        let form = census.form_at(query).unwrap();
        let mut values = 0usize;
        binders[form]
            .bind_each(&predicates.record_bytes(query).unwrap(), |_, comparands| values += comparands.len())
            .unwrap();
        if let Some(text) = &texts[form] {
            assert_eq!(text.matches(":p").count(), values, "query {query}");
            served += 1;
        }
    }
    assert_eq!(served + refused, census.count(), "every predicate is served or was refused up front");
}

/// **A packaged renderer is chosen by name**, through the lookup that
/// was always there, and is the same kind of thing as the adopter's:
/// both are record codecs. The packaged `shape` vernacular writes the
/// key the census labels each form with.
#[test]
fn packaged_renderers_resolve_by_name() {
    let (_tmp, group) = fixture();
    let view = group.profile("default").unwrap();
    let predicates = view.open_facet_records("metadata_predicates").unwrap();
    let census = FormCensus::of_facet(&predicates, &mut NoProgress).unwrap();

    for name in ["cql", "sql", "json", "shape"] {
        assert!(codec_by_name(name).is_some(), "{name}");
    }
    assert!(codec_by_name("nope").is_none());

    let by_name = codec_by_name("shape").unwrap();
    // Over the facet itself: by name and by type agree, and each
    // predicate's key is its shape's.
    let named = predicates.decode(by_name);
    let typed = predicates.decode(Text(Vernacular::Shape));
    for query in 0..census.count() {
        let key = named.get(query).unwrap();
        assert_eq!(key, typed.get(query).unwrap());
        assert_eq!(Some(key.as_str()), census.forms()[census.form_at(query).unwrap()].key(), "query {query}");
    }
}

/// **A record goes the same way**: the adopter's codec writes the
/// values tuple from the layout's exemplar, once; the binder hands
/// over each record's fields to put in it.
#[test]
fn a_record_is_rendered_once_and_bound_per_row() {
    let (_tmp, group) = fixture();
    let view = group.profile("default").unwrap();
    let layout = Layout::resolve(&*view).unwrap();
    let exemplar = anode::encode(&layout.exemplar());

    let tuple = Prepared.decode(&exemplar).unwrap();
    assert_eq!(tuple.matches(":p").count(), layout.names().len());
    // The packaged schema renderer over the same exemplar names every column.
    let columns = Text(Vernacular::CqlSchema).decode(&exemplar).unwrap();
    for name in layout.names() {
        assert!(columns.contains(name.as_str()), "{name} in {columns}");
    }

    let content = view.open_facet_records("metadata_content").unwrap();
    let binder = Binder::all(&layout);
    for ordinal in [0u64, 57, 189] {
        let mut fields = 0usize;
        binder
            .bind_each(&content.record_bytes(ordinal).unwrap(), |slot, field| {
                assert!(field.is_null() || !binder.types()[slot].is_underdetermined(), "record {ordinal}");
                fields += 1;
            })
            .unwrap();
        assert_eq!(fields, layout.names().len(), "record {ordinal}");
    }
    // And the same record as text, by a packaged renderer.
    assert!(content.decode(Text(Vernacular::Json)).get(0).unwrap().starts_with('{'));
}

/// A codec refuses what its dialect cannot say, and a caller reading a
/// facet through it hears the refusal as a decode error.
#[test]
fn a_refusal_surfaces_as_a_decode_error() {
    let (_tmp, group) = fixture();
    let view = group.profile("default").unwrap();
    let predicates = view.open_facet_records("metadata_predicates").unwrap();
    let rendered = predicates.decode(Prepared);
    let refusals: Vec<String> =
        (0..rendered.count().unwrap()).filter_map(|q| rendered.get(q).err()).map(|e| e.to_string()).collect();
    assert!(!refusals.is_empty(), "the fixture's mixed set has an upper-bound condition");
    assert!(refusals.iter().all(|m| m.contains("prepared: no `<=`")), "{refusals:?}");
}
