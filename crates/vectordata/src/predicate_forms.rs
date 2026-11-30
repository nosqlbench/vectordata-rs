// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. The predicate form census: every form a predicate
//! facet holds, with what each needs served.
//!
//! A system under test declares indexes, and prepares statements,
//! against predicate **forms**, not predicates:
//! `topic_l3 = ? AND citation_percentile >= ?` needs the same indexes
//! and the same statement whatever the literals are. The census decodes
//! every predicate of a facet, abstracts its literals, canonicalises
//! conjunct order, and holds the distinct forms.
//!
//! This is the one census of predicate structure. `analyze
//! predicate-forms` reports it, `veks check` holds a facet's declared
//! structural class to it (PS-23), the predicate generators tag their
//! output from it, and a consumer preparing statements before a run
//! reads it through [`FormCensus::of_facet`].
//!
//! ## What a form carries
//!
//! | | |
//! |---|---|
//! | [`form`](PredicateForm::form) | the rendered form, `(citation_percentile >= ? AND topic_l3 = ?)` — the `form_shape` tag a uniform set publishes |
//! | [`key`](PredicateForm::key) | the derived id, `citation_percentile.range_topic_l3.eq` — the `form` tag (PS-11); only a flat conjunction has one |
//! | [`template`](PredicateForm::template) | the form as a [`PredicateTemplate`], every slot open: what a statement's text is rendered from |
//! | [`binder`](PredicateForm::binder) | the form compiled against a metadata layout: typed conditions, and each predicate's comparands in their order |
//! | [`count`](PredicateForm::count), [`accesses`](PredicateForm::accesses), [`families`](PredicateForm::families), [`selectivities`](PredicateForm::selectivities) | how many predicates take it, the (field, access) pairs it needs indexed, who generated them, and what they realised |
//!
//! See `docs/design/srd-profile-selectors.md` (PS-11, PS-23) and
//! `docs/design/srd-record-binding-and-forms.md` (OT-14).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::binding::{BindError, Layout, PredicateBinder};
use crate::formats::anode::{self, ANode};
use crate::formats::mnode::MValue;
use crate::formats::pnode::shape::Shape;
use crate::formats::pnode::template::PredicateTemplate;
use crate::formats::pnode::{ConjugateType, FieldRef, OpType, PNode};
use crate::metadata_schema::{FAMILIES_NAMESPACE, band_label, selectivity_decade};
use crate::records::RecordFacet;

type Result<T> = std::result::Result<T, BindError>;

/// How a predicate leaf reaches into a field, which is what an index
/// has to support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Access {
    /// `=`
    Equality,
    /// `!=`
    Inequality,
    /// `<`, `<=`, `>`, `>=`
    Range,
    /// `IN`
    Set,
    /// `MATCHES`
    Pattern,
}

impl Access {
    /// The access an operator needs.
    pub fn of(op: OpType) -> Self {
        match op {
            OpType::Eq => Access::Equality,
            OpType::Ne => Access::Inequality,
            OpType::Gt | OpType::Lt | OpType::Ge | OpType::Le => Access::Range,
            OpType::In => Access::Set,
            OpType::Matches => Access::Pattern,
        }
    }

    /// The access's name in a report.
    pub fn label(self) -> &'static str {
        match self {
            Access::Equality => "equality",
            Access::Inequality => "inequality",
            Access::Range => "range",
            Access::Set => "set",
            Access::Pattern => "pattern",
        }
    }
}

fn field_name(f: &FieldRef) -> String {
    match f {
        FieldRef::Named(n) => n.clone(),
        FieldRef::Index(i) => format!("field[{i}]"),
    }
}

fn op_symbol(op: OpType) -> &'static str {
    match op {
        OpType::Eq => "=",
        OpType::Ne => "!=",
        OpType::Lt => "<",
        OpType::Le => "<=",
        OpType::Gt => ">",
        OpType::Ge => ">=",
        OpType::In => "in",
        OpType::Matches => "matches",
    }
}

/// The form of a predicate: its tree with every literal replaced by `?`
/// and the conjuncts of each junction sorted, so two predicates that
/// differ only in literals or in conjunct order render identically.
///
/// This text is what a uniform predicate set publishes as its
/// `form_shape` tag, so it is a published spelling and does not change.
///
/// ```
/// use vectordata::formats::pnode::from_display::from_display;
/// use vectordata::predicate_forms::form_of;
/// let a = from_display("(topic_l3 = 'tax' AND citation_percentile >= 99)").unwrap();
/// let b = from_display("(citation_percentile >= 50 AND topic_l3 = 'ml')").unwrap();
/// assert_eq!(form_of(&a), form_of(&b));
/// assert_eq!(form_of(&a), "(citation_percentile >= ? AND topic_l3 = ?)");
/// ```
pub fn form_of(p: &PNode) -> String {
    match p {
        PNode::Predicate(leaf) => {
            let arity = leaf.comparands.len();
            let slot = match (leaf.op, arity) {
                (OpType::In, n) if n != 1 => format!("(?×{n})"),
                _ => "?".to_string(),
            };
            format!("{} {} {}", field_name(&leaf.field), op_symbol(leaf.op), slot)
        }
        PNode::Conjugate(c) => {
            let mut parts: Vec<String> = c.children.iter().map(form_of).collect();
            parts.sort();
            match (c.conjugate_type, parts.len()) {
                (_, 1) => parts.remove(0),
                (ConjugateType::Or, _) => format!("({})", parts.join(" OR ")),
                (ConjugateType::And | ConjugateType::Pred, _) => {
                    format!("({})", parts.join(" AND "))
                }
            }
        }
    }
}

/// How many parts a predicate's top-level junction has: one for a
/// leaf, the child count of a conjunction or disjunction (PS-23).
pub fn parts_of(p: &PNode) -> usize {
    match p {
        PNode::Predicate(_) => 1,
        PNode::Conjugate(c) => c.children.len().max(1),
    }
}

/// Every (field, access) pair a predicate needs served.
pub fn accesses_of(p: &PNode, out: &mut BTreeSet<(String, Access)>) {
    match p {
        PNode::Predicate(leaf) => {
            out.insert((field_name(&leaf.field), Access::of(leaf.op)));
        }
        PNode::Conjugate(c) => {
            for child in &c.children {
                accesses_of(child, out);
            }
        }
    }
}

fn depth_of(p: &PNode) -> usize {
    match p {
        PNode::Predicate(_) => 1,
        PNode::Conjugate(c) => 1 + c.children.iter().map(depth_of).max().unwrap_or(0),
    }
}

fn leaves_of(p: &PNode) -> usize {
    match p {
        PNode::Predicate(_) => 1,
        PNode::Conjugate(c) => c.children.iter().map(leaves_of).sum(),
    }
}

fn junctions_of(p: &PNode, out: &mut BTreeMap<&'static str, usize>) {
    if let PNode::Conjugate(c) = p {
        if c.children.len() > 1 {
            let kind = match c.conjugate_type {
                ConjugateType::And | ConjugateType::Pred => "AND",
                ConjugateType::Or => "OR",
            };
            *out.entry(kind).or_default() += 1;
        }
        for child in &c.children {
            junctions_of(child, out);
        }
    }
}

fn count_ops(p: &PNode, out: &mut BTreeMap<&'static str, usize>) {
    match p {
        PNode::Predicate(leaf) => *out.entry(op_symbol(leaf.op)).or_default() += 1,
        PNode::Conjugate(c) => {
            for child in &c.children {
                count_ops(child, out);
            }
        }
    }
}

/// The structural class of a predicate facet (PS-23): how many
/// distinct forms it holds, and, when it holds one, how many parts
/// that form has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FormClasses {
    /// Number of distinct literal-abstracted forms across all predicates.
    pub forms: usize,
    /// Conjunct count of the single form when `forms` is 1 (a bare
    /// predicate counts as one part); `None` when the facet holds more
    /// than one form or is empty.
    pub parts: Option<usize>,
}

/// One form of a predicate facet.
#[derive(Debug, Clone, PartialEq)]
pub struct PredicateForm {
    form: String,
    template: PredicateTemplate,
    /// The derived id, or why the form has none.
    key: std::result::Result<String, String>,
    parts: usize,
    count: u64,
    accesses: BTreeSet<(String, Access)>,
    families: BTreeMap<String, u64>,
    selectivities: Vec<f64>,
}

impl PredicateForm {
    fn of(form: String, p: &PNode) -> Self {
        // A flat conjunction of named fields has a canonical parameter
        // order and a key; its template is in that order. Any other
        // tree keeps the order its first predicate was written in.
        let (template, key) = match Shape::of(p) {
            Ok(shaped) => (shaped.shape.template(), Ok(shaped.shape.key())),
            Err(e) => (PredicateTemplate::of(p), Err(e.to_string())),
        };
        let mut accesses = BTreeSet::new();
        accesses_of(p, &mut accesses);
        PredicateForm {
            form,
            template,
            key,
            parts: parts_of(p),
            count: 0,
            accesses,
            families: BTreeMap::new(),
            selectivities: Vec::new(),
        }
    }

    /// The rendered form: literals as `?`, conjuncts sorted. See
    /// [`form_of`].
    pub fn form(&self) -> &str {
        &self.form
    }

    /// The form's derived id (PS-11): its fields and access kinds in
    /// canonical order, `citation_percentile.range_topic_l3.eq`. Stable
    /// across releases and usable as a metric label. `None` for a form
    /// that is not a flat conjunction of named-field comparisons;
    /// [`unkeyed`](Self::unkeyed) says why.
    pub fn key(&self) -> Option<&str> {
        self.key.as_deref().ok()
    }

    /// Why the form has no [`key`](Self::key), when it has none: it
    /// holds a disjunction, or addresses a field by index.
    pub fn unkeyed(&self) -> Option<&str> {
        self.key.as_ref().err().map(String::as_str)
    }

    /// The form as a template, every comparand an open slot: what a
    /// statement's text is rendered from, once per form and before any
    /// query. For a form with a [`key`](Self::key) the conditions are
    /// in canonical order — the order a [binder](Self::binder) hands a
    /// predicate's comparands in.
    pub fn template(&self) -> &PredicateTemplate {
        &self.template
    }

    /// The form compiled against a metadata layout: its conditions,
    /// each typed as its field, and a binder for every predicate of the
    /// form.
    ///
    /// Refused for a form that is not a flat conjunction, and for one
    /// that names a field the layout does not have — with
    /// [`count`](Self::count) predicates behind the refusal.
    pub fn binder(&self, layout: &Layout) -> Result<PredicateBinder> {
        PredicateBinder::compile(&self.template, layout)
    }

    /// How many predicates of the facet take this form.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// How many parts the form's top-level junction has (PS-23).
    pub fn parts(&self) -> usize {
        self.parts
    }

    /// The (field, access) pairs the form needs served. A range spelled
    /// as two leaves on one field is one pair.
    pub fn accesses(&self) -> &BTreeSet<(String, Access)> {
        &self.accesses
    }

    /// How many of the form's predicates each generating family
    /// produced. Empty for a facet with no `families` namespace.
    pub fn families(&self) -> &BTreeMap<String, u64> {
        &self.families
    }

    /// The realised selectivities recorded for the form's predicates,
    /// in the order they were recorded. Empty unless the census was
    /// given them.
    pub fn selectivities(&self) -> &[f64] {
        &self.selectivities
    }
}

/// What a predicate facet publishes about each predicate beyond the
/// predicate itself: the family that generated it and the selectivity
/// band it was drawn for.
///
/// Read from the facet's `families` namespace, which the stratified
/// and uniform predicate generators write. Both values are closed
/// sets, known before any query.
///
/// The **band** is the decade of the selectivity the predicate was
/// generated at — `1e-3` for a predicate admitting about one row in a
/// thousand — under the half-decade tiling the generators use
/// ([`selectivity_decade`]). It describes the predicate against the
/// whole corpus it was generated from; a sized profile realises its own
/// selectivity.
///
/// (Not [`dataset::Strata`](crate::dataset::Strata), which are a
/// dataset's sized-profile strata.)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredicateStrata {
    families: Vec<String>,
    bands: Vec<String>,
    /// Per predicate: an index into `families`, and into `bands` when
    /// the predicate has a selectivity a band can be read from.
    per_predicate: Vec<(u32, Option<u32>)>,
}

impl PredicateStrata {
    /// The distinct families, sorted.
    pub fn families(&self) -> &[String] {
        &self.families
    }

    /// The distinct bands, widest first (`1e-1` before `1e-2`).
    pub fn bands(&self) -> &[String] {
        &self.bands
    }

    /// The family of the predicate at `ordinal`.
    pub fn family_at(&self, ordinal: u64) -> Option<&str> {
        let (family, _) = self.per_predicate.get(ordinal as usize)?;
        Some(&self.families[*family as usize])
    }

    /// The band of the predicate at `ordinal`. `None` past the end, and
    /// for a predicate whose recorded selectivity is not a positive
    /// number.
    pub fn band_at(&self, ordinal: u64) -> Option<&str> {
        let (_, band) = self.per_predicate.get(ordinal as usize)?;
        band.map(|b| self.bands[b as usize].as_str())
    }
}

/// The census of a predicate facet: its distinct forms, the form of
/// each predicate, and the grammar space the facet uses.
///
/// Built from a facet with [`of_facet`](Self::of_facet), or one
/// predicate at a time with [`record`](Self::record) by a caller that
/// has something to add per predicate (a realised selectivity, say).
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use vectordata::binding::{BindType, Layout};
/// use vectordata::formats::mnode::{MNode, MValue};
/// use vectordata::formats::pnode::from_display::from_display;
/// use vectordata::predicate_forms::FormCensus;
/// use vectordata::{NoProgress, TestDataView};
/// # let tmp = tempfile::tempdir()?;
/// # let dir = tmp.path();
/// # let write = |name: &str, records: &[Vec<u8>]| {
/// #     let mut w = slabtastic::SlabWriter::new(dir.join(name), slabtastic::WriterConfig::default()).unwrap();
/// #     for r in records { w.add_record(r).unwrap(); }
/// #     w.finish().unwrap();
/// # };
/// // Two queries, one form, written in opposite orders.
/// let predicates = [
///     from_display("(topic = 'graphs' AND year >= 2001)").unwrap(),
///     from_display("(year >= 1990 AND topic = 'trees')").unwrap(),
/// ];
/// # let mut row = MNode::new();
/// # row.insert("topic".into(), MValue::Text("graphs".into()));
/// # row.insert("year".into(), MValue::Int32(2020));
/// # write("metadata_content.slab", &[row.to_bytes()]);
/// # write("predicates.slab", &predicates.iter().map(|p| p.to_bytes_named()).collect::<Vec<_>>());
/// # std::fs::write(dir.join("dataset.yaml"),
/// #     "name: d\nprofiles:\n  default:\n    metadata_content: metadata_content.slab\n    metadata_predicates: predicates.slab\n")?;
/// let view = vectordata::TestDataGroup::load(dir.to_str().unwrap())?.profile("default").unwrap();
/// let facet = view.open_facet_records("metadata_predicates")?;
/// let census = FormCensus::of_facet(&facet, &mut NoProgress)?;
///
/// // Before the first query: one form, its key, its statement text.
/// let form = &census.forms()[0];
/// assert_eq!((census.forms().len(), form.count()), (1, 2));
/// assert_eq!(form.key(), Some("topic.eq_year.range"));
/// assert_eq!(form.template().to_string(), "(topic = ? AND year >= ?)");
///
/// // Its conditions, typed as the fields are.
/// let binder = form.binder(&Layout::resolve(&*view)?)?;
/// assert_eq!(binder.conditions()[1].bind_type, BindType::Int32, "the field's type, not the comparand's");
///
/// // Per query: the form's index, and the comparands in the form's order.
/// assert_eq!(census.form_at(1), Some(0));
/// let mut seen = Vec::new();
/// binder.bind_each(&facet.record_bytes(1)?, |condition, comparands| {
///     seen.push(format!("{} {}", condition.field, comparands[0]));
/// })?;
/// assert_eq!(seen, ["topic 'trees'", "year 1990"]);
/// # Ok(()) }
/// ```
#[derive(Debug, Clone, Default)]
pub struct FormCensus {
    forms: Vec<PredicateForm>,
    index: HashMap<String, usize>,
    /// Per predicate, in the order recorded: its form's index.
    form_per: Vec<u32>,
    max_depth: usize,
    max_leaves: usize,
    junctions: BTreeMap<&'static str, usize>,
    ops: BTreeMap<&'static str, usize>,
    strata: Option<PredicateStrata>,
}

impl FormCensus {
    /// An empty census, to [`record`](Self::record) predicates into.
    pub fn new() -> Self {
        Self::default()
    }

    /// Census a predicate facet.
    ///
    /// Reads every predicate once, and the facet's `families` namespace
    /// when it has one, attributing each form to the families that
    /// generated its predicates. The forms come back in the order of
    /// their rendered text, whatever order the predicates are in.
    ///
    /// A record that is not a predicate is an error naming its ordinal.
    ///
    /// `progress` hears `(label, done, total)` as predicates are read.
    /// A facet is typically ten thousand small records and takes well
    /// under a second locally; against a remote facet the census
    /// fetches it, which is when the reports matter.
    pub fn of_facet(predicates: &RecordFacet, progress: &mut dyn crate::ProgressSink) -> Result<Self> {
        const LABEL: &str = "censusing predicate forms";
        let total = predicates.count()?;
        let strata = read_strata(predicates, total)?;
        let mut census = FormCensus::new();
        progress.report(LABEL, 0, total);
        for ordinal in 0..total {
            let record = predicates.record_bytes(ordinal)?;
            let node = anode::decode(&record)
                .map_err(|e| BindError::Record(format!("predicate {ordinal}: {e}")))?;
            let ANode::PNode(predicate) = node else {
                // The leader byte is the authority on what a record is.
                return Err(BindError::Record(format!(
                    "predicate {ordinal} of facet '{}' is a metadata record, not a predicate",
                    predicates.name()
                )));
            };
            census.record(&predicate, strata.as_ref().and_then(|s| s.family_at(ordinal)), None);
            if (ordinal + 1).is_multiple_of(1_000) {
                progress.report(LABEL, ordinal + 1, total);
            }
        }
        progress.report(LABEL, total, total);
        census.strata = strata;
        Ok(census.sorted())
    }

    /// Record one predicate, with the family that generated it and the
    /// selectivity it realised, where the caller knows them.
    pub fn record(&mut self, p: &PNode, family: Option<&str>, selectivity: Option<f64>) {
        let form = form_of(p);
        let at = match self.index.get(&form) {
            Some(at) => *at,
            None => {
                let at = self.forms.len();
                self.index.insert(form.clone(), at);
                self.forms.push(PredicateForm::of(form, p));
                at
            }
        };
        let entry = &mut self.forms[at];
        entry.count += 1;
        if let Some(f) = family {
            *entry.families.entry(f.to_string()).or_default() += 1;
        }
        if let Some(s) = selectivity {
            entry.selectivities.push(s);
        }
        self.form_per.push(at as u32);
        self.max_depth = self.max_depth.max(depth_of(p));
        self.max_leaves = self.max_leaves.max(leaves_of(p));
        junctions_of(p, &mut self.junctions);
        count_ops(p, &mut self.ops);
    }

    /// The census with its forms in the order of their rendered text —
    /// the same order whatever order the predicates were recorded in.
    /// [`of_facet`](Self::of_facet) returns it so.
    pub fn sorted(mut self) -> Self {
        let mut order: Vec<usize> = (0..self.forms.len()).collect();
        order.sort_by(|a, b| self.forms[*a].form.cmp(&self.forms[*b].form));
        let mut new_index = vec![0u32; order.len()];
        for (new, old) in order.iter().enumerate() {
            new_index[*old] = new as u32;
        }
        let mut slots: Vec<Option<PredicateForm>> = self.forms.into_iter().map(Some).collect();
        self.forms = order.iter().map(|old| slots[*old].take().expect("each form moves once")).collect();
        for at in &mut self.form_per {
            *at = new_index[*at as usize];
        }
        self.index = self.forms.iter().enumerate().map(|(i, f)| (f.form.clone(), i)).collect();
        self
    }

    /// The distinct forms.
    pub fn forms(&self) -> &[PredicateForm] {
        &self.forms
    }

    /// How many predicates were recorded.
    pub fn count(&self) -> u64 {
        self.form_per.len() as u64
    }

    /// The form of the predicate at `ordinal`, as an index into
    /// [`forms`](Self::forms). `None` past the end.
    pub fn form_at(&self, ordinal: u64) -> Option<usize> {
        self.form_per.get(ordinal as usize).map(|i| *i as usize)
    }

    /// The facet's structural class (PS-23).
    pub fn classes(&self) -> FormClasses {
        FormClasses {
            forms: self.forms.len(),
            parts: match self.forms.as_slice() {
                [one] => Some(one.parts),
                _ => None,
            },
        }
    }

    /// The distinct metadata fields the facet's predicates constrain,
    /// sorted: what a system under test indexes to serve the facet.
    pub fn fields(&self) -> BTreeSet<&str> {
        self.forms.iter().flat_map(|f| f.accesses.iter().map(|(field, _)| field.as_str())).collect()
    }

    /// Predicates per (field, access): the index declaration.
    pub fn index_needs(&self) -> BTreeMap<(String, Access), u64> {
        let mut out: BTreeMap<(String, Access), u64> = BTreeMap::new();
        for form in &self.forms {
            for key in &form.accesses {
                *out.entry(key.clone()).or_default() += form.count;
            }
        }
        out
    }

    /// The deepest predicate tree recorded: one for a bare comparison.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// The most comparisons any one predicate holds.
    pub fn max_leaves(&self) -> usize {
        self.max_leaves
    }

    /// How many junctions of each kind (`AND`, `OR`) were recorded.
    pub fn junctions(&self) -> &BTreeMap<&'static str, usize> {
        &self.junctions
    }

    /// How many comparisons used each operator, by its symbol.
    pub fn operators(&self) -> &BTreeMap<&'static str, usize> {
        &self.ops
    }

    /// The facet's strata — each predicate's family and band — when it
    /// publishes them. `None` for a facet with no `families` namespace,
    /// which is one unlabelled family and not an error, and for a
    /// census not built by [`of_facet`](Self::of_facet).
    pub fn strata(&self) -> Option<&PredicateStrata> {
        self.strata.as_ref()
    }
}

/// The facet's `families` namespace as strata, when it has one.
fn read_strata(predicates: &RecordFacet, total: u64) -> Result<Option<PredicateStrata>> {
    let namespace = predicates.namespace(FAMILIES_NAMESPACE);
    let count = namespace.count()?;
    if count == 0 {
        return Ok(None);
    }
    if count != total {
        return Err(BindError::Facet(format!(
            "facet '{}': the families namespace describes {count} predicates and the facet holds {total}",
            predicates.name()
        )));
    }
    let mut family_per: Vec<String> = Vec::with_capacity(total as usize);
    let mut decade_per: Vec<Option<i32>> = Vec::with_capacity(total as usize);
    for ordinal in 0..total {
        let bytes = namespace.record_bytes(ordinal)?;
        let ANode::MNode(node) = anode::decode(&bytes).map_err(BindError::Record)? else {
            return Err(BindError::Facet(format!(
                "facet '{}': families record {ordinal} is not a metadata record",
                predicates.name()
            )));
        };
        let family = match node.fields.get("family") {
            Some(MValue::Text(family)) => family.clone(),
            _ => {
                return Err(BindError::Facet(format!(
                    "facet '{}': families record {ordinal} names no family",
                    predicates.name()
                )))
            }
        };
        let decade = match node.fields.get("selectivity") {
            Some(MValue::Float(s)) => selectivity_decade(*s),
            _ => None,
        };
        family_per.push(family);
        decade_per.push(decade);
    }
    let mut families: Vec<String> = family_per.clone();
    families.sort_unstable();
    families.dedup();
    // Widest band first: the decades in descending order.
    let mut decades: Vec<i32> = decade_per.iter().flatten().copied().collect();
    decades.sort_unstable_by(|a, b| b.cmp(a));
    decades.dedup();
    let per_predicate = family_per
        .iter()
        .zip(&decade_per)
        .map(|(family, decade)| {
            let f = families.binary_search(family).expect("collected from these") as u32;
            let b = decade.map(|d| decades.iter().position(|x| *x == d).expect("collected from these") as u32);
            (f, b)
        })
        .collect();
    Ok(Some(PredicateStrata {
        families,
        bands: decades.into_iter().map(band_label).collect(),
        per_predicate,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::pnode::{Comparand, ConjugateNode, PredicateNode};

    fn leaf(field: &str, op: OpType, c: Comparand) -> PNode {
        PNode::Predicate(PredicateNode { field: FieldRef::Named(field.into()), op, comparands: vec![c] })
    }

    fn and(children: Vec<PNode>) -> PNode {
        PNode::Conjugate(ConjugateNode { conjugate_type: ConjugateType::And, children })
    }

    fn or(children: Vec<PNode>) -> PNode {
        PNode::Conjugate(ConjugateNode { conjugate_type: ConjugateType::Or, children })
    }

    /// Literals do not distinguish forms, and neither does conjunct order.
    #[test]
    fn a_form_abstracts_literals_and_conjunct_order() {
        let a = and(vec![
            leaf("topic_l3", OpType::Eq, Comparand::Text("tax".into())),
            leaf("citation_percentile", OpType::Ge, Comparand::Int(99)),
        ]);
        let b = and(vec![
            leaf("citation_percentile", OpType::Ge, Comparand::Int(50)),
            leaf("topic_l3", OpType::Eq, Comparand::Text("ml".into())),
        ]);
        assert_eq!(form_of(&a), form_of(&b));
        assert_eq!(form_of(&a), "(citation_percentile >= ? AND topic_l3 = ?)");
        assert_eq!(form_of(&leaf("year", OpType::Le, Comparand::Int(2000))), "year <= ?");
        // A one-child junction is its child.
        assert_eq!(form_of(&and(vec![leaf("year", OpType::Eq, Comparand::Int(1))])), "year = ?");
    }

    /// The access a leaf needs follows its operator, and a range on one
    /// field spelled as two leaves is one (field, range) need.
    #[test]
    fn index_needs_follow_operators_and_fold_a_range_pair() {
        let range = and(vec![
            leaf("year", OpType::Ge, Comparand::Int(1990)),
            leaf("year", OpType::Le, Comparand::Int(2000)),
        ]);
        let mut acc = BTreeSet::new();
        accesses_of(&range, &mut acc);
        assert_eq!(acc.len(), 1);
        assert!(acc.contains(&("year".to_string(), Access::Range)));
        assert_eq!(Access::of(OpType::Eq), Access::Equality);
        assert_eq!(Access::of(OpType::In), Access::Set);
        assert_eq!(Access::of(OpType::Matches), Access::Pattern);
        assert_eq!(Access::of(OpType::Ne), Access::Inequality);
    }

    /// The census counts predicates per form, attributes families, keeps
    /// selectivities, sums index needs across forms, and gives each
    /// form its key and its template.
    #[test]
    fn the_census_counts_forms_families_and_needs() {
        let mut census = FormCensus::new();
        let topical = |t: &str| leaf("topic_l3", OpType::Eq, Comparand::Text(t.into()));
        census.record(&topical("a"), Some("topical"), Some(0.01));
        census.record(
            &and(vec![topical("c"), leaf("citation_percentile", OpType::Ge, Comparand::Int(90))]),
            Some("conjunction"),
            Some(0.0001),
        );
        census.record(&topical("b"), Some("topical"), Some(0.001));
        let census = census.sorted();

        assert_eq!(census.forms().len(), 2);
        // Sorted by rendered form, with each predicate's form following.
        let both = &census.forms()[0];
        let single = &census.forms()[1];
        assert_eq!(both.form(), "(citation_percentile >= ? AND topic_l3 = ?)");
        assert_eq!(single.form(), "topic_l3 = ?");
        assert_eq!([census.form_at(0), census.form_at(1), census.form_at(2), census.form_at(3)], [Some(1), Some(0), Some(1), None]);

        assert_eq!(single.key(), Some("topic_l3.eq"));
        assert_eq!(both.key(), Some("citation_percentile.range_topic_l3.eq"));
        assert_eq!(both.template().to_string(), "(citation_percentile >= ? AND topic_l3 = ?)");
        assert_eq!((single.count(), single.families()["topical"], single.selectivities().len()), (2, 2, 2));
        assert_eq!((census.max_depth(), census.max_leaves(), census.junctions()["AND"]), (2, 2, 1));
        let needs = census.index_needs();
        assert_eq!(needs[&("topic_l3".to_string(), Access::Equality)], 3);
        assert_eq!(needs[&("citation_percentile".to_string(), Access::Range)], 1);
        assert_eq!(census.classes(), FormClasses { forms: 2, parts: None });
    }

    /// A form that is not a flat conjunction is still a form — counted,
    /// rendered, with a template — and has no key and no binder.
    #[test]
    fn a_disjunction_is_a_form_without_a_key() {
        let mut census = FormCensus::new();
        census.record(
            &or(vec![leaf("a", OpType::Eq, Comparand::Int(1)), leaf("b", OpType::Eq, Comparand::Int(2))]),
            None,
            None,
        );
        let form = &census.forms()[0];
        assert_eq!(form.form(), "(a = ? OR b = ?)");
        assert_eq!(form.key(), None);
        assert!(form.unkeyed().unwrap().contains("disjunction"), "{:?}", form.unkeyed());
        assert_eq!(form.template().to_string(), "(a = ? OR b = ?)");
        assert_eq!(census.classes(), FormClasses { forms: 1, parts: Some(2) });
    }
}
