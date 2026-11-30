// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Library API. Binding records to operation parameters.
//!
//! A workload generator addresses a facet per cycle: cycle, ordinal,
//! record, bound operation. [`crate::records`] delivers the first three.
//! This delivers the fourth.
//!
//! ## Binding is not rendering
//!
//! The vernacular codecs produce text for a human — `to_cql` inlines
//! literals, quotes strings by hand, and drops the field names. That is
//! right for `inspect` and wrong for a prepared statement, where the
//! statement is prepared once and only values move per cycle. Both
//! contracts are legitimate and neither is a degraded form of the
//! other; this module is the second one.
//!
//! ## What it costs
//!
//! Names are resolved to **positions** once, from the facet's schema.
//! Per record the names are skipped and values are read in place, so
//! binding a record allocates nothing per field name — the mechanism is
//! `veks_anode::mnode::scan`, built for predicate evaluation and reused
//! here unchanged.
//!
//! ## The parts
//!
//! | For | Use |
//! |---|---|
//! | every field's name and type, before the first record | [`Layout::resolve`] |
//! | a record's fields, in a loop | [`Binder::bind_each`] |
//! | every form of predicate a facet holds, before the first query | [`FormCensus::of_facet`](crate::predicate_forms::FormCensus::of_facet) |
//! | one form's typed conditions, and a predicate's comparands in their order | [`PredicateBinder`] |
//!
//! Values are handed over as the record holds them — a
//! [`Field`](crate::formats::mnode::scan::Field) for a record, a
//! [`Comparand`] for a predicate — beside the [`BindType`] its
//! parameter binds as. Mapping those to a driver's types is the
//! adapter's: this crate knows no driver.
//!
//! See `docs/design/srd-record-binding-and-forms.md`.

use crate::formats::mnode::TypeTag;

/// The type a parameter binds as.
///
/// **Distinct from the rendering mapping**, deliberately. `cql_type`
/// answers "what column would hold this" and is correct as DDL; it maps
/// `Half` to `smallint`, gives `Null` a type of `text`, and collapses
/// container element types. Binding a value through those answers would
/// send a float's bit pattern as an integer and every collection's
/// elements as strings.
///
/// Dialect-neutral: this names what the value *is*, and an adapter maps
/// it to a driver's type. The mapping from [`TypeTag`] is exhaustive
/// with no wildcard arm, so a new tag fails to compile until it is
/// handled here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindType {
    /// UTF-8 text.
    Text,
    /// Text constrained to ASCII.
    Ascii,
    /// True or false.
    Bool,
    /// Opaque bytes.
    Blob,
    /// Signed integers, by width.
    Int16,
    /// 32-bit signed integer.
    Int32,
    /// 64-bit signed integer.
    Int64,
    /// IEEE binary16.
    Float16,
    /// IEEE binary32.
    Float32,
    /// IEEE binary64.
    Float64,
    /// Arbitrary-precision decimal.
    Decimal,
    /// Arbitrary-precision integer.
    Varint,
    /// A date with no time.
    Date,
    /// A time with no date.
    Time,
    /// An instant, in milliseconds.
    TimestampMillis,
    /// An instant, in seconds plus a nanosecond adjustment.
    TimestampNanos,
    /// An instant carried as text. Distinct from the numeric
    /// timestamps because that is what it is on the wire, and a
    /// parameter typed as a number would be bound from a string.
    TimestampText,
    /// A UUID whose ordering carries a timestamp.
    TimeUuid,
    /// A UUID.
    Uuid,
    /// A ULID.
    Ulid,
    /// Absent. Carries no type of its own — the parameter's type comes
    /// from the schema, not from the null.
    Null,
    /// An ordered collection. `None` when the element type is not
    /// determined by the tag alone, which is the schema-level case:
    /// only a value knows what it holds.
    List(Option<Box<BindType>>),
    /// An unordered collection.
    Set(Option<Box<BindType>>),
    /// Key/value pairs.
    Map(Option<Box<BindType>>, Option<Box<BindType>>),
}

impl BindType {
    /// The bind type a tag implies.
    ///
    /// Container element types come back as `None`: a tag says a field
    /// holds a list, and only the value says a list of what. Reporting
    /// that honestly is the point — the rendering mapping guesses
    /// `text` there, which is fine in a `CREATE TABLE` and wrong in a
    /// bind.
    pub fn of_tag(tag: TypeTag) -> BindType {
        match tag {
            TypeTag::Text | TypeTag::TextValidated | TypeTag::EnumStr => BindType::Text,
            TypeTag::Ascii => BindType::Ascii,
            TypeTag::Bool => BindType::Bool,
            TypeTag::Bytes => BindType::Blob,
            TypeTag::Short => BindType::Int16,
            TypeTag::Int32 | TypeTag::EnumOrd => BindType::Int32,
            TypeTag::Int => BindType::Int64,
            // A 16-bit float is a float. The rendering mapping calls it
            // a smallint, which would bind the bit pattern.
            TypeTag::Half => BindType::Float16,
            TypeTag::Float32 => BindType::Float32,
            TypeTag::Float => BindType::Float64,
            TypeTag::Decimal => BindType::Decimal,
            TypeTag::Varint => BindType::Varint,
            TypeTag::Date => BindType::Date,
            TypeTag::Time => BindType::Time,
            TypeTag::Millis => BindType::TimestampMillis,
            TypeTag::Nanos => BindType::TimestampNanos,
            // Textual on the wire, whatever the name suggests.
            TypeTag::DateTime => BindType::TimestampText,
            TypeTag::UuidV1 => BindType::TimeUuid,
            TypeTag::UuidV7 => BindType::Uuid,
            TypeTag::Ulid => BindType::Ulid,
            TypeTag::Null => BindType::Null,
            TypeTag::List | TypeTag::Array => BindType::List(None),
            TypeTag::Set => BindType::Set(None),
            TypeTag::Map | TypeTag::TypedMap => BindType::Map(None, None),
        }
    }

    /// Whether this type is still missing an element type.
    ///
    /// A schema built from tags alone leaves containers open; a caller
    /// preparing a statement against one needs either a form that says
    /// what they hold, or a sample value.
    pub fn is_underdetermined(&self) -> bool {
        match self {
            BindType::List(e) | BindType::Set(e) => e.is_none(),
            BindType::Map(k, v) => k.is_none() || v.is_none(),
            _ => false,
        }
    }

    /// The bind type of one value: its tag, and for a container the
    /// type of what it holds.
    ///
    /// Where [`of_tag`](Self::of_tag) must leave a container open, a
    /// value can close it: a list whose elements all have one type is a
    /// list of that type. A container that is empty, or whose elements
    /// disagree, stays undetermined — it is not guessed.
    ///
    /// ```
    /// use vectordata::binding::BindType;
    /// use vectordata::formats::mnode::MValue;
    ///
    /// let tags = MValue::List(vec![MValue::Text("a".into()), MValue::Text("b".into())]);
    /// assert_eq!(BindType::of_value(&tags), BindType::List(Some(Box::new(BindType::Text))));
    /// assert_eq!(BindType::of_value(&MValue::List(vec![])), BindType::List(None));
    /// ```
    pub fn of_value(value: &MValue) -> BindType {
        // One type when every entry has the same one.
        fn uniform<'a>(values: impl Iterator<Item = &'a MValue>) -> Option<Box<BindType>> {
            let mut types = values.map(BindType::of_value);
            let first = types.next()?;
            types.all(|t| t == first).then(|| Box::new(first))
        }
        match value {
            MValue::List(items) => BindType::List(uniform(items.iter())),
            MValue::Set(items) => BindType::Set(uniform(items.iter())),
            // An array states its element type even when it is empty —
            // unless that tag is null, which says it is not stated.
            MValue::Array(TypeTag::Null, items) if items.is_empty() => BindType::List(None),
            MValue::Array(element, items) if items.is_empty() => {
                BindType::List(Some(Box::new(BindType::of_tag(*element))))
            }
            MValue::Array(_, items) => BindType::List(uniform(items.iter())),
            // A nested record: its keys are field names.
            MValue::Map(node) => BindType::Map(Some(Box::new(BindType::Text)), uniform(node.fields.values())),
            MValue::TypedMap(entries) => {
                BindType::Map(uniform(entries.iter().map(|(k, _)| k)), uniform(entries.iter().map(|(_, v)| v)))
            }
            scalar => BindType::of_tag(scalar.tag()),
        }
    }

    /// Whether a value of type `value` may appear in a field this type
    /// describes.
    ///
    /// Equal types agree. A null value agrees with any type, because a
    /// field's type comes from the layout and not from one record's
    /// absence. A container whose element type is open on either side
    /// agrees with a container of the same kind.
    fn admits(&self, value: &BindType) -> bool {
        fn open_or_same(a: &Option<Box<BindType>>, b: &Option<Box<BindType>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => a.admits(b),
                _ => true,
            }
        }
        match (self, value) {
            (_, BindType::Null) => true,
            (BindType::List(a), BindType::List(b)) | (BindType::Set(a), BindType::Set(b)) => {
                open_or_same(a, b)
            }
            (BindType::Map(ak, av), BindType::Map(bk, bv)) => {
                open_or_same(ak, bk) && open_or_same(av, bv)
            }
            (a, b) => a == b,
        }
    }
}

use crate::formats::mnode::scan::{self, Field};
use crate::formats::mnode::{MNode, MValue};
use crate::records::{RecordError, RecordFacet};
use std::collections::HashMap;

/// What went wrong preparing or binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BindError {
    /// The facet could not be read.
    Facet(String),
    /// No record was available to learn the layout from.
    NoLayout(String),
    /// A record could not be walked.
    Record(String),
    /// A parameter names a field the facet does not have.
    NoSuchField {
        /// The field asked for.
        field: String,
        /// The fields the facet does have, in order.
        available: Vec<String>,
    },
    /// A record does not have the layout it is being read against.
    LayoutMismatch {
        /// Where the layout came from.
        source: LayoutSource,
        /// What differs, in words.
        detail: String,
    },
    /// A form was asked for that this facet does not offer.
    NoSuchForm {
        /// The form asked for.
        form: String,
        /// The forms the facet does offer.
        available: Vec<String>,
    },
}

impl std::fmt::Display for BindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Facet(s) => write!(f, "{s}"),
            Self::NoLayout(s) => write!(f, "{s}: no record to learn the field layout from"),
            Self::Record(s) => write!(f, "{s}"),
            Self::NoSuchField { field, available } => write!(
                f,
                "no field '{field}' in this facet; it has: {}",
                available.join(", ")
            ),
            Self::LayoutMismatch { source, detail } => {
                write!(f, "the layout from {source} does not describe this facet's records: {detail}")
            }
            Self::NoSuchForm { form, available } => write!(
                f,
                "this facet offers no form '{form}'; it offers: {}",
                if available.is_empty() {
                    "(only its implicit form)".to_string()
                } else {
                    available.join(", ")
                }
            ),
        }
    }
}

impl std::error::Error for BindError {}

impl From<RecordError> for BindError {
    fn from(e: RecordError) -> Self {
        BindError::Facet(e.to_string())
    }
}

type Result<T> = std::result::Result<T, BindError>;

/// Where a [`Layout`] was learned from, strongest first.
///
/// The order is the order [`Layout::resolve`] tries them in. The first
/// three are **declared**: someone who knew the schema wrote it down.
/// The last is **inferred** from one record, and is weaker in ways a
/// caller proving types before a run needs to know about — see
/// [`Layout::unproven`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutSource {
    /// The dataset's `metadata_layout` facet: the authoritative home.
    LayoutFacet,
    /// The `layout` namespace inside the `metadata_content` slab: a
    /// copy of the same bytes, which slab rebuilds may drop.
    LayoutNamespace,
    /// The `schema` namespace inside the `metadata_content` slab: the
    /// source's column names and type names, as a converter wrote
    /// them. It does not say what a container holds.
    SchemaNamespace,
    /// The facet's first record. A field that is null there has no
    /// type, and a container that is empty there has no element type.
    FirstRecord,
}

impl Nullability {
    /// From a schema's `nullable` flag.
    fn of(nullable: bool) -> Self {
        if nullable { Nullability::Nullable } else { Nullability::NeverNull }
    }
}

impl LayoutSource {
    /// Whether the layout was written down by a producer, as opposed
    /// to inferred from a record.
    pub fn is_declared(self) -> bool {
        !matches!(self, LayoutSource::FirstRecord)
    }
}

impl std::fmt::Display for LayoutSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LayoutSource::LayoutFacet => "the metadata_layout facet",
            LayoutSource::LayoutNamespace => "the content slab's layout namespace",
            LayoutSource::SchemaNamespace => "the content slab's schema namespace",
            LayoutSource::FirstRecord => "the facet's first record",
        })
    }
}

/// Whether a field may hold a null, as the dataset declares it.
///
/// A declaration, made by whoever wrote the records: a converter
/// records it from its source's schema and writes a null only for a
/// column that schema calls nullable, so *never null* is true of
/// converted records by construction. It is what lets a consumer read a
/// field at its type with no null test — and refuse, before a run, a
/// field that does not promise it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nullability {
    /// No record holds a null in this field.
    NeverNull,
    /// A record may hold a null in this field.
    Nullable,
    /// The dataset does not say. A layout learned from a record, or
    /// from a layout facet that carries no schema, says this of every
    /// field.
    Unknown,
}

/// A facet's field layout: names in wire order, with the type each
/// binds as.
///
/// Learned **once**. The names are the metadata's own, in the order the
/// records carry them, and that order is the position a binder
/// addresses fields by for the rest of the run.
///
/// Obtain one with [`Layout::resolve`], which prefers what the dataset
/// declares over what one record happens to show.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    /// The layout record: every field at its type's default value.
    record: MNode,
    names: Vec<String>,
    types: Vec<BindType>,
    nullability: Vec<Nullability>,
    source: LayoutSource,
}

impl Layout {
    /// The layout of a profile's `metadata_content` records, from the
    /// strongest source the dataset offers.
    ///
    /// In order: the `metadata_layout` facet, the content slab's
    /// `layout` namespace, its `schema` namespace, and last the first
    /// record. [`source`](Self::source) says which was used, and
    /// [`unproven`](Self::unproven) names the fields whose type the
    /// source could not establish.
    ///
    /// A declared layout is then checked against the facet's first
    /// record: the same field names in the same order, and no value of
    /// a type its field does not have. A layout that does not describe
    /// the records it is published beside is refused here, by name,
    /// rather than discovered as wrong values on a later cycle.
    ///
    /// Costs the tail of each container consulted and one page of the
    /// content facet; nothing is downloaded whole.
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use vectordata::binding::{BindType, Layout, LayoutSource};
    /// use vectordata::formats::mnode::{MNode, MValue, TypeTag};
    /// # let tmp = tempfile::tempdir()?;
    /// # let dir = tmp.path();
    /// # let write = |name: &str, records: &[Vec<u8>]| {
    /// #     let mut w = slabtastic::SlabWriter::new(dir.join(name), slabtastic::WriterConfig::default()).unwrap();
    /// #     for r in records { w.add_record(r).unwrap(); }
    /// #     w.finish().unwrap();
    /// # };
    /// // The first record has no `note`; the layout says it is text.
    /// let mut first = MNode::new();
    /// first.insert("id".into(), MValue::Int(1));
    /// first.insert("note".into(), MValue::Null);
    /// write("metadata_content.slab", &[first.to_bytes()]);
    /// let mut declared = MNode::new();
    /// declared.insert("id".into(), MValue::default_for(TypeTag::Int));
    /// declared.insert("note".into(), MValue::default_for(TypeTag::Text));
    /// write("metadata_layout.slab", &[declared.to_bytes()]);
    /// std::fs::write(dir.join("dataset.yaml"),
    ///     "name: d\nprofiles:\n  default:\n    metadata_content: metadata_content.slab\n    metadata_layout: metadata_layout.slab\n")?;
    ///
    /// let view = vectordata::TestDataGroup::load(dir.to_str().unwrap())?.profile("default").unwrap();
    /// let layout = Layout::resolve(&*view)?;
    /// assert_eq!(layout.source(), LayoutSource::LayoutFacet);
    /// assert_eq!(layout.types(), [BindType::Int64, BindType::Text]);
    /// assert!(layout.unproven().is_empty());
    /// # Ok(()) }
    /// ```
    pub fn resolve<V: crate::TestDataView + ?Sized>(view: &V) -> Result<Self> {
        let content = view.open_facet_records(CONTENT_FACET)?;
        let schema_of = |facet: &RecordFacet| facet.namespace(crate::metadata_schema::SCHEMA_NAMESPACE);
        let layout = if view.metadata_layout().is_some() {
            let facet = view.open_facet_records(LAYOUT_FACET)?;
            if facet.count()? == 0 {
                return Err(BindError::NoLayout(format!(
                    "the {LAYOUT_FACET} facet is declared and holds no record"
                )));
            }
            // The exemplar types the fields; a schema record published
            // beside it says which of them are never null.
            Self::from_exemplar(&facet.record_bytes(0)?, LayoutSource::LayoutFacet)?
                .with_nullability_from(&schema_of(&facet))?
        } else {
            let embedded = content.namespace(crate::dataset::layout::LAYOUT_NAMESPACE);
            let schema = schema_of(&content);
            if embedded.count()? > 0 {
                Self::from_exemplar(&embedded.record_bytes(0)?, LayoutSource::LayoutNamespace)?
                    .with_nullability_from(&schema)?
            } else if schema.count()? > 0 {
                let parsed = crate::metadata_schema::MetadataSchema::from_json_bytes(
                    &schema.record_bytes(0)?,
                )
                .map_err(BindError::Facet)?;
                Self::from_schema(&parsed)?
            } else {
                return Self::discover(&content);
            }
        };
        if content.count()? > 0 {
            layout.check_record(&content.record_bytes(0)?)?;
        }
        Ok(layout)
    }

    /// A layout from a layout record: one record in which every field
    /// is present at its type's default value — a record's
    /// [fingerprint](MNode::fingerprint) — as the `metadata_layout`
    /// facet and the `layout` namespace hold it. Any record of the
    /// facet serves: it is fingerprinted here.
    pub fn from_exemplar(record: &[u8], source: LayoutSource) -> Result<Self> {
        let node = MNode::from_bytes(record).map_err(|e| BindError::Record(e.to_string()))?;
        Ok(Self::of_record(node.fingerprint(), source))
    }

    /// A layout over `record`, which is already a fingerprint.
    fn of_record(record: MNode, source: LayoutSource) -> Self {
        let names: Vec<String> = record.fields.keys().cloned().collect();
        let types = record.fields.values().map(BindType::of_value).collect();
        let nullability = vec![Nullability::Unknown; names.len()];
        Layout { record, names, types, nullability, source }
    }

    /// Take each field's nullability from the schema record in
    /// `schema`, when it holds one.
    ///
    /// The schema must name this layout's fields in this layout's
    /// order; one that does not describes other records, and is a
    /// mismatch rather than a source of half the answers.
    fn with_nullability_from(mut self, schema: &RecordFacet) -> Result<Self> {
        if schema.count()? == 0 {
            return Ok(self);
        }
        let parsed = crate::metadata_schema::MetadataSchema::from_json_bytes(&schema.record_bytes(0)?)
            .map_err(BindError::Facet)?;
        let declared: Vec<&str> = parsed.fields.iter().map(|f| f.name.as_str()).collect();
        if declared != self.names.iter().map(String::as_str).collect::<Vec<_>>() {
            return Err(BindError::LayoutMismatch {
                source: self.source,
                detail: format!(
                    "the schema published beside the layout names the fields [{}] and the layout names [{}]",
                    declared.join(", "),
                    self.names.join(", ")
                ),
            });
        }
        self.nullability = parsed.fields.iter().map(|f| Nullability::of(f.nullable)).collect();
        Ok(self)
    }

    /// A layout from a metadata schema descriptor: the column names
    /// and type names a converter recorded.
    ///
    /// A type name no tag has is refused naming the field, since a
    /// descriptor this build cannot read must not become a layout with
    /// a guessed type in it.
    pub fn from_schema(schema: &crate::metadata_schema::MetadataSchema) -> Result<Self> {
        let mut record = MNode::new();
        for field in &schema.fields {
            let tag = TypeTag::from_name(&field.type_name).ok_or_else(|| {
                BindError::Facet(format!(
                    "the schema gives field '{}' the type '{}', which is not a record type",
                    field.name, field.type_name
                ))
            })?;
            record.insert(field.name.clone(), MValue::default_for(tag));
        }
        let mut layout = Self::of_record(record, LayoutSource::SchemaNamespace);
        layout.nullability = schema.fields.iter().map(|f| Nullability::of(f.nullable)).collect();
        Ok(layout)
    }

    /// Learn a facet's layout from its first record.
    ///
    /// The weakest source, and the one [`resolve`](Self::resolve) falls
    /// back to when a dataset declares nothing: a field that is null in
    /// the first record gets no type, a field that record lacks is not
    /// in the layout at all, and an empty container gets no element
    /// type. [`unproven`](Self::unproven) names the fields affected.
    pub fn discover(facet: &RecordFacet) -> Result<Self> {
        if facet.count()? == 0 {
            return Err(BindError::NoLayout(facet.name().to_string()));
        }
        Self::from_exemplar(&facet.record_bytes(0)?, LayoutSource::FirstRecord)
    }

    /// Where this layout was learned from.
    pub fn source(&self) -> LayoutSource {
        self.source
    }

    /// Field names, in wire order.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// What each field binds as, by position.
    pub fn types(&self) -> &[BindType] {
        &self.types
    }

    /// The layout as a record: every field present, in order, at its
    /// type's default value — the layout record the dataset publishes,
    /// or the one this layout was learned as.
    ///
    /// What a rendering codec is applied to — encoded with
    /// [`anode::encode`](crate::formats::anode::encode) — to produce the
    /// text one record stands for (a column list, a values tuple of
    /// markers) before any record is read. A container whose element
    /// type is not stated appears empty.
    pub fn exemplar(&self) -> crate::formats::anode::ANode {
        crate::formats::anode::ANode::MNode(self.record.clone())
    }

    /// Whether each field may hold a null, by position, as the dataset
    /// declares it. See [`Nullability`].
    pub fn nullability(&self) -> &[Nullability] {
        &self.nullability
    }

    /// The position of a named field.
    pub fn position_of(&self, field: &str) -> Option<usize> {
        self.names.iter().position(|n| n == field)
    }

    /// The fields whose bind type this layout does not establish, by
    /// name: a container with no element type, and — in a layout
    /// inferred from a record — a field that was null there.
    ///
    /// A declared layout may type a field as null on purpose, for a
    /// column that holds nothing; that is a statement, not a gap, and
    /// is not listed. Empty means every parameter's type is known
    /// before the first record is bound.
    pub fn unproven(&self) -> Vec<&str> {
        self.names
            .iter()
            .zip(&self.types)
            .filter(|(_, t)| {
                t.is_underdetermined()
                    || (**t == BindType::Null && !self.source.is_declared())
            })
            .map(|(n, _)| n.as_str())
            .collect()
    }

    /// Check that `record` has this layout: the same field names in
    /// the same order, each value of a type its field admits.
    ///
    /// A null value agrees with any field not declared never null, and
    /// a container whose element type is open on either side agrees
    /// with a container of the same kind.
    pub fn check_record(&self, record: &[u8]) -> Result<()> {
        let mismatch = |detail: String| BindError::LayoutMismatch { source: self.source, detail };
        let node = MNode::from_bytes(record).map_err(|e| BindError::Record(e.to_string()))?;
        for (index, (name, value)) in node.fields.iter().enumerate() {
            let Some(expected) = self.names.get(index) else {
                return Err(mismatch(format!(
                    "the record has a field '{name}' at position {index}, past the layout's {} fields",
                    self.names.len()
                )));
            };
            if expected != name {
                return Err(mismatch(format!(
                    "position {index} is '{expected}' in the layout and '{name}' in the record"
                )));
            }
            let actual = BindType::of_value(value);
            if actual == BindType::Null
                && self.types[index] != BindType::Null
                && self.nullability[index] == Nullability::NeverNull
            {
                return Err(mismatch(format!(
                    "field '{name}' is declared never null and is null in the record"
                )));
            }
            if !self.types[index].admits(&actual) {
                return Err(mismatch(format!(
                    "field '{name}' is {:?} in the layout and {actual:?} in the record",
                    self.types[index]
                )));
            }
        }
        let seen = node.fields.len();
        if seen < self.names.len() {
            return Err(mismatch(format!(
                "the record has {seen} fields and the layout has {}; it lacks '{}'",
                self.names.len(),
                self.names[seen]
            )));
        }
        Ok(())
    }
}

/// The facet whose records a [`Layout`] describes.
const CONTENT_FACET: &str = "metadata_content";

/// The facet that holds a layout as its one record.
const LAYOUT_FACET: &str = "metadata_layout";

/// A compiled binding: which positions to read, and what to call them.
///
/// Built once from a [`Layout`], then used for every record. The
/// per-record path never looks at a field name — that work is done
/// here, which is what keeps binding free of per-record allocation.
#[derive(Debug, Clone)]
pub struct Binder {
    /// Positions to bind, in parameter order.
    positions: Vec<usize>,
    /// Parameter names, in the same order.
    parameters: Vec<String>,
    /// What each parameter binds as.
    types: Vec<BindType>,
}

impl Binder {
    /// Bind every field of the layout, under its own name.
    pub fn all(layout: &Layout) -> Self {
        Binder {
            positions: (0..layout.names.len()).collect(),
            parameters: layout.names.clone(),
            types: layout.types.clone(),
        }
    }

    /// Bind the named fields, in the order given.
    ///
    /// A field the facet does not have is refused here, at compile
    /// time, naming what the facet does have — rather than binding a
    /// missing value on the first cycle.
    pub fn select(layout: &Layout, fields: &[&str]) -> Result<Self> {
        let mut positions = Vec::with_capacity(fields.len());
        for f in fields {
            positions.push(layout.position_of(f).ok_or_else(|| {
                BindError::NoSuchField {
                    field: (*f).to_string(),
                    available: layout.names.clone(),
                }
            })?);
        }
        Ok(Binder {
            parameters: positions.iter().map(|i| layout.names[*i].clone()).collect(),
            types: positions.iter().map(|i| layout.types[*i].clone()).collect(),
            positions,
        })
    }

    /// Rename parameters for substitution.
    ///
    /// The metadata name is the parameter name unless a runtime says
    /// otherwise. An override is applied here, against resolved
    /// positions, so it costs nothing per record and cannot reach the
    /// data — the field keeps its name in the facet.
    pub fn with_overrides(mut self, overrides: &HashMap<String, String>) -> Self {
        for p in &mut self.parameters {
            if let Some(to) = overrides.get(p.as_str()) {
                *p = to.clone();
            }
        }
        self
    }

    /// Parameter names, in bind order. Read once, to prepare a
    /// statement.
    pub fn parameters(&self) -> &[String] {
        &self.parameters
    }

    /// What each parameter binds as, in bind order.
    pub fn types(&self) -> &[BindType] {
        &self.types
    }

    /// Bind one record, handing each parameter to `f` in bind order.
    ///
    /// The form for a cycle loop: nothing is allocated, nothing is
    /// copied, and no field name is looked at. Values borrow the
    /// record, so they are handed over rather than returned — a buffer
    /// living across cycles could not hold borrows of two different
    /// records, which is a property worth having rather than working
    /// around.
    pub fn bind_each<'a, F>(&self, record: &'a [u8], mut f: F) -> Result<()>
    where
        F: FnMut(usize, Field<'a>),
    {
        let mut seen = 0usize;
        for field in scan::fields(record).map_err(|e| BindError::Record(e.to_string()))? {
            let field = field.map_err(|e| BindError::Record(e.to_string()))?;
            for (slot, want) in self.positions.iter().enumerate() {
                if *want == field.index {
                    f(slot, field);
                    seen += 1;
                }
            }
        }
        if seen < self.positions.len() {
            return Err(BindError::Record(format!(
                "record has {seen} of the {} bound fields — its layout differs \
                 from the one this binder was compiled against",
                self.positions.len()
            )));
        }
        Ok(())
    }

    /// Bind one record into `out`, in bind order.
    ///
    /// For a caller that wants random access to the bound values.
    /// `out` borrows the record, so it is scoped to it — see
    /// [`Self::bind_each`] for the loop form.
    pub fn bind<'a>(&self, record: &'a [u8], out: &mut Vec<Field<'a>>) -> Result<()> {
        out.clear();
        // One walk, picking out the wanted positions. The positions are
        // sorted for the walk and restored to parameter order after, so
        // a template may name fields in any order without costing a
        // second pass.
        let mut found: Vec<Option<Field<'a>>> = vec![None; self.positions.len()];
        for field in scan::fields(record).map_err(|e| BindError::Record(e.to_string()))? {
            let field = field.map_err(|e| BindError::Record(e.to_string()))?;
            for (slot, want) in self.positions.iter().enumerate() {
                if *want == field.index {
                    found[slot] = Some(field);
                }
            }
        }
        for (slot, f) in found.into_iter().enumerate() {
            out.push(f.ok_or_else(|| BindError::NoSuchField {
                field: self.parameters[slot].clone(),
                available: Vec::new(),
            })?);
        }
        Ok(())
    }
}

/// Slab namespace enumerating the op-template forms a facet offers.
///
/// Absent from every dataset written so far, and absent means one
/// implicit form rather than none.
pub const FORMS_NAMESPACE: &str = "forms";

/// One op-template form a facet offers.
///
/// Open by construction: unknown keys are kept in `extra` rather than
/// rejected. A writer recording a form this build does not implement is
/// recording, not misbehaving.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Form {
    /// The form's name, as selected.
    pub name: String,
    /// Which dialect of record this form is for — `metadata` or
    /// `predicate`. Advisory: the record's leader byte remains the
    /// authority on what a record is.
    #[serde(default)]
    pub kind: Option<String>,
    /// The record encoding this form consumes, e.g. `mnode:v1`.
    #[serde(default)]
    pub wire_format: Option<String>,
    /// What operation the bound record becomes, e.g. `insert`.
    #[serde(default)]
    pub operation: Option<String>,
    /// Fields this form binds, in bind order. Absent means all of them,
    /// in the facet's own order.
    #[serde(default)]
    pub fields: Option<Vec<String>>,
    /// Parameter renames, keyed by field name.
    #[serde(default)]
    pub parameters: HashMap<String, String>,
    /// Anything this build does not recognise, preserved.
    #[serde(flatten)]
    pub extra: HashMap<String, serde_json::Value>,
}

impl Form {
    /// The name an unnamed, implicit form goes by.
    pub const IMPLICIT: &'static str = "default";

    /// The form a facet with no `forms` namespace offers: every field,
    /// under its own name.
    pub fn implicit() -> Self {
        Form {
            name: Self::IMPLICIT.to_string(),
            kind: None,
            wire_format: None,
            operation: None,
            fields: None,
            parameters: HashMap::new(),
            extra: HashMap::new(),
        }
    }

    /// Compile this form against a layout.
    pub fn binder(&self, layout: &Layout) -> Result<Binder> {
        let binder = match &self.fields {
            None => Binder::all(layout),
            Some(names) => {
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                Binder::select(layout, &refs)?
            }
        };
        Ok(binder.with_overrides(&self.parameters))
    }
}

/// The forms a facet offers.
///
/// Read from the `forms` namespace when a facet has one. A facet
/// without it offers exactly one form — the implicit one its records
/// already have — which is every dataset in existence and must keep
/// working unchanged. Absence is not an empty set.
pub fn forms_of(facet: &RecordFacet) -> Result<Vec<Form>> {
    let ns = facet.namespace(FORMS_NAMESPACE);
    let count = ns.count()?;
    if count == 0 {
        return Ok(vec![Form::implicit()]);
    }
    let mut out = Vec::with_capacity(count as usize);
    for o in 0..count {
        let bytes = ns.record_bytes(o)?;
        // A form record this build cannot parse is skipped rather than
        // failing the facet: the forms it *can* read are still usable,
        // and refusing all of them over one would make a facet
        // unreadable for describing a capability it also has.
        match serde_json::from_slice::<Form>(&bytes) {
            Ok(form) => out.push(form),
            Err(e) => log::warn!(
                "facet '{}': form record {o} not understood, skipping: {e}",
                facet.name()
            ),
        }
    }
    if out.is_empty() {
        out.push(Form::implicit());
    }
    Ok(out)
}

/// Select a form by name.
///
/// A name this facet does not offer is refused naming what it does —
/// the same rule as a wrong-door reader error, for the same reason.
pub fn form_by_name(facet: &RecordFacet, name: &str) -> Result<Form> {
    let forms = forms_of(facet)?;
    forms
        .iter()
        .find(|f| f.name == name)
        .cloned()
        .ok_or_else(|| BindError::NoSuchForm {
            form: name.to_string(),
            available: forms
                .iter()
                .map(|f| f.name.clone())
                .filter(|n| n != Form::IMPLICIT)
                .collect(),
        })
}

// ---------------------------------------------------------------------------
// Predicate binding
// ---------------------------------------------------------------------------

use crate::formats::anode::{self, ANode};
use crate::formats::pnode::shape::Shape;
use crate::formats::pnode::template::PredicateTemplate;
use crate::formats::pnode::{Comparand, OpType};

/// One condition of a predicate, prepared.
///
/// The statement fragment is `field op ?`; only the comparands move per
/// record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Condition {
    /// The metadata field this condition constrains.
    pub field: String,
    /// What to call the parameter. The field's name unless a runtime
    /// overrode it.
    pub parameter: String,
    /// The comparison.
    pub op: OpType,
    /// What the parameter binds as.
    ///
    /// **From the field's tag, not the comparand's variant.** `MValue`
    /// has many kinds and `Comparand` has six, so a predicate over a
    /// `DateTime` field carries an `Int` comparand — typing the
    /// parameter from that would collapse every temporal and UUID
    /// column to a bigint or a string.
    pub bind_type: BindType,
    /// How many comparands this condition carries. One for the
    /// scalar operators; a membership set for `In`.
    pub arity: usize,
}

/// A compiled predicate template: the form of a filter, prepared once.
///
/// Compiled against **two** things — a [`PredicateTemplate`], which
/// supplies the fields and operators, and the metadata layout, which
/// supplies the types. Neither alone is enough: a predicate knows what
/// it constrains and not what type that field is.
///
/// The conditions are in **canonical order** (see
/// [`shape`](crate::formats::pnode::shape)), and
/// [`bind_each`](Self::bind_each) hands a predicate's comparands over
/// in that order, however the predicate wrote its conditions. So one
/// binder serves every predicate of a form — which is what a
/// [`FormCensus`](crate::predicate_forms::FormCensus) groups them by.
#[derive(Debug, Clone)]
pub struct PredicateBinder {
    conditions: Vec<Condition>,
    /// The shape every bound record must have.
    shape: Shape,
}

impl PredicateBinder {
    /// Compile a predicate template.
    ///
    /// Only a flat conjunction compiles: a nested or disjunctive
    /// predicate has no flat parameter list, and pretending otherwise
    /// would bind values into the wrong conditions. Such a template is
    /// refused by name rather than partially flattened. A pinned slot
    /// is a parameter like an open one: the template supplies the
    /// structure, and every predicate bound supplies its own values.
    pub fn compile(template: &PredicateTemplate, layout: &Layout) -> Result<Self> {
        let sample = template
            .fill(&mut |_, _| Ok::<_, std::convert::Infallible>(Comparand::Null))
            .unwrap_or_else(|never| match never {});
        let shape = Shape::of(&sample)
            .map_err(|e| {
                BindError::Record(format!(
                    "this predicate has no parameter list — {e} — so bind its conditions \
                     individually, or use a template that is a flat conjunction"
                ))
            })?
            .shape;
        let mut conditions = Vec::with_capacity(shape.conditions().len());
        for c in shape.conditions() {
            let position = layout.position_of(&c.field).ok_or_else(|| BindError::NoSuchField {
                field: c.field.clone(),
                available: layout.names().to_vec(),
            })?;
            conditions.push(Condition {
                parameter: c.field.clone(),
                field: c.field.clone(),
                op: c.op,
                // The field's type, not the comparand's.
                bind_type: layout.types()[position].clone(),
                arity: c.arity,
            });
        }
        Ok(PredicateBinder { conditions, shape })
    }

    /// Rename parameters for substitution, as the metadata binder does.
    pub fn with_overrides(mut self, overrides: &HashMap<String, String>) -> Self {
        for c in &mut self.conditions {
            if let Some(to) = overrides.get(c.field.as_str()) {
                c.parameter = to.clone();
            }
        }
        self
    }

    /// The conditions, in canonical order. Read once, to build the
    /// filter.
    pub fn conditions(&self) -> &[Condition] {
        &self.conditions
    }

    /// The template this binder binds: its conditions in canonical
    /// order, every comparand an open slot. What the filter's text is
    /// rendered from.
    pub fn template(&self) -> PredicateTemplate {
        self.shape.template()
    }

    /// Bind one predicate record, handing each condition's comparands
    /// to `f` in condition order.
    ///
    /// The record is checked against the compiled shape first: a
    /// predicate of a different shape would otherwise bind values into
    /// conditions they do not belong to, which no downstream check
    /// would catch.
    pub fn bind_each<F>(&self, record: &[u8], mut f: F) -> Result<()>
    where
        F: FnMut(&Condition, &[Comparand]),
    {
        let node = anode::decode(record).map_err(BindError::Record)?;
        // The leader byte is the authority on what a record is; a
        // template cannot make an MNode into a predicate.
        let ANode::PNode(pnode) = node else {
            return Err(BindError::Record(
                "this record is not a predicate — its dialect byte says MNode, \
                 and a form does not override what a record is"
                    .to_string(),
            ));
        };
        let shaped = Shape::of(&pnode).map_err(|e| BindError::Record(e.to_string()))?;
        if shaped.shape != self.shape {
            return Err(BindError::Record(format!(
                "this predicate's shape ({}) differs from the one this binder was \
                 compiled against ({}); its values would bind to the wrong conditions",
                shaped.shape.key(),
                self.shape.key()
            )));
        }
        for (condition, comparands) in self.conditions.iter().zip(&shaped.comparands) {
            f(condition, comparands);
        }
        Ok(())
    }
}
