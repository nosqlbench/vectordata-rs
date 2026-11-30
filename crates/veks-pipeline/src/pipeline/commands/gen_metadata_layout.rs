// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! `generate metadata-layout` — write the layout of a metadata slab as
//! the standalone slab that backs the `metadata_layout` facet.
//!
//! A layout is one record: every field of the metadata records, in
//! order, at its type's default value — a record's
//! [`fingerprint`](vectordata::formats::mnode::MNode::fingerprint). A consumer binding records to
//! statement parameters reads it to learn every field's type before
//! the first record, including the fields the first record happens to
//! hold as null.
//!
//! `generate metadata` writes its own layout as it synthesizes. This
//! command is for metadata that came from somewhere else — converted
//! from a source file, then reordered or sliced — where the records
//! exist and no layout does. It reads the strongest statement of the
//! schema the source slab carries:
//!
//! 1. its `layout` namespace, copied as it is;
//! 2. its `schema` namespace, the column names and types a converter
//!    recorded from the source file;
//! 3. the records themselves, scanned until every field has shown a
//!    value that settles its type.
//!
//! Whichever is used, the result is checked against the source's first
//! record before it is written.

use std::path::{Path, PathBuf};
use std::time::Instant;

use slabtastic::SlabReader;
use vectordata::binding::{Layout, LayoutSource};
use vectordata::dataset::layout::LAYOUT_NAMESPACE;
use vectordata::formats::mnode::{MNode, MValue, TypeTag};
use vectordata::metadata_schema::{MetadataSchema, SCHEMA_KIND_METADATA, SCHEMA_NAMESPACE, sidecar_kind};

use crate::pipeline::command::{
    ArtifactManifest, CommandDoc, CommandOp, CommandResult, OptionDesc, OptionRole, Options,
    Status, StreamContext, render_options_table,
};

/// Pipeline command: derive a metadata slab's layout and write it as a standalone slab.
pub struct GenerateMetadataLayoutOp;

/// Creates a boxed [`GenerateMetadataLayoutOp`]; registered as the `generate metadata-layout` command.
pub fn factory() -> Box<dyn CommandOp> {
    Box::new(GenerateMetadataLayoutOp)
}

fn error_result(msg: impl Into<String>, start: Instant) -> CommandResult {
    CommandResult {
        status: Status::Error,
        message: msg.into(),
        produced: vec![],
        elapsed: start.elapsed(),
    }
}

fn resolve_path(s: &str, workspace: &Path) -> PathBuf {
    let p = Path::new(s);
    if p.is_absolute() { p.to_path_buf() } else { workspace.join(p) }
}

/// Where a derived layout came from, for the log line and the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Derivation {
    /// The source's `layout` namespace, copied.
    LayoutNamespace,
    /// The source's `schema` namespace.
    SchemaNamespace,
    /// The source's records, scanned; `scanned` of them were read.
    Records {
        /// How many records were read before every field was settled,
        /// or the whole slab when some never were.
        scanned: u64,
    },
}

impl Derivation {
    fn describe(self) -> String {
        match self {
            Derivation::LayoutNamespace => "the source's layout namespace".into(),
            Derivation::SchemaNamespace => "the source's schema namespace".into(),
            Derivation::Records { scanned } => format!("{scanned} scanned record(s)"),
        }
    }
}

/// The one record of `namespace` in the slab at `path`, when the slab
/// has that namespace and it holds a record.
fn namespace_record(path: &Path, namespace: &str) -> Option<Vec<u8>> {
    SlabReader::open_namespace(path, Some(namespace)).ok()?.get(0).ok()
}

/// The layout record a `schema` namespace states: every field at the
/// default value of its named type.
fn layout_from_schema(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let kind = sidecar_kind(bytes)?;
    if kind != SCHEMA_KIND_METADATA {
        return Err(format!(
            "the source's schema namespace describes a {kind} slab, not metadata records"
        ));
    }
    let schema = MetadataSchema::from_json_bytes(bytes)?;
    let mut layout = MNode::new();
    for field in &schema.fields {
        let tag = TypeTag::from_name(&field.type_name).ok_or_else(|| {
            format!(
                "the source's schema gives field '{}' the type '{}', which is not a record type",
                field.name, field.type_name
            )
        })?;
        layout.insert(field.name.clone(), MValue::default_for(tag));
    }
    Ok(layout.to_bytes())
}

/// Whether a field's fingerprint settles its type: it is not null, and
/// a container is not in its empty, element-type-not-stated form.
fn is_settled(print: &MValue) -> bool {
    match print {
        MValue::Null => false,
        MValue::List(items) | MValue::Set(items) => !items.is_empty(),
        MValue::TypedMap(entries) => !entries.is_empty(),
        MValue::Map(node) => !node.fields.is_empty(),
        // An array states its element tag even when it is empty.
        _ => true,
    }
}
/// Derive a layout by scanning records: each field takes the exemplar
/// of the first value that settles its type. Stops as soon as every
/// field is settled; a field no record settles keeps what the first
/// record showed.
///
/// Every scanned record must have the first record's field names in
/// the first record's order — the property a layout exists to state —
/// and one that does not is an error naming the record.
fn layout_from_records(
    reader: &SlabReader,
    total: u64,
    progress: &veks_core::ui::ProgressHandle,
) -> Result<(Vec<u8>, u64), String> {
    let mut layout = MNode::new();
    let mut scanned = 0u64;
    for ordinal in 0..total {
        let record = reader
            .get(ordinal as i64)
            .map_err(|e| format!("read record {ordinal}: {e}"))?;
        let print = MNode::from_bytes(&record)
            .map_err(|e| format!("record {ordinal}: {e}"))?
            .fingerprint();
        if ordinal == 0 {
            layout = print;
        } else {
            if print.fields.len() != layout.fields.len() {
                return Err(format!(
                    "record {ordinal} has {} fields where record 0 has {}; \
                     metadata records must share one layout",
                    print.fields.len(),
                    layout.fields.len()
                ));
            }
            for (position, ((name, value), (expected, slot))) in
                print.fields.into_iter().zip(layout.fields.iter_mut()).enumerate()
            {
                if name != *expected {
                    return Err(format!(
                        "record {ordinal} has field '{name}' at position {position} where record 0 has \
                         '{expected}'; metadata records must share one layout"
                    ));
                }
                // A settling value replaces what is there; so does the
                // first non-null value, which at least names the kind.
                if !is_settled(slot) && (is_settled(&value) || *slot == MValue::Null) {
                    *slot = value;
                }
            }
        }
        scanned = ordinal + 1;
        if scanned.is_multiple_of(10_000) {
            progress.set_position(scanned);
        }
        if layout.fields.values().all(is_settled) {
            break;
        }
    }
    Ok((layout.to_bytes(), scanned))
}

/// A derived layout: the exemplar record, where it came from, and the
/// source's schema record when it has one — which is what says which
/// fields are never null, and is published beside the exemplar.
pub(crate) struct Derived {
    pub(crate) exemplar: Vec<u8>,
    pub(crate) derivation: Derivation,
    pub(crate) schema: Option<Vec<u8>>,
}

/// Derive the layout record of the metadata slab at `source` from the
/// strongest statement of its schema it carries, and check it against
/// the slab's first record.
pub(crate) fn derive_layout(
    source: &Path,
    ui: &veks_core::ui::UiHandle,
) -> Result<Derived, String> {
    let reader = SlabReader::open(source).map_err(|e| format!("open {}: {e}", source.display()))?;
    let total = reader.total_records();

    // A metadata schema record, when the source carries one, is
    // published with the layout whichever way the types were derived.
    let schema = namespace_record(source, SCHEMA_NAMESPACE)
        .filter(|record| sidecar_kind(record).is_ok_and(|kind| kind == SCHEMA_KIND_METADATA));
    let (bytes, derivation) = if let Some(layout) = namespace_record(source, LAYOUT_NAMESPACE) {
        (layout, Derivation::LayoutNamespace)
    } else if let Some(schema) = namespace_record(source, SCHEMA_NAMESPACE) {
        (layout_from_schema(&schema)?, Derivation::SchemaNamespace)
    } else {
        if total == 0 {
            return Err(format!(
                "{} holds no records and carries no layout or schema namespace; there is nothing to derive a layout from",
                source.display()
            ));
        }
        let progress = ui.bar_with_unit(total, "scanning for field types", "records");
        let derived = layout_from_records(&reader, total, &progress);
        progress.finish();
        let (bytes, scanned) = derived?;
        (bytes, Derivation::Records { scanned })
    };

    // The layout must describe the records it is published beside.
    let source_kind = match derivation {
        Derivation::LayoutNamespace => LayoutSource::LayoutNamespace,
        Derivation::SchemaNamespace => LayoutSource::SchemaNamespace,
        Derivation::Records { .. } => LayoutSource::FirstRecord,
    };
    let layout = Layout::from_exemplar(&bytes, source_kind).map_err(|e| format!("derived layout: {e}"))?;
    if total > 0 {
        let first = reader.get(0).map_err(|e| format!("read record 0: {e}"))?;
        layout.check_record(&first).map_err(|e| e.to_string())?;
    }
    Ok(Derived { exemplar: bytes, derivation, schema })
}

impl CommandOp for GenerateMetadataLayoutOp {
    fn command_path(&self) -> &str {
        "generate metadata-layout"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_GENERATE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag {
        &crate::pipeline::command::LVL_PRIMARY
    }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Write the field layout of a metadata slab as the standalone metadata_layout slab".into(),
            body: format!(
                r#"# generate metadata-layout

Derive the layout of a metadata slab — every field's name and type, in
record order — and write it as a standalone slab holding one record.
That slab backs a profile's `metadata_layout` facet, which a consumer
binding records to statement parameters reads to learn each field's
type before the first record, including fields the first record holds
as null.

The layout is taken from the strongest statement of the schema the
source carries:

1. the source's `layout` namespace, copied unchanged;
2. the source's `schema` namespace — the column names and types
   `transform convert` records from a source file;
3. the records themselves, scanned from the first until every field
   has shown a value that settles its type. A field that is null in
   every record stays null, and a container that is empty in every
   record stays without an element type.

Point `source` at the slab that still carries a `schema` namespace —
the output of `transform convert` — when there is one: `transform
extract` and windowed slab rebuilds do not carry namespaces across, and
a layout scanned from records cannot type a column that is always null.

The derived layout is checked against the source's first record before
it is written: the same field names in the same order, and no value of
a type its field does not have.

When the source carries a `schema` namespace, that record is written
to the output's `schema` namespace as well. It is what declares which
fields are never null, which a consumer reads through
`Layout::nullability`. A layout scanned from records says nothing on
that, and the command says so.

`generate metadata` writes the layout of what it synthesizes through
its own `layout-output` option; this command is for metadata that was
converted or imported.

## Options

{}
"#,
                render_options_table(&options)
            ),
        }
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();
        let source = match options.require("source") {
            Ok(s) => resolve_path(s, &ctx.workspace),
            Err(e) => return error_result(e, start),
        };
        let output = match options.require("output") {
            Ok(s) => resolve_path(s, &ctx.workspace),
            Err(e) => return error_result(e, start),
        };

        let Derived { exemplar: bytes, derivation, schema } = match derive_layout(&source, &ctx.ui) {
            Ok(d) => d,
            Err(e) => return error_result(e, start),
        };
        let layout = match Layout::from_exemplar(&bytes, LayoutSource::LayoutFacet) {
            Ok(l) => l,
            Err(e) => return error_result(format!("derived layout: {e}"), start),
        };
        let unproven: Vec<String> = layout
            .names()
            .iter()
            .zip(layout.types())
            .filter(|(_, t)| t.is_underdetermined() || **t == vectordata::binding::BindType::Null)
            .map(|(n, _)| n.clone())
            .collect();

        if let Some(parent) = output.parent()
            && !parent.exists()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let config = match slabtastic::WriterConfig::new(512, 4096, u32::MAX, false) {
            Ok(c) => c,
            Err(e) => return error_result(format!("layout slab config: {e}"), start),
        };
        let mut writer = match slabtastic::SlabWriter::new(&output, config) {
            Ok(w) => w,
            Err(e) => return error_result(format!("create {}: {e}", output.display()), start),
        };
        if let Err(e) = writer.add_record(&bytes) {
            return error_result(format!("write layout record: {e}"), start);
        }
        // The source's schema record beside the exemplar: the exemplar
        // types the fields, and the schema says which are never null.
        if let Some(schema) = &schema {
            if let Err(e) = writer.start_namespace(SCHEMA_NAMESPACE) {
                return error_result(format!("open schema namespace: {e}"), start);
            }
            if let Err(e) = writer.add_record(schema) {
                return error_result(format!("write schema record: {e}"), start);
            }
        }
        if let Err(e) = writer.finish() {
            return error_result(format!("finalize {}: {e}", output.display()), start);
        }

        ctx.ui.log(&format!(
            "  metadata layout: {} fields from {}, written to {}",
            layout.names().len(),
            derivation.describe(),
            output.display()
        ));
        let never_null: std::collections::HashMap<String, bool> = schema
            .as_deref()
            .and_then(|record| MetadataSchema::from_json_bytes(record).ok())
            .map(|s| s.fields.into_iter().map(|f| (f.name, !f.nullable)).collect())
            .unwrap_or_default();
        for (name, ty) in layout.names().iter().zip(layout.types()) {
            let nullable = match never_null.get(name) {
                Some(true) => ", never null",
                Some(false) => ", nullable",
                None => "",
            };
            ctx.ui.log(&format!("    {name}: {ty:?}{nullable}"));
        }
        if schema.is_none() {
            ctx.ui.log(
                "  the source carries no schema record, so the layout does not say which fields are never null",
            );
        }
        if !unproven.is_empty() {
            ctx.ui.log(&format!(
                "  WARNING: no type could be established for: {} — a field that is null, or a \
                 container that is empty, in every record read",
                unproven.join(", ")
            ));
        }

        CommandResult {
            status: Status::Ok,
            message: format!(
                "{} fields from {}{}",
                layout.names().len(),
                derivation.describe(),
                if unproven.is_empty() {
                    String::new()
                } else {
                    format!("; {} without an established type", unproven.len())
                }
            ),
            produced: vec![output],
            elapsed: start.elapsed(),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "source".into(),
                type_name: "Path".into(),
                required: true,
                default: None,
                description: "Metadata slab (MNode records) to derive the layout of".into(),
                extended_description: Some(
                    "Its `layout` namespace is used when it has one, then its `schema` \
                     namespace, then its records. Prefer the slab `transform convert` \
                     wrote, which carries the source file's schema."
                        .into(),
                ),
                role: OptionRole::Input,
            },
            OptionDesc {
                name: "output".into(),
                type_name: "Path".into(),
                required: true,
                default: None,
                description: "Standalone slab to receive the layout, backing the `metadata_layout` facet".into(),
                extended_description: None,
                role: OptionRole::Output,
            },
        ]
    }

    fn project_artifacts(&self, step_id: &str, options: &Options) -> ArtifactManifest {
        crate::pipeline::command::manifest_from_keys(
            step_id,
            self.command_path(),
            options,
            &["source"],
            &["output"],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::progress::ProgressLog;
    use indexmap::IndexMap;
    use vectordata::binding::BindType;
    use vectordata::formats::mnode::{MNode, MValue};
    use vectordata::metadata_schema::SchemaField;

    fn make_ctx(workspace: &Path, sink: std::sync::Arc<veks_core::ui::TestSink>) -> StreamContext {
        StreamContext {
            attributes: Vec::new(),
            dataset_name: String::new(),
            profile: String::new(),
            profile_names: vec![],
            workspace: workspace.to_path_buf(),
            cache: workspace.join(".cache"),
            defaults: IndexMap::new(),
            dry_run: false,
            progress: ProgressLog::new(),
            threads: 1,
            step_id: String::new(),
            governor: crate::pipeline::resource::ResourceGovernor::default_governor(),
            ui: veks_core::ui::UiHandle::new(sink),
            status_interval: std::time::Duration::from_secs(1),
            estimated_total_steps: 0,
            provenance_selector: crate::pipeline::provenance::ProvenanceFlags::STRICT,
        }
    }

    fn slab(path: &Path, records: &[MNode], namespaces: &[(&str, Vec<u8>)]) {
        let cfg = slabtastic::WriterConfig::new(512, 4096, u32::MAX, false).unwrap();
        let mut w = slabtastic::SlabWriter::new(path, cfg).unwrap();
        for r in records {
            w.add_record(&r.to_bytes()).unwrap();
        }
        for (name, record) in namespaces {
            w.start_namespace(name).unwrap();
            w.add_record(record).unwrap();
        }
        w.finish().unwrap();
    }

    fn record(id: i64, note: Option<&str>, tags: &[&str]) -> MNode {
        let mut n = MNode::new();
        n.insert("id".into(), MValue::Int(id));
        n.insert("note".into(), note.map(|s| MValue::Text(s.into())).unwrap_or(MValue::Null));
        n.insert("tags".into(), MValue::List(tags.iter().map(|t| MValue::Text((*t).into())).collect()));
        n
    }

    /// Run the command and read back the layout it wrote.
    fn run(dir: &Path, source: &Path) -> (CommandResult, Option<Layout>) {
        let out = dir.join("metadata_layout.slab");
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("output", out.to_string_lossy().to_string());
        let mut ctx = make_ctx(dir, std::sync::Arc::new(veks_core::ui::TestSink::new()));
        let result = GenerateMetadataLayoutOp.execute(&opts, &mut ctx);
        let layout = (result.status == Status::Ok).then(|| {
            let bytes = SlabReader::open(&out).unwrap().get(0).unwrap();
            Layout::from_exemplar(&bytes, LayoutSource::LayoutFacet).unwrap()
        });
        (result, layout)
    }

    fn text_list() -> BindType {
        BindType::List(Some(Box::new(BindType::Text)))
    }

    /// **Scanning types what the first record cannot**: a field null
    /// in record 0 and a list empty there are settled by later
    /// records, and the scan stops at the record that settles the last.
    #[test]
    fn scanning_settles_fields_the_first_record_leaves_open() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        let mut records = vec![record(1, None, &[]), record(2, None, &["a"]), record(3, Some("n"), &[])];
        records.extend((4..200).map(|i| record(i, Some("later"), &["x", "y"])));
        slab(&source, &records, &[]);

        let (result, layout) = run(tmp.path(), &source);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        let layout = layout.unwrap();
        assert_eq!(layout.names(), ["id", "note", "tags"]);
        assert_eq!(layout.types(), [BindType::Int64, BindType::Text, text_list()]);
        assert!(result.message.contains("3 scanned record(s)"), "stops when settled: {}", result.message);
    }

    /// A field no record settles keeps what it showed, and the result
    /// says how many fields that is rather than passing silently.
    #[test]
    fn a_field_no_record_settles_is_reported() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        slab(&source, &(0..50).map(|i| record(i, None, &[])).collect::<Vec<_>>(), &[]);
        let (result, layout) = run(tmp.path(), &source);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        assert_eq!(layout.unwrap().types(), [BindType::Int64, BindType::Null, BindType::List(None)]);
        assert!(result.message.contains("50 scanned record(s)"), "{}", result.message);
        assert!(result.message.contains("2 without an established type"), "{}", result.message);
    }

    /// **The schema namespace outranks the records**: a column that is
    /// null in every record is still typed, because the converter
    /// recorded what the source file said it was.
    #[test]
    fn the_schema_namespace_types_an_always_null_column() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        let field = |name: &str, ty: TypeTag| SchemaField { name: name.into(), type_name: ty.name().into(), nullable: true };
        let schema = MetadataSchema::new(
            "parquet:/x",
            vec![field("id", TypeTag::Int), field("note", TypeTag::Text), field("tags", TypeTag::List)],
        );
        slab(
            &source,
            &(0..10).map(|i| record(i, None, &[])).collect::<Vec<_>>(),
            &[(SCHEMA_NAMESPACE, schema.to_json_bytes().unwrap())],
        );
        let (result, layout) = run(tmp.path(), &source);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        assert!(result.message.contains("schema namespace"), "{}", result.message);
        assert_eq!(layout.unwrap().types(), [BindType::Int64, BindType::Text, BindType::List(None)]);
        // The schema record travels with the exemplar, byte for byte:
        // it is what declares which fields are never null.
        let carried = SlabReader::open_namespace(tmp.path().join("metadata_layout.slab"), Some(SCHEMA_NAMESPACE))
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(carried, schema.to_json_bytes().unwrap());
    }

    /// A layout scanned from records carries no schema, and so makes no
    /// claim about which fields are never null.
    #[test]
    fn a_scanned_layout_carries_no_schema() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        slab(&source, &[record(1, Some("n"), &["a"])], &[]);
        let (result, _) = run(tmp.path(), &source);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        assert!(SlabReader::open_namespace(tmp.path().join("metadata_layout.slab"), Some(SCHEMA_NAMESPACE)).is_err());
    }

    /// The layout namespace outranks both and is copied byte for byte,
    /// so the standalone slab and the embedded copy stay comparable by
    /// bytes.
    #[test]
    fn the_layout_namespace_is_copied_unchanged() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        let embedded = record(0, Some("n"), &["t"]).fingerprint().to_bytes();
        slab(&source, &[record(1, None, &[])], &[(LAYOUT_NAMESPACE, embedded.clone())]);
        let (result, _) = run(tmp.path(), &source);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        assert!(result.message.contains("layout namespace"), "{}", result.message);
        let written = SlabReader::open(tmp.path().join("metadata_layout.slab")).unwrap().get(0).unwrap();
        assert_eq!(written, embedded);
    }

    /// A schema that does not describe the records is refused naming
    /// the field, and nothing is written.
    #[test]
    fn a_schema_that_disagrees_with_the_records_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        let schema = MetadataSchema::new(
            "parquet:/x",
            vec![SchemaField { name: "id".into(), type_name: "text".into(), nullable: false }],
        );
        let mut n = MNode::new();
        n.insert("id".into(), MValue::Int(1));
        slab(&source, &[n], &[(SCHEMA_NAMESPACE, schema.to_json_bytes().unwrap())]);
        let (result, _) = run(tmp.path(), &source);
        assert_eq!(result.status, Status::Error);
        assert!(result.message.contains("field 'id' is Text in the layout and Int64 in the record"), "{}", result.message);
        assert!(!tmp.path().join("metadata_layout.slab").exists(), "nothing is written on refusal");
    }

    /// Records that do not share a layout are refused naming the first
    /// record that differs.
    #[test]
    fn records_that_do_not_share_a_layout_are_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        let mut odd = MNode::new();
        odd.insert("id".into(), MValue::Int(2));
        odd.insert("other".into(), MValue::Null);
        odd.insert("tags".into(), MValue::List(vec![]));
        slab(&source, &[record(1, None, &[]), odd], &[]);
        let (result, _) = run(tmp.path(), &source);
        assert_eq!(result.status, Status::Error);
        assert!(result.message.contains("record 1 has field 'other' at position 1 where record 0 has 'note'"), "{}", result.message);
    }

    /// An empty slab with nothing declared has no layout to derive.
    #[test]
    fn an_empty_slab_with_no_schema_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        slab(&source, &[], &[]);
        let (result, _) = run(tmp.path(), &source);
        assert_eq!(result.status, Status::Error);
        assert!(result.message.contains("nothing to derive a layout from"), "{}", result.message);
    }

    /// **A long scan reports progress.** With a column no record
    /// settles the scan reads every record, and the bar advances as it
    /// goes rather than only at the end.
    #[test]
    fn a_full_scan_reports_progress() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("m.slab");
        slab(&source, &(0..25_000).map(|i| record(i, None, &[])).collect::<Vec<_>>(), &[]);
        let sink = std::sync::Arc::new(veks_core::ui::TestSink::new());
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("output", tmp.path().join("l.slab").to_string_lossy().to_string());
        let mut ctx = make_ctx(tmp.path(), sink.clone());
        let result = GenerateMetadataLayoutOp.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        let events = format!("{:?}", sink.events());
        assert!(events.contains("scanning for field types"), "{events}");
        assert!(events.contains("10000") && events.contains("20000"), "the bar advances during the scan: {events}");
    }
}
