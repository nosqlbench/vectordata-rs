# generate metadata-layout

Derive the field layout of a metadata slab — every field's name and
type, in record order — and write it as the standalone slab that backs
a profile's `metadata_layout` facet.

A consumer that binds metadata records to statement parameters reads
the layout to learn each field's type before the first record. Without
one it can only look at the first record, where a field that happens
to be null has no type and a list that happens to be empty has no
element type.

`generate metadata` writes the layout of what it synthesizes through
its own `layout-output` option. This command is for metadata that was
converted or imported: the records exist and no layout does.

## Usage (pipeline step)

```yaml
- id: generate-metadata-layout
  run: generate metadata-layout
  after: [convert-metadata]
  source: ${cache}/metadata_all.slab
  output: profiles/base/metadata_layout.slab
```

and in the profile:

```yaml
profiles:
  default:
    metadata_content: profiles/base/metadata_content.slab
    metadata_layout: profiles/base/metadata_layout.slab
```

`veks prepare import` adds both when a metadata source is given.

## Where the layout comes from

The strongest statement of the schema the source slab carries, in this
order:

| Source | What it gives |
|---|---|
| the slab's `layout` namespace | the layout itself, copied byte for byte |
| the slab's `schema` namespace | the column names and types `transform convert` recorded from the source file; a column that is null in every record is still typed |
| the records | scanned from the first until every field has shown a value that settles its type |

Point `source` at the slab `transform convert` wrote when there is
one. `transform extract` and windowed slab rebuilds do not carry
namespaces across, so the reordered `metadata_content.slab` of a
self-search dataset has only its records to offer.

A scan stops at the record that settles the last open field, so it is
usually a handful of records. A field that is null in every record, or
a container that is empty in every record, is never settled: the scan
reads the whole slab, reports progress as it goes, and the result names
how many fields were left without an established type.

The derived layout is checked against the source's first record before
anything is written: the same field names in the same order, and no
value of a type its field does not have. Records that do not share one
layout are refused naming the first record that differs.

## Options

| Option | Required | Description |
|--------|----------|-------------|
| `--source` | yes | Metadata slab (MNode records) to derive the layout of |
| `--output` | yes | Standalone slab to receive the layout |

## Reading it

```rust
use vectordata::binding::{Layout, LayoutSource};

let layout = Layout::resolve(&*view)?;
assert_eq!(layout.source(), LayoutSource::LayoutFacet);
for (name, ty) in layout.names().iter().zip(layout.types()) {
    println!("{name}: {ty:?}");
}
```

See [record binding](../../design/srd-record-binding-and-forms.md) §13.
