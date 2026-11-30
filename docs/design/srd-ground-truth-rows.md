# SRD — Ground-truth rows, coverage, and admitted rows

**Status:** implemented
**Scope:** `vectordata::ground_truth` (`GroundTruth`, `Coverage`,
`AdmittedRows`, `OrdinalSet`, `live_depth`), `vectordata::verify`
(V5, V6, V10), `veks check --exhaustive`, `compute prefiltered-knn`.

**Depends on** [srd-loose-files-overlays-integrity.md](srd-loose-files-overlays-integrity.md)
§5.1 (the verifier, V1 to V9).

**Requested by** nmbrs SRD-115 (predicated vector search), §7 V-5 and
V-7 to V-9 and V-11, under its rulings D-7 (a consumer makes no
normative calculation about a dataset) and D-11 (what publishing
guarantees is verified where datasets are published, and not asserted
again on the read path).

## 1. Problem

A ground-truth facet is a file of fixed-width rows. A row has as many
slots as the facet is wide, and names fewer neighbors than that when
fewer exist: a predicate that admits three rows has three nearest
neighbors at any depth. The slots left over hold `-1`.

Before this, what a `-1` meant was written down in three places that
did not agree:

- the three writers each padded the tail of a row with `-1`;
- the verifier admitted `-1` in a filtered truth and **refused** it in
  the unfiltered one, which the unfiltered writer also pads;
- every consumer that scored against a truth decided for itself which
  entries were neighbors.

And the admitted rows a filtered truth is computed from
(`metadata_results`) had no reader that said what they are: a consumer
checking that a returned row is one the predicate admits carried its
own assumption about their order.

## 2. The definition

**GT-1.** One definition, for the unfiltered truth and both filtered
truths:

> A row's **live neighbors** are its entries before the first negative
> entry, in rank order. Every entry from there to the end of the row is
> exactly `-1`. Each live neighbor is a position in the profile's base
> vectors — at least zero and less than the base count — and none
> appears twice.

**GT-2.** A row's **live depth** is the number of its live neighbors.
For the prefiltered truth it equals the lesser of the row's width and
the number of rows its predicate admits; that is how many rows a
correct filtered search returns.

**GT-3.** The on-disk form does not change. Fixed-width rows are what
make a row one mapped slice, every published dataset has them, and so
does the Java reader. A sentinel declared per facet would be a second
place for a fact that has one value.

**GT-4.** A facet stored at an unsigned type cannot hold a sentinel;
every entry of it is a neighbor.

**GT-5.** Paired distances pad where their indices do: `+∞` at a
padded slot, and at no other.

## 3. Verified where published, relied on where read

**GT-6.** That a dataset's rows meet the definition is established
**once**, by verification, and **not again on the read path**.
`GroundTruth::neighbors` returns the entries before the first negative
one; finding it is the read itself. It checks nothing else. A reader
is what a measurement runs through, and re-checking a published
guarantee per row spends the measurement's time re-establishing it.

**GT-7.** The first cut made a malformed row an error from the read
call. That put the check in the wrong place twice over: on the
measured path, and after the dataset had already been published. The
check is `live_depth`, public, and the verifier runs it on every row.

## 4. Readers

**GT-8.** `GroundTruth::open(view, kind)` gives `neighbors(query)`,
`neighbors_into(query, &mut buf)`, `depth(query)`, `width()` and
`queries()` for a kind (`Unfiltered`, `Prefiltered`, `Postfiltered`).
Opening reads the facet's header.

**GT-9.** `coverage(k)` reports, for a depth no greater than the
width: rows with at least `k` neighbors (**full**), rows with none
(**empty**), and the **ceiling** — live neighbors within the first `k`
of every row, over rows times `k` — which is the recall a perfect
search scores when every row is scored out of `k`. One pass over the
facet, with progress. The threshold a caller holds the ceiling to is
the caller's policy; the number is the dataset's.

**GT-10.** `AdmittedRows::open(view)` reads `metadata_results` in each
form it is stored in — a slab of packed 32-bit positions, a
variable-length integer vector file, a fixed-width one — and
`get(query)` returns an **`OrdinalSet`**.

**GT-11.** An `OrdinalSet` has **no lifetime**: `Clone + Send + Sync +
'static`, one record behind its shared owner (`SharedBytes`, the
mapping itself when the facet is mapped). A caller reads it before
issuing a query and consults it when the results return, on any
thread. `contains`, `len`, `is_empty`, `get`, `iter`, and a `Debug`
that prints the positions.

**GT-12.** Making a set **does not read the record**, and `contains`
is a binary search that relies on the positions being strictly
ascending. That order is a publishing guarantee: the evaluator that
writes these records refuses to write one out of order. On the
reference dataset the facet is 57 GB at its largest sized profile —
5.7 MB a query on average, about 160 MB for a predicate admitting a
tenth of the base — so a pass over the record per query would dominate
whatever was being measured.

**GT-13.** `count_at(query)` is the admitted count from the record's
extent, reading none of it.

## 5. One numbering, from zero

**GT-14.** Every position in these facets counts from the first base
vector of the profile.

**GT-15.** The pipeline writes the unfiltered and prefiltered truths
as positions within the base *window*, and the admitted rows as
positions in the metadata *facet*; the postfiltered writer compares
the two directly. They are one numbering exactly when the window
starts at zero, which is every profile the pipeline lays out (a sized
profile is a prefix). Past zero the prefiltered rows are
window-relative, the admitted rows are not, and the postfiltered rows
are computed across the two.

**GT-16.** That case is **refused, not supported**. No dataset needs a
predicated profile over a window that starts mid-file, and supporting
one means renumbering the admitted rows per profile, which the
evaluation's shared, range-independent cache is built not to do.

- `compute prefiltered-knn` refuses a base window that starts past
  zero.
- `GroundTruth::open` (filtered kinds) and `AdmittedRows::open` refuse
  such a profile (`Error::IncoherentFacet`), once, on open.
- V10 reports it for each filtered facet the profile declares.

The unfiltered truth depends on no predicate and is read on any
window.

## 6. Verification

**GT-17. V5** holds every row of all three truths to GT-1, and reports
the first row that fails it by row and position. The unfiltered truth
is no longer refused its padding.

**GT-18. V6** holds each distance to GT-5, read row for row beside the
indices.

**GT-19. V10** holds the filtered truths to the admitted rows:

| Relation | Read |
|---|---|
| `metadata_results` has one row per query | header |
| prefiltered depth = min(width, admitted count) | the record's extent; every query |
| every prefiltered neighbor is admitted | binary search; checked queries |
| postfiltered row = unfiltered row with what is not admitted removed, in order | binary search; checked queries |
| admitted positions strictly ascending, each a base vector | the whole record; exhaustive only |
| the profile's base starts at zero | the declaration |

**GT-20.** V10 is **cheap by default and exhaustive when asked**.
Every query's depth is checked, which reads no admitted row. Membership
is checked for 64 queries spread across the facet
(`FilteredRows::Spread`), or for every query, reading every admitted
row (`FilteredRows::Every`, `veks check --exhaustive`). Reading every
admitted row of a large profile is reading tens of gigabytes; it is
the pass to run before publishing, not on every check.

**GT-21.** V10 runs only when `metadata_results` is here, as V8 does
for the base: verifying never fetches it.

## 7. Acceptance

| # | Case | Expect |
|---|---|---|
| 1 | full, short and empty rows | depth 3, 2, 0 |
| 2 | neighbor after padding; sentinel other than -1; position past the base; neighbor twice | each a defect at its position (`live_depth`) |
| 3 | each truth kind | live neighbors in rank order; padding excluded |
| 4 | a row that breaks the definition, read | its prefix, unchecked; reported by `verify` |
| 5 | unsigned truth | every entry a neighbor |
| 6 | coverage at the width and below it | full, empty, live, ceiling as defined |
| 7 | coverage at depth 0 or past the width | refused |
| 8 | admitted rows as slab, variable and fixed vectors | the same sets |
| 9 | ordinal set past its view, on another thread | still answers |
| 10 | admitted record out of order | opens; reported by exhaustive `verify` |
| 11 | filtered facet over a base window past zero | refused on open; V10 failure; pipeline refusal |
| 12 | prefiltered row too short, too long, holding a non-admitted neighbor | V10, named with row and position |
| 13 | postfiltered row that kept, dropped or reordered | V10, named with row and position |
| 14 | defect in a row the spread does not land on | default passes; exhaustive reports |
| 15 | distance not `+∞` at padding, or `+∞` at a neighbor | V6 |
| 16 | coverage and V10 | report progress |

## 8. Not done here

**Nullability proved independently.** A layout declares which metadata
fields are never null
([srd-record-binding-and-forms.md](srd-record-binding-and-forms.md)
§14). Proving it means reading every record of the content facet —
195 GB for the reference dataset. It is true by construction for
converted data and is not checked by any pass today.
