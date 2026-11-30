# The predicated fixture

A small predicated dataset for tests: 190 base vectors, 10 queries, a
metadata record per base vector, a layout facet, predicate sets with
their admitted rows, and unfiltered, prefiltered and postfiltered
ground truths at depth 5.

It is embedded in the `vectordata` crate under its `fixtures` feature
and written out by `vectordata::fixtures::predicated(dir)`; that
module's documentation describes the profiles.

Nothing here is edited by hand. The files are copied from the dataset
the pipeline's end-to-end test builds and verifies. To regenerate,
from the repository root:

```
VEKS_REGENERATE_FIXTURE=1 cargo test -p veks --test e2e_topic_predicates
```

then run `cargo test -p vectordata --test fixtures`, which holds the
copy to the properties its consumers rely on. `FILES` lists what was
copied; if it changes, update the list in
`crates/vectordata/src/fixtures.rs` to match.
