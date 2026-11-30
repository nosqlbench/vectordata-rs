# SRD — Data descriptors and the descriptor-driven IO layer

**Status:** design sketch for review, 2026-11-12. Nothing here is
implemented. The grammar in §5 is a proposal; §12 lists the choices that
are the reviewer's.
**Scope:** a canonical descriptor string for vector data at rest and in
memory, the algebraic type behind it, the stage vocabulary (packing,
conditioning, space maps, quantizers, layouts), parameter tensors, metric
transport, and the `veks-datatypes` / `veks-io` surface that opens data
through a descriptor.
**Builds on** `srd-element-access.md` (the element model, the
"lossless or refused" conversion rule, the `quant_*` facets — all of
which become special cases of this), `srd-multifile-facet-shards.md`
(series and windows are orthogonal to the descriptor and unchanged), and
`srd-native-simd-kernels.md` (kernels are selected from descriptors).

---

## 1. Problem

The workspace describes data with a file extension. An extension names a
machine element type and one of three containers, and that is all it can
say. Everything else that determines what the bytes *mean* is either an
untyped attribute or not recorded:

| What needs saying | Where it lives today |
|---|---|
| machine scalar (f32, bf16, u8 …) | extension → `ElementType` (12 variants) |
| logical cell narrower than its carrier (1-bit in u8, int7 in i8, 4-bit nibbles) | nowhere |
| bit order, signed/unsigned carrier for packed bits | nowhere |
| record framing | extension → `Container::{Scalar, Vec, Vvec}`; `VecFormat` for npy/parquet/slab |
| header-prefixed matrix (`u32 n, u32 d`), big-endian, blocked/interleaved layouts | unsupported |
| conditioning (unit length, centred) | `is_normalized` attribute; `normalize` flags on three commands |
| space maps (rotation, projection, truncation, MIPS augmentation) | nowhere; PCA is TUI-only and never persisted |
| quantization | one `quantization` attribute, per-vector affine only; per-dimension/per-block "declared but not specified" (EA-24) |
| parameter tensors (centroids, codebooks, rotations) | `veks-cluster` centroids are never written; no shape convention |
| metric | `DistanceFunction` (declaration), `veks_simd::Metric` (smaller is closer), `knn_segment::Metric` (larger is nearer) — three enums, two sign conventions |

Each new encoding so far has cost a new extension, a new `VecFormat`
variant, a new facet, or a new attribute. That does not scale to the
formats in §3, and it gives a user no single string that says what a
file holds.

## 2. What the layers are

The request names the layers; the design needs them separated precisely,
because the failures in §1 are all one layer being mistaken for another.

| # | Layer | Maps between | Examples |
|---|---|---|---|
| L0 | scalar encoding | bits ↔ one number | IEEE binary16/32/64, bfloat16, two's complement, byte order |
| L1 | cell packing | logical cells ↔ machine carriers | 1024 one-bit cells in 128 `u8`, MSB first; int7 held in `i8`; nibbles |
| L2 | shape | cells ↔ one record | `x768`, rows × 128 (multi-vector), ragged, sparse |
| L3 | layout | records ↔ a byte stream | per-record header, header-free, file header, blocks of 32, columns vs inline fields |
| L4 | value maps | one space ↔ another | normalize, centre, rotate, project, truncate, quantize |
| L5 | geometry | — | which proximity is meaningful, and how it survives each L4 map |

L0–L3 are **representation**: they change bytes, never values. L4 is
**semantics**: it changes values, sometimes irreversibly, and usually
needs parameters. L5 is not a stage; it is a property of a space that
each L4 stage either preserves, weakens, or destroys.

## 3. Survey

Compiled from primary documentation where it could be fetched, from the
fastervector source, and from this workspace. Items marked † were *not*
verified against a primary source in this pass and must be checked
before any stage is specified from them.

**3.1 Scalars in use.** f32 everywhere. f16: pgvector `halfvec`, Milvus,
Qdrant, FAISS `QT_fp16`. bf16: Milvus, Elasticsearch, Vespa, FAISS
`QT_bf16`, safetensors, GGUF, fastervector (in memory). i8: Elasticsearch
`byte`, Milvus, Vespa. u8: Qdrant, FAISS, bvecs. 1-bit: pgvector `bit`,
Elasticsearch `bit`, Milvus `BINARY_VECTOR`. 2-bit and 4-bit appear only
as quantizer codes (FAISS `QT_4bit`, PQ `x4fs`, Elasticsearch `int4`).
DLPack counts **bits**, not bytes, and is the only common standard that
states sub-byte bit order — little bit-endian, the opposite of the
embedding providers.

**3.2 Encodings that ride on a carrier.** sentence-transformers and
Voyage document the same rule: bit = `x > 0`, packed MSB-first
(`np.packbits`); "ubinary" is `u8`, "binary" is the same bits minus 128
as `i8`. Cohere offers the same five types but does not document bit
order or threshold. fastervector packs bit **planes**, LSB-first, one
plane per code bit. Scalar quantization is per-dimension min/max in
sentence-transformers and FAISS `QT_8bit`, global in `QT_8bit_uniform`,
per-vector in fastervector (`scale`, `zp`, `vsum`) and in LVQ†.

**3.3 Quantizers and what they carry.**

| Scheme | Parameter tensors | Per-record auxiliaries |
|---|---|---|
| scalar, global / per-dimension | `(min,max)` or `[2×d]` | none |
| scalar, per-vector (fastervector, LVQ†) | optional mean | scale, zero point, (code sum) |
| Lucene int7/int4† | per-segment quantiles | one corrective f32 |
| Lucene BBQ (original) | segment centroid | 2 or 3 correction floats |
| PQ / OPQ | `[M×K×dsub]` codebook; `[d×d]` rotation | none |
| RQ / LSQ | M stacked `[K×d]` codebooks | optional norm code |
| RaBitQ† | orthogonal matrix, centroid | two or three f32 |
| ASH (fastervector) | Stiefel `[d′×D]`, landmark per bucket | scale f32, offset f32 |
| fast-scan PQ† | as PQ | none — but codes are block-interleaved in 32s |

**3.4 File layouts.** fvecs/ivecs/bvecs: `i32 dim` per record. big-ann
`.fbin/.u8bin/.i8bin` and DiskANN `.bin`†: `u32 n, u32 d`, then
row-major. big-ann sparse: `int64[3]` then CSR arrays. `.npy`: typestr
header, self-describing. Arrow: `arrow.fixed_shape_tensor` and
`arrow.variable_shape_tensor` (`uniform_shape: [null,128]` for token
matrices). safetensors, GGUF, Zarr v3: self-describing, dtype by name.
fastervector's bucket blob is struct-of-arrays: planes, 64-byte pad,
`scale[N]`, `offset[N]`, `ids[N]`, 4096-byte pad.

**3.5 Conditioning and space maps.** L2 normalization makes L2, cosine
and IP rank identically and *loses* the original IP ordering. Centring
preserves L2 and changes IP and cosine. Orthogonal rotation preserves all
three. Truncation (Matryoshka) and truncated PCA are approximate and need
renormalizing for cosine. MIPS→L2 appends one dimension and differs for
base and query. Sign-binarization leaves Hamming as a proxy for angle
only. Asymmetric distance means the query and base sides are encoded
differently.

**3.6 Distance conventions.** FAISS L2 is squared; pgvector `<->` is not.
pgvector `<#>` is *negative* IP; `<=>` is `1 − cos`. Elasticsearch
rescales every metric into a score. This workspace has both conventions
internally (§1). A name like "dot" does not identify a stored number.

**3.7 Descriptor grammars worth borrowing from.**

| Model | Take | Leave |
|---|---|---|
| DLPack `(code, bits, lanes)` | count bits; state bit order | not a string |
| Zarr v3 codec chain | ordered stages with a typed array→bytes boundary | verbose JSON |
| FAISS `index_factory` | transforms + codes on one line, encode order | per-token micro-syntax |
| PROJ pipelines | steps are invertible and say so | `+key=value` noise |
| Vespa `tensor<int8>(x[96],tok{})` | one grammar for dense, mapped, mixed | shell-hostile; four cell types |
| NumPy typestr | endianness first-class | bytes not bits; no bf16 |
| multicodec | names are never redefined | opaque integers |

No existing grammar covers L1 and L4 together; that gap is the reason to
define one rather than adopt one.

## 4. Model

**DT-1. A descriptor is a path.** It starts at a **space** — a typed,
shaped collection of numbers with an optional geometry — and applies an
ordered chain of **stages** until it reaches bytes. It is written in
encode order (space → bytes) and read backwards to decode.

```
space ──map──▶ space ──map──▶ cells ──pack──▶ carriers ──layout──▶ bytes
 L5,L2          L4             L4→L1           L1                  L3,L0
```

**DT-2. Every intermediate point is itself a typed value.** The chain
defines a **tower** of levels, and each level has a type computed from
the one above. For `f32x1024,cos.sign.pack,u8,msb@npy`:

| Level | Type | Geometry |
|---|---|---|
| space | `f32x1024` | `cos`, exact |
| after `sign` | `u1x1024` | `hamming`, proxy for `cos` |
| after `pack` | `u8x128` | none of its own (it is a carrier) |
| layout | `.npy` bytes | — |

A consumer asks for the level it wants. An engine that popcounts wants
`u8x128` zero-copy; a rescoring pass wants `u1x1024`; a tool that wants
floats gets the reconstruction and is told it is one.

**DT-3. The type algebra.** `Type` is an ordinary algebraic data type:

| Constructor | Meaning | Written |
|---|---|---|
| scalar | one cell: `uN`/`iN` for N in 1..=64, `f16 f32 f64 bf16` | `u1`, `i8`, `bf16` |
| array (product, fixed) | `T^n` | `f32x768`, `f32x16x256x48` |
| ragged (dependent sum over n) | a length, then `T^n` | `i32x_`, `f32x_x128` |
| sparse | index/value pairs over a declared dimension | `f32xs30522` |
| record (product, named) | fields produced by one stage | not written — see DT-6 |
| scheme variable | a dimension bound at open | `f32xn` |

The twelve `ElementType` variants are exactly the scalars that are also
machine **carriers**. `u1`, `u4`, `u7` are cells that are not.

**DT-4. Stages are optics, of three classes.** Every stage is a pair
`(encode, decode)`, pure in its input and its parameters:

| Class | Law | Examples |
|---|---|---|
| **iso** | `decode ∘ encode = id` and `encode ∘ decode = id` | byte order, bit packing, framing, rotation, int→wider int |
| **embed** | `decode ∘ encode = id`; encode is partial and checked | u8 held in i16; a `unit` claim; int7 in `i8` |
| **retract** | `encode ∘ decode = id` only; decode is a reconstruction | every quantizer, f32→bf16, normalize, truncate |

Chains compose by the obvious rule: all iso is iso; any retract makes
the chain a retract. This generalizes `ElementConversion` (EA-5):
`Native` is the empty chain, `Widening` an iso or embed, `CrossSign` a
checked embed, and `Refused` is a retract **nobody asked for**. A retract
is permitted only when the descriptor names it. *Lossless or refused*
becomes *lossless, or the loss is in the type*.

**DT-5. Stages act at one of three levels and are lifted through the
others.** A scalar stage (byte order, cast) lifts over shape to a record
stage; a record stage (pack, rotate, quantize) lifts over the collection.
Lifting is functorial, which is a testable statement, not decoration:
every lifted stage preserves record count and ordinals, and commutes with
windows and shards — `window(at(level))` equals `at(level)` of the
window. Collection stages (blocked interleave, compression) are the
declared exceptions and handle windows themselves.

**DT-6. Stages have signatures.** A stage declares, as data: its input
type constraint, its output type, its class, the **parameter tensors** it
needs (role name and descriptor scheme, e.g. `codebook: f32xMxKxS`), the
**per-record auxiliaries** it emits (e.g. `scale: f32`, `zero: i32`), how
it transports each metric (DT-9), and its verification predicates. A
per-vector quantizer's output is therefore a record
`{codes, scale, zero}`; the product type comes from the signature and
never has to be spelled in the string.

**DT-7. Parameters are data, described the same way.** A codebook, a
rotation, a mean, a centroid set is a facet with its own descriptor. A
stage refers to a parameter by **role**; the dataset binds roles to
facets. A descriptor whose roles are unbound is **open**; binding each
role to a content digest **closes** it:

```
f32x960,l2.rot.pq,16,8@raw                                 open
f32x960,l2.rot,r=sha256-9f86….pq,16,8,cb=sha256-2c26…@raw  closed
```

Two closed descriptors that are equal as strings denote interchangeable
data: codes from one are comparable with codes from the other. Open
descriptors are equal only as *kinds*.

**DT-8. Refinements are claims; maps are actions.** `unit` on a space is
a checkable claim (every norm within tolerance). `norm` is a stage that
makes it true. Today `is_normalized` and `--normalize` are the same idea
in two unrelated places. The others follow the same split: `centered` /
`center`, `nonneg`, and so on.

**DT-9. Geometry is transported, not asserted.** A space may carry a
metric. Each stage declares what happens to it:

| Transport | Meaning | Example |
|---|---|---|
| exact | same values | rotation under l2/ip/cos |
| order | same ranking, different values | `norm` takes cos → ip; MIPS augmentation takes ip → l2 |
| estimator | unbiased/bounded estimate, needs the auxiliaries | per-vector SQ, ASH, RaBitQ |
| proxy | correlated only; rescore | `sign` takes cos → hamming |
| none | meaningless afterwards | centring under ip |

So the metric at any level of the tower is *derived*, with its strength,
and a kernel request that the chain cannot justify is a typed refusal
that says which stage broke it.

**DT-10. A stored score names the quantity.** A distances facet is a
space whose attribute is the number actually stored — `l2`, `l2sq`,
`ip`, `negip`, `cos`, `cosdist` — each with a fixed definition and a
fixed ordering. The three metric enums of §1 reduce to this vocabulary,
and "which sign convention" stops being a question a reader can get
wrong.

**DT-11. Base and query are two descriptors over one space.** Asymmetric
schemes encode the two sides differently (u8 query against i8 codes;
augmented base against zero-padded query). A kernel is selected by the
*pair* of level types plus the origin metric, and reports its transport
class. Stages with two sides take the side as an argument.

**DT-12. What, not where.** A descriptor never contains a path, a
column name, an HDF5 dataset path, a slab namespace, a window, or a shard
pattern. Those are the source's. This is also why the descriptor is a
separate key and is never appended to source sugar (`[0..1M]`, `:ns`,
`#ns`, `=N` are untouched).

## 5. The string

**DT-13. Requirements on the spelling.** One canonical spelling per
meaning; equality of canonical strings is equality of descriptors.
Safe unquoted in bash and zsh, in YAML plain scalars, and as a file or
directory name on Linux and Windows — so the alphabet is
`a-z 0-9 . , = @ - _` and nothing else. No uppercase. **No floating-point
literals**: a real-valued parameter is a parameter tensor (DT-7), which
removes the whole class of `0.999` vs `.999` canonicalization problems.

```
descriptor := space ( '.' stage )* ( '@' layout )?
space      := type ( ',' attr )*
type       := scalar ( 'x' dim )*
dim        := integer | '_' | 's' integer | letter
stage      := name ( ',' arg )*
layout     := frame ( '.' frame )*
frame      := name ( ',' arg )*
arg        := word | integer | key '=' ( word | integer | digest )
digest     := algorithm '-' hex
```

`.` chains, `,` separates arguments, `@` begins the layout. A descriptor
without `@layout` denotes values with no byte representation, which is
what a reader hands out.

**DT-14. Canonical form** is a normal form of *spelling*, not of
mathematics: positional arguments in the stage's declared order, keyed
arguments in declared order, defaults omitted, identity stages dropped,
integers without leading zeros. Two rotations are not fused; algebraic
equivalence is a separate relation the library may offer, and never
identity.

**DT-15. Names are forever.** The stage vocabulary is an append-only
registry. A stage whose behaviour must change gets a new name. There is
therefore no version prefix on the string, and an unknown stage is
preserved and reported (the OT-6 rule), never guessed at.

**DT-16. Extensions are aliases for schemes.** Every existing extension
becomes shorthand for a descriptor scheme, in one table that replaces the
`ElementType × Container` extension table:

| Extension | Scheme |
|---|---|
| `.fvec` / `.f32vecs` | `f32xn@xvec` |
| `.bvec` | `u8xn@xvec` |
| `.i32vvec` | `i32x_@xvec` |
| `.f32` | `f32@raw` |
| `.fbin` (new) | `f32xn@bin` |

Every dataset in existence therefore already has a descriptor, and reads
unchanged. Where both an extension and a declared descriptor are present
they must agree; disagreement is a `veks check` failure, not a
precedence rule.

**Worked examples.**

| Data | Descriptor |
|---|---|
| SIFT base | `f32x128,l2@xvec` |
| unit-length embeddings, cosine | `f32x768,unit,cos@xvec` |
| the same, stored as bf16 | `f32x768,unit,cos.cast,bf16@xvec` |
| provider "ubinary" 1024-d | `f32x1024,cos.sign.pack,u8,msb@npy` |
| provider "binary" (same bits, i8 − 128) | `f32x1024,cos.sign.pack,i8,msb,excess@npy` |
| packed bits, origin unknown | `u1x1024,hamming.pack,u8,msb@npy` |
| Matryoshka 3072 → 256 | `f32x3072,cos.trunc,256.norm@xvec` |
| per-vector affine u8 (today's `quantization` attribute) | `f32x768,ip.sq,u8,affine,pv@cols.xvec` |
| per-dimension int8 | `f32x768,cos.sq,i8,affine,pd@raw` |
| OPQ + PQ16×8 | `f32x960,l2.rot.pq,16,8@bin` |
| fast-scan PQ16×4 | `f32x960,l2.pq,16,4.pack,u8,lsb@blk,32.raw` |
| MIPS reduced to L2, base side | `f32x200,ip.aug,mips,base@bin` |
| ColBERT token matrices | `f32x_x128,maxsim@parquet` |
| SPLADE | `f32xs30522,ip@parquet` |
| PQ codebook (a parameter) | `f32x16x256x60@raw` |
| k=100 ground-truth scores | `f32x100,negip@xvec` |
| fastervector ASH payload (illustrative) | `f32x768,ip.resid.norm.proj,384.ash,2.planes,u8,lsb@cols.raw` |

The last row is the test of the design: bucket-residual, normalize,
Stiefel projection, a 2-bit latent-level code, LSB-first bit planes,
struct-of-arrays with `scale` and `offset` columns — each is one stage
with one signature, and none needed a new format.

## 6. Initial vocabulary

Sized to cover §3. Each row is a registry entry with a signature (DT-6).

| Layer | Stage | Class | Parameters / auxiliaries |
|---|---|---|---|
| L0 | `cast,<scalar>` | iso / embed / retract by EA-5's table | — |
| L1 | `pack,<carrier>,<msb\|lsb>[,excess]` | iso | — |
| L1 | `planes,<carrier>,<msb\|lsb>` | iso | — |
| L1 | `in,<carrier>` (narrow cell held unpacked) | embed | — |
| L4 | `norm` | retract (`norm,keep` is iso) | aux `norm: f32` when kept |
| L4 | `center` | iso | param `mean` |
| L4 | `rot` | iso | param `r: f32xdxd`, orthonormal |
| L4 | `proj,<k>` | retract | param `w: f32xkxd`, orthonormal rows |
| L4 | `trunc,<k>` | retract | — |
| L4 | `lin` (whitening, adapters) | iso or retract by rank | param `a` |
| L4 | `aug,mips,<base\|query>` | iso | param `bound` |
| L4 | `resid` | iso given the assignment | param `centroids`; aux `assign` |
| L4 | `sign` | retract | — |
| L4 | `sq,<cell>,<affine\|sym>,<g\|pd\|pv\|pb>` | retract | `g`/`pd`: param `range`; `pv`: aux `scale`, `zero`, `sum` |
| L4 | `pq,<m>,<bits>` | retract | param `codebook: f32xMxKxS` |
| L4 | `rq`, `rabitq`, `lvq`, `ash,<bits>` | retract | per §3.3, each specified when first needed |
| L3 | `xvec` (per-record `i32` length) | iso | — |
| L3 | `raw` (header-free) | iso | — |
| L3 | `bin` (`u32 n, u32 d`) | iso | — |
| L3 | `npy`, `parquet`, `slab`, `safetensors` | iso, self-describing | — |
| L3 | `cols` / `inline` (aux fields as columns or in-record) | iso | — |
| L3 | `blk,<n>` (blocked transposition) | iso, collection-level | — |
| L3 | `be`, `align,<n>` | iso | — |

For a self-describing container the descriptor is **derived from the
file and verified against it**; for the others the descriptor is the
authority. Both go through the same check.

## 7. The IO layer

**DT-17.** `veks-datatypes` owns the model: `Descriptor` (constructed
only in canonical form; `FromStr`/`Display` round-trip exactly), `Type`,
the stage registry and signatures, `tower()`, `is_closed()`,
`close(&Bindings)`, and `path_to(&other) -> ConversionPlan`. It does no
IO. `ElementType` stays, as the carrier subset of `Type`.

**DT-18.** `veks-io` owns execution — it remains *the* format layer:

```rust
let d: Descriptor = "f32x1024,cos.sign.pack,u8,msb@npy".parse()?;
let v = veks_io::open(source, &d, &bindings)?;       // verifies; no data read
let bytes = v.at::<u8>(Level::Carrier)?;             // zero-copy
let bits  = v.at::<u1>(Level::Stage(1))?;            // unpacked on read
let recon = v.reconstruct::<f32>()?;                 // explicit: decodes a retract
```

`at` returns the existing `VectorReader<T>` / `VvecReader<T>`, so
everything above the reader is untouched. `ConvertingReader` becomes the
general chain executor. Stage kernels are batch-oriented and
monomorphic, dispatched once at open.

**DT-19. Zero-copy has one rule.** `as_slice()` is `Some` exactly when
the chain from bytes to the requested level is the identity on memory:
native byte order, header-free or one mapped file, no stage in between.
EA-8's list of cases becomes a consequence.

**DT-20. Conversion is path-finding.** To convert data from descriptor A
to B, find their longest common prefix in the tower, decode A's suffix,
encode B's. The plan is classified by DT-4 before any byte moves. A plan
that would decode a retract and re-encode (transcoding quantized data) is
refused unless requested by name. `transform convert`'s `--to/--from`
and `--normalize` collapse into "convert to this descriptor".

**DT-21. Verification is generated from signatures.** `veks check
descriptors` runs each stage's predicates: file size against shape,
header against descriptor, `unit` within tolerance, cell range (an
`i8` carrier declared `u7` holds nothing above 127), auxiliary columns
index-aligned with the codes (EA-25's cardinality check, generalized),
parameter shapes against the stage's scheme, orthonormality of `rot`,
and digests of a closed descriptor. Every pass over data reports
progress.

**DT-22. dataset.yaml and the CLI mirror each other.** A facet gains a
`type:` key and a `params:` map binding roles to facets; every command
that reads or writes vectors gains `--type` with the same grammar.
Absent `type:` means the scheme its extension aliases (DT-16) — absence
is not a variant. `veks describe` prints the closed descriptor and its
tower for every facet.

```yaml
profiles:
  default:
    base_vectors:
      source: base.u8vecs
      type: f32x768,ip.sq,u8,affine,pv@cols.xvec
      params: { scale: quant_scale.f32, zero: quant_zero_point.i32, sum: quant_sum.i32 }
```

## 8. What this subsumes

| Today | Becomes |
|---|---|
| `ElementType`, `Element` | unchanged; the carrier scalars |
| `ElementConversion` and `conversion_to` | DT-4's classification of a `cast` chain |
| `Container`, `VecFormat`, the extension table | layout frames and the alias table (DT-16) |
| `FacetFormat` membership sets | a constraint on a facet's descriptor scheme |
| `attributes.quantization`, `QuantizedBase<C>`, `quant_*` facets | the `sq,…,pv` stage, its auxiliaries, and `at(Level)` |
| `is_normalized`, `--normalize`, `Normalization` | the `unit` claim and the `norm` stage (DT-8) |
| `distance_function`, `veks_simd::Metric`, `knn_segment::Metric` | space metric and score quantity (DT-9, DT-10) |
| `NpyDtype`, `VectorElement`, `ElementPlan` | deleted; derived from the descriptor |
| `veks-cluster` centroids held in memory | a parameter facet, `f32xkxd@raw` |

## 9. Non-goals

- Index structures (graphs, inverted lists, posting layouts). A
  descriptor describes vectors and their parameters, not what is built
  over them.
- Training any quantizer. The descriptor says what a quantizer produced;
  producing it is a pipeline command specified separately.
- General-purpose compression. A `zstd` frame can be added as a
  collection-level stage later; it is not designed here.
- A descriptor for metadata records. MNode/PNode keep `wire_format`.
- Replacing series, windows or shards. They compose with the descriptor
  (DT-5) and are not restated in it.

## 10. Acceptance tests (for the eventual implementation)

| # | Case | Expect |
|---|---|---|
| 1 | every extension in the alias table | parses to its scheme; every existing dataset opens unchanged |
| 2 | `parse(s).to_string()` over a golden corpus | canonical; idempotent |
| 3 | every stage × every legal input scalar | `decode ∘ encode` and `encode ∘ decode` obey its declared class (property test) |
| 4 | every lifted stage | commutes with windows and shards; preserves count |
| 5 | `pack` msb vs lsb, with and without `excess` | bit-exact against `np.packbits` fixtures and fastervector's planes |
| 6 | a chain with an unnamed retract | refused, naming the stage |
| 7 | a kernel request the chain cannot justify | refused, naming the stage that broke the metric |
| 8 | `as_slice` | `Some` iff DT-19 holds — a bytes-bound guard, not a timing test |
| 9 | closed descriptor with a wrong parameter | digest mismatch at open |
| 10 | unknown stage name | preserved, reported, not rejected |
| 11 | golden corpus shared with the Java mirror | identical canonical strings and parse trees |

## 11. Plan

1. **Model.** `Descriptor`, `Type`, grammar, canonicalizer, registry with
   signatures, the golden corpus. No IO.
2. **Aliases.** The extension table becomes DT-16; `describe` prints
   descriptors; `type:` and `--type` are accepted and checked.
3. **Layouts.** `bin`, `be`, all npy dtypes, `cols`/`inline`, driven by
   frames; `VecFormat` dispatch goes.
4. **Cells and packing.** `u1`…, `pack`, `planes`, `in`; Hamming and
   Jaccard kernels.
5. **Parameters and scalar quantization.** Roles, bindings, closing;
   `sq` in all four granularities; the `quantization` attribute retired.
6. **Conditioning, linear maps, metric transport.** `norm`, `center`,
   `rot`, `proj`, `trunc`, `aug`; the three metric enums become one.
7. **Product-family quantizers and pairings.** `pq`, `resid`, `blk`,
   base/query pairs; then `rabitq`/`lvq`/`ash` as consumers need them.

## 12. Open — the reviewer's

1. **Spelling.** `.` for the chain and `,` for arguments is the
   recommendation because it is the only assignment that is unquoted-safe
   in shells *and* legal in Windows file names. `/` or `:` read better
   and fail one of those. Is file-name safety worth it?
2. **Shape tokens.** `_` for ragged, `sN` for sparse, a letter for a
   dimension bound at open. Sparse in particular is thin: it does not say
   the index type or whether indices are sorted.
3. **Is the origin space mandatory?** The sketch allows a descriptor to
   start at whatever is known (`u1x1024,hamming…`). Requiring the origin
   makes every descriptor comparable and makes some real files
   undescribable.
4. **Digest algorithm** for closed descriptors — sha256, matching the
   merkle and publish machinery, is assumed.
5. **Consumer-specific stages** (`ash`): in the shared registry, or under
   a reserved prefix a consumer owns?
6. **Tolerances.** `unit` and `rot`'s orthonormality need a tolerance,
   and DT-13 forbids float literals. One fixed tolerance per scalar type
   is assumed; a per-dataset one would have to be an attribute.
7. **Sum types.** Nullable vectors and mixed-encoding facets have a place
   in the algebra and no spelling here. Nothing surveyed needs them yet.
