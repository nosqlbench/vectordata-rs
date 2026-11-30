# merkle compare

Compare two directory hierarchies by their merkle trees.

## Usage

```bash
veks merkle compare --left <dir> --right <dir> [--generate]
```

## Usage (pipeline step)

```yaml
- id: compare-with-mirror
  run: merkle compare
  left: .
  right: /srv/mirror/my-dataset
  generate: false
```

## Which files are compared

A file is compared when either root holds a merkle companion for it:

| Companion | What it is |
|-----------|------------|
| `<file>.mref` | A reference tree: the hashes of the file's chunks, as published beside it |
| `<file>.mrkl` | A verification state: the same hashes, with a bit for each chunk a local copy has been checked against. A cache keeps one beside a file it is still fetching |

Where a side has a `.mref`, that is the tree compared; with only a
`.mrkl`, the tree it carries is. Two further findings come from a
`.mrkl`:

- **unverified** — the state does not record every chunk as verified.
  Its hashes say what the file is to be, and only the verified chunks
  are known to be that, so the comparison is not called identical on
  the strength of it.
- **disagreeing merkle files** — a side holds both a `.mref` and a
  `.mrkl` for a file, and their hashes differ.

A file with a tree on one side only is reported as that, with whether
the other side holds the file without a tree or has no such file.

A file with no tree on either side is not compared. Those that
`merkle create` would make a tree for are counted and listed, so
nothing is passed over in silence.

## Generating the missing trees

With `generate`, every file `merkle create` would make a tree for that
lacks one on its side is first given a `.mref`, written beside the
file, and is then compared like any other. A generated tree takes the
chunk size of the other side's tree for the file when there is one,
and `chunk-size` otherwise. Generating reads those files in full and
writes into the hierarchies; without it the command writes nothing and
reads only merkle files.

## How trees are compared

Both roots are walked in full. No directory is skipped and symbolic
links are not followed. Each pair of trees is compared from the root
hash down, entering only the subtrees whose hashes differ, and is
reported as one of:

| Result | Meaning |
|--------|---------|
| identical | Equal node for node |
| different chunks | Same chunk size, content size and chunk count; different content. Names how many chunks differ and their index ranges |
| different shape | A different chunk size, content size or chunk count, so the chunks do not correspond |
| inconsistent | The trees differ where their children agree: one is not the tree of its own leaves |
| unreadable | A merkle file is not one, or a tree could not be generated |

The result is OK when every tree on one side is on the other and
equal, no state leaves a chunk unverified, and no side's two merkle
files disagree. It is a warning otherwise.

## Example

```bash
veks merkle compare --left ./published-copy --right ./regenerated-copy
```

```
MERKLE HIERARCHY COMPARISON
===========================
Left:  ./published-copy
Right: ./regenerated-copy
Mode:  existing trees only — files with a .mref or .mrkl on either side

  only in left: my-dataset/docs/notes.md — right has the file and no tree
  my-dataset/profiles/base/base_vectors.fvecs — different chunks: 2 of 1412 (1.0 MiB each): 17, 902-903
  my-dataset/profiles/base/query_vectors.fvecs — the right .mrkl vouches for 3 of 15 chunks

merkle compare: 273 identical, 1 different, 1 only in left, 0 only in right, 1 unverified, 0 with disagreeing merkle files, 0 not compared, 0 generated
```

## Options

| Option | Description |
|--------|-------------|
| `left` | First directory root |
| `right` | Second directory root |
| `generate` | Write a `.mref` for every file lacking a tree on its side, then compare those too. Default `false` |
| `chunk-size` | Chunk size of a generated tree when the other side has none to match; a power of 2. Default `1048576` |

To compare one pair of trees and see a map of where they differ, use
`merkle diff`.
