// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! Pipeline commands: merkle tree create and verify for file integrity.
//!
//! Creates SHA-256 merkle trees over file chunks and stores them as `.mref`
//! files. Verification rebuilds the tree and compares against the stored
//! reference to detect corruption.
//!
//! Chunk size is configurable (default 1 MiB, must be power of 2).
//!
//! Equivalent to the Java `CMD_merkle_create` and `CMD_merkle_verify` commands.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::pipeline::command::{
    ArtifactManifest, CommandDoc, CommandOp, CommandResult, OptionDesc, OptionRole, Options,
    ResourceDesc, Status, StreamContext, render_options_table,
};

const DEFAULT_CHUNK_SIZE: usize = 1 << 20; // 1 MiB
const HASH_SIZE: usize = 32; // SHA-256
const MREF_EXT: &str = "mref";

// -- Merkle tree data structure -----------------------------------------------

/// In-memory merkle tree: array of SHA-256 hashes.
///
/// Layout: `hashes[0..internal_count]` are internal nodes (root at 0),
/// `hashes[internal_count..total]` are leaf nodes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MerkleTree {
    /// All node hashes, root at index 0.
    hashes: Vec<[u8; HASH_SIZE]>,
    /// Number of leaf nodes.
    leaf_count: usize,
    /// Chunk size in bytes.
    chunk_size: usize,
    /// Original file size.
    file_size: u64,
}

impl MerkleTree {
    /// Validate that chunk_size is a positive power of 2.
    ///
    /// This matches the Java MerkleTree requirement: chunk sizes must be
    /// powers of 2 so that tree structure is consistent across
    /// implementations.
    fn validate_chunk_size(chunk_size: usize) {
        assert!(chunk_size > 0 && chunk_size.is_power_of_two(),
            "chunk size must be a positive power of 2, got {}", chunk_size);
    }

    /// Build a merkle tree from file data in memory.
    fn from_data(data: &[u8], chunk_size: usize) -> Self {
        Self::validate_chunk_size(chunk_size);
        let leaf_count = if data.is_empty() {
            1
        } else {
            data.len().div_ceil(chunk_size)
        };

        let mut leaf_hashes: Vec<[u8; HASH_SIZE]> = Vec::with_capacity(leaf_count);
        for i in 0..leaf_count {
            let start = i * chunk_size;
            let end = std::cmp::min(start + chunk_size, data.len());
            let chunk = if start < data.len() { &data[start..end] } else { &[] };
            leaf_hashes.push(Sha256::digest(chunk).into());
        }

        Self::from_leaf_hashes(leaf_hashes, leaf_count, chunk_size, data.len() as u64)
    }

    /// Build a merkle tree from a file via parallel `pread(2)` workers.
    ///
    /// Each worker owns a disjoint range of chunk indices, reads them
    /// with `FileExt::read_at` (no shared file cursor, no shared reader
    /// thread), hashes, and writes its output into a pre-sized result
    /// slot. No mpsc channels, no mutex on a reader queue.
    ///
    /// Compared to `from_reader_parallel`:
    ///   - I/O is fully parallel instead of serialised through one
    ///     reader thread. On NVMe / ext4 / xfs this saturates the
    ///     device with far fewer hash workers idling.
    ///   - No per-chunk `Vec<u8>` allocation: each worker owns one
    ///     buffer sized to `chunk_size` and reuses it across its range.
    ///   - After each chunk, `posix_fadvise(DONTNEED)` hints the
    ///     kernel to drop the just-read pages from the page cache.
    ///     A merkle scan is one-shot — keeping 1.5 TB of source bytes
    ///     resident only evicts genuinely hot pages belonging to other
    ///     workloads.
    ///
    /// Calls `progress_fn(chunks_hashed_total)` from inside workers as
    /// chunks complete. The callback must be cheap + thread-safe.
    fn from_file_parallel(
        file: &std::fs::File,
        file_size: u64,
        chunk_size: usize,
        hash_threads: usize,
        progress_fn: impl Fn(u64) + Send + Sync,
    ) -> std::io::Result<Self> {
        Self::validate_chunk_size(chunk_size);
        use veks_io::file::pread;
        use std::sync::atomic::{AtomicU64, Ordering};

        let leaf_count = if file_size == 0 {
            1
        } else {
            (file_size as usize).div_ceil(chunk_size)
        };

        if file_size == 0 {
            let empty: [u8; HASH_SIZE] = Sha256::digest([]).into();
            progress_fn(1);
            return Ok(Self::from_leaf_hashes(vec![empty], 1, chunk_size, file_size));
        }

        // Hint the kernel: we'll read once, sequentially, then never
        // again. SEQUENTIAL + DONTNEED together minimise cache
        // pollution and enable aggressive readahead.
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(
                    file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
            }
        }

        // Results buffer: workers write directly into their slot.
        // `ManuallyDrop` + `UnsafeCell` would be tidier, but a plain
        // pre-sized Vec with disjoint &mut splits is safe and simple.
        let mut results: Vec<[u8; HASH_SIZE]> = vec![[0u8; HASH_SIZE]; leaf_count];

        let hash_threads = hash_threads.max(1).min(leaf_count);
        // Round-robin chunk distribution: worker `w` handles chunks
        // `w, w + hash_threads, w + 2*hash_threads, ...`. Spreads
        // large-file sequential pressure across workers evenly instead
        // of giving the first worker the whole first half.
        let progress = AtomicU64::new(0);
        let progress_ref = &progress;
        let progress_fn_ref = &progress_fn;

        // Split `results` into per-index disjoint mutable slices so
        // workers can write without synchronisation. Each worker gets
        // a Vec<(usize, &mut [u8; HASH_SIZE])> of (chunk_index, slot).
        let mut worker_slots: Vec<Vec<(usize, &mut [u8; HASH_SIZE])>> =
            (0..hash_threads).map(|_| Vec::new()).collect();
        for (i, slot) in results.iter_mut().enumerate() {
            worker_slots[i % hash_threads].push((i, slot));
        }

        std::thread::scope(|scope| -> std::io::Result<()> {
            let mut handles = Vec::with_capacity(hash_threads);
            for slots in worker_slots {
                let file_ref = file;
                let handle = scope.spawn(move || -> std::io::Result<()> {
                    let mut buf = vec![0u8; chunk_size];
                    for (idx, slot) in slots {
                        let offset = idx as u64 * chunk_size as u64;
                        let want = if offset + chunk_size as u64 > file_size {
                            (file_size - offset) as usize
                        } else {
                            chunk_size
                        };
                        // pread_exact equivalent — handle short reads.
                        let mut filled = 0;
                        while filled < want {
                            match pread(file_ref, &mut buf[filled..want], offset + filled as u64) {
                                Ok(0) => return Err(std::io::Error::new(
                                    std::io::ErrorKind::UnexpectedEof,
                                    format!("short read at offset {}", offset + filled as u64),
                                )),
                                Ok(n) => filled += n,
                                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                                Err(e) => return Err(e),
                            }
                        }
                        *slot = Sha256::digest(&buf[..want]).into();

                        // Drop freshly-read pages from the cache. A
                        // single chunk is already well past any
                        // useful prefetch horizon by the time the
                        // next round-robin pass wants it.
                        #[cfg(target_os = "linux")]
                        {
                            use std::os::unix::io::AsRawFd;
                            unsafe {
                                libc::posix_fadvise(
                                    file_ref.as_raw_fd(),
                                    offset as libc::off_t,
                                    want as libc::off_t,
                                    libc::POSIX_FADV_DONTNEED,
                                );
                            }
                        }

                        let n = progress_ref.fetch_add(1, Ordering::Relaxed) + 1;
                        progress_fn_ref(n);
                    }
                    Ok(())
                });
                handles.push(handle);
            }
            for h in handles {
                h.join().map_err(|_| std::io::Error::other(
                    "merkle worker panicked"))??;
            }
            Ok(())
        })?;

        Ok(Self::from_leaf_hashes(results, leaf_count, chunk_size, file_size))
    }

    /// Build a merkle tree by streaming chunks with parallel hashing.
    ///
    /// A reader thread reads chunks sequentially into a bounded queue.
    /// `hash_threads` worker threads pull chunks and hash them in parallel.
    /// Results are collected in chunk-index order so the tree is deterministic.
    ///
    /// Calls `progress_fn(chunks_hashed)` as each hash completes.
    ///
    /// Prefer `from_file_parallel` when you have a `std::fs::File` — this
    /// variant exists for `Read`-only sources (stdin, pipes, decoders).
    #[allow(dead_code)]
    fn from_reader_parallel<R: std::io::Read + Send + 'static>(
        reader: R,
        file_size: u64,
        chunk_size: usize,
        hash_threads: usize,
        mut progress_fn: impl FnMut(u64),
    ) -> std::io::Result<Self> {
        Self::validate_chunk_size(chunk_size);
        use std::sync::mpsc;

        let leaf_count = if file_size == 0 {
            1
        } else {
            (file_size as usize).div_ceil(chunk_size)
        };

        // Channel: reader → hash workers (bounded to limit memory)
        let queue_depth = (hash_threads * 2).max(4);
        let (chunk_tx, chunk_rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(queue_depth);
        let chunk_rx = std::sync::Arc::new(std::sync::Mutex::new(chunk_rx));

        // Channel: hash workers → collector (unbounded, hashes are small)
        let (hash_tx, hash_rx) = mpsc::channel::<(usize, [u8; HASH_SIZE])>();

        // Reader thread: sequential I/O, fills chunk buffers
        let reader_handle = std::thread::Builder::new()
            .name("merkle-reader".into())
            .spawn(move || {
                let mut reader = std::io::BufReader::with_capacity(chunk_size * 2, reader);
                let mut chunk_idx = 0usize;
                loop {
                    let mut buf = vec![0u8; chunk_size];
                    let mut filled = 0;
                    while filled < chunk_size {
                        match std::io::Read::read(&mut reader, &mut buf[filled..]) {
                            Ok(0) => break,
                            Ok(n) => filled += n,
                            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                            Err(e) => {
                                log::error!("merkle reader error: {}", e);
                                return;
                            }
                        }
                    }
                    if filled == 0 {
                        break;
                    }
                    buf.truncate(filled);
                    if chunk_tx.send((chunk_idx, buf)).is_err() {
                        break;
                    }
                    chunk_idx += 1;
                }
                // chunk_tx drops here, closing the channel
            })
            .map_err(std::io::Error::other)?;

        // Hash worker threads: pull chunks, compute SHA-256, send results
        let mut workers = Vec::with_capacity(hash_threads);
        for _ in 0..hash_threads {
            let rx = std::sync::Arc::clone(&chunk_rx);
            let tx = hash_tx.clone();
            workers.push(std::thread::Builder::new()
                .name("merkle-hash".into())
                .spawn(move || {
                    loop {
                        let (idx, data) = match rx.lock().unwrap().recv() {
                            Ok(item) => item,
                            Err(_) => break,
                        };
                        let hash: [u8; HASH_SIZE] = Sha256::digest(&data).into();
                        if tx.send((idx, hash)).is_err() {
                            break;
                        }
                    }
                })
                .unwrap());
        }
        drop(hash_tx); // so collector sees EOF when all workers finish

        // Collect results in order
        let mut results: Vec<(usize, [u8; HASH_SIZE])> = Vec::with_capacity(leaf_count);
        let mut done: u64 = 0;
        for item in hash_rx {
            results.push(item);
            done += 1;
            progress_fn(done);
        }

        // Wait for threads
        let _ = reader_handle.join();
        for w in workers {
            let _ = w.join();
        }

        // Sort by chunk index to restore deterministic order
        results.sort_by_key(|(idx, _)| *idx);
        let leaf_hashes: Vec<[u8; HASH_SIZE]> = results.into_iter().map(|(_, h)| h).collect();

        if leaf_hashes.is_empty() {
            return Ok(Self::from_leaf_hashes(
                vec![Sha256::digest([]).into()], 1, chunk_size, file_size,
            ));
        }

        let actual_leaf_count = leaf_hashes.len();
        Ok(Self::from_leaf_hashes(leaf_hashes, actual_leaf_count, chunk_size, file_size))
    }

    /// Build internal nodes from leaf hashes.
    fn from_leaf_hashes(
        mut leaf_hashes: Vec<[u8; HASH_SIZE]>,
        leaf_count: usize,
        chunk_size: usize,
        file_size: u64,
    ) -> Self {
        // Pad to next power of 2 for balanced tree
        let padded_leaves = leaf_count.next_power_of_two().max(1);
        let empty_hash: [u8; HASH_SIZE] = Sha256::digest([]).into();
        while leaf_hashes.len() < padded_leaves {
            leaf_hashes.push(empty_hash);
        }

        // Build internal nodes bottom-up
        let internal_count = padded_leaves - 1;
        let total = internal_count + padded_leaves;
        let mut hashes = vec![[0u8; HASH_SIZE]; total];

        for (i, h) in leaf_hashes.into_iter().enumerate() {
            hashes[internal_count + i] = h;
        }

        for i in (0..internal_count).rev() {
            let left = 2 * i + 1;
            let right = 2 * i + 2;
            let mut hasher = Sha256::new();
            hasher.update(hashes[left]);
            hasher.update(hashes[right]);
            hashes[i] = hasher.finalize().into();
        }

        MerkleTree {
            hashes,
            leaf_count,
            chunk_size,
            file_size,
        }
    }

    /// Find mismatched chunks between two trees.
    fn find_mismatches(&self, other: &MerkleTree) -> Vec<usize> {
        if self.leaf_count != other.leaf_count {
            return (0..self.leaf_count.max(other.leaf_count)).collect();
        }
        let internal_count = self.hashes.len() - self.leaf_count.next_power_of_two();
        let mut mismatches = Vec::new();
        for i in 0..self.leaf_count {
            let idx = internal_count + i;
            if idx < self.hashes.len()
                && idx < other.hashes.len()
                && self.hashes[idx] != other.hashes[idx]
            {
                mismatches.push(i);
            }
        }
        mismatches
    }

    /// Root hash.
    fn root_hash(&self) -> &[u8; HASH_SIZE] {
        &self.hashes[0]
    }

    /// Serialize to bytes: [chunk_size: u32 LE][file_size: u64 LE][leaf_count: u32 LE][hashes...]
    /// Serialize to the standard `.mref` format compatible with
    /// `vectordata::merkle::MerkleRef::from_bytes`.
    ///
    /// Layout: `[hashes: node_count * 32 bytes][footer: 41 bytes]`
    fn to_bytes(&self) -> Vec<u8> {
        let mref = self.to_merkle_ref();
        mref.to_bytes()
    }

    /// Convert to a `vectordata::merkle::MerkleRef` for serialization.
    fn to_merkle_ref(&self) -> vectordata::merkle::MerkleRef {
        let cap_leaf = (self.leaf_count as u32).next_power_of_two().max(1);
        let internal_node_count = cap_leaf - 1;
        let shape = vectordata::merkle::MerkleShape {
            chunk_size: self.chunk_size as u64,
            total_content_size: self.file_size,
            total_chunks: self.leaf_count as u32,
            leaf_count: cap_leaf,
            cap_leaf,
            node_count: self.hashes.len() as u32,
            offset: internal_node_count,
            internal_node_count,
        };
        vectordata::merkle::MerkleRef::from_parts(shape, self.hashes.clone())
    }

    /// Deserialize from the standard `.mref` format (Java-compatible).
    fn from_bytes(data: &[u8]) -> Result<Self, String> {
        let mref = vectordata::merkle::MerkleRef::from_bytes(data)
            .map_err(|e| format!("invalid mref: {}", e))?;
        Self::from_merkle_ref(&mref)
    }

    /// The tree a reference holds — one read from a `.mref`, or the one
    /// a `.mrkl` verification state carries.
    fn from_merkle_ref(mref: &vectordata::merkle::MerkleRef) -> Result<Self, String> {
        let chunk_size = mref.shape().chunk_size as usize;
        if chunk_size == 0 || !chunk_size.is_power_of_two() {
            return Err(format!(
                "invalid mref: chunk size must be a positive power of 2, got {}",
                chunk_size
            ));
        }
        Ok(Self {
            hashes: mref.hashes().to_vec(),
            leaf_count: mref.shape().total_chunks as usize,
            chunk_size,
            file_size: mref.shape().total_content_size,
        })
    }
}

/// Get the `.mref` path for a given file.
fn mref_path(file_path: &Path) -> PathBuf {
    file_path.with_extension(
        format!(
            "{}.{}",
            file_path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or(""),
            MREF_EXT
        )
    )
}

// -- Merkle Create command ----------------------------------------------------

/// Pipeline command: create merkle tree reference files.
pub struct MerkleCreateOp;

/// Creates a boxed `MerkleCreateOp` for command registration.
pub fn create_factory() -> Box<dyn CommandOp> {
    Box::new(MerkleCreateOp)
}

impl CommandOp for MerkleCreateOp {
    fn command_path(&self) -> &str {
        "merkle create"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_PRIMARY }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Create a Merkle hash tree for a file".into(),
            body: format!(
                r#"# merkle create

Create a Merkle hash tree for a file.

## Description

Creates a SHA-256 Merkle tree over file chunks and stores it as an
`.mref` reference file alongside the source. The chunk size is
configurable (default 1 MiB) and must be a power of 2. If an
up-to-date `.mref` already exists (newer than the source), the
command skips tree creation unless `force=true`.

## How It Works

The source file is read into memory and divided into fixed-size
chunks. Each chunk is hashed with SHA-256 to produce a leaf node.
The leaf array is padded to the next power of two (with empty-data
hashes for padding leaves), then internal nodes are computed
bottom-up by hashing concatenated child pairs. The resulting binary
tree -- stored as a flat array with the root at index 0 -- is
serialized to an `.mref` file containing the chunk size, original
file size, leaf count, and all node hashes.

## Data Preparation Role

`merkle create` enables chunk-level integrity checking for large
dataset files such as vector files, metadata slabs, and downloaded
archives. By creating a Merkle reference at the end of a pipeline
step that produces a file, subsequent runs can use `merkle verify`
to confirm that the file has not been corrupted by storage errors,
incomplete transfers, or accidental modification. The chunk-level
granularity means that corruption can be localized to specific
byte ranges rather than requiring a full file re-download.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn describe_resources(&self) -> Vec<ResourceDesc> {
        vec![
            ResourceDesc { name: "threads".into(), description: "Parallel SHA-256 hash workers".into(), adjustable: true },
            ResourceDesc { name: "readahead".into(), description: "Sequential read prefetch for hashing".into(), adjustable: false },
        ]
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let source_str = match options.require("source") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };

        let chunk_size: usize = options
            .get("chunk-size")
            .and_then(|s| s.parse().ok())
            .unwrap_or(DEFAULT_CHUNK_SIZE);

        if !chunk_size.is_power_of_two() || chunk_size == 0 {
            return error_result(
                format!("chunk-size must be a positive power of 2, got {}", chunk_size),
                start,
            );
        }

        let force = options.get("force") == Some("true");
        let min_size: u64 = options.get("min-size")
            .and_then(veks_core::paths::parse_size)
            .unwrap_or(100_000_000);

        let source_path = resolve_path(source_str, &ctx.workspace);
        let hash_threads = ctx.governor.current_or("threads", ctx.threads as u64)
            .max(1) as usize;

        // If source is a directory, walk it and process all eligible files.
        // If source is a single file, process just that file.
        let files = if source_path.is_dir() {
            collect_eligible_files(&source_path, min_size)
        } else {
            let size = std::fs::metadata(&source_path).map(|m| m.len()).unwrap_or(0);
            if size >= min_size {
                vec![source_path.clone()]
            } else {
                ctx.ui.log(&format!(
                    "Merkle: {} ({}) below min-size ({}), skipping",
                    source_path.file_name().unwrap_or_default().to_string_lossy(),
                    format_bytes(size),
                    format_bytes(min_size),
                ));
                return CommandResult {
                    status: Status::Ok,
                    message: format!("0 files above {} threshold", format_bytes(min_size)),
                    produced: vec![],
                    elapsed: start.elapsed(),
                };
            }
        };

        if files.is_empty() {
            ctx.ui.log(&format!(
                "Merkle: no files >= {} in {}",
                format_bytes(min_size),
                source_path.display(),
            ));
            return CommandResult {
                status: Status::Ok,
                message: format!("0 files above {} threshold", format_bytes(min_size)),
                produced: vec![],
                elapsed: start.elapsed(),
            };
        }

        ctx.ui.log(&format!(
            "Merkle: {} file(s) to process, min-size={}, {} hash thread(s)",
            files.len(), format_bytes(min_size), hash_threads,
        ));

        let mut produced: Vec<PathBuf> = Vec::new();
        let mut created = 0usize;
        let mut skipped_fresh = 0usize;
        let mut total_bytes: u64 = 0;

        // A sidecar that describes nothing a reader ranges over is
        // removed, and the check would call it extraneous: one of a file
        // the rule now exempts (a document's, from before documents were
        // exempt), or of a file that is gone (a `knn_entries.yaml` the
        // catalog generator removed when nothing could be listed).
        if source_path.is_dir() {
            for (orphan, why) in collect_orphan_sidecars(&source_path) {
                match std::fs::remove_file(&orphan) {
                    Ok(()) => ctx.ui.log(&format!(
                        "  removed {} — {why}",
                        orphan.strip_prefix(&ctx.workspace).unwrap_or(&orphan).display()
                    )),
                    Err(e) => ctx.ui.log(&format!("  could not remove {}: {e}", orphan.display())),
                }
            }
        }

        // Outer progress: files
        let files_pb = ctx.ui.bar_with_unit(files.len() as u64, "files", "files");
        let mut files_done = 0u64;

        for file in &files {
            let mref = mref_path(file);
            let file_size = std::fs::metadata(file).map(|m| m.len()).unwrap_or(0);
            let rel = file.strip_prefix(&ctx.workspace).unwrap_or(file);
            let rel_name = rel.display().to_string();

            // Check if mref already exists and is up-to-date
            if mref.exists() && !force {
                let src_t = std::fs::metadata(file).ok().and_then(|m| m.modified().ok());
                let mref_t = std::fs::metadata(&mref).ok().and_then(|m| m.modified().ok());
                if let (Some(st), Some(mt)) = (src_t, mref_t)
                    && mt > st {
                        skipped_fresh += 1;
                        produced.push(mref);
                        files_done += 1;
                        files_pb.set_position(files_done);
                        continue;
                    }
            }

            let total_chunks = if file_size == 0 { 1 } else {
                (file_size as usize).div_ceil(chunk_size)
            };

            ctx.ui.log(&format!(
                "  {} ({}, {} chunks)",
                rel_name, format_bytes(file_size), total_chunks,
            ));

            let tree = match build_tree(file, chunk_size, hash_threads, &ctx.ui, &rel_name) {
                Ok(t) => t,
                Err(e) => {
                    ctx.ui.log(&format!("    ERROR: {}", e));
                    files_done += 1;
                    files_pb.set_position(files_done);
                    continue;
                }
            };

            if let Err(e) = std::fs::write(&mref, tree.to_bytes()) {
                ctx.ui.log(&format!("    ERROR writing mref: {}", e));
                files_done += 1;
                files_pb.set_position(files_done);
                continue;
            }

            total_bytes += file_size;
            created += 1;
            produced.push(mref);
            files_done += 1;
            files_pb.set_position(files_done);
        }
        files_pb.finish();

        let elapsed = start.elapsed();
        let throughput = if elapsed.as_secs_f64() > 0.0 {
            total_bytes as f64 / (1024.0 * 1024.0) / elapsed.as_secs_f64()
        } else {
            0.0
        };

        let msg = format!(
            "{} created, {} up-to-date, {} total ({}, {:.1}s, {:.0} MB/s)",
            created, skipped_fresh, files.len(),
            format_bytes(total_bytes), elapsed.as_secs_f64(), throughput,
        );
        ctx.ui.log(&msg);

        CommandResult {
            status: Status::Ok,
            message: msg,
            produced,
            elapsed,
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "source".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "File or directory to create merkle references for".to_string(),
                extended_description: None,
                role: OptionRole::Input,
        },
            OptionDesc {
                name: "chunk-size".to_string(),
                type_name: "int".to_string(),
                required: false,
                default: Some("1048576".to_string()),
                description: "Chunk size in bytes (must be power of 2)".to_string(),
                extended_description: None,
                role: OptionRole::Config,
        },
            OptionDesc {
                name: "force".to_string(),
                type_name: "bool".to_string(),
                required: false,
                default: Some("false".to_string()),
                description: "Overwrite existing mref even if up-to-date".to_string(),
                extended_description: None,
                role: OptionRole::Config,
        },
            OptionDesc {
                name: "min-size".to_string(),
                type_name: "size".to_string(),
                required: false,
                default: Some("0".to_string()),
                description: "Skip merkle creation for files smaller than this (supports K/M/G suffixes)".to_string(),
                extended_description: None,
                role: OptionRole::Config,
        },
        ]
    }

    fn project_artifacts(&self, step_id: &str, options: &Options) -> ArtifactManifest {
        self.project_artifacts_in(step_id, options, Path::new("."))
    }

    /// The trees follow from what the source directory holds, so the
    /// projection reads it under the dataset directory the caller names;
    /// read from elsewhere it enumerated the wrong tree and called the
    /// dataset's own sidecars extraneous.
    fn project_artifacts_in(&self, step_id: &str, options: &Options, workspace: &Path) -> ArtifactManifest {
        let source_str = options.get("source").unwrap_or(".");
        let min_size: u64 = options.get("min-size")
            .and_then(veks_core::paths::parse_size)
            .unwrap_or(100_000_000);

        let source_path = {
            let p = PathBuf::from(source_str);
            if p.is_absolute() { p } else { workspace.join(p) }
        };

        let mut inputs = Vec::new();
        let mut outputs = Vec::new();

        if source_path.is_dir() {
            // Walk the directory and enumerate actual eligible files
            let files = collect_eligible_files(&source_path, min_size);
            for file in &files {
                let rel = file.strip_prefix(&source_path)
                    .or_else(|_| file.strip_prefix("."))
                    .unwrap_or(file);
                let rel_str = rel.to_string_lossy().to_string();
                inputs.push(rel_str.clone());
                outputs.push(format!("{}.mref", rel_str));
            }
        } else if source_path.exists() {
            let size = std::fs::metadata(&source_path).map(|m| m.len()).unwrap_or(0);
            if size >= min_size {
                inputs.push(source_str.to_string());
                outputs.push(format!("{}.mref", source_str));
            }
        } else {
            // Source doesn't exist yet — use the path as-is
            inputs.push(source_str.to_string());
            outputs.push(format!("{}.mref", source_str));
        }

        ArtifactManifest {
            step_id: step_id.to_string(),
            command: self.command_path().to_string(),
            inputs,
            outputs,
            intermediates: vec![],
        }
    }
}

// -- Merkle Verify command ----------------------------------------------------

/// Pipeline command: verify file integrity against merkle reference.
pub struct MerkleVerifyOp;

/// Creates a boxed `MerkleVerifyOp` for command registration.
pub fn verify_factory() -> Box<dyn CommandOp> {
    Box::new(MerkleVerifyOp)
}

impl CommandOp for MerkleVerifyOp {
    fn command_path(&self) -> &str {
        "merkle verify"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_PRIMARY }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Verify file integrity against a Merkle tree".into(),
            body: format!(
                r#"# merkle verify

Verify file integrity against a Merkle tree.

## Description

Rebuilds the Merkle tree from the current file data and compares it
against the stored `.mref` reference to detect corruption. Reports
whether the file is intact, and if not, identifies which chunks have
changed.

## How It Works

The command reads the source file, rebuilds a Merkle tree using the
same chunk size recorded in the `.mref`, and compares the freshly
computed root hash against the stored root hash. If the roots match,
the file is verified intact. If they differ, the command performs a
leaf-by-leaf comparison to identify exactly which chunks have changed
and reports their indices and byte offsets. A braille-art mismatch
map provides a visual overview of corruption distribution.

## Data Preparation Role

`merkle verify` is the counterpart to `merkle create` and serves as
a data integrity gate in pipelines. It is typically placed at the
beginning of a pipeline run to confirm that previously downloaded or
generated files are still valid before expensive processing begins.
This catches silent corruption from storage failures, incomplete
network transfers, or filesystem errors that would otherwise produce
subtly wrong results in downstream steps like index building or
predicate computation.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn describe_resources(&self) -> Vec<ResourceDesc> {
        vec![
            ResourceDesc { name: "readahead".into(), description: "Sequential read prefetch for verification".into(), adjustable: false },
        ]
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let source_str = match options.require("source") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };

        let source_path = resolve_path(source_str, &ctx.workspace);
        let mref = mref_path(&source_path);

        if !mref.exists() {
            return error_result(
                format!("no merkle reference found at {}", mref.display()),
                start,
            );
        }

        // Load reference tree
        let mref_data = match std::fs::read(&mref) {
            Ok(d) => d,
            Err(e) => {
                return error_result(
                    format!("failed to read {}: {}", mref.display(), e),
                    start,
                )
            }
        };
        let ref_tree = match MerkleTree::from_bytes(&mref_data) {
            Ok(t) => t,
            Err(e) => return error_result(format!("invalid mref: {}", e), start),
        };

        // Build verification tree via parallel pread workers.
        // The earlier implementation slurped the entire file into RAM
        // with `std::fs::read` before hashing — OK for a few MB, but
        // on a 1.5 TB base file that's both fatal (OOM) and
        // gratuitously slow (no concurrency between I/O and hashing).
        let file_size = std::fs::metadata(&source_path).map(|m| m.len()).unwrap_or(0);
        let f = match std::fs::File::open(&source_path) {
            Ok(f) => f,
            Err(e) => return error_result(
                format!("failed to open {}: {}", source_path.display(), e), start),
        };
        let hash_threads = ctx.governor.current_or("threads", ctx.threads as u64)
            .max(1) as usize;
        let current_tree = match MerkleTree::from_file_parallel(
            &f, file_size, ref_tree.chunk_size, hash_threads, |_| {},
        ) {
            Ok(t) => t,
            Err(e) => return error_result(
                format!("failed to hash {}: {}", source_path.display(), e), start),
        };

        // Compare
        if ref_tree == current_tree {
            ctx.ui.log(&format!(
                "Merkle verify: {} OK ({} chunks)",
                source_path.display(),
                current_tree.leaf_count
            ));
            CommandResult {
                status: Status::Ok,
                message: format!(
                    "verification successful: {} ({} chunks)",
                    source_path.display(),
                    current_tree.leaf_count
                ),
                produced: vec![],
                elapsed: start.elapsed(),
            }
        } else {
            let mismatches = ref_tree.find_mismatches(&current_tree);
            let mismatch_detail: Vec<String> = mismatches
                .iter()
                .take(5)
                .map(|&i| {
                    let byte_offset = i * ref_tree.chunk_size;
                    format!(
                        "chunk {} (offset {}..{})",
                        i,
                        byte_offset,
                        byte_offset + ref_tree.chunk_size
                    )
                })
                .collect();

            let extra = if mismatches.len() > 5 {
                format!(" (and {} more)", mismatches.len() - 5)
            } else {
                String::new()
            };

            ctx.ui.log(&format!(
                "Merkle verify: {} FAILED ({} mismatched chunks)",
                source_path.display(),
                mismatches.len()
            ));
            for d in &mismatch_detail {
                ctx.ui.log(&format!("  {}", d));
            }

            CommandResult {
                status: Status::Error,
                message: format!(
                    "verification failed: {} mismatched chunks: {}{}",
                    mismatches.len(),
                    mismatch_detail.join(", "),
                    extra
                ),
                produced: vec![],
                elapsed: start.elapsed(),
            }
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![OptionDesc {
            name: "source".to_string(),
            type_name: "Path".to_string(),
            required: true,
            default: None,
            description: "File to verify against its merkle reference".to_string(),
            extended_description: None,
                role: OptionRole::Input,
    }]
    }
}

// -- Merkle Diff command -----------------------------------------------------

/// Pipeline command: compare two merkle references.
pub struct MerkleDiffOp;

/// Creates a boxed `MerkleDiffOp` for command registration.
pub fn diff_factory() -> Box<dyn CommandOp> {
    Box::new(MerkleDiffOp)
}

impl CommandOp for MerkleDiffOp {
    fn command_path(&self) -> &str {
        "merkle diff"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_PRIMARY }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Diff two Merkle trees to find changed chunks".into(),
            body: format!(
                r#"# merkle diff

Diff two Merkle trees to find changed chunks.

## Description

Compares two `.mref` files and reports which chunks differ between
them, along with metadata comparisons (chunk size, file size, leaf
count) and a visual mismatch map. Requires both trees to use the
same chunk size for meaningful comparison.

## How It Works

The command loads both `.mref` files and first compares their basic
metadata: chunk size, total file size, and leaf count. If the chunk
sizes differ, comparison is not possible and a warning is returned.
Otherwise, it performs a leaf-by-leaf hash comparison, collecting the
indices of all mismatched chunks. Results include the number and
percentage of changed chunks, the first ten mismatched chunk offsets,
and a braille-art visualization showing the spatial distribution of
changes across the file.

## Data Preparation Role

`merkle diff` identifies which portions of a file changed between
two versions. This is useful for incremental dataset updates: when a
new version of a vector file or metadata slab is produced, diffing
the Merkle trees reveals exactly which chunks need to be re-processed
or re-uploaded, avoiding a full re-transfer. It also helps diagnose
partial corruption by showing whether damage is localized to a few
chunks or spread across the file.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn describe_resources(&self) -> Vec<ResourceDesc> {
        vec![
            ResourceDesc { name: "readahead".into(), description: "Read prefetch for file comparison".into(), adjustable: false },
        ]
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let file1_str = match options.require("file1") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };
        let file2_str = match options.require("file2") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };

        let path1 = resolve_mref_path(file1_str, &ctx.workspace);
        let path2 = resolve_mref_path(file2_str, &ctx.workspace);

        let tree1 = match load_mref(&path1) {
            Ok(t) => t,
            Err(e) => return error_result(e, start),
        };
        let tree2 = match load_mref(&path2) {
            Ok(t) => t,
            Err(e) => return error_result(e, start),
        };

        ctx.ui.log("MERKLE REFERENCE DIFF SUMMARY");
        ctx.ui.log("============================");
        ctx.ui.log(&format!("File 1: {}", path1.display()));
        ctx.ui.log(&format!("File 2: {}", path2.display()));
        ctx.ui.log("");

        // Compare metadata
        let chunk_match = tree1.chunk_size == tree2.chunk_size;
        let size_match = tree1.file_size == tree2.file_size;
        let leaf_match = tree1.leaf_count == tree2.leaf_count;

        ctx.ui.log("Basic Information Comparison:");
        ctx.ui.log(&format!(
            "  Chunk Size: {} vs {} ({})",
            tree1.chunk_size,
            tree2.chunk_size,
            if chunk_match { "MATCH" } else { "MISMATCH" }
        ));
        ctx.ui.log(&format!(
            "  Total Size: {} vs {} ({})",
            tree1.file_size,
            tree2.file_size,
            if size_match { "MATCH" } else { "MISMATCH" }
        ));
        ctx.ui.log(&format!(
            "  Leaf Count: {} vs {} ({})",
            tree1.leaf_count,
            tree2.leaf_count,
            if leaf_match { "MATCH" } else { "MISMATCH" }
        ));
        ctx.ui.log("");

        if !chunk_match {
            return CommandResult {
                status: Status::Warning,
                message: "cannot compare: different chunk sizes".to_string(),
                produced: vec![],
                elapsed: start.elapsed(),
            };
        }

        let mismatches = tree1.find_mismatches(&tree2);

        if mismatches.is_empty() {
            ctx.ui.log("No differences found — files are identical.");
            CommandResult {
                status: Status::Ok,
                message: "merkle diff: no differences".to_string(),
                produced: vec![],
                elapsed: start.elapsed(),
            }
        } else {
            let pct = (mismatches.len() as f64
                / tree1.leaf_count.max(tree2.leaf_count) as f64)
                * 100.0;

            ctx.ui.log("Leaf Node Differences:");
            ctx.ui.log(&format!("  Total Mismatched Chunks: {}", mismatches.len()));
            ctx.ui.log(&format!("  Percentage: {:.2}%", pct));

            let show = mismatches.len().min(10);
            if show > 0 {
                ctx.ui.log(&format!("  First {} mismatches:", show));
                for &chunk_idx in mismatches.iter().take(show) {
                    let offset = chunk_idx * tree1.chunk_size;
                    let length = tree1.chunk_size;
                    ctx.ui.log(&format!("    Chunk {}: offset {}, length {}", chunk_idx, offset, length));
                }
                if mismatches.len() > show {
                    ctx.ui.log(&format!("    ... and {} more", mismatches.len() - show));
                }
            }

            // Braille visualization
            let max_leaves = tree1.leaf_count.max(tree2.leaf_count);
            let braille = render_braille_bitset(&mismatches, max_leaves);
            ctx.ui.log("");
            ctx.ui.log("  Mismatch Map (braille):");
            ctx.ui.log(&format!("  {}", braille));

            CommandResult {
                status: Status::Warning,
                message: format!(
                    "merkle diff: {} mismatched chunks ({:.2}%)",
                    mismatches.len(),
                    pct
                ),
                produced: vec![],
                elapsed: start.elapsed(),
            }
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "file1".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "First file or .mref path".to_string(),
                extended_description: None,
                        role: OptionRole::Input,
        },
            OptionDesc {
                name: "file2".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "Second file or .mref path".to_string(),
                extended_description: None,
                        role: OptionRole::Input,
        },
        ]
    }
}

// -- Merkle Compare command --------------------------------------------------

/// Extension of a merkle verification state: the reference tree's
/// hashes with a bit for each chunk a local copy has been checked
/// against, as a cache keeps beside a file it is still fetching.
const MRKL_EXT: &str = "mrkl";

/// One of the two hierarchies a comparison is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// The hierarchy named by `left`.
    Left,
    /// The hierarchy named by `right`.
    Right,
}

impl std::fmt::Display for Side {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Side::Left => "left",
            Side::Right => "right",
        })
    }
}

/// How the trees of one file compare.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeDifference {
    /// The trees describe files of different geometry — chunk size,
    /// content size or chunk count — so their chunks do not correspond.
    Shape {
        /// `(chunk size, content size, chunk count)` of the first tree.
        left: (usize, u64, usize),
        /// `(chunk size, content size, chunk count)` of the second.
        right: (usize, u64, usize),
    },
    /// Same geometry, different content: the chunks whose hashes differ,
    /// found by descending from the root into the subtrees that differ.
    Chunks {
        /// Indices of the chunks that differ, ascending.
        differing: Vec<usize>,
        /// Chunks in the file.
        total: usize,
        /// Chunk size in bytes.
        chunk_size: usize,
    },
    /// The trees differ at nodes whose children agree, or agree at the
    /// root and differ beneath it: one of them is not the tree of its
    /// own leaves.
    Inconsistent {
        /// Nodes that differ with nothing beneath them to account for it.
        nodes: usize,
    },
    /// A merkle file could not be read as a tree, or a tree that was to
    /// be generated could not be.
    Unreadable(String),
}

impl std::fmt::Display for TreeDifference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TreeDifference::Shape { left, right } => write!(
                f,
                "different shape: chunk size {} vs {}, content size {} vs {}, chunks {} vs {}",
                left.0, right.0, left.1, right.1, left.2, right.2
            ),
            TreeDifference::Chunks { differing, total, chunk_size } => write!(
                f,
                "different chunks: {} of {} ({} each): {}",
                differing.len(),
                total,
                format_bytes(*chunk_size as u64),
                chunk_runs(differing, 8)
            ),
            TreeDifference::Inconsistent { nodes } => {
                write!(f, "inconsistent: {nodes} node(s) differ where their children agree")
            }
            TreeDifference::Unreadable(e) => write!(f, "unreadable: {e}"),
        }
    }
}

/// A file whose tree only one hierarchy holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OneSided {
    /// The file, relative to its root.
    pub path: String,
    /// Whether the other hierarchy holds the file itself, without a
    /// tree — one that generating would build — or has no such file.
    pub other_has_file: bool,
}

/// A side whose tree for a file is a verification state (`.mrkl`) that
/// does not vouch for every chunk: the hashes say what the file is to
/// be, and only the verified chunks are known to be that.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unverified {
    /// The file, relative to its root.
    pub path: String,
    /// The hierarchy whose state is incomplete.
    pub side: Side,
    /// Chunks the state records as verified.
    pub verified: usize,
    /// Chunks in the file.
    pub total: usize,
}

/// The comparison of two directory hierarchies by their merkle trees,
/// file for file by path relative to each root.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HierarchyComparison {
    /// Files with a tree under both roots, equal node for node.
    pub identical: Vec<String>,
    /// Files with a tree under both roots that differ, each with how.
    pub different: Vec<(String, TreeDifference)>,
    /// Files only the left root holds a tree for.
    pub only_left: Vec<OneSided>,
    /// Files only the right root holds a tree for.
    pub only_right: Vec<OneSided>,
    /// Sides whose verification state leaves chunks unverified.
    pub unverified: Vec<Unverified>,
    /// Sides holding both a `.mref` and a `.mrkl` for a file whose
    /// hashes disagree, each with how.
    pub sidecar_conflicts: Vec<(String, Side, TreeDifference)>,
    /// Files a tree is made for that have none under either root, and
    /// so were not compared.
    pub uncovered: Vec<String>,
    /// Trees generated for the comparison, by side and file.
    pub generated: Vec<(Side, String)>,
}

impl HierarchyComparison {
    /// Whether the two hierarchies are shown to hold the same content:
    /// every tree on one side is on the other, equal node for node, no
    /// side's two merkle files disagree, and no state leaves a chunk
    /// unverified. Files with no tree on either side were not compared
    /// and do not enter into it; see [`HierarchyComparison::uncovered`].
    pub fn is_identical(&self) -> bool {
        self.different.is_empty()
            && self.only_left.is_empty()
            && self.only_right.is_empty()
            && self.unverified.is_empty()
            && self.sidecar_conflicts.is_empty()
    }
}

/// What a comparison does beyond reading the trees that are there.
#[derive(Debug, Clone)]
pub struct CompareOptions {
    /// Build and write a `.mref` for every file a tree is made for
    /// that has none on its side, then compare it like any other.
    pub generate: bool,
    /// Chunk size of a generated tree when the other side has no tree
    /// for the file to match.
    pub chunk_size: usize,
    /// Hash workers for generating.
    pub threads: usize,
}

impl Default for CompareOptions {
    fn default() -> Self {
        CompareOptions { generate: false, chunk_size: DEFAULT_CHUNK_SIZE, threads: 1 }
    }
}

impl MerkleTree {
    /// `(chunk size, content size, chunk count)`.
    fn geometry(&self) -> (usize, u64, usize) {
        (self.chunk_size, self.file_size, self.leaf_count)
    }

    /// Compare with `other` from the root down: a subtree whose hash
    /// agrees is not entered, so the work is proportional to what
    /// differs, not to the size of the file. `None` when the trees are
    /// equal node for node.
    fn difference_from_root(&self, other: &MerkleTree) -> Option<TreeDifference> {
        if self == other {
            return None;
        }
        if self.geometry() != other.geometry() || self.hashes.len() != other.hashes.len() {
            return Some(TreeDifference::Shape { left: self.geometry(), right: other.geometry() });
        }
        let total = self.hashes.len();
        let internal = total - self.leaf_count.next_power_of_two().min(total);
        let mut differing = Vec::new();
        let mut inconsistent = 0usize;
        let mut stack = vec![0usize];
        while let Some(node) = stack.pop() {
            if node >= internal {
                differing.push(node - internal);
                continue;
            }
            let entered = stack.len();
            for child in [2 * node + 2, 2 * node + 1] {
                if child < total && self.hashes[child] != other.hashes[child] {
                    stack.push(child);
                }
            }
            if stack.len() == entered {
                inconsistent += 1;
            }
        }
        if self.hashes[0] == other.hashes[0] {
            // Equal roots over unequal trees: nothing was entered above.
            let nodes = self.hashes.iter().zip(&other.hashes).filter(|(a, b)| a != b).count();
            return Some(TreeDifference::Inconsistent { nodes });
        }
        if inconsistent > 0 {
            return Some(TreeDifference::Inconsistent { nodes: inconsistent });
        }
        differing.sort_unstable();
        Some(TreeDifference::Chunks { differing, total: self.leaf_count, chunk_size: self.chunk_size })
    }
}

/// Load the tree a `.mrkl` verification state carries, with how many
/// of its chunks the state records as verified, and of how many.
fn load_mrkl(path: &Path) -> Result<(MerkleTree, usize, usize), String> {
    let state = vectordata::merkle::MerkleState::load(path)
        .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    let tree = MerkleTree::from_merkle_ref(&state.to_ref())?;
    Ok((tree, state.valid_count() as usize, state.shape().total_chunks as usize))
}

/// What one root holds, by forward-slashed path relative to it.
#[derive(Default)]
struct HierarchyScan {
    /// Files with a merkle companion: `(has .mref, has .mrkl)`.
    trees: BTreeMap<String, (bool, bool)>,
    /// Every regular file that is not itself a merkle file.
    files: BTreeSet<String>,
    /// The files `merkle create` makes a tree for.
    eligible: BTreeSet<String>,
}

fn rel_key(root: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(root).ok()?;
    Some(rel.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/"))
}

/// Walk `root` in full — every directory is entered, since a
/// comparison leaves nothing out, and symbolic links are not followed.
fn scan_hierarchy(root: &Path) -> Result<HierarchyScan, String> {
    fn walk(root: &Path, dir: &Path, scan: &mut HierarchyScan) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            let path = entry.path();
            if kind.is_dir() {
                walk(root, &path, scan)?;
            } else if kind.is_file()
                && let Some(rel) = rel_key(root, &path)
            {
                if let Some(base) = rel.strip_suffix(".mref") {
                    scan.trees.entry(base.to_string()).or_default().0 = true;
                } else if let Some(base) = rel.strip_suffix(".mrkl") {
                    scan.trees.entry(base.to_string()).or_default().1 = true;
                } else {
                    scan.files.insert(rel);
                }
            }
        }
        Ok(())
    }
    if !root.is_dir() {
        return Err(format!("not a directory: {}", root.display()));
    }
    let mut scan = HierarchyScan::default();
    walk(root, root, &mut scan).map_err(|e| format!("failed to walk {}: {e}", root.display()))?;
    scan.eligible = collect_eligible_files(root, 0)
        .iter()
        .filter_map(|p| rel_key(root, p))
        .filter(|rel| scan.files.contains(rel))
        .collect();
    Ok(scan)
}

/// `path` with `.ext` appended to its file name.
fn with_suffix(path: &Path, ext: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(".");
    name.push(ext);
    PathBuf::from(name)
}

/// The tree one side holds for a file. A `.mref` is the tree compared;
/// with only a `.mrkl`, the tree it carries is. A `.mrkl` that is
/// there says how much of the file is verified, and when both are
/// there they are checked against each other.
struct SideTree {
    tree: MerkleTree,
    /// `(verified, total)` chunks, when the side has a `.mrkl`.
    state: Option<(usize, usize)>,
    /// How the side's `.mref` and `.mrkl` differ, when they do.
    conflict: Option<TreeDifference>,
}

fn load_side(root: &Path, rel: &str, (has_mref, has_mrkl): (bool, bool)) -> Result<SideTree, String> {
    let file = root.join(rel);
    let state = if has_mrkl { Some(load_mrkl(&with_suffix(&file, MRKL_EXT))?) } else { None };
    match (has_mref, state) {
        (true, state) => {
            let tree = load_mref(&with_suffix(&file, MREF_EXT))?;
            let conflict = state.as_ref().and_then(|(s, _, _)| tree.difference_from_root(s));
            Ok(SideTree { tree, state: state.map(|(_, v, t)| (v, t)), conflict })
        }
        (false, Some((tree, v, t))) => Ok(SideTree { tree, state: Some((v, t)), conflict: None }),
        (false, None) => Err(format!("no merkle file for {}", file.display())),
    }
}

/// Hash `file` into a tree at `chunk_size`, on `threads` workers, with
/// a chunk progress bar labelled `label`.
fn build_tree(
    file: &Path,
    chunk_size: usize,
    threads: usize,
    ui: &veks_core::ui::UiHandle,
    label: &str,
) -> Result<MerkleTree, String> {
    let file_size = std::fs::metadata(file).map_err(|e| e.to_string())?.len();
    let total_chunks = if file_size == 0 { 1 } else { (file_size as usize).div_ceil(chunk_size) };
    let f = std::fs::File::open(file).map_err(|e| e.to_string())?;
    let bar = ui.bar_with_unit(total_chunks as u64, label, "chunks");
    let bar_ref = &bar;
    let tree = MerkleTree::from_file_parallel(&f, file_size, chunk_size, threads.max(1), |done| {
        bar_ref.set_position(done);
    });
    bar.finish();
    tree.map_err(|e| format!("hashing: {e}"))
}

/// For every file under `root` a tree is made for that has none
/// there, build one and write its `.mref` — at the chunk size of the
/// other side's tree for the file when it has one, so the two
/// correspond. A file that cannot be given a tree is returned with why.
fn generate_missing(
    side: Side,
    root: &Path,
    scan: &mut HierarchyScan,
    other_root: &Path,
    other: &HierarchyScan,
    opts: &CompareOptions,
    ui: &veks_core::ui::UiHandle,
    out: &mut HierarchyComparison,
) {
    let missing: Vec<String> = scan.eligible.iter().filter(|rel| !scan.trees.contains_key(*rel)).cloned().collect();
    for rel in missing {
        let chunk_size = other
            .trees
            .get(&rel)
            .and_then(|have| load_side(other_root, &rel, *have).ok())
            .map(|s| s.tree.chunk_size)
            .unwrap_or(opts.chunk_size);
        let file = root.join(&rel);
        let size = std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
        ui.log(&format!("  generating {side} tree: {rel} ({}, {} chunks)", format_bytes(size), format_bytes(chunk_size as u64)));
        let written = build_tree(&file, chunk_size, opts.threads, ui, &format!("{side}: {rel}"))
            .and_then(|tree| write_mref(&with_suffix(&file, MREF_EXT), &tree));
        match written {
            Ok(()) => {
                scan.trees.insert(rel.clone(), (true, false));
                out.generated.push((side, rel));
            }
            Err(e) => out
                .different
                .push((rel, TreeDifference::Unreadable(format!("could not generate the {side} tree: {e}")))),
        }
    }
}

/// Compare two directory hierarchies by their merkle trees. A file is
/// compared when either root holds a merkle companion for it — a
/// `.mref` reference tree or a `.mrkl` verification state — and its
/// two trees are compared from the root hash down. A file with a tree
/// on one side only is reported as that, with whether the other side
/// holds the file. With [`CompareOptions::generate`], every file a
/// tree is made for that lacks one on its side is given one first, so
/// the comparison covers all of them.
pub fn compare_hierarchies(
    left: &Path,
    right: &Path,
    opts: &CompareOptions,
    ui: &veks_core::ui::UiHandle,
) -> Result<HierarchyComparison, String> {
    let mut l = scan_hierarchy(left)?;
    let mut r = scan_hierarchy(right)?;
    let mut out = HierarchyComparison::default();
    if opts.generate {
        generate_missing(Side::Left, left, &mut l, right, &r, opts, ui, &mut out);
        generate_missing(Side::Right, right, &mut r, left, &l, opts, ui, &mut out);
    }
    let failed: BTreeSet<String> = out.different.iter().map(|(rel, _)| rel.clone()).collect();
    let paths: BTreeSet<&String> = l.trees.keys().chain(r.trees.keys()).collect();
    out.uncovered = l.eligible.union(&r.eligible).filter(|rel| !paths.contains(rel)).cloned().collect();

    let bar = ui.bar_with_unit(paths.len() as u64, "trees compared", "trees");
    for (done, rel) in paths.iter().enumerate() {
        let rel = (*rel).clone();
        bar.set_position(done as u64 + 1);
        if failed.contains(&rel) {
            continue;
        }
        let mut side = |which: Side, root: &Path, have: Option<&(bool, bool)>| -> Option<Result<MerkleTree, String>> {
            let have = have?;
            Some(load_side(root, &rel, *have).map(|s| {
                if let Some(conflict) = s.conflict {
                    out.sidecar_conflicts.push((rel.clone(), which, conflict));
                }
                if let Some((verified, total)) = s.state
                    && verified < total
                {
                    out.unverified.push(Unverified { path: rel.clone(), side: which, verified, total });
                }
                s.tree
            }))
        };
        let a = side(Side::Left, left, l.trees.get(&rel));
        let b = side(Side::Right, right, r.trees.get(&rel));
        match (a, b) {
            (Some(Ok(a)), Some(Ok(b))) => match a.difference_from_root(&b) {
                None => out.identical.push(rel),
                Some(d) => out.different.push((rel, d)),
            },
            (Some(Err(e)), _) | (_, Some(Err(e))) => out.different.push((rel, TreeDifference::Unreadable(e))),
            (Some(Ok(_)), None) => {
                let other_has_file = r.files.contains(&rel);
                out.only_left.push(OneSided { path: rel, other_has_file });
            }
            (None, Some(Ok(_))) => {
                let other_has_file = l.files.contains(&rel);
                out.only_right.push(OneSided { path: rel, other_has_file });
            }
            (None, None) => unreachable!("every path came from one of the two scans"),
        }
    }
    bar.finish();
    Ok(out)
}

/// Runs of consecutive chunk indices, as `first-last` or `n`, at most
/// `limit` of them.
fn chunk_runs(chunks: &[usize], limit: usize) -> String {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &c in chunks {
        match runs.last_mut() {
            Some((_, last)) if *last + 1 == c => *last = c,
            _ => runs.push((c, c)),
        }
    }
    let shown: Vec<String> = runs
        .iter()
        .take(limit)
        .map(|(a, b)| if a == b { a.to_string() } else { format!("{a}-{b}") })
        .collect();
    let more = runs.len().saturating_sub(limit);
    if more > 0 { format!("{} … and {more} more run(s)", shown.join(", ")) } else { shown.join(", ") }
}

/// Pipeline command: compare two directory hierarchies by their merkle trees.
pub struct MerkleCompareOp;

/// Creates a boxed `MerkleCompareOp` for command registration.
pub fn compare_factory() -> Box<dyn CommandOp> {
    Box::new(MerkleCompareOp)
}

impl CommandOp for MerkleCompareOp {
    fn command_path(&self) -> &str {
        "merkle compare"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_PRIMARY }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Compare two directory hierarchies by their Merkle trees".into(),
            body: format!(
                r#"# merkle compare

Compare two directory hierarchies by their Merkle trees.

## Description

Takes two directory roots and compares, file for file by path relative
to each root, the Merkle trees found beside the files. It reports the
files whose trees are identical, those that differ and how, and those
only one side holds a tree for. Without `generate` only merkle files
are read: the data they describe is not opened, so two terabyte-scale
datasets compare in the time it takes to read their trees.

## Which Files Are Compared

A file is compared when either root holds a merkle companion for it:

- `<file>.mref`, a reference tree: the hashes of the file's chunks, as
  published beside it;
- `<file>.mrkl`, a verification state: the same hashes with a bit for
  each chunk a local copy has been checked against, as a cache keeps
  beside a file it is still fetching.

Where a side has a `.mref`, that is the tree compared; with only a
`.mrkl`, the tree it carries is. A `.mrkl` that does not record every
chunk as verified is reported as unverified, since its hashes say what
the file is to be and only the verified chunks are known to be that.
A side holding both, with hashes that disagree, is reported too.

A file with a tree on one side only is reported as that, with whether
the other side holds the file without a tree or has no such file. A
file with no tree on either side is not compared; the count of those
that `merkle create` would make a tree for is reported.

With `generate`, every such file is first given a `.mref` on each side
that lacks one, written beside the file, and is then compared like any
other. A generated tree takes the chunk size of the other side's tree
for the file when there is one, and `chunk-size` otherwise. This reads
the files it generates for, in full.

## How Trees Are Compared

Both roots are walked in full; no directory is skipped and symbolic
links are not followed. Each pair of trees is compared from the root
hash down, entering only the subtrees whose hashes differ, which ends
at the chunks that differ. A pair is reported as one of:

- identical: equal node for node;
- different chunks: the same geometry and different content, with the
  count and index ranges of the chunks that differ;
- different shape: a different chunk size, content size or chunk
  count, so the chunks do not correspond;
- inconsistent: the trees differ where their children agree, so one
  of them is not the tree of its own leaves;
- unreadable: a merkle file is not one, or a tree could not be
  generated.

The result is OK when every tree on one side is on the other and
equal, no state leaves a chunk unverified, and no side's two merkle
files disagree; it is a warning otherwise.

## Data Preparation Role

`merkle compare` answers whether two copies of a dataset hold the same
content without reading the content: a local copy against a mirror of
what is published, or a copy whose trees were regenerated against the
trees it was published with. Equal trees mean equal data, chunk for
chunk; unequal ones name the files and the byte ranges to look at.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn describe_resources(&self) -> Vec<ResourceDesc> {
        vec![
            ResourceDesc { name: "threads".into(), description: "Parallel SHA-256 hash workers, when generating".into(), adjustable: true },
            ResourceDesc { name: "readahead".into(), description: "Read prefetch for merkle files and generated trees".into(), adjustable: false },
        ]
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();
        let left_str = match options.require("left") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };
        let right_str = match options.require("right") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };
        let left = resolve_path(left_str, &ctx.workspace);
        let right = resolve_path(right_str, &ctx.workspace);
        let chunk_size: usize = match options.get("chunk-size").map(str::parse).transpose() {
            Ok(c) => c.unwrap_or(DEFAULT_CHUNK_SIZE),
            Err(_) => return error_result("chunk-size must be an integer".to_string(), start),
        };
        if chunk_size == 0 || !chunk_size.is_power_of_two() {
            return error_result(format!("chunk-size must be a positive power of 2, got {chunk_size}"), start);
        }
        let opts = CompareOptions {
            generate: options.get("generate") == Some("true"),
            chunk_size,
            threads: ctx.governor.current_or("threads", ctx.threads as u64).max(1) as usize,
        };

        ctx.ui.log("MERKLE HIERARCHY COMPARISON");
        ctx.ui.log("===========================");
        ctx.ui.log(&format!("Left:  {}", left.display()));
        ctx.ui.log(&format!("Right: {}", right.display()));
        ctx.ui.log(&format!(
            "Mode:  {}",
            if opts.generate {
                "generate — files without a tree are given one, then compared"
            } else {
                "existing trees only — files with a .mref or .mrkl on either side"
            }
        ));
        ctx.ui.log("");

        let cmp = match compare_hierarchies(&left, &right, &opts, &ctx.ui) {
            Ok(c) => c,
            Err(e) => return error_result(e, start),
        };

        for (side, rel) in &cmp.generated {
            ctx.ui.log(&format!("  generated ({side}):  {rel}.{MREF_EXT}"));
        }
        for (label, list, other) in [("left", &cmp.only_left, "right"), ("right", &cmp.only_right, "left")] {
            for one in list {
                ctx.ui.log(&format!(
                    "  only in {label}: {} — {}",
                    one.path,
                    if one.other_has_file {
                        format!("{other} has the file and no tree")
                    } else {
                        format!("{other} has no such file")
                    }
                ));
            }
        }
        for (rel, how) in &cmp.different {
            ctx.ui.log(&format!("  {rel} — {how}"));
        }
        for (rel, side, how) in &cmp.sidecar_conflicts {
            ctx.ui.log(&format!("  {rel} — the {side} .mref and .mrkl disagree: {how}"));
        }
        for u in &cmp.unverified {
            ctx.ui.log(&format!(
                "  {} — the {} .mrkl vouches for {} of {} chunks",
                u.path, u.side, u.verified, u.total
            ));
        }
        if !cmp.uncovered.is_empty() {
            ctx.ui.log(&format!(
                "  {} file(s) have no tree on either side and were not compared; `generate` builds them:",
                cmp.uncovered.len()
            ));
            for rel in cmp.uncovered.iter().take(20) {
                ctx.ui.log(&format!("    {rel}"));
            }
            if cmp.uncovered.len() > 20 {
                ctx.ui.log(&format!("    ... and {} more", cmp.uncovered.len() - 20));
            }
        }
        ctx.ui.log("");
        let message = format!(
            "merkle compare: {} identical, {} different, {} only in left, {} only in right, {} unverified, {} with disagreeing merkle files, {} not compared, {} generated",
            cmp.identical.len(),
            cmp.different.len(),
            cmp.only_left.len(),
            cmp.only_right.len(),
            cmp.unverified.len(),
            cmp.sidecar_conflicts.len(),
            cmp.uncovered.len(),
            cmp.generated.len(),
        );
        ctx.ui.log(&message);
        if cmp.is_identical() {
            ctx.ui.log("Every tree on one side is on the other, and equal.");
        }
        CommandResult {
            status: if cmp.is_identical() { Status::Ok } else { Status::Warning },
            message,
            produced: cmp
                .generated
                .iter()
                .map(|(side, rel)| {
                    let root = if *side == Side::Left { &left } else { &right };
                    with_suffix(&root.join(rel), MREF_EXT)
                })
                .collect(),
            elapsed: start.elapsed(),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "left".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "First directory root".to_string(),
                extended_description: None,
                role: OptionRole::Input,
            },
            OptionDesc {
                name: "right".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "Second directory root".to_string(),
                extended_description: None,
                role: OptionRole::Input,
            },
            OptionDesc {
                name: "generate".to_string(),
                type_name: "bool".to_string(),
                required: false,
                default: Some("false".to_string()),
                description: "Write a .mref for every file lacking a tree on its side, then compare those too".to_string(),
                extended_description: None,
                role: OptionRole::Config,
            },
            OptionDesc {
                name: "chunk-size".to_string(),
                type_name: "int".to_string(),
                required: false,
                default: Some("1048576".to_string()),
                description: "Chunk size of a generated tree when the other side has none to match (power of 2)".to_string(),
                extended_description: None,
                role: OptionRole::Config,
            },
        ]
    }
}

// -- Merkle Summary command --------------------------------------------------

/// Pipeline command: display merkle tree summary.
pub struct MerkleSummaryOp;

/// Creates a boxed `MerkleSummaryOp` for command registration.
pub fn summary_factory() -> Box<dyn CommandOp> {
    Box::new(MerkleSummaryOp)
}

impl CommandOp for MerkleSummaryOp {
    fn command_path(&self) -> &str {
        "merkle summary"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_PRIMARY }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Print Merkle tree summary statistics".into(),
            body: format!(
                r#"# merkle summary

Print Merkle tree summary statistics.

## Description

Loads an `.mref` file and displays summary statistics including the
original file size, chunk size, leaf count, total node count, tree
depth, and root hash. This provides a quick overview of the tree's
structure without performing any verification.

## How It Works

The command reads the `.mref` binary file, deserializes its header
(chunk size, file size, leaf count), and computes derived metrics: the
number of internal nodes, total tree nodes, and tree depth
(log2 of the padded leaf count plus one). The root hash is extracted
from index zero of the hash array and displayed in hexadecimal.

## Data Preparation Role

`merkle summary` provides a quick sanity check on Merkle reference
files without the overhead of reading the source data. It is useful
for confirming that an `.mref` was created correctly (right chunk
size, expected file size), for comparing tree sizes across different
files, and for obtaining root hashes to include in dataset manifests
or integrity reports.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let source_str = match options.require("source") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };

        let mref_path = resolve_mref_path(source_str, &ctx.workspace);

        let tree = match load_mref(&mref_path) {
            Ok(t) => t,
            Err(e) => return error_result(e, start),
        };

        let mref_size = std::fs::metadata(&mref_path)
            .map(|m| m.len())
            .unwrap_or(0);

        let padded_leaves = tree.leaf_count.next_power_of_two();
        let internal_count = padded_leaves - 1;
        let total_nodes = internal_count + padded_leaves;

        ctx.ui.log("MERKLE REFERENCE FILE SUMMARY");
        ctx.ui.log("============================");
        ctx.ui.log(&format!("File: {}", mref_path.display()));
        ctx.ui.log(&format!("File Size: {} bytes", mref_size));
        ctx.ui.log(&format!("Content File Size: {} bytes", tree.file_size));
        ctx.ui.log(&format!("Chunk Size: {} bytes", tree.chunk_size));
        ctx.ui.log(&format!("Number of Chunks: {}", tree.leaf_count));
        ctx.ui.log("");
        ctx.ui.log("Tree Shape:");
        ctx.ui.log(&format!("  Leaf Nodes: {}", tree.leaf_count));
        ctx.ui.log(&format!("  Padded Leaves: {}", padded_leaves));
        ctx.ui.log(&format!("  Internal Nodes: {}", internal_count));
        ctx.ui.log(&format!("  Total Nodes: {}", total_nodes));
        ctx.ui.log(&format!("  Tree Depth: {}", (padded_leaves as f64).log2().ceil() as usize + 1));
        ctx.ui.log("");
        ctx.ui.log(&format!("Root Hash: {}", hex::encode(tree.root_hash())));

        let ratio = if tree.file_size > 0 {
            (mref_size as f64 / tree.file_size as f64) * 100.0
        } else {
            0.0
        };
        ctx.ui.log(&format!("Size Ratio: {:.2}% of content file", ratio));

        CommandResult {
            status: Status::Ok,
            message: format!(
                "merkle summary: {} chunks, {} nodes, root={}",
                tree.leaf_count,
                total_nodes,
                &hex::encode(tree.root_hash())[..16]
            ),
            produced: vec![],
            elapsed: start.elapsed(),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![OptionDesc {
            name: "source".to_string(),
            type_name: "Path".to_string(),
            required: true,
            default: None,
            description: "File or .mref path to summarize".to_string(),
            extended_description: None,
                role: OptionRole::Input,
    }]
    }
}

// -- Merkle Treeview command -------------------------------------------------

/// Pipeline command: ASCII tree visualization of a merkle tree.
pub struct MerkleTreeviewOp;

/// Creates a boxed `MerkleTreeviewOp` for command registration.
pub fn treeview_factory() -> Box<dyn CommandOp> {
    Box::new(MerkleTreeviewOp)
}

impl CommandOp for MerkleTreeviewOp {
    fn command_path(&self) -> &str {
        "merkle treeview"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_PRIMARY }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Display Merkle tree structure visually".into(),
            body: format!(
                r#"# merkle treeview

Display Merkle tree structure visually.

## Description

Loads an `.mref` file and renders the tree structure as an indented
diagram using box-drawing characters, showing hash prefixes for both
internal nodes and leaf nodes. The display depth and starting node
are configurable.

## How It Works

The command loads the Merkle tree from the `.mref` file, then
recursively renders the tree starting from the specified base node.
Each node is displayed with its index and a truncated hex hash prefix
(configurable length). Internal nodes show their children with
box-drawing connectors, while leaf nodes show the leaf index. The
rendering stops at the configured depth limit, displaying an
ellipsis for deeper subtrees.

## Data Preparation Role

`merkle treeview` is a visual diagnostic tool for understanding the
hierarchical structure of a Merkle tree. It is particularly useful for
verifying that the tree was constructed correctly, for understanding
how specific chunks map to internal nodes, and for educational
purposes when explaining how Merkle integrity verification works in
the dataset pipeline.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let source_str = match options.require("source") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };

        let hash_length: usize = options
            .get("hash-length")
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let levels: usize = options
            .get("levels")
            .and_then(|s| s.parse().ok())
            .unwrap_or(4);
        let base_node: usize = options
            .get("base")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let mref_path = resolve_mref_path(source_str, &ctx.workspace);

        let tree = match load_mref(&mref_path) {
            Ok(t) => t,
            Err(e) => return error_result(e, start),
        };

        let padded_leaves = tree.leaf_count.next_power_of_two();
        let internal_count = padded_leaves - 1;
        let total_nodes = tree.hashes.len();

        if base_node >= total_nodes {
            return error_result(
                format!("base node {} out of range (total nodes: {})", base_node, total_nodes),
                start,
            );
        }

        ctx.ui.log("Merkle Tree Visualization");
        ctx.ui.log("------------------------");
        ctx.ui.log(&format!("Base node: {}", base_node));
        ctx.ui.log(&format!("Levels: {}", levels));
        ctx.ui.log("");

        render_tree_node(
            &tree.hashes,
            base_node,
            internal_count,
            total_nodes,
            hash_length,
            levels,
            0,
            "",
            "",
        );

        CommandResult {
            status: Status::Ok,
            message: format!(
                "merkle treeview: {} nodes displayed from base {}",
                total_nodes.min(2usize.pow(levels as u32)),
                base_node
            ),
            produced: vec![],
            elapsed: start.elapsed(),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "source".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "File or .mref path to visualize".to_string(),
                extended_description: None,
                        role: OptionRole::Input,
        },
            OptionDesc {
                name: "hash-length".to_string(),
                type_name: "int".to_string(),
                required: false,
                default: Some("16".to_string()),
                description: "Bytes of hash to display per node".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
            OptionDesc {
                name: "levels".to_string(),
                type_name: "int".to_string(),
                required: false,
                default: Some("4".to_string()),
                description: "Depth of tree to render".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
            OptionDesc {
                name: "base".to_string(),
                type_name: "int".to_string(),
                required: false,
                default: Some("0".to_string()),
                description: "Tree node index to start rendering from".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
        ]
    }
}

/// Recursively render a tree node with box-drawing characters.
fn render_tree_node(
    hashes: &[[u8; HASH_SIZE]],
    node: usize,
    internal_count: usize,
    total_nodes: usize,
    hash_length: usize,
    max_levels: usize,
    depth: usize,
    prefix: &str,
    child_prefix: &str,
) {
    if node >= total_nodes {
        return;
    }

    let is_leaf = node >= internal_count;
    let hash_str = format_hash(&hashes[node], hash_length);

    let label = if is_leaf {
        let leaf_idx = node - internal_count;
        format!("Leaf {}: {}", leaf_idx, hash_str)
    } else {
        format!("Node {}: {}", node, hash_str)
    };

    log::info!("{}{}", prefix, label);

    if is_leaf || depth + 1 >= max_levels {
        if !is_leaf {
            log::info!("{}    ... (deeper levels not shown)", child_prefix);
        }
        return;
    }

    let left = 2 * node + 1;
    let right = 2 * node + 2;

    if left < total_nodes && right < total_nodes {
        render_tree_node(
            hashes,
            left,
            internal_count,
            total_nodes,
            hash_length,
            max_levels,
            depth + 1,
            &format!("{}\u{251c}\u{2500}\u{2500} ", child_prefix),
            &format!("{}\u{2502}   ", child_prefix),
        );
        render_tree_node(
            hashes,
            right,
            internal_count,
            total_nodes,
            hash_length,
            max_levels,
            depth + 1,
            &format!("{}\u{2514}\u{2500}\u{2500} ", child_prefix),
            &format!("{}    ", child_prefix),
        );
    } else if left < total_nodes {
        render_tree_node(
            hashes,
            left,
            internal_count,
            total_nodes,
            hash_length,
            max_levels,
            depth + 1,
            &format!("{}\u{2514}\u{2500}\u{2500} ", child_prefix),
            &format!("{}    ", child_prefix),
        );
    }
}

/// Format a hash as hex, truncated to `max_bytes` bytes.
fn format_hash(hash: &[u8; HASH_SIZE], max_bytes: usize) -> String {
    let show = max_bytes.min(HASH_SIZE);
    let hex_str = hex::encode(&hash[..show]);
    if show < HASH_SIZE {
        format!("{}...", hex_str)
    } else {
        hex_str
    }
}

// -- Merkle Path command -----------------------------------------------------

/// Pipeline command: show authentication path from leaf to root.
pub struct MerklePathOp;

/// Creates a boxed `MerklePathOp` for command registration.
pub fn path_factory() -> Box<dyn CommandOp> {
    Box::new(MerklePathOp)
}

impl CommandOp for MerklePathOp {
    fn command_path(&self) -> &str {
        "merkle path"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_PRIMARY }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Show the hash path for a specific chunk".into(),
            body: format!(
                r#"# merkle path

Show the hash path for a specific chunk.

## Description

Displays the authentication path from a specific leaf chunk up to
the root of the Merkle tree, showing the hash at each level. This
is the sequence of hashes that would be needed to independently
verify the integrity of a single chunk.

## How It Works

The command loads the `.mref` file and locates the leaf node
corresponding to the given chunk index. Starting from that leaf, it
walks up the tree by repeatedly computing the parent index
(`(node - 1) / 2`) and recording the hash at each level. The path
is displayed from leaf to root, with each level labeled. The root
hash is the final entry in the path.

## Data Preparation Role

`merkle path` is useful for debugging chunk-level integrity issues.
When `merkle verify` reports a corrupted chunk, `merkle path` shows
the exact chain of hashes from that chunk to the root, making it
possible to trace where in the tree the mismatch propagates. It also
demonstrates the logarithmic proof property of Merkle trees: verifying
a single chunk requires only O(log N) hashes rather than re-reading
the entire file.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let source_str = match options.require("source") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };
        let chunk_index: usize = match options.require("chunk") {
            Ok(s) => match s.parse() {
                Ok(n) => n,
                _ => return error_result(format!("invalid chunk index: '{}'", s), start),
            },
            Err(e) => return error_result(e, start),
        };

        let mref_file = resolve_mref_path(source_str, &ctx.workspace);

        let tree = match load_mref(&mref_file) {
            Ok(t) => t,
            Err(e) => return error_result(e, start),
        };

        if chunk_index >= tree.leaf_count {
            return error_result(
                format!(
                    "chunk index {} out of range (leaf count: {})",
                    chunk_index, tree.leaf_count
                ),
                start,
            );
        }

        // Compute path from leaf to root
        let padded_leaves = tree.leaf_count.next_power_of_two();
        let internal_count = padded_leaves - 1;
        let mut node_idx = internal_count + chunk_index;

        let mut path_hashes: Vec<(String, [u8; HASH_SIZE])> = Vec::new();
        path_hashes.push((format!("Leaf {}", chunk_index), tree.hashes[node_idx]));

        let mut level = 1;
        while node_idx > 0 {
            node_idx = (node_idx - 1) / 2;
            let label = if node_idx == 0 {
                "Root".to_string()
            } else {
                format!("Level {}", level)
            };
            path_hashes.push((label, tree.hashes[node_idx]));
            level += 1;
        }

        ctx.ui.log(&format!("Authentication path for chunk {} to root:", chunk_index));
        for (label, hash) in &path_hashes {
            ctx.ui.log(&format!("  {:>10}: {}", label, hex::encode(hash)));
        }

        CommandResult {
            status: Status::Ok,
            message: format!(
                "merkle path: chunk {} → root ({} levels)",
                chunk_index,
                path_hashes.len()
            ),
            produced: vec![],
            elapsed: start.elapsed(),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "source".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "File or .mref path".to_string(),
                extended_description: None,
                        role: OptionRole::Input,
        },
            OptionDesc {
                name: "chunk".to_string(),
                type_name: "int".to_string(),
                required: true,
                default: None,
                description: "Chunk (leaf) index to show path for".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
        ]
    }
}

// -- Shared helpers ----------------------------------------------------------

/// Resolve a path that might be a base file or .mref file.
fn resolve_mref_path(path_str: &str, workspace: &Path) -> PathBuf {
    let base = resolve_path(path_str, workspace);

    // If it already ends in .mref, use as-is
    if base.extension().and_then(|e| e.to_str()) == Some(MREF_EXT) {
        return base;
    }

    // Try appending .mref
    let with_mref = mref_path(&base);
    if with_mref.exists() {
        return with_mref;
    }

    // Return the original path (will fail later with appropriate error)
    base
}

/// Load a merkle tree from an .mref file.
fn load_mref(path: &Path) -> Result<MerkleTree, String> {
    let data = std::fs::read(path)
        .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    MerkleTree::from_bytes(&data)
}

/// Render a braille visualization of which positions are set.
fn render_braille_bitset(set_positions: &[usize], total: usize) -> String {
    if total == 0 {
        return String::new();
    }

    // Each braille character represents 2 columns × 4 rows = 8 dots
    // We map positions to a single row, so each char covers 2 positions
    let char_count = total.div_ceil(2);
    let mut result = String::with_capacity(char_count * 3);

    // Build a bitset
    let mut bits = vec![false; total];
    for &pos in set_positions {
        if pos < total {
            bits[pos] = true;
        }
    }

    // Braille base: U+2800
    // Dot positions for our 1-row display: left dot = bit 0 (0x01), right dot = bit 3 (0x08)
    for i in (0..total).step_by(2) {
        let mut code: u32 = 0x2800;
        if bits[i] {
            code |= 0x01; // left dot
        }
        if i + 1 < total && bits[i + 1] {
            code |= 0x08; // right dot
        }
        if let Some(c) = char::from_u32(code) {
            result.push(c);
        }
    }

    result
}

// -- Hex encoding helper (avoid adding hex crate dependency) ------------------

mod hex {
    pub fn encode(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{:02x}", b)).collect()
    }
}

fn format_bytes(bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    if bytes >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

/// Recursively collect files eligible for merkle tree creation.
///
/// Walks a directory tree, skipping hidden directories (dot-prefixed),
/// `.mref` files, and files below `min_size`. Returns paths sorted for
/// deterministic ordering.
fn collect_eligible_files(dir: &Path, min_size: u64) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut orphans = Vec::new();
    collect_eligible_recursive(dir, min_size, &mut files, &mut orphans);
    files.sort();
    files
}

/// The `.mref` sidecars under `dir` that describe nothing, each with
/// why: its base file is merkle-exempt (a document's, an
/// infrastructure file's, left by an earlier rule), or it is gone. They
/// say nothing a reader uses and the step removes them.
fn collect_orphan_sidecars(dir: &Path) -> Vec<(PathBuf, &'static str)> {
    let mut files = Vec::new();
    let mut orphans = Vec::new();
    collect_eligible_recursive(dir, 0, &mut files, &mut orphans);
    let mut out: Vec<(PathBuf, &'static str)> = orphans
        .into_iter()
        .map(|p| {
            let gone = !p.with_extension("").exists();
            (p, if gone { "its file is gone" } else { "its file is not merkled" })
        })
        .collect();
    out.sort();
    out
}

fn collect_eligible_recursive(dir: &Path, min_size: u64, files: &mut Vec<PathBuf>, orphans: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();

        if path.is_dir() {
            if veks_core::filters::is_excluded_dir(&name_str) { continue; }
            collect_eligible_recursive(&path, min_size, files, orphans);
        } else {
            if let Some(base) = name_str.strip_suffix(".mref")
                && ((veks_core::filters::is_merkle_exempt(base) && !veks_core::filters::is_derived_sidecar(base))
                    || !path.with_extension("").exists())
            {
                orphans.push(path);
                continue;
            }
            if veks_core::filters::is_merkle_exempt(&name_str) { continue; }
            let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            if size >= min_size {
                files.push(path);
            }
        }
    }
}

fn resolve_path(path_str: &str, workspace: &Path) -> PathBuf {
    let p = PathBuf::from(path_str);
    if p.is_absolute() {
        p
    } else {
        workspace.join(p)
    }
}

fn error_result(message: String, start: Instant) -> CommandResult {
    CommandResult {
        status: Status::Error,
        message,
        produced: vec![],
        elapsed: start.elapsed(),
    }
}

// -- Merkle spoilbits command -------------------------------------------------

/// Pipeline command: corrupt merkle tree leaf bits to simulate data corruption.
pub struct MerkleSpoilbitsOp;

/// Creates a boxed `MerkleSpoilbitsOp` for command registration.
pub fn spoilbits_factory() -> Box<dyn CommandOp> {
    Box::new(MerkleSpoilbitsOp)
}

impl CommandOp for MerkleSpoilbitsOp {
    fn command_path(&self) -> &str {
        "merkle spoilbits"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_ADVANCED }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Report bit-level differences between trees".into(),
            body: format!(
                r#"# merkle spoilbits

Report bit-level differences between trees.

## Description

Deliberately corrupts leaf node hashes in an `.mref` file to simulate
data corruption at the bit level. A configurable percentage of leaf
nodes are zeroed out and the internal tree nodes are recomputed. This
is a testing tool for validating that `merkle verify` correctly
detects and localizes corruption.

## How It Works

The command loads the `.mref` file, selects a seeded-random subset
of leaf nodes (controlled by `percentage` and `seed`), replaces their
hashes with all-zero bytes, then recomputes all internal node hashes
bottom-up to produce a self-consistent but intentionally corrupted
tree. The modified tree is written back to the `.mref` file. In
`dryrun` mode the command previews which leaves would be corrupted
without modifying the file.

## Data Preparation Role

`merkle spoilbits` is a testing and validation tool used to confirm
that the Merkle verification pipeline works correctly. By introducing
known corruption at the hash level (without modifying the source file),
you can verify that `merkle verify` detects the expected number of
mismatched chunks and that `merkle diff` correctly identifies the
corrupted regions. This is typically used during pipeline development
and integration testing rather than in production dataset preparation.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let input_str = match options.require("source") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };
        let percentage: f64 = options
            .get("percentage")
            .and_then(|s| s.parse().ok())
            .unwrap_or(10.0);
        let seed: u64 = options
            .get("seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42);
        let dryrun = options.get("dryrun") == Some("true");

        let mref_path = resolve_mref_path(input_str, &ctx.workspace);
        let tree = match load_mref(&mref_path) {
            Ok(t) => t,
            Err(e) => return error_result(e, start),
        };

        let leaf_count = tree.leaf_count;
        let internal_count = tree.hashes.len() - leaf_count;

        // Determine which leaves to spoil
        let spoil_count = ((leaf_count as f64 * percentage / 100.0).ceil() as usize).max(1).min(leaf_count);

        // Use simple seeded selection
        let mut selected = Vec::new();
        let mut rng_state = seed;
        while selected.len() < spoil_count {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let idx = (rng_state >> 33) as usize % leaf_count;
            if !selected.contains(&idx) {
                selected.push(idx);
            }
        }
        selected.sort();

        if dryrun {
            ctx.ui.log(&format!("Dry run: would spoil {} of {} leaf nodes ({:.1}%)", spoil_count, leaf_count, percentage));
            for &idx in &selected {
                let abs_idx = internal_count + idx;
                let hash = &tree.hashes[abs_idx];
                ctx.ui.log(&format!("  leaf {} (node {}): {}", idx, abs_idx, format_hash(hash, 8)));
            }
            return CommandResult {
                status: Status::Ok,
                message: format!("dry run: {} leaves would be spoiled", spoil_count),
                produced: vec![],
                elapsed: start.elapsed(),
            };
        }

        // Actually spoil: zero out selected leaf hashes and recompute parents
        let mut spoiled = tree;
        for &idx in &selected {
            let abs_idx = internal_count + idx;
            spoiled.hashes[abs_idx] = [0u8; HASH_SIZE];
        }
        // Recompute internal nodes bottom-up
        recompute_internal_nodes(&mut spoiled);

        // Write back
        if let Err(e) = write_mref(&mref_path, &spoiled) {
            return error_result(e, start);
        }

        ctx.ui.log(&format!("Spoiled {} of {} leaf nodes in {}", spoil_count, leaf_count, mref_path.display()));

        CommandResult {
            status: Status::Ok,
            message: format!("spoiled {} leaves", spoil_count),
            produced: vec![mref_path],
            elapsed: start.elapsed(),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "source".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "Path to .mref file or source file".to_string(),
                extended_description: None,
                        role: OptionRole::Input,
        },
            OptionDesc {
                name: "percentage".to_string(),
                type_name: "float".to_string(),
                required: false,
                default: Some("10".to_string()),
                description: "Percentage of leaf nodes to invalidate (0-100)".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
            OptionDesc {
                name: "seed".to_string(),
                type_name: "int".to_string(),
                required: false,
                default: Some("42".to_string()),
                description: "Random seed for reproducible selection".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
            OptionDesc {
                name: "dryrun".to_string(),
                type_name: "bool".to_string(),
                required: false,
                default: Some("false".to_string()),
                description: "Preview changes without modifying".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
        ]
    }
}

// -- Merkle spoilchunks command -----------------------------------------------

/// Pipeline command: corrupt merkle leaf bits AND the corresponding source file chunks.
pub struct MerkleSpoilchunksOp;

/// Creates a boxed `MerkleSpoilchunksOp` for command registration.
pub fn spoilchunks_factory() -> Box<dyn CommandOp> {
    Box::new(MerkleSpoilchunksOp)
}

impl CommandOp for MerkleSpoilchunksOp {
    fn command_path(&self) -> &str {
        "merkle spoilchunks"
    }

    fn category(&self) -> &'static dyn veks_completion::CategoryTag {
        &crate::pipeline::command::CAT_MERKLE
    }

    fn level(&self) -> &'static dyn veks_completion::LevelTag { &crate::pipeline::command::LVL_ADVANCED }

    fn command_doc(&self) -> CommandDoc {
        let options = self.describe_options();
        CommandDoc {
            summary: "Report chunk-level differences between trees".into(),
            body: format!(
                r#"# merkle spoilchunks

Report chunk-level differences between trees.

## Description

Deliberately corrupts random byte ranges in the actual source file
and rebuilds the Merkle tree to verify that corruption is detected
and localized to the correct chunks. Unlike `spoilbits` which only
modifies the `.mref` hashes, `spoilchunks` modifies the real data
file to simulate realistic storage corruption.

## How It Works

The command reads the source file into memory, selects a seeded-random
subset of chunks (controlled by `percentage` and `seed`), and XOR-flips
a configurable number of bytes within each selected chunk. The modified
data is written back to the source file. The Merkle tree is then
rebuilt from the corrupted data and compared against the original
`.mref` to confirm that exactly the expected chunks are flagged as
changed.

## Data Preparation Role

`merkle spoilchunks` is a more thorough testing tool than `spoilbits`
because it corrupts the actual file data rather than just the hash
reference. This validates the full round-trip: corrupted data leads to
different chunk hashes, which leads to different leaf nodes, which
propagates up to the root. It is used during pipeline integration
testing to ensure that the `merkle verify` step would catch real-world
corruption scenarios such as disk bit-rot or truncated downloads.

## Options

{}"#,
                render_options_table(&options)
            ),
        }
    }

    fn execute(&mut self, options: &Options, ctx: &mut StreamContext) -> CommandResult {
        let start = Instant::now();

        let input_str = match options.require("source") {
            Ok(s) => s,
            Err(e) => return error_result(e, start),
        };
        let percentage: f64 = options
            .get("percentage")
            .and_then(|s| s.parse().ok())
            .unwrap_or(10.0);
        let bytes_to_corrupt: usize = options
            .get("bytes-to-corrupt")
            .and_then(|s| s.parse().ok())
            .unwrap_or(1);
        let seed: u64 = options
            .get("seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42);
        let dryrun = options.get("dryrun") == Some("true");

        // Resolve the source file and mref
        let input_path = resolve_path_ws(input_str, &ctx.workspace);
        let source_path = if input_path.extension().is_some_and(|e| e == MREF_EXT) {
            input_path.with_extension("")
        } else {
            input_path.clone()
        };
        let mref_path = PathBuf::from(format!("{}.{}", source_path.display(), MREF_EXT));

        if !source_path.exists() {
            return error_result(format!("source file not found: {}", source_path.display()), start);
        }

        let tree = match load_mref(&mref_path) {
            Ok(t) => t,
            Err(e) => return error_result(e, start),
        };

        let leaf_count = tree.leaf_count;
        let chunk_size = tree.chunk_size;
        let internal_count = tree.hashes.len() - leaf_count;

        let spoil_count = ((leaf_count as f64 * percentage / 100.0).ceil() as usize).max(1).min(leaf_count);

        // Select leaves using seeded selection
        let mut selected = Vec::new();
        let mut rng_state = seed;
        while selected.len() < spoil_count {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let idx = (rng_state >> 33) as usize % leaf_count;
            if !selected.contains(&idx) {
                selected.push(idx);
            }
        }
        selected.sort();

        if dryrun {
            ctx.ui.log(&format!("Dry run: would spoil {} chunks ({} bytes each) in {}", spoil_count, bytes_to_corrupt, source_path.display()));
            for &idx in &selected {
                let offset = idx * chunk_size;
                ctx.ui.log(&format!("  chunk {}: offset {} ({} bytes to corrupt)", idx, offset, bytes_to_corrupt));
            }
            return CommandResult {
                status: Status::Ok,
                message: format!("dry run: {} chunks would be corrupted", spoil_count),
                produced: vec![],
                elapsed: start.elapsed(),
            };
        }

        // Read source file, corrupt chunks, write back
        let mut data = match std::fs::read(&source_path) {
            Ok(d) => d,
            Err(e) => return error_result(format!("read error: {}", e), start),
        };

        for &idx in &selected {
            let offset = idx * chunk_size;
            let end = (offset + chunk_size).min(data.len());
            let corrupt_end = (offset + bytes_to_corrupt).min(end);
            for byte in &mut data[offset..corrupt_end] {
                *byte ^= 0xFF; // Flip all bits
            }
        }

        if let Err(e) = std::fs::write(&source_path, &data) {
            return error_result(format!("write error: {}", e), start);
        }

        // Also spoil the merkle tree
        let mut spoiled = tree;
        for &idx in &selected {
            let abs_idx = internal_count + idx;
            spoiled.hashes[abs_idx] = [0u8; HASH_SIZE];
        }
        recompute_internal_nodes(&mut spoiled);

        if let Err(e) = write_mref(&mref_path, &spoiled) {
            return error_result(e, start);
        }

        ctx.ui.log(&format!(
            "Corrupted {} chunks ({} bytes each) in {}",
            spoil_count, bytes_to_corrupt, source_path.display()
        ));

        CommandResult {
            status: Status::Ok,
            message: format!("corrupted {} chunks", spoil_count),
            produced: vec![source_path, mref_path],
            elapsed: start.elapsed(),
        }
    }

    fn describe_options(&self) -> Vec<OptionDesc> {
        vec![
            OptionDesc {
                name: "source".to_string(),
                type_name: "Path".to_string(),
                required: true,
                default: None,
                description: "Path to source file or .mref file".to_string(),
                extended_description: None,
                        role: OptionRole::Input,
        },
            OptionDesc {
                name: "percentage".to_string(),
                type_name: "float".to_string(),
                required: false,
                default: Some("10".to_string()),
                description: "Percentage of chunks to corrupt (0-100)".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
            OptionDesc {
                name: "bytes-to-corrupt".to_string(),
                type_name: "int".to_string(),
                required: false,
                default: Some("1".to_string()),
                description: "Number of bytes to corrupt per chunk".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
            OptionDesc {
                name: "seed".to_string(),
                type_name: "int".to_string(),
                required: false,
                default: Some("42".to_string()),
                description: "Random seed for reproducible selection".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
            OptionDesc {
                name: "dryrun".to_string(),
                type_name: "bool".to_string(),
                required: false,
                default: Some("false".to_string()),
                description: "Preview changes without modifying".to_string(),
                extended_description: None,
                        role: OptionRole::Config,
        },
        ]
    }
}

/// Recompute internal nodes of a merkle tree from its leaves bottom-up.
fn recompute_internal_nodes(tree: &mut MerkleTree) {
    let total = tree.hashes.len();
    if total <= 1 {
        return;
    }
    // Internal nodes: indices 0..internal_count
    // For node i, children are at 2*i+1 and 2*i+2
    let internal_count = total - tree.leaf_count;
    for i in (0..internal_count).rev() {
        let left = 2 * i + 1;
        let right = 2 * i + 2;
        let mut hasher = Sha256::new();
        if left < total {
            hasher.update(tree.hashes[left]);
        }
        if right < total {
            hasher.update(tree.hashes[right]);
        }
        let result = hasher.finalize();
        tree.hashes[i].copy_from_slice(&result);
    }
}

/// Write a merkle tree to an .mref file using the existing serialization format.
fn write_mref(path: &Path, tree: &MerkleTree) -> Result<(), String> {
    let bytes = tree.to_bytes();
    std::fs::write(path, &bytes)
        .map_err(|e| format!("failed to write {}: {}", path.display(), e))
}

/// Create a merkle `.mref` file for a single file on disk.
///
/// Uses the default 1 MiB chunk size. The `.mref` is written as a sibling
/// file (e.g., `catalog.json` → `catalog.json.mref`). Intended for small
/// infrastructure files (catalogs) that are generated outside the normal
/// merkle pipeline step.
pub fn create_mref_for_file(file_path: &Path) -> Result<PathBuf, String> {
    let data = std::fs::read(file_path)
        .map_err(|e| format!("read {}: {}", file_path.display(), e))?;
    let tree = MerkleTree::from_data(&data, DEFAULT_CHUNK_SIZE);
    let mref_path = file_path.with_extension(
        format!("{}.{}", file_path.extension().and_then(|e| e.to_str()).unwrap_or(""), MREF_EXT)
    );
    write_mref(&mref_path, &tree)?;
    Ok(mref_path)
}

fn resolve_path_ws(path_str: &str, workspace: &Path) -> PathBuf {
    let p = PathBuf::from(path_str);
    if p.is_absolute() {
        p
    } else {
        workspace.join(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::command::StreamContext;
    use crate::pipeline::progress::ProgressLog;
    use indexmap::IndexMap;

    fn test_ctx(dir: &Path) -> StreamContext {
        StreamContext {
            attributes: Vec::new(),
            dataset_name: String::new(),
            profile: String::new(),
            profile_names: vec![],
            workspace: dir.to_path_buf(),
            cache: dir.join(".cache"),
            defaults: IndexMap::new(),
            dry_run: false,
            progress: ProgressLog::new(),
            threads: 1,
            step_id: String::new(),
            governor: crate::pipeline::resource::ResourceGovernor::default_governor(),
            ui: veks_core::ui::UiHandle::new(std::sync::Arc::new(veks_core::ui::TestSink::new())),
            status_interval: std::time::Duration::from_secs(1),
            estimated_total_steps: 0,
            provenance_selector: crate::pipeline::provenance::ProvenanceFlags::STRICT,
        }
    }

    #[test]
    fn test_merkle_tree_roundtrip() {
        let data = b"Hello, world! This is test data for merkle tree.";
        let tree = MerkleTree::from_data(data, 16);
        assert!(tree.leaf_count > 0);
        assert!(!tree.hashes.is_empty());

        let bytes = tree.to_bytes();
        let restored = MerkleTree::from_bytes(&bytes).unwrap();
        assert_eq!(tree, restored);
    }

    #[test]
    fn test_merkle_tree_detects_corruption() {
        let data1 = b"original content here";
        let data2 = b"modified content here";
        let tree1 = MerkleTree::from_data(data1, 8);
        let tree2 = MerkleTree::from_data(data2, 8);

        assert_ne!(tree1.root_hash(), tree2.root_hash());
        let mismatches = tree1.find_mismatches(&tree2);
        assert!(!mismatches.is_empty());
    }

    #[test]
    fn test_merkle_tree_identical() {
        let data = b"same content";
        let tree1 = MerkleTree::from_data(data, 8);
        let tree2 = MerkleTree::from_data(data, 8);
        assert_eq!(tree1, tree2);
        assert!(tree1.find_mismatches(&tree2).is_empty());
    }

    /// **A sidecar whose file is gone is removed**, and one whose file is
    /// there is kept: once the catalog generator removes a
    /// `knn_entries.yaml` that could list nothing, its `.mref` describes
    /// nothing and must not be published beside the absence.
    #[test]
    fn a_sidecar_of_a_file_that_is_gone_is_removed() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);
        std::fs::write(ws.join("kept.dat"), b"data that stays, for its merkle tree").unwrap();
        std::fs::write(ws.join("knn_entries.yaml"), b"\"d:default\":\n  base: b.fvec\n").unwrap();
        let mut opts = Options::new();
        opts.set("source", ws.to_string_lossy().to_string());
        opts.set("min-size", "0");
        assert_eq!(MerkleCreateOp.execute(&opts, &mut ctx).status, Status::Ok);
        assert!(ws.join("kept.dat.mref").exists());
        assert!(ws.join("knn_entries.yaml.mref").exists());

        std::fs::remove_file(ws.join("knn_entries.yaml")).unwrap();
        assert_eq!(MerkleCreateOp.execute(&opts, &mut ctx).status, Status::Ok);
        assert!(!ws.join("knn_entries.yaml.mref").exists(), "the sidecar of a file that is gone stays");
        assert!(ws.join("kept.dat.mref").exists(), "a sidecar of a file that is there is kept");
    }

    #[test]
    fn test_merkle_create_and_verify() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        // Create a test file
        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"test data for merkle verification").unwrap();

        // Create merkle reference
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk-size", "16");

        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        let result = create_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok);
        assert!(!result.produced.is_empty());

        // Verify should pass
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());

        let mut verify_op = MerkleVerifyOp;
        let result = verify_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "verify failed: {}", result.message);
    }

    #[test]
    fn test_merkle_verify_detects_modification() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"original file content here").unwrap();

        // Create reference
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk-size", "8");
        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&opts, &mut ctx);

        // Modify the file
        std::fs::write(&source, b"modified file content here").unwrap();

        // Verify should fail
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        let mut verify_op = MerkleVerifyOp;
        let result = verify_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Error);
        assert!(result.message.contains("mismatched"));
    }

    #[test]
    fn test_merkle_verify_no_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"data").unwrap();

        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        let mut verify_op = MerkleVerifyOp;
        let result = verify_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Error);
        assert!(result.message.contains("no merkle reference"));
    }

    #[test]
    fn test_mref_path() {
        let p = PathBuf::from("/data/file.fvec");
        assert_eq!(mref_path(&p), PathBuf::from("/data/file.fvec.mref"));
    }

    #[test]
    fn test_chunk_size_validation() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"data").unwrap();

        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk-size", "100"); // not power of 2

        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        let result = create_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Error);
        assert!(result.message.contains("power of 2"));
    }

    #[test]
    fn test_hex_encode() {
        assert_eq!(hex::encode(&[0xde, 0xad, 0xbe, 0xef]), "deadbeef");
        assert_eq!(hex::encode(&[0, 255]), "00ff");
    }

    #[test]
    fn test_merkle_diff_identical() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"test data for diff comparison").unwrap();

        // Create reference
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk-size", "8");
        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&opts, &mut ctx);

        // Copy mref to another name
        let mref1 = mref_path(&source);
        let mref2 = ws.join("testfile.dat.copy.mref");
        std::fs::copy(&mref1, &mref2).unwrap();

        // Diff should show no differences
        let mut opts = Options::new();
        opts.set("file1", mref1.to_string_lossy().to_string());
        opts.set("file2", mref2.to_string_lossy().to_string());

        let mut diff_op = MerkleDiffOp;
        let result = diff_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok);
        assert!(result.message.contains("no differences"));
    }

    #[test]
    fn test_merkle_diff_different() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        // Create two different files
        let file1 = ws.join("file1.dat");
        let file2 = ws.join("file2.dat");
        std::fs::write(&file1, b"original content 12345678").unwrap();
        std::fs::write(&file2, b"modified content 12345678").unwrap();

        // Create references for both
        let mut opts = Options::new();
        opts.set("source", file1.to_string_lossy().to_string());
        opts.set("chunk-size", "8");
        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&opts, &mut ctx);

        let mut opts = Options::new();
        opts.set("source", file2.to_string_lossy().to_string());
        opts.set("chunk-size", "8");
        opts.set("min-size", "0");
        create_op.execute(&opts, &mut ctx);

        // Diff should find mismatches
        let mref1 = mref_path(&file1);
        let mref2 = mref_path(&file2);
        let mut opts = Options::new();
        opts.set("file1", mref1.to_string_lossy().to_string());
        opts.set("file2", mref2.to_string_lossy().to_string());

        let mut diff_op = MerkleDiffOp;
        let result = diff_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Warning);
        assert!(result.message.contains("mismatched"));
    }

    #[test]
    fn test_merkle_summary() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"some content for summary display").unwrap();

        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk-size", "8");
        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&opts, &mut ctx);

        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());

        let mut summary_op = MerkleSummaryOp;
        let result = summary_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok);
        assert!(result.message.contains("merkle summary"));
    }

    #[test]
    fn test_merkle_treeview() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"tree view test data here!").unwrap();

        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk-size", "8");
        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&opts, &mut ctx);

        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("levels", "3");
        opts.set("hash-length", "8");

        let mut tv_op = MerkleTreeviewOp;
        let result = tv_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok);
    }

    #[test]
    fn test_braille_rendering() {
        let braille = render_braille_bitset(&[0, 3, 4], 8);
        assert!(!braille.is_empty());
        // Should produce 4 braille characters (8 positions / 2 per char)
        assert_eq!(braille.chars().count(), 4);
    }

    #[test]
    fn test_merkle_path() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"data for path test, multi-chunk").unwrap();

        // Create reference with small chunks
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk-size", "8");
        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&opts, &mut ctx);

        // Show path for chunk 0
        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk", "0");

        let mut path_op = MerklePathOp;
        let result = path_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "failed: {}", result.message);
        assert!(result.message.contains("levels"));
    }

    #[test]
    fn test_merkle_path_out_of_range() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let source = ws.join("testfile.dat");
        std::fs::write(&source, b"small data").unwrap();

        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk-size", "8");
        opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&opts, &mut ctx);

        let mut opts = Options::new();
        opts.set("source", source.to_string_lossy().to_string());
        opts.set("chunk", "999");

        let mut path_op = MerklePathOp;
        let result = path_op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Error);
    }

    #[test]
    fn test_resolve_mref_path() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();

        // Direct .mref path
        let p = resolve_mref_path("test.mref", ws);
        assert_eq!(p, ws.join("test.mref"));

        // Base file with existing .mref
        let base = ws.join("data.fvec");
        std::fs::write(&base, b"data").unwrap();
        let mref = ws.join("data.fvec.mref");
        std::fs::write(&mref, b"mref").unwrap();

        let p = resolve_mref_path("data.fvec", ws);
        assert_eq!(p, mref);
    }

    #[test]
    fn test_spoilbits_dryrun() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        // Create a test file and merkle reference
        let data = vec![42u8; 4096];
        let data_path = ws.join("test.bin");
        std::fs::write(&data_path, &data).unwrap();

        let mut create_opts = Options::new();
        create_opts.set("source", data_path.to_string_lossy().to_string());
        create_opts.set("chunk-size", "1024");
        create_opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        let result = create_op.execute(&create_opts, &mut ctx);
        assert_eq!(result.status, Status::Ok, "create failed: {}", result.message);

        // Spoilbits in dry-run mode
        let mut opts = Options::new();
        opts.set("source", data_path.to_string_lossy().to_string());
        opts.set("percentage", "50");
        opts.set("dryrun", "true");
        let mut op = MerkleSpoilbitsOp;
        let result = op.execute(&opts, &mut ctx);
        if result.status != Status::Ok {
            panic!("spoilbits failed: {}", result.message);
        }
        assert!(result.message.contains("dry run"));
    }

    #[test]
    fn test_spoilbits_modifies_mref() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let data = vec![42u8; 4096];
        let data_path = ws.join("test.bin");
        std::fs::write(&data_path, &data).unwrap();

        let mut create_opts = Options::new();
        create_opts.set("source", data_path.to_string_lossy().to_string());
        create_opts.set("chunk-size", "1024");
        create_opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&create_opts, &mut ctx);

        let mref_path = ws.join("test.bin.mref");
        let original = std::fs::read(&mref_path).unwrap();

        // Spoil bits
        let mut opts = Options::new();
        opts.set("source", data_path.to_string_lossy().to_string());
        opts.set("percentage", "50");
        opts.set("seed", "42");
        let mut op = MerkleSpoilbitsOp;
        let result = op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok);

        let modified = std::fs::read(&mref_path).unwrap();
        assert_ne!(original, modified, "mref should have changed");
    }

    #[test]
    fn test_spoilchunks_corrupts_data() {
        let tmp = tempfile::tempdir().unwrap();
        let ws = tmp.path();
        let mut ctx = test_ctx(ws);

        let data = vec![42u8; 4096];
        let data_path = ws.join("test.bin");
        std::fs::write(&data_path, &data).unwrap();

        let mut create_opts = Options::new();
        create_opts.set("source", data_path.to_string_lossy().to_string());
        create_opts.set("chunk-size", "1024");
        create_opts.set("min-size", "0");
        let mut create_op = MerkleCreateOp;
        create_op.execute(&create_opts, &mut ctx);

        // Spoil chunks
        let mut opts = Options::new();
        opts.set("source", data_path.to_string_lossy().to_string());
        opts.set("percentage", "25");
        opts.set("bytes-to-corrupt", "2");
        opts.set("seed", "42");
        let mut op = MerkleSpoilchunksOp;
        let result = op.execute(&opts, &mut ctx);
        assert_eq!(result.status, Status::Ok);

        let corrupted = std::fs::read(&data_path).unwrap();
        assert_ne!(data, corrupted, "data should be corrupted");
    }

    /// Two hierarchies for the comparison tests: `left` and `right`
    /// under `ws`, each holding `a.dat` and `deep/er/b.dat` with trees
    /// at 8-byte chunks, the same on both sides.
    fn twin_hierarchies(ws: &Path, ctx: &mut StreamContext) -> (PathBuf, PathBuf) {
        let (left, right) = (ws.join("left"), ws.join("right"));
        for root in [&left, &right] {
            std::fs::create_dir_all(root.join("deep/er")).unwrap();
            std::fs::write(root.join("a.dat"), b"the first file, sixty-four bytes of content, the same both sides.").unwrap();
            std::fs::write(root.join("deep/er/b.dat"), b"the second file, nested two directories down, same both sides.").unwrap();
            retree(root, 8, ctx);
        }
        (left, right)
    }

    /// Regenerate every tree under `root` at `chunk` bytes a chunk.
    fn retree(root: &Path, chunk: usize, ctx: &mut StreamContext) {
        let mut opts = Options::new();
        opts.set("source", root.to_string_lossy().to_string());
        opts.set("chunk-size", chunk.to_string());
        opts.set("min-size", "0");
        opts.set("force", "true");
        assert_eq!(MerkleCreateOp.execute(&opts, ctx).status, Status::Ok);
    }

    fn compare(left: &Path, right: &Path, ctx: &mut StreamContext) -> CommandResult {
        let mut opts = Options::new();
        opts.set("left", left.to_string_lossy().to_string());
        opts.set("right", right.to_string_lossy().to_string());
        MerkleCompareOp.execute(&opts, ctx)
    }

    fn existing(left: &Path, right: &Path, ctx: &StreamContext) -> HierarchyComparison {
        compare_hierarchies(left, right, &CompareOptions::default(), &ctx.ui).unwrap()
    }

    /// Replace `file`'s `.mref` with a `.mrkl` of the same tree that
    /// records the first `verified` chunks as verified.
    fn as_state(file: &Path, verified: u32, keep_mref: bool) {
        let mref = with_suffix(file, MREF_EXT);
        let reference = vectordata::merkle::MerkleRef::load(&mref).unwrap();
        let state = vectordata::merkle::MerkleState::from_ref(&reference);
        for chunk in 0..verified {
            state.mark_valid(chunk);
        }
        state.save(&with_suffix(file, MRKL_EXT)).unwrap();
        if !keep_mref {
            std::fs::remove_file(mref).unwrap();
        }
    }

    /// **Two hierarchies with the same data compare as identical**, tree
    /// for tree at every depth, whichever side is named first.
    #[test]
    fn merkle_compare_finds_equal_hierarchies_identical() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(tmp.path());
        let (left, right) = twin_hierarchies(tmp.path(), &mut ctx);

        let cmp = existing(&left, &right, &ctx);
        assert!(cmp.is_identical(), "{cmp:?}");
        assert_eq!(cmp.identical, vec!["a.dat".to_string(), "deep/er/b.dat".to_string()]);
        assert!(cmp.uncovered.is_empty() && cmp.generated.is_empty(), "{cmp:?}");

        let result = compare(&right, &left, &mut ctx);
        assert_eq!(result.status, Status::Ok, "{}", result.message);
        assert!(result.message.contains("2 identical, 0 different, 0 only in left, 0 only in right"), "{}", result.message);
    }

    /// **A changed chunk is found by descending from the root**, in the
    /// nested file it is in and nowhere else, and the chunks named are
    /// the ones a leaf-by-leaf scan finds.
    #[test]
    fn merkle_compare_names_the_chunks_that_differ() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(tmp.path());
        let (left, right) = twin_hierarchies(tmp.path(), &mut ctx);
        // Same length, bytes 16..24 and 40..48 changed: chunks 2 and 5.
        let mut data = std::fs::read(right.join("deep/er/b.dat")).unwrap();
        data[17] ^= 0xff;
        data[44] ^= 0xff;
        std::fs::write(right.join("deep/er/b.dat"), &data).unwrap();
        retree(&right, 8, &mut ctx);

        let cmp = existing(&left, &right, &ctx);
        assert_eq!(cmp.identical, vec!["a.dat".to_string()]);
        assert!(cmp.only_left.is_empty() && cmp.only_right.is_empty(), "{cmp:?}");
        let (rel, how) = &cmp.different[0];
        assert_eq!(rel, "deep/er/b.dat");
        let a = load_mref(&left.join("deep/er/b.dat.mref")).unwrap();
        let b = load_mref(&right.join("deep/er/b.dat.mref")).unwrap();
        match how {
            TreeDifference::Chunks { differing, total, chunk_size } => {
                assert_eq!(differing, &vec![2, 5]);
                assert_eq!(differing, &a.find_mismatches(&b), "the descent and the leaf scan agree");
                assert_eq!((*total, *chunk_size), (a.leaf_count, 8));
            }
            other => panic!("expected differing chunks, got {other:?}"),
        }

        let result = compare(&left, &right, &mut ctx);
        assert_eq!(result.status, Status::Warning);
        assert!(result.message.contains("1 identical, 1 different"), "{}", result.message);
    }

    /// **A tree on one side only is flagged, and says what the other
    /// side has**: the file without a tree, or no such file. A tree of
    /// another geometry and a file that is not a tree are each reported
    /// as what they are, and nothing in a hidden directory is skipped.
    #[test]
    fn merkle_compare_reports_one_sided_reshaped_and_unreadable_trees() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(tmp.path());
        let (left, right) = twin_hierarchies(tmp.path(), &mut ctx);
        // Right: a.dat's tree at another chunk size; b's tree gone, its
        // file kept; a tree, with no file, that the left lacks
        // entirely; and, in a hidden directory, a non-tree on both sides.
        let mut opts = Options::new();
        opts.set("source", right.join("a.dat").to_string_lossy().to_string());
        opts.set("chunk-size", "16");
        opts.set("min-size", "0");
        opts.set("force", "true");
        assert_eq!(MerkleCreateOp.execute(&opts, &mut ctx).status, Status::Ok);
        std::fs::remove_file(right.join("deep/er/b.dat.mref")).unwrap();
        std::fs::copy(left.join("a.dat.mref"), right.join("deep/extra.dat.mref")).unwrap();
        for root in [&left, &right] {
            std::fs::create_dir_all(root.join(".hidden")).unwrap();
            std::fs::write(root.join(".hidden/junk.mref"), b"not a tree").unwrap();
        }

        let cmp = existing(&left, &right, &ctx);
        assert!(cmp.identical.is_empty(), "{cmp:?}");
        assert_eq!(cmp.only_left, vec![OneSided { path: "deep/er/b.dat".into(), other_has_file: true }]);
        assert_eq!(cmp.only_right, vec![OneSided { path: "deep/extra.dat".into(), other_has_file: false }]);
        let by_path: BTreeMap<_, _> = cmp.different.iter().cloned().collect();
        assert!(matches!(by_path.get(".hidden/junk"), Some(TreeDifference::Unreadable(_))), "{by_path:?}");
        match by_path.get("a.dat") {
            Some(TreeDifference::Shape { left, right }) => assert_eq!((left.0, right.0), (8, 16)),
            other => panic!("expected a shape difference, got {other:?}"),
        }
        assert_eq!(compare(&left, &right, &mut ctx).status, Status::Warning);
    }

    /// **A tree that is not the tree of its own leaves is called
    /// inconsistent**, not different content: the leaves agree, so no
    /// chunk differs, and the root says otherwise.
    #[test]
    fn merkle_compare_calls_a_tree_with_a_spoiled_node_inconsistent() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(tmp.path());
        let (left, right) = twin_hierarchies(tmp.path(), &mut ctx);
        let mref = right.join("a.dat.mref");
        let mut tree = load_mref(&mref).unwrap();
        tree.hashes[0][0] ^= 0xff;
        write_mref(&mref, &tree).unwrap();

        let cmp = existing(&left, &right, &ctx);
        assert_eq!(cmp.different, vec![("a.dat".to_string(), TreeDifference::Inconsistent { nodes: 1 })]);
    }

    /// **A `.mrkl` is compared by the tree it carries, and is held to
    /// what it has verified.** A complete state on one side against a
    /// reference on the other is identical. A state that vouches for
    /// some of the chunks carries the same hashes — the tree still
    /// compares equal — and is reported as unverified, so the
    /// hierarchies are not called identical on the strength of hashes
    /// no local byte was checked against.
    #[test]
    fn merkle_compare_reads_a_state_file_and_holds_it_to_what_it_verified() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(tmp.path());
        let (left, right) = twin_hierarchies(tmp.path(), &mut ctx);
        let chunks = load_mref(&right.join("a.dat.mref")).unwrap().leaf_count as u32;
        as_state(&right.join("a.dat"), chunks, false);

        let cmp = existing(&left, &right, &ctx);
        assert!(cmp.is_identical(), "a complete state vouches for the whole file: {cmp:?}");
        assert_eq!(cmp.identical.len(), 2);

        as_state(&left.join("deep/er/b.dat"), 3, false);
        let cmp = existing(&left, &right, &ctx);
        assert_eq!(cmp.identical.len(), 2, "the hashes a partial state carries still compare: {cmp:?}");
        let total = load_mref(&right.join("deep/er/b.dat.mref")).unwrap().leaf_count;
        assert_eq!(
            cmp.unverified,
            vec![Unverified { path: "deep/er/b.dat".into(), side: Side::Left, verified: 3, total }]
        );
        assert!(!cmp.is_identical());
        let result = compare(&left, &right, &mut ctx);
        assert_eq!(result.status, Status::Warning);
        assert!(result.message.contains("1 unverified"), "{}", result.message);
    }

    /// **A side whose `.mref` and `.mrkl` disagree is reported**: the
    /// reference is the tree compared, and the state beside it carrying
    /// other hashes is a finding of its own.
    #[test]
    fn merkle_compare_reports_a_side_whose_two_merkle_files_disagree() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(tmp.path());
        let (left, right) = twin_hierarchies(tmp.path(), &mut ctx);
        let chunks = load_mref(&right.join("a.dat.mref")).unwrap().leaf_count as u32;
        as_state(&right.join("a.dat"), chunks, true);
        assert!(existing(&left, &right, &ctx).is_identical(), "a state agreeing with its reference is no finding");

        // The file changes and its reference is rebuilt; the state is stale.
        let mut data = std::fs::read(right.join("a.dat")).unwrap();
        data[0] ^= 0xff;
        std::fs::write(right.join("a.dat"), &data).unwrap();
        retree(&right, 8, &mut ctx);
        let cmp = existing(&left, &right, &ctx);
        assert_eq!(cmp.sidecar_conflicts.len(), 1, "{cmp:?}");
        let (rel, side, how) = &cmp.sidecar_conflicts[0];
        assert_eq!((rel.as_str(), *side), ("a.dat", Side::Right));
        assert!(matches!(how, TreeDifference::Chunks { differing, .. } if differing == &vec![0]), "{how:?}");
    }

    /// **Without `generate`, only files with a merkle companion are
    /// compared, and the rest are counted, not passed over in silence.
    /// With it, every file a tree is made for is given one and
    /// compared**, at the chunk size of the other side's tree, and the
    /// difference the missing tree was hiding is found.
    #[test]
    fn merkle_compare_generates_the_missing_trees_when_asked() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(tmp.path());
        let (left, right) = twin_hierarchies(tmp.path(), &mut ctx);
        // A file with no tree on either side, differing between them,
        // and a tree missing on the right for a file that is the same.
        std::fs::write(left.join("deep/c.dat"), b"no tree on either side: left ").unwrap();
        std::fs::write(right.join("deep/c.dat"), b"no tree on either side: right").unwrap();
        std::fs::remove_file(right.join("a.dat.mref")).unwrap();

        let cmp = existing(&left, &right, &ctx);
        assert_eq!(cmp.uncovered, vec!["deep/c.dat".to_string()]);
        assert_eq!(cmp.only_left, vec![OneSided { path: "a.dat".into(), other_has_file: true }]);
        assert!(cmp.generated.is_empty());
        assert!(!right.join("a.dat.mref").exists() && !left.join("deep/c.dat.mref").exists(), "nothing is written unasked");

        let opts = CompareOptions { generate: true, chunk_size: 16, threads: 2 };
        let cmp = compare_hierarchies(&left, &right, &opts, &ctx.ui).unwrap();
        assert_eq!(
            cmp.generated,
            vec![
                (Side::Left, "deep/c.dat".to_string()),
                (Side::Right, "a.dat".to_string()),
                (Side::Right, "deep/c.dat".to_string()),
            ]
        );
        assert!(cmp.uncovered.is_empty() && cmp.only_left.is_empty() && cmp.only_right.is_empty(), "{cmp:?}");
        assert_eq!(cmp.identical, vec!["a.dat".to_string(), "deep/er/b.dat".to_string()]);
        assert_eq!(load_mref(&right.join("a.dat.mref")).unwrap().chunk_size, 8, "matched to the left tree, not the option");
        assert_eq!(load_mref(&left.join("deep/c.dat.mref")).unwrap().chunk_size, 16, "no tree to match: the option's size");
        assert!(
            matches!(&cmp.different[..], [(rel, TreeDifference::Chunks { differing, .. })] if rel == "deep/c.dat" && differing == &vec![1]),
            "{:?}",
            cmp.different
        );

        // A second run has nothing left to generate and finds the same.
        let again = compare_hierarchies(&left, &right, &opts, &ctx.ui).unwrap();
        assert!(again.generated.is_empty());
        assert_eq!((again.identical, again.different), (cmp.identical, cmp.different));
    }

    /// A root that is not a directory is an error, not an empty side.
    #[test]
    fn merkle_compare_refuses_a_root_that_is_not_a_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let mut ctx = test_ctx(tmp.path());
        let (left, _) = twin_hierarchies(tmp.path(), &mut ctx);
        let result = compare(&left, &tmp.path().join("absent"), &mut ctx);
        assert_eq!(result.status, Status::Error);
        assert!(result.message.contains("not a directory"), "{}", result.message);
    }
}
