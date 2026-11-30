// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests for the push engine, exercised against the
//! `file://` transport (the fully-local, fully-deterministic one). The
//! engine itself is transport-agnostic, so these cover the binding,
//! checksum, provenance, overwrite-gate, and convergence logic that the
//! `https`/`s3` transports also ride.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("vd-push-test-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A minimal known-good structured dataset: required publishable
/// attributes plus a couple of content files at two directory levels.
fn make_dataset(dir: &Path) {
    std::fs::write(
        dir.join("dataset.yaml"),
        "name: testds\n\
         attributes:\n  \
           is_zero_vector_free: true\n  \
           is_duplicate_vector_free: true\n",
    )
    .unwrap();
    std::fs::write(dir.join("base.fvec"), b"BASEDATA").unwrap();
    std::fs::create_dir_all(dir.join("profiles/1m")).unwrap();
    std::fs::write(dir.join("profiles/1m/neighbor.ivec"), b"NEIGHBORS").unwrap();
}

fn file_url(dir: &Path) -> String {
    format!("file://{}/", dir.display())
}

fn opts(src: &Path, remote: &Path) -> Options {
    Options {
        path: src.to_path_buf(),
        to: Some(file_url(remote)),
        message: None,
        raw: false,
        checksums: ChecksumPolicy::Auto,
        dry_run: false,
        no_check: false,
        assume_yes: true,
        delete: false,
        abort_incomplete: false,
        concurrency: 4,
        files: None,
        transport: TransportOptions::default(),
        cmd: "vectordata push (test)".to_string(),
        actor: "tester@host".to_string(),
        progress: ProgressSink::Silent,
    }
}

/// **A push says what it is doing, phase by phase, all the way through**
/// — reaching the remote, the log, the listing, the checksum fetches,
/// the upload with files and bytes, the checksum files, the version
/// going live — so a terminal is never silent for minutes. The old
/// upload loop printed nothing; this holds every phase to a line.
#[test]
fn a_push_reports_every_phase() {
    let src = unique("progress-src");
    let remote = unique("progress-remote");
    make_dataset(&src);
    let (sink, lines) = ProgressSink::capture();
    let mut o = opts(&src, &remote);
    o.progress = sink;
    let outcome = execute(&o).expect("push ok");
    let lines = lines.lock().unwrap().clone();
    let has = |needle: &str| lines.iter().any(|l| l.contains(needle));
    assert!(has("remote: reaching"), "{lines:?}");
    assert!(has("remote: reading the push log"), "{lines:?}");
    assert!(has("remote: listing the publish root"), "{lines:?}");
    assert!(has("unchanged since the last committed push"), "{lines:?}");
    assert!(has(&format!("upload: {} file(s)", outcome.added)), "{lines:?}");
    assert!(has(&format!("upload: {}/{} files", outcome.added, outcome.added)), "the counter reaches the end: {lines:?}");
    assert!(has("upload: checksum files of"), "{lines:?}");
    assert!(has("complete: version 1 is live"), "{lines:?}");

    // A dry run reports the plan's phases and no upload.
    let (sink, lines) = ProgressSink::capture();
    o.progress = sink;
    o.dry_run = true;
    execute(&o).expect("dry run ok");
    let lines = lines.lock().unwrap().clone();
    assert!(lines.iter().any(|l| l.contains("remote: listing the publish root")), "{lines:?}");
    assert!(!lines.iter().any(|l| l.starts_with("upload")), "{lines:?}");
}

/// **A push sends the checksum files of only the directories that
/// changed, and says how far along it is** — and so do its deletions.
/// Every directory's `SHA256SUMS` used to be sent again, one at a time
/// and without a word: over S3, a change to four directories of 186
/// sat for minutes on one line.
#[test]
fn a_push_sends_only_the_changed_checksum_files_and_reports_them() {
    let src = unique("sums-src");
    let remote = unique("sums-remote");
    make_dataset(&src);
    std::fs::write(src.join("orphan.fvec"), b"ORPHAN").unwrap();
    execute(&opts(&src, &remote)).expect("first push ok");
    let unchanged_sums = remote.join(plan::sums_key("profiles/1m"));
    let older = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    std::fs::File::options().write(true).open(&unchanged_sums).unwrap().set_modified(older).unwrap();

    // One root file changes and another goes: only the root's sums move.
    std::fs::write(src.join("base.fvec"), b"BASEDATA-2").unwrap();
    std::fs::remove_file(src.join("orphan.fvec")).unwrap();
    let (sink, lines) = ProgressSink::capture();
    let mut o = opts(&src, &remote);
    o.progress = sink;
    o.delete = true;
    o.message = Some("base rewritten, orphan dropped".to_string());
    execute(&o).expect("second push ok");
    let lines = lines.lock().unwrap().clone();
    let has = |needle: &str| lines.iter().any(|l| l.contains(needle));

    assert_eq!(std::fs::read(remote.join("base.fvec")).unwrap(), b"BASEDATA-2");
    assert!(!remote.join("orphan.fvec").exists(), "the orphan was not deleted");
    assert_eq!(
        std::fs::metadata(&unchanged_sums).unwrap().modified().unwrap(),
        older,
        "an unchanged directory's checksum file was sent again"
    );
    let root_sums = std::fs::read_to_string(remote.join(plan::sums_key(""))).unwrap();
    assert!(!root_sums.contains("orphan.fvec"), "the root's sums were not sent: {root_sums}");
    assert!(has("upload: checksum files of 1 directory (1 unchanged)"), "{lines:?}");
    assert!(has("upload: checksum files: 1/1"), "{lines:?}");
    assert!(has("delete: 1 remote object(s) no longer published"), "{lines:?}");
    assert!(has("delete: 1/1 — orphan.fvec"), "{lines:?}");
}

fn remote_log(remote: &Path) -> Log {
    Log::parse(&std::fs::read_to_string(remote.join(pushlog::PUSHLOG_FILE)).unwrap()).unwrap()
}

#[test]
fn first_push_creates_all_artifacts() {
    let src = unique("first-src");
    let remote = unique("first-remote");
    make_dataset(&src);

    let outcome = execute(&opts(&src, &remote)).expect("push should succeed");
    assert_eq!(outcome.version, 1);
    assert_eq!(outcome.overwritten, 0);
    assert!(outcome.added >= 2, "added {}", outcome.added);
    assert_eq!(outcome.skipped, 0);

    // Content copied.
    assert_eq!(std::fs::read(remote.join("base.fvec")).unwrap(), b"BASEDATA");
    assert_eq!(
        std::fs::read(remote.join("profiles/1m/neighbor.ivec")).unwrap(),
        b"NEIGHBORS"
    );
    // Per-directory SHA256SUMS present at both levels.
    assert!(remote.join("SHA256SUMS").is_file());
    assert!(remote.join("profiles/1m/SHA256SUMS").is_file());
    // Binding written remotely and mirrored locally.
    assert!(remote.join(".publish_url").is_file());
    assert!(src.join(".publish_url").is_file());
    // Provenance: begin + complete for seq 1, stable at 1.
    let rl = remote_log(&remote);
    assert_eq!(rl.stable_version(), Some(1));
    assert_eq!(rl.events.len(), 2);
    assert!(rl.events[0].is_begin());
    // Local pushlog mirrors the remote.
    assert_eq!(remote_log(&remote), super::read_local_log(&src).unwrap());
}

#[test]
fn repush_unchanged_skips_everything() {
    let src = unique("repush-src");
    let remote = unique("repush-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap();

    let outcome = execute(&opts(&src, &remote)).expect("idempotent re-push");
    assert_eq!(outcome.added, 0);
    assert_eq!(outcome.overwritten, 0);
    assert!(outcome.skipped >= 2);
    assert_eq!(outcome.version, 2, "version advances even for an additive/no-op push");
    assert_eq!(remote_log(&remote).stable_version(), Some(2));
}

#[test]
fn overwrite_without_message_is_blocked() {
    let src = unique("ow-block-src");
    let remote = unique("ow-block-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap();

    // Change existing content; checksums auto-refresh will pick it up.
    std::fs::write(src.join("base.fvec"), b"CHANGEDDATA").unwrap();
    let err = execute(&opts(&src, &remote)).expect_err("overwrite must be gated");
    match err {
        Failure::Usage(m) => assert!(m.contains("overwrite"), "{m}"),
        other => panic!("expected Usage, got {other:?}"),
    }
    // The remote data must be untouched (no begin written either).
    assert_eq!(std::fs::read(remote.join("base.fvec")).unwrap(), b"BASEDATA");
    assert_eq!(remote_log(&remote).stable_version(), Some(1));
}

#[test]
fn overwrite_with_message_succeeds_and_logs() {
    let src = unique("ow-ok-src");
    let remote = unique("ow-ok-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap();

    std::fs::write(src.join("base.fvec"), b"CHANGEDDATA").unwrap();
    let mut o = opts(&src, &remote);
    o.message = Some("regen base after dedup".to_string());
    let outcome = execute(&o).expect("gated overwrite with -m");
    assert_eq!(outcome.overwritten, 1);
    assert_eq!(outcome.version, 2);
    assert_eq!(std::fs::read(remote.join("base.fvec")).unwrap(), b"CHANGEDDATA");

    // The begin event carries the message and the overwrite.
    let rl = remote_log(&remote);
    let begin = rl.events.iter().find(|e| e.is_begin() && e.seq() == 2).unwrap();
    match begin {
        Event::Begin { message, overwrites, .. } => {
            assert_eq!(message.as_deref(), Some("regen base after dedup"));
            assert!(overwrites.iter().any(|o| o.key == "base.fvec"));
        }
        _ => unreachable!(),
    }
}

#[test]
fn dry_run_hashes_nothing_and_reports_what_a_push_would_hash() {
    let src = unique("dry-src");
    let remote = unique("dry-remote");
    make_dataset(&src);

    let mut o = opts(&src, &remote);
    o.dry_run = true;
    let outcome = execute(&o).expect("dry run ok");
    assert!(outcome.dry_run);
    // Files absent from the remote are new whatever their digest.
    assert!(outcome.added >= 2);
    assert_eq!(outcome.undetermined, 0);
    // No sums exist, so every content file would be hashed by a real
    // push; the dry run computes none and writes nothing anywhere.
    assert_eq!(outcome.to_hash_files, outcome.added);
    assert!(outcome.to_hash_bytes > 0);
    assert!(!remote.join("base.fvec").exists());
    assert!(!remote.join(pushlog::PUSHLOG_FILE).exists());
    assert!(!src.join("SHA256SUMS").exists());
    assert!(!src.join("profiles/1m/SHA256SUMS").exists());
}

/// **An unchanged directory is judged from the push log, not fetched.**
/// The digest the last `complete` recorded for a directory's SHA256SUMS
/// is the remote file's content; equal to the local one, every file in
/// the directory is unchanged. With the remote sums files gone, the
/// plan still knows every file is unchanged — it never asked for them —
/// and a real push restores them.
#[test]
fn unchanged_directories_are_judged_from_the_push_log_not_fetched() {
    let src = unique("vouch-src");
    let remote = unique("vouch-remote");
    make_dataset(&src);
    let first = execute(&opts(&src, &remote)).expect("first push");
    let total = first.added;
    assert!(remote.join("SHA256SUMS").exists() && remote.join("profiles/1m/SHA256SUMS").exists());
    std::fs::remove_file(remote.join("SHA256SUMS")).unwrap();
    std::fs::remove_file(remote.join("profiles/1m/SHA256SUMS")).unwrap();

    let mut o = opts(&src, &remote);
    o.dry_run = true;
    let outcome = execute(&o).expect("dry run ok");
    assert_eq!((outcome.added, outcome.overwritten, outcome.undetermined), (0, 0, 0), "{outcome:?}");
    assert_eq!(outcome.skipped, total, "every file is known unchanged without a fetch");
    assert_eq!(outcome.dirs_fetched, 0, "nothing to fetch: the log vouched for every directory");
    assert_eq!(outcome.dirs_from_log, 2);

    // A changed file's directory is no longer vouched for and is fetched
    // (the remote root sums are gone, so its files read as overwrites of
    // unknown content, which the gate wants a message for).
    let sums_mtime = std::fs::metadata(src.join("SHA256SUMS")).unwrap().modified().unwrap();
    std::fs::write(src.join("base.fvec"), b"BASEDATA-v3").unwrap();
    filetime::set_file_mtime(src.join("base.fvec"), filetime::FileTime::from_system_time(sums_mtime + std::time::Duration::from_secs(5))).unwrap();
    o.message = Some("base rewritten".to_string());
    let outcome = execute(&o).expect("dry run ok");
    assert_eq!(outcome.dirs_fetched, 1, "the root directory changed: its sums are fetched");
    assert_eq!(outcome.dirs_from_log, 1, "the other is still vouched for");
}

/// After a push, a dry run knows every unchanged file from the sums it
/// kept; a file written since is reported as one a real push would
/// hash, and — being on the remote — as awaiting its digest.
#[test]
fn dry_run_after_a_push_reports_only_what_changed() {
    let src = unique("dry2-src");
    let remote = unique("dry2-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).expect("first push");
    let sums_mtime = std::fs::metadata(src.join("SHA256SUMS")).unwrap().modified().unwrap();
    std::fs::write(src.join("base.fvec"), b"BASEDATA-v2").unwrap();
    filetime::set_file_mtime(src.join("base.fvec"), filetime::FileTime::from_system_time(sums_mtime + std::time::Duration::from_secs(5))).unwrap();

    let mut o = opts(&src, &remote);
    o.dry_run = true;
    let outcome = execute(&o).expect("dry run ok");
    assert_eq!(outcome.to_hash_files, 1, "only the rewritten file would be hashed");
    assert_eq!(outcome.to_hash_bytes, b"BASEDATA-v2".len() as u64);
    assert_eq!(outcome.undetermined, 1, "it is on the remote: unchanged or overwritten waits on the hash");
    assert_eq!(outcome.added, 0);
    assert_eq!(outcome.overwritten, 0);
    assert!(outcome.skipped >= 1, "the untouched file is known unchanged from its kept digest");
    // The sums on disk are exactly as the push left them.
    assert_eq!(std::fs::metadata(src.join("SHA256SUMS")).unwrap().modified().unwrap(), sums_mtime);
}

/// Regeneration keeps the digest of every file the existing sums list
/// and that is not newer than them, and hashes only the rest.
#[test]
fn regeneration_hashes_only_what_is_newer_than_the_sums() {
    let dir = unique("incremental");
    std::fs::write(dir.join("a.bin"), b"aaaa").unwrap();
    std::fs::write(dir.join("b.bin"), b"bbbb").unwrap();
    let names = vec!["a.bin".to_string(), "b.bin".to_string()];
    let first = checksums::generate(&dir, &names).unwrap();
    let sums_mtime = std::fs::metadata(dir.join("SHA256SUMS")).unwrap().modified().unwrap();
    // `a.bin` changes under the sums' mtime: by the invariant it was
    // hashed as it is, so its digest is kept without a read.
    std::fs::write(dir.join("a.bin"), b"AAAA").unwrap();
    filetime::set_file_mtime(dir.join("a.bin"), filetime::FileTime::from_system_time(sums_mtime - std::time::Duration::from_secs(5))).unwrap();
    // `b.bin` is newer than the sums: hashed again.
    std::fs::write(dir.join("b.bin"), b"BBBB").unwrap();
    filetime::set_file_mtime(dir.join("b.bin"), filetime::FileTime::from_system_time(sums_mtime + std::time::Duration::from_secs(5))).unwrap();
    let second = checksums::generate(&dir, &names).unwrap();
    assert_eq!(second.digest_of("a.bin"), first.digest_of("a.bin"), "kept without hashing");
    assert_ne!(second.digest_of("b.bin"), first.digest_of("b.bin"), "hashed again");
    assert_eq!(second.digest_of("b.bin").unwrap(), &checksums::sha256_bytes(b"BBBB"));
    // The sums are again anchored to the newest described file.
    let anchored = std::fs::metadata(dir.join("SHA256SUMS")).unwrap().modified().unwrap();
    assert_eq!(anchored, sums_mtime + std::time::Duration::from_secs(5));
}

#[test]
fn binding_conflict_is_refused() {
    let src = unique("conflict-src");
    let remote = unique("conflict-remote");
    make_dataset(&src);
    // Pre-bind the source somewhere else.
    std::fs::write(src.join(".publish_url"), "file:///somewhere/else/\n").unwrap();

    let err = execute(&opts(&src, &remote)).expect_err("binding conflict");
    assert!(matches!(err, Failure::Usage(m) if m.contains("conflict")));
}

#[test]
fn divergent_provenance_is_refused() {
    let src = unique("diverge-src");
    let remote = unique("diverge-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap();

    // Simulate someone else pushing: remote log gains seq 2 that the
    // local copy never saw.
    let mut rl = remote_log(&remote);
    rl.events.push(Event::Begin {
        seq: 2,
        ts: "Mon, 01 Jan 2024 00:00:00 GMT".into(),
        actor: "other@host".into(),
        cmd: "vectordata push".into(),
        message: None,
        overwrites: vec![],
        added: vec![],
        deletes: vec![],
        sums: std::collections::BTreeMap::new(),
        tool_version: "x".into(),
    });
    rl.events.push(Event::Complete {
        seq: 2,
        ts: "Mon, 01 Jan 2024 00:00:01 GMT".into(),
        sums: std::collections::BTreeMap::new(),
    });
    std::fs::write(remote.join(pushlog::PUSHLOG_FILE), rl.render()).unwrap();

    let err = execute(&opts(&src, &remote)).expect_err("remote ahead → divergent");
    assert!(matches!(err, Failure::Usage(m) if m.contains("divergent")));
}

#[test]
fn open_update_tombstone_blocks() {
    let src = unique("open-src");
    let remote = unique("open-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap();

    // Append an unmatched begin to BOTH logs (so it's not a divergence,
    // just an open/crashed update both sides agree happened).
    let extra_begin = Event::Begin {
        seq: 2,
        ts: "Mon, 01 Jan 2024 00:00:00 GMT".into(),
        actor: "crashed@host".into(),
        cmd: "vectordata push".into(),
        message: None,
        overwrites: vec![],
        added: vec![],
        deletes: vec![],
        sums: std::collections::BTreeMap::new(),
        tool_version: "x".into(),
    };
    for log_path in [remote.join(pushlog::PUSHLOG_FILE), src.join(pushlog::PUSHLOG_FILE)] {
        let mut l = Log::parse(&std::fs::read_to_string(&log_path).unwrap()).unwrap();
        l.events.push(extra_begin.clone());
        std::fs::write(&log_path, l.render()).unwrap();
    }

    // The open begin's (empty) sums don't match the current content, and
    // --abort-incomplete was not given → refuse, pointing at resume/abort.
    let err = execute(&opts(&src, &remote)).expect_err("open update blocks");
    assert!(matches!(err, Failure::Usage(m) if m.contains("incomplete push")));
}

#[test]
fn raw_mode_pushes_arbitrary_files() {
    let src = unique("raw-src");
    let remote = unique("raw-remote");
    std::fs::write(src.join("notes.txt"), b"hello").unwrap();
    std::fs::write(src.join("model.bin"), b"\x00\x01\x02").unwrap();

    let mut o = opts(&src, &remote);
    o.raw = true;
    let outcome = execute(&o).expect("raw push ok");
    assert_eq!(outcome.mode, SourceMode::Raw);
    assert_eq!(std::fs::read(remote.join("notes.txt")).unwrap(), b"hello");
    assert!(remote.join("SHA256SUMS").is_file());
}

#[test]
fn delete_removes_orphans_gated_by_message() {
    let src = unique("del-src");
    let remote = unique("del-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap();

    // Drop a whole profile locally (file + its minted SHA256SUMS) so the
    // remote copies become orphans.
    std::fs::remove_dir_all(src.join("profiles/1m")).unwrap();

    // --delete without -m is gated (destructive).
    let mut o = opts(&src, &remote);
    o.delete = true;
    let err = execute(&o).expect_err("delete must be gated");
    assert!(matches!(err, Failure::Usage(m) if m.contains("delete")));
    // Orphan still present.
    assert!(remote.join("profiles/1m/neighbor.ivec").is_file());

    // With -m, the orphan (and its now-empty dir's SHA256SUMS) are removed.
    o.message = Some("drop 1m profile".to_string());
    let outcome = execute(&o).expect("gated delete with -m");
    assert!(outcome.deleted >= 1, "deleted {}", outcome.deleted);
    assert!(!remote.join("profiles/1m/neighbor.ivec").exists());
    // The surviving root content is untouched.
    assert_eq!(std::fs::read(remote.join("base.fvec")).unwrap(), b"BASEDATA");
    // The deletion is recorded on the begin event for audit.
    let rl = remote_log(&remote);
    let begin = rl.events.iter().rev().find(|e| e.is_begin()).unwrap();
    match begin {
        Event::Begin { deletes, .. } => {
            assert!(deletes.iter().any(|d| d.contains("neighbor.ivec")));
        }
        _ => unreachable!(),
    }
}

#[test]
fn injected_set_publishes_only_selected_files_as_one_hierarchy() {
    // Mirrors how `veks publish` delegates: a publish root holding two
    // datasets plus a root catalog and some junk the producer excludes.
    let root = unique("hier-src");
    let remote = unique("hier-remote");
    std::fs::create_dir_all(root.join("ds-a")).unwrap();
    std::fs::create_dir_all(root.join("ds-b")).unwrap();
    std::fs::write(root.join("catalog.json"), b"{}").unwrap();
    std::fs::write(root.join("ds-a/base.fvec"), b"A").unwrap();
    std::fs::write(root.join("ds-b/base.fvec"), b"B").unwrap();
    std::fs::write(root.join("ds-a/.publish"), b"").unwrap(); // producer marker, excluded
    std::fs::write(root.join("README.md"), b"not published").unwrap(); // excluded

    // The producer-selected set (relative, forward-slashed) — note the
    // catalog and both datasets, but NOT README or the .publish marker.
    let selected = vec![
        "catalog.json".to_string(),
        "ds-a/base.fvec".to_string(),
        "ds-b/base.fvec".to_string(),
    ];

    let mut o = opts(&root, &remote);
    o.files = Some(selected);
    let outcome = execute(&o).expect("hierarchy push ok");
    assert_eq!(outcome.mode, SourceMode::Hierarchy);
    assert_eq!(outcome.version, 1);

    // Exactly the selected files shipped — README did not.
    assert!(remote.join("catalog.json").is_file());
    assert!(remote.join("ds-a/base.fvec").is_file());
    assert!(remote.join("ds-b/base.fvec").is_file());
    assert!(!remote.join("README.md").exists());
    // One root pushlog covers the whole hierarchy; per-dir SHA256SUMS.
    assert_eq!(remote_log(&remote).stable_version(), Some(1));
    assert!(remote.join("SHA256SUMS").is_file());
    assert!(remote.join("ds-a/SHA256SUMS").is_file());
    // The root SHA256SUMS lists the catalog but not README.
    let root_sums = std::fs::read_to_string(remote.join("SHA256SUMS")).unwrap();
    assert!(root_sums.contains("catalog.json"));
    assert!(!root_sums.contains("README.md"));
}

/// Turn a completed remote (…begin(N), complete(N)) into a crashed one
/// (…begin(N) open), and roll the local log back to before N — exactly
/// the on-disk state a push that died after `begin` but before
/// `complete` leaves behind.
fn simulate_crash(remote: &Path, src: &Path) {
    let mut rl = remote_log(remote);
    rl.events.pop(); // drop the trailing complete → open begin remains
    std::fs::write(remote.join(pushlog::PUSHLOG_FILE), rl.render()).unwrap();
    // The crash never mirrored the new version locally.
    std::fs::write(src.join(pushlog::PUSHLOG_FILE), rl.committed().render()).unwrap();
}

#[test]
fn resume_finishes_an_interrupted_push() {
    let src = unique("resume-src");
    let remote = unique("resume-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap(); // version 1

    // A second, additive version: a new file.
    std::fs::write(src.join("extra.fvec"), b"EXTRA").unwrap();
    execute(&opts(&src, &remote)).unwrap(); // version 2 completes…
    assert_eq!(remote_log(&remote).stable_version(), Some(2));

    // …now rewrite history to look like version 2 crashed mid-upload:
    // open begin(2) remains, local rolled back, and one object plus the
    // root checksum file never made it up.
    simulate_crash(&remote, &src);
    std::fs::remove_file(remote.join("extra.fvec")).unwrap();
    std::fs::remove_file(remote.join("SHA256SUMS")).unwrap();
    assert!(remote_log(&remote).open_update().is_some(), "precondition: open begin");

    // Re-running the same push (content unchanged) resumes seq 2 — no -m,
    // no new version — and idempotently restores the missing object.
    let outcome = execute(&opts(&src, &remote)).expect("resume should finish seq 2");
    assert!(outcome.resumed, "should have resumed");
    assert_eq!(outcome.version, 2, "resume keeps the same seq, not a new one");
    assert_eq!(std::fs::read(remote.join("extra.fvec")).unwrap(), b"EXTRA");
    let rl = remote_log(&remote);
    assert_eq!(rl.stable_version(), Some(2), "seq 2 is now complete");
    assert!(rl.open_update().is_none(), "no open update remains");
    // Local mirrors the finished remote.
    assert_eq!(rl, super::read_local_log(&src).unwrap());
}

#[test]
fn open_push_with_changed_source_refuses_then_aborts() {
    let src = unique("abort-src");
    let remote = unique("abort-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap(); // version 1
    std::fs::write(src.join("extra.fvec"), b"EXTRA").unwrap();
    execute(&opts(&src, &remote)).unwrap(); // version 2
    simulate_crash(&remote, &src); // open begin(2)

    // The source changes after the crash → current intent no longer
    // matches the open begin's recorded content fingerprint.
    std::fs::write(src.join("extra.fvec"), b"DIFFERENT-NOW").unwrap();

    // Default: refuse, pointing at both recovery routes.
    let err = execute(&opts(&src, &remote)).expect_err("mismatched open push must refuse");
    assert!(matches!(&err, Failure::Usage(m)
        if m.contains("incomplete push") && m.contains("--abort-incomplete")), "{err:?}");

    // With --abort-incomplete: abandon seq 2, push current state as seq 3.
    // The new content overwrites the crashed v2's bytes, so -m is required
    // (the abort path is a fresh push and the gate still applies).
    let mut o = opts(&src, &remote);
    o.abort_incomplete = true;
    o.message = Some("supersede the abandoned push".to_string());
    let outcome = execute(&o).expect("abort + fresh push");
    assert!(!outcome.resumed);
    assert_eq!(outcome.version, 3, "fresh seq after the aborted one");
    assert_eq!(std::fs::read(remote.join("extra.fvec")).unwrap(), b"DIFFERENT-NOW");
    let rl = remote_log(&remote);
    assert_eq!(rl.stable_version(), Some(3));
    // The aborted seq is recorded between the old begin and the new push.
    assert!(rl.events.iter().any(|e| matches!(e, Event::Abort { seq: 2, .. })));
}

// ─── binding failure modes ──────────────────────────────────────────

#[test]
fn no_destination_is_refused() {
    let src = unique("nodest-src");
    make_dataset(&src);
    let mut o = opts(&src, Path::new("/unused"));
    o.to = None; // and no .publish_url in src
    let err = execute(&o).expect_err("no .publish_url and no --to");
    assert!(matches!(err, Failure::Usage(m) if m.contains("no destination")));
}

#[cfg(feature = "cli")]
#[test]
fn build_to_url_resolves_namespace_shorthands() {
    let nss = vec![
        "datasets/glove".to_string(),
        "general".to_string(),
        "experiments/glove".to_string(),
    ];
    let b = |to: &str| super::cli::build_to_url("http://h:8443", "toy", to, &nss);

    // `root` / `/` → the root namespace (no namespace segment).
    assert_eq!(b("root").unwrap(), "http://h:8443/toy/");
    assert_eq!(b("/").unwrap(), "http://h:8443/toy/");

    // Exact full-path match.
    assert_eq!(b("general").unwrap(), "http://h:8443/general/toy/");
    assert_eq!(b("datasets/glove").unwrap(), "http://h:8443/datasets/glove/toy/");

    // Ambiguous last-segment (`glove` matches two) → error.
    assert!(b("glove").unwrap_err().contains("ambiguous"));

    // Unknown name → error listing what's available.
    let err = b("nope").unwrap_err();
    assert!(err.contains("no writable namespace 'nope'") && err.contains("general"), "{err}");
}

#[cfg(feature = "cli")]
#[test]
fn build_to_url_unique_last_segment_resolves() {
    let nss = vec!["datasets/glove".to_string(), "general".to_string()];
    // `glove` matches only datasets/glove → resolves to its full path.
    assert_eq!(
        super::cli::build_to_url("http://h:8443/", "toy", "glove", &nss).unwrap(),
        "http://h:8443/datasets/glove/toy/"
    );
}

#[test]
fn existing_binding_is_used_without_to() {
    let src = unique("bind-src");
    let remote = unique("bind-remote");
    make_dataset(&src);
    std::fs::write(src.join(".publish_url"), format!("{}\n", file_url(&remote))).unwrap();
    let mut o = opts(&src, &remote);
    o.to = None; // rely solely on the persisted binding
    let outcome = execute(&o).expect("bound via .publish_url");
    assert_eq!(outcome.version, 1);
    assert!(remote.join("base.fvec").is_file());
}

#[test]
fn malformed_publish_url_is_a_hard_stop() {
    let src = unique("bad-url-src");
    make_dataset(&src);
    std::fs::write(src.join(".publish_url"), "ftp://nope/path\n").unwrap();
    let mut o = opts(&src, Path::new("/unused"));
    o.to = None;
    let err = execute(&o).expect_err("unsupported scheme");
    assert!(matches!(err, Failure::Usage(m) if m.contains("unsupported transport")));
}

#[test]
fn remote_bound_elsewhere_is_a_conflict() {
    let src = unique("rconf-src");
    let remote = unique("rconf-remote");
    make_dataset(&src);
    // The remote root is already bound to a different endpoint.
    std::fs::create_dir_all(&remote).unwrap();
    std::fs::write(remote.join(".publish_url"), "file:///some/other/place/\n").unwrap();
    let err = execute(&opts(&src, &remote)).expect_err("remote bound elsewhere");
    assert!(matches!(err, Failure::Usage(m) if m.contains("remote conflict")));
}

// ─── source-mode / validation failure modes ─────────────────────────

#[test]
fn no_recognized_mode_without_raw_is_refused() {
    let src = unique("nomode-src");
    let remote = unique("nomode-remote");
    std::fs::write(src.join("loose.bin"), b"x").unwrap(); // no dataset.yaml/knn_entries
    let err = execute(&opts(&src, &remote)).expect_err("no mode, no --raw");
    assert!(matches!(err, Failure::Usage(m) if m.contains("--raw")));
}

#[test]
fn structured_missing_attributes_is_refused_but_no_check_bypasses() {
    let src = unique("attrs-src");
    let remote = unique("attrs-remote");
    std::fs::write(src.join("dataset.yaml"), "name: x\n").unwrap(); // no required attrs
    std::fs::write(src.join("base.fvec"), b"B").unwrap();

    let err = execute(&opts(&src, &remote)).expect_err("missing publishable attrs");
    assert!(matches!(err, Failure::Usage(m) if m.contains("is_zero_vector_free")));

    // --no-check bypasses known-good validation (binding/provenance still apply).
    let mut o = opts(&src, &remote);
    o.no_check = true;
    assert_eq!(execute(&o).expect("no_check bypass").version, 1);
}

#[test]
fn catalog_mode_end_to_end_and_missing_file_is_refused() {
    let src = unique("knn-src");
    let remote = unique("knn-remote");
    std::fs::write(
        src.join("knn_entries.yaml"),
        "\"ds:default\":\n  base: base.fvec\n  query: query.fvec\n  gt: gt.ivec\n",
    )
    .unwrap();
    std::fs::write(src.join("base.fvec"), b"B").unwrap();
    std::fs::write(src.join("query.fvec"), b"Q").unwrap();

    // gt.ivec referenced but absent → refuse.
    let err = execute(&opts(&src, &remote)).expect_err("missing gt");
    assert!(matches!(err, Failure::Usage(m) if m.contains("missing")));

    // Provide it → catalog push succeeds.
    std::fs::write(src.join("gt.ivec"), b"G").unwrap();
    let outcome = execute(&opts(&src, &remote)).expect("catalog push");
    assert_eq!(outcome.mode, SourceMode::Catalog);
    assert!(remote.join("gt.ivec").is_file());
}

// ─── convergence / provenance failure modes ─────────────────────────

#[test]
fn forked_provenance_is_refused() {
    let src = unique("fork-src");
    let remote = unique("fork-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap(); // v1: both [b1,c1]
    std::fs::write(src.join("extra.fvec"), b"E").unwrap();
    execute(&opts(&src, &remote)).unwrap(); // v2: both [b1,c1,b2,c2]

    // Rewrite the remote's v2 to a *different* push that shares only the
    // [b1,c1] prefix → neither log is a prefix of the other.
    let mut rl = remote_log(&remote);
    rl.events.truncate(2); // keep real [b1,c1]
    rl.events.push(Event::Begin {
        seq: 2, ts: "Mon, 01 Jan 2024 00:00:00 GMT".into(), actor: "other@host".into(),
        cmd: "x".into(), message: None, overwrites: vec![], added: vec![], deletes: vec![],
        sums: std::collections::BTreeMap::new(), tool_version: "x".into(),
    });
    rl.events.push(Event::Complete {
        seq: 2, ts: "Mon, 01 Jan 2024 00:00:01 GMT".into(),
        sums: std::collections::BTreeMap::new(),
    });
    std::fs::write(remote.join(pushlog::PUSHLOG_FILE), rl.render()).unwrap();

    let err = execute(&opts(&src, &remote)).expect_err("forked histories");
    assert!(matches!(err, Failure::Usage(m) if m.contains("forked")));
}

#[test]
fn local_ahead_carries_its_tail_up() {
    let src = unique("la-src");
    let remote = unique("la-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap(); // v1
    std::fs::write(src.join("extra.fvec"), b"E").unwrap();
    execute(&opts(&src, &remote)).unwrap(); // v2: both [b1,c1,b2,c2]

    // Roll the REMOTE pushlog back to [b1,c1] (remote fell behind the
    // local provenance); local stays at v2.
    let mut rl = remote_log(&remote);
    rl.events.truncate(2);
    std::fs::write(remote.join(pushlog::PUSHLOG_FILE), rl.render()).unwrap();

    // A v3 push proceeds and carries the local-only b2/c2 tail back up.
    std::fs::write(src.join("more.fvec"), b"M").unwrap();
    let outcome = execute(&opts(&src, &remote)).expect("local-ahead push");
    assert_eq!(outcome.version, 3);
    let rl = remote_log(&remote);
    assert_eq!(rl.stable_version(), Some(3));
    assert!(rl.events.iter().any(|e| matches!(e, Event::Complete { seq: 2, .. })),
        "the local-only v2 tail was carried up");
}

#[test]
fn crash_after_complete_before_mirror_fast_forwards() {
    let src = unique("ff-src");
    let remote = unique("ff-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap(); // v1 completes on remote + local

    // Simulate: the remote `complete` landed but the local mirror never
    // did → local pushlog is missing entirely. Content is unchanged.
    std::fs::remove_file(src.join(pushlog::PUSHLOG_FILE)).unwrap();

    let outcome = execute(&opts(&src, &remote)).expect("should fast-forward, not wedge");
    assert!(!outcome.resumed);
    assert_eq!(outcome.version, 1, "recognizes we're already at the remote head");
    assert_eq!(outcome.added, 0);
    // Local provenance was fast-forwarded to match the remote.
    assert_eq!(remote_log(&remote), super::read_local_log(&src).unwrap());
}

// ─── transport compare-and-swap (the pushlog concurrency guard) ──────

#[test]
fn transport_conditional_put_enforces_if_match() {
    use super::transport::{open, PushError, TransportOptions};
    let dir = unique("cas");
    let binding = binding::parse_publish_url(&file_url(&dir)).unwrap();
    let tx = open(&binding, &TransportOptions::default(), 1, false).unwrap();

    // must-not-exist precondition: succeeds while absent…
    tx.put_bytes("log", b"v1", Some("")).unwrap();
    // …and fails once it exists.
    assert!(matches!(tx.put_bytes("log", b"v2", Some("")), Err(PushError::PreconditionFailed)));

    let etag = tx.head("log").unwrap().unwrap().etag.unwrap();
    // correct etag → ok; this changes the content (and thus the etag).
    tx.put_bytes("log", b"v2", Some(&etag)).unwrap();
    // the old etag is now stale → precondition fails (no silent clobber).
    assert!(matches!(tx.put_bytes("log", b"v3", Some(&etag)), Err(PushError::PreconditionFailed)));
}

/// End-to-end proof of the tombstone-on-failure property using a *real*
/// injected fault (a read-only remote subdir), rather than a manufactured
/// crash state: a push that dies mid-upload must leave an open `begin`
/// (because begin is written before any object), and a rerun must resume
/// it to completion once the fault clears.
#[cfg(unix)]
#[test]
fn real_midupload_failure_leaves_resumable_tombstone() {
    use std::os::unix::fs::PermissionsExt;

    let src = unique("fault-src");
    let remote = unique("fault-remote");
    // v1: a root file and a file in subdir p/.
    std::fs::write(
        src.join("dataset.yaml"),
        "name: f\nattributes:\n  is_zero_vector_free: true\n  is_duplicate_vector_free: true\n",
    )
    .unwrap();
    std::fs::write(src.join("base.fvec"), b"BASE").unwrap();
    std::fs::create_dir_all(src.join("p")).unwrap();
    std::fs::write(src.join("p/a.fvec"), b"AAA").unwrap();
    execute(&opts(&src, &remote)).unwrap(); // v1 completes

    // v2 adds p/b.fvec. Make the remote's p/ read-only so its upload
    // fails — but the root (pushlog, binding) stays writable so begin(2)
    // is recorded.
    std::fs::write(src.join("p/b.fvec"), b"BBB").unwrap();
    let mut perms = std::fs::metadata(remote.join("p")).unwrap().permissions();
    perms.set_mode(0o555);
    std::fs::set_permissions(remote.join("p"), perms).unwrap();

    let err = execute(&opts(&src, &remote)).expect_err("upload into read-only dir must fail");
    assert!(matches!(err, Failure::Operational(_)), "{err:?}");
    // The interrupted push left an open begin(2) on the remote…
    let rl = remote_log(&remote);
    assert_eq!(rl.open_update().map(|(s, _, _)| s), Some(2), "tombstone present");
    assert!(!remote.join("p/b.fvec").exists(), "object did not land");

    // Clear the fault and re-run: it resumes seq 2 and finishes.
    let mut perms = std::fs::metadata(remote.join("p")).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(remote.join("p"), perms).unwrap();

    let outcome = execute(&opts(&src, &remote)).expect("resume after fault cleared");
    assert!(outcome.resumed);
    assert_eq!(outcome.version, 2);
    assert_eq!(std::fs::read(remote.join("p/b.fvec")).unwrap(), b"BBB");
    assert_eq!(remote_log(&remote).stable_version(), Some(2));
    assert!(remote_log(&remote).open_update().is_none());
}

// ─── robustness: scan refuses what it can't publish faithfully ──────

#[cfg(unix)]
#[test]
fn scan_follows_file_symlinks() {
    // A symlink to a regular file is published as that file's content under the
    // link's own name — followed, not refused.
    let src = unique("symlink-src");
    make_dataset(&src);
    std::os::unix::fs::symlink(src.join("base.fvec"), src.join("link.fvec")).unwrap();
    let scan = super::plan::scan(&src).expect("a file symlink is followed, not refused");
    assert!(
        scan.files.iter().any(|f| f == "link.fvec"),
        "symlinked file should publish under its link name: {:?}",
        scan.files
    );
}

#[cfg(unix)]
#[test]
fn scan_refuses_dir_and_broken_symlinks() {
    let src = unique("symlink-bad-src");
    make_dataset(&src);
    // Symlink to a directory → refused (can't be a "whole file").
    std::fs::create_dir_all(src.join("realdir")).unwrap();
    std::fs::write(src.join("realdir/x.fvec"), b"x").unwrap();
    std::os::unix::fs::symlink(src.join("realdir"), src.join("dirlink")).unwrap();
    let err = super::plan::scan(&src).expect_err("dir symlink refused");
    assert!(err.contains("symlink to a directory"), "{err}");
    std::fs::remove_file(src.join("dirlink")).unwrap();

    // Broken symlink → refused.
    std::os::unix::fs::symlink(src.join("does-not-exist"), src.join("broken.fvec")).unwrap();
    let err2 = super::plan::scan(&src).expect_err("broken symlink refused");
    assert!(err2.contains("broken symbolic link"), "{err2}");
}

#[test]
fn scan_excludes_hidden_scratch_and_temp() {
    // Push honors the same `filters` rules as `veks publish`: hidden/scratch
    // files & dirs, temp/partial artifacts — never shipped.
    let src = unique("filter-src");
    make_dataset(&src);
    std::fs::write(src.join(".hidden"), b"x").unwrap();
    std::fs::write(src.join("_scratch.fvec"), b"x").unwrap();
    std::fs::write(src.join("data.tmp"), b"x").unwrap();
    std::fs::create_dir_all(src.join(".git")).unwrap();
    std::fs::write(src.join(".git/config"), b"x").unwrap();

    let scan = super::plan::scan(&src).unwrap();
    assert!(!scan.files.iter().any(|f| f.contains(".hidden")), "{:?}", scan.files);
    assert!(!scan.files.iter().any(|f| f.contains("_scratch")), "{:?}", scan.files);
    assert!(!scan.files.iter().any(|f| f.ends_with(".tmp")), "{:?}", scan.files);
    assert!(!scan.files.iter().any(|f| f.contains(".git")), "{:?}", scan.files);
    assert!(scan.files.iter().any(|f| f == "base.fvec"), "real content kept: {:?}", scan.files);
}

#[cfg(unix)]
#[test]
fn scan_refuses_non_utf8_names() {
    use std::os::unix::ffi::OsStrExt;
    let src = unique("nonutf8-src");
    let remote = unique("nonutf8-remote");
    make_dataset(&src);
    let bad = std::ffi::OsStr::from_bytes(b"bad\xFFname.bin");
    // APFS (macOS) enforces UTF-8 filenames at the filesystem level
    // and refuses to create this fixture (EILSEQ). On such a
    // filesystem the invariant under test cannot be violated in the
    // first place — there is nothing for scan to refuse — so skip
    // instead of failing the platform's release build. (This single
    // fixture write blocked every macOS release leg from v1.3.0 on.)
    if std::fs::write(src.join(bad), b"x").is_err() {
        eprintln!("skipping: filesystem refuses non-UTF-8 names; invariant is fs-enforced here");
        return;
    }
    let err = execute(&opts(&src, &remote)).expect_err("non-utf8 name must be refused");
    assert!(matches!(err, Failure::Usage(m) if m.contains("non-UTF-8")));
}

#[test]
fn changed_since_detects_mid_push_mutation() {
    let d = unique("toctou");
    std::fs::write(d.join("a"), b"one").unwrap();
    let mut pre = std::collections::BTreeMap::new();
    pre.insert("a".to_string(), super::checksums::len_mtime(&d.join("a")).unwrap());
    assert!(super::changed_since(&d, &pre).unwrap().is_none(), "unchanged → None");

    // Rewrite with different content and a clearly-newer mtime.
    std::fs::write(d.join("a"), b"two-and-longer").unwrap();
    let future =
        filetime::FileTime::from_unix_time(filetime::FileTime::now().unix_seconds() + 100, 0);
    filetime::set_file_mtime(d.join("a"), future).unwrap();
    assert_eq!(super::changed_since(&d, &pre).unwrap().as_deref(), Some("a"));
}

#[test]
fn crash_between_abort_and_begin_heals_not_wedges() {
    let src = unique("abrt-heal-src");
    let remote = unique("abrt-heal-remote");
    make_dataset(&src);
    execute(&opts(&src, &remote)).unwrap(); // v1: both [b1,c1]

    // Manufacture the "crashed between abort and the fresh begin" state:
    // remote = [b1, c1, begin(2), abort(2)]; local stays at [b1, c1].
    let mut rl = remote_log(&remote);
    rl.events.push(Event::Begin {
        seq: 2, ts: "Mon, 01 Jan 2024 00:00:00 GMT".into(), actor: "crashed@host".into(),
        cmd: "x".into(), message: None, overwrites: vec![], added: vec![], deletes: vec![],
        sums: std::collections::BTreeMap::new(), tool_version: "x".into(),
    });
    rl.events.push(Event::Abort {
        seq: 2, ts: "Mon, 01 Jan 2024 00:00:01 GMT".into(),
        actor: "crashed@host".into(), reason: Some("crash".into()),
    });
    std::fs::write(remote.join(pushlog::PUSHLOG_FILE), rl.render()).unwrap();

    // New (additive) content; the push should proceed as v3, not wedge.
    std::fs::write(src.join("extra.fvec"), b"E").unwrap();
    let outcome = execute(&opts(&src, &remote)).expect("should heal and proceed");
    assert!(!outcome.resumed);
    assert_eq!(outcome.version, 3);
    let rl = remote_log(&remote);
    assert_eq!(rl.stable_version(), Some(3));
    assert!(rl.events.iter().any(|e| matches!(e, Event::Abort { seq: 2, .. })));
}

#[test]
fn keep_policy_refuses_stale_checksums() {
    let src = unique("keep-src");
    let remote = unique("keep-remote");
    make_dataset(&src);
    // No SHA256SUMS exists yet → under keep that's a hard stop.
    let mut o = opts(&src, &remote);
    o.checksums = ChecksumPolicy::Keep;
    let err = execute(&o).expect_err("keep with missing sums");
    assert!(matches!(err, Failure::Usage(m) if m.contains("SHA256SUMS")));
}

/// **The plan is the run's output, and it goes where the caller says.**
/// A capturing sink holds every plan line — the header, the source and
/// destination, each file to add — so a library caller can show or
/// keep it; nothing of it reaches the terminal.
#[test]
fn the_plan_is_written_to_the_callers_sink() {
    let src = unique("plan-sink-src");
    let remote = unique("plan-sink-remote");
    make_dataset(&src);
    let (sink, lines) = ProgressSink::capture();
    let mut o = opts(&src, &remote);
    o.progress = sink;
    o.dry_run = true;
    execute(&o).expect("dry run ok");
    let lines = lines.lock().unwrap().clone();
    assert!(lines.iter().any(|l| l == "DRY RUN — nothing will be written."), "{lines:?}");
    assert!(lines.iter().any(|l| l == &format!("Destination: {}", file_url(&remote))), "{lines:?}");
    assert!(lines.iter().any(|l| l == "  + base.fvec"), "{lines:?}");
    assert!(lines.iter().any(|l| l == "  + profiles/1m/neighbor.ivec"), "{lines:?}");

    let (sink, lines) = ProgressSink::capture();
    o.progress = sink;
    o.dry_run = false;
    execute(&o).expect("push ok");
    assert!(lines.lock().unwrap().iter().any(|l| l == "PLAN — what this push will do."));
}

/// **Only a run reporting to a terminal can ask for confirmation.** A
/// capturing or silent sink is a program, not a person: without `-y`
/// the push is refused with a usage error naming `-y`, before anything
/// is uploaded — whatever stdin is.
#[test]
fn a_push_without_a_terminal_sink_is_refused_without_assume_yes() {
    for (tag, sink) in [("capture", ProgressSink::capture().0), ("silent", ProgressSink::Silent)] {
        let src = unique(&format!("confirm-{tag}-src"));
        let remote = unique(&format!("confirm-{tag}-remote"));
        make_dataset(&src);
        let mut o = opts(&src, &remote);
        o.progress = sink;
        o.assume_yes = false;
        match execute(&o) {
            Err(Failure::Usage(m)) => assert!(m.contains("pass -y"), "{tag}: {m}"),
            other => panic!("{tag}: expected a usage refusal, got {other:?}"),
        }
        assert!(!remote.join("base.fvec").exists(), "{tag}: nothing uploaded");
        assert!(!remote.join(pushlog::PUSHLOG_FILE).exists(), "{tag}: nothing logged");
    }
}

/// **A live line reaches a capturing sink once, at its end**, trimmed;
/// the redraws before it and a silent sink keep nothing. This is how
/// the checksum hashing reports through the caller's sink.
#[test]
fn live_lines_keep_only_their_final_state_in_a_capturing_sink() {
    let (sink, lines) = ProgressSink::capture();
    let report = Reporter::new(&sink);
    report.live_line("  hashing .: 1 B / 4 B", false);
    report.live_line("  hashing .: 4 B / 4 B", true);
    assert_eq!(*lines.lock().unwrap(), ["hashing .: 4 B / 4 B"]);
    let silent = Reporter::new(&ProgressSink::Silent);
    silent.live_line("x", true);
    silent.out("y");
}

/// **A checksum file is sorted by name however its names were listed.**
/// Generation takes the names in the caller's order; the parsed value
/// and the file on disk both come out sorted, so two runs over the same
/// files write the same bytes.
#[test]
fn generated_checksums_are_sorted_whatever_the_name_order() {
    let dir = unique("sums-order");
    for n in ["c.bin", "a.bin", "b.bin"] {
        std::fs::write(dir.join(n), n.as_bytes()).unwrap();
    }
    let names: Vec<String> = ["c.bin", "a.bin", "b.bin"].iter().map(|s| s.to_string()).collect();
    let generated = checksums::generate(&dir, &names).unwrap();
    let order: Vec<&str> = generated.entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(order, ["a.bin", "b.bin", "c.bin"]);
    let on_disk = std::fs::read_to_string(dir.join(checksums::CHECKSUMS_FILE)).unwrap();
    assert_eq!(checksums::ChecksumFile::parse(&on_disk).unwrap(), generated);
    let listed: Vec<&str> = on_disk.lines().map(|l| l.rsplit(' ').next().unwrap()).collect();
    assert_eq!(listed, ["a.bin", "b.bin", "c.bin"], "{on_disk}");
}

/// **Hashing reports through the caller's sink.** A push that hashes a
/// gigabyte or more of content shows a live hashing line; through a
/// capturing sink it arrives once, finished, naming the files and bytes.
/// The file is sparse, so the gigabyte costs no disk, and the
/// destination refuses connections: the sums are made before the remote
/// is reached, so the push hashes and then stops, uploading nothing.
#[test]
fn hashing_progress_reaches_the_callers_sink() {
    let src = tempfile::tempdir().unwrap();
    make_dataset(src.path());
    let f = std::fs::OpenOptions::new().write(true).open(src.path().join("base.fvec")).unwrap();
    f.set_len(1 << 30).unwrap();
    drop(f);
    let (sink, lines) = ProgressSink::capture();
    let mut o = opts(src.path(), src.path());
    o.to = Some("http://127.0.0.1:1/hash-progress/".to_string());
    o.progress = sink;
    execute(&o).expect_err("the destination refuses connections");
    assert!(src.path().join("SHA256SUMS").is_file(), "the sums were made before the remote was reached");
    let lines = lines.lock().unwrap().clone();
    let hashing: Vec<&String> = lines.iter().filter(|l| l.starts_with("hashing ")).collect();
    assert_eq!(hashing.len(), 1, "one finished line per hashed directory: {lines:?}");
    assert!(hashing[0].contains("1.0 GiB / 1.0 GiB"), "{}", hashing[0]);
}

/// A variable-length file of `records`, as `i32` elements.
fn write_ivvec(path: &Path, records: &[&[i32]]) {
    let mut bytes = Vec::new();
    for r in records {
        bytes.extend_from_slice(&(r.len() as i32).to_le_bytes());
        for x in *r {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

/// **A pushed variable-length file ships with its offset index**: a
/// push writes the `IDXFOR__` sidecar a file has none of, publishes and
/// checksums it, merkles it when the file is merkled, and leaves it
/// alone on the next push. The uniform `.ivec` gets no index.
#[test]
fn a_pushed_vvec_ships_with_its_offset_index() {
    let src = unique("vvec-src");
    let remote = unique("vvec-remote");
    make_dataset(&src);
    let data = src.join("profiles/1m/metadata_results.ivvec");
    write_ivvec(&data, &[&[3, 1], &[], &[2]]);
    let tree = crate::merkle::MerkleRef::from_content(&std::fs::read(&data).unwrap(), 1 << 20);
    std::fs::write(src.join("profiles/1m/metadata_results.ivvec.mref"), tree.to_bytes()).unwrap();

    let (sink, lines) = ProgressSink::capture();
    let mut o = opts(&src, &remote);
    o.progress = sink;
    execute(&o).expect("push should succeed");

    let index = "profiles/1m/IDXFOR__metadata_results.ivvec.i32";
    let shipped = std::fs::read(remote.join(index)).expect("index published");
    let starts: Vec<i32> = shipped.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(starts, vec![0, 12, 16]);
    assert!(remote.join(format!("{index}.mref")).is_file(), "a merkled file's index is merkled");
    let sums = std::fs::read_to_string(remote.join("profiles/1m/SHA256SUMS")).unwrap();
    assert!(sums.contains("IDXFOR__metadata_results.ivvec.i32"), "{sums}");
    assert!(!remote.join("profiles/1m/IDXFOR__neighbor.ivec.i32").exists());
    let said = lines.lock().unwrap().join("\n");
    assert!(said.contains(&format!("index: wrote {index}")), "{said}");

    let again = execute(&opts(&src, &remote)).expect("repush");
    assert_eq!((again.added, again.overwritten), (0, 0), "an unchanged index is not pushed again");
}

/// **A dry run writes no index**: it says which it would write, and
/// leaves the source as it found it.
#[test]
fn a_dry_run_names_the_index_it_would_write() {
    let src = unique("vvec-dry-src");
    let remote = unique("vvec-dry-remote");
    make_dataset(&src);
    write_ivvec(&src.join("m.ivvec"), &[&[1]]);
    let (sink, lines) = ProgressSink::capture();
    let mut o = opts(&src, &remote);
    o.dry_run = true;
    o.progress = sink;
    execute(&o).expect("dry run");
    assert!(!src.join("IDXFOR__m.ivvec.i32").exists());
    let said = lines.lock().unwrap().join("\n");
    assert!(said.contains("index: would write IDXFOR__m.ivvec.i32"), "{said}");
}

/// **A producer-selected set gets its indexes too**: `veks publish`
/// names the files, and the index of a variable-length one is added.
#[test]
fn an_injected_set_ships_its_vvec_indexes() {
    let root = unique("vvec-inj-src");
    let remote = unique("vvec-inj-remote");
    std::fs::create_dir_all(root.join("ds")).unwrap();
    write_ivvec(&root.join("ds/m.ivvec"), &[&[1, 2]]);
    let mut o = opts(&root, &remote);
    o.files = Some(vec!["ds/m.ivvec".to_string()]);
    execute(&o).expect("hierarchy push ok");
    assert!(remote.join("ds/IDXFOR__m.ivvec.i32").is_file());
}

/// **An empty variable-length file is refused**, not published with an
/// empty index: a facet with no records is what a failed producer
/// leaves.
#[test]
fn an_empty_vvec_is_refused() {
    let src = unique("vvec-empty-src");
    let remote = unique("vvec-empty-remote");
    make_dataset(&src);
    std::fs::write(src.join("m.ivvec"), b"").unwrap();
    match execute(&opts(&src, &remote)) {
        Err(Failure::Usage(m)) => assert!(m.contains("m.ivvec") && m.contains("is empty"), "{m}"),
        other => panic!("{:?}", other.map(|o| o.version)),
    }
    assert!(!remote.join("m.ivvec").exists());
}

/// Every file under `dir`, relative and sorted, with its length and
/// modification time — what a run that writes nothing leaves equal.
fn tree_state(dir: &Path) -> Vec<(String, u64, std::time::SystemTime)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, u64, std::time::SystemTime)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let meta = std::fs::metadata(&path).unwrap();
                let rel = path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                out.push((rel, meta.len(), meta.modified().unwrap()));
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// **A dry run to a local destination that does not exist creates
/// nothing.** The reachability check reads only: an absent publish root
/// is an empty remote, and the first write of a real push is what
/// creates it. The check used to create the directory, so a dry run
/// left one behind.
#[test]
fn dry_run_to_an_absent_local_destination_creates_nothing() {
    let src = unique("absent-src");
    let remote = unique("absent-parent").join("not-yet-there");
    make_dataset(&src);

    let mut o = opts(&src, &remote);
    o.dry_run = true;
    let planned = execute(&o).expect("dry run ok");
    assert!(planned.added >= 2 && planned.overwritten == 0 && planned.undetermined == 0, "{planned:?}");
    assert!(!remote.exists(), "the dry run created {}", remote.display());

    let pushed = execute(&opts(&src, &remote)).expect("real push ok");
    assert_eq!(pushed.added, planned.added, "the push did what the dry run said");
    assert!(remote.join("base.fvec").exists() && remote.join(pushlog::PUSHLOG_FILE).exists());
}

/// **Rehearsing a publish against a local copy of a remote changes
/// neither side.** The remote here is what a publish from before the
/// checksum files and push log left: the content, and nothing else. A
/// dry run of the producer's publish set against it lists the remote,
/// finds every file present, and — with no digest recorded on either
/// side — reports each as awaiting its digest, never as new. Source and
/// remote are the same afterwards, file for file, size and time.
#[test]
fn dry_run_against_a_local_copy_of_a_pre_checksum_remote_changes_nothing() {
    let src = unique("rehearse-src");
    let remote = unique("rehearse-remote");
    make_dataset(&src);
    let files: Vec<String> = tree_state(&src).into_iter().map(|(rel, _, _)| rel).collect();
    for rel in &files {
        let to = remote.join(rel);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(src.join(rel), &to).unwrap();
    }
    // Bound the way a producer binds a publish root: by its `.publish_url`.
    std::fs::write(src.join(binding::PUBLISH_FILE), format!("{}\n", file_url(&remote))).unwrap();
    let (src_before, remote_before) = (tree_state(&src), tree_state(&remote));

    let mut o = opts(&src, &remote);
    o.to = None;
    o.files = Some(files.clone());
    o.dry_run = true;
    let outcome = execute(&o).expect("dry run ok");

    assert_eq!(outcome.added, 0, "nothing is new: the remote lists every file: {outcome:?}");
    assert_eq!(outcome.undetermined, files.len(), "every file awaits its digest: {outcome:?}");
    assert_eq!((outcome.overwritten, outcome.deleted, outcome.skipped), (0, 0, 0), "{outcome:?}");
    assert_eq!(outcome.to_hash_files, files.len(), "a real push would hash them all first");
    assert_eq!(tree_state(&src), src_before, "the dry run wrote to the source");
    assert_eq!(tree_state(&remote), remote_before, "the dry run wrote to the remote");
}
