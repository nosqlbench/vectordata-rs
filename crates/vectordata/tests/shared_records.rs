// Copyright (c) Jonathan Shook
// SPDX-License-Identifier: Apache-2.0

//! A record behind a shared owner: the same bytes a borrowed read
//! gives, with no lifetime, and — for a mapped record — read and bound
//! without copying a byte or allocating.

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;

use vectordata::binding::{Binder, Layout};
use vectordata::formats::mnode::{MNode, MValue};
use vectordata::records::{RecordFacet, SharedBytes};

// Counted per thread: the allocator is process-wide and the suite runs
// in parallel, so a global counter would tally other tests' work.
thread_local! {
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static ARMED: Cell<bool> = const { Cell::new(false) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: AllocLayout) -> *mut u8 {
        let _ = ARMED.try_with(|a| {
            if a.get() {
                let _ = COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: AllocLayout) {
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// How many allocations `work` makes on this thread.
fn allocations(work: impl FnOnce()) -> usize {
    COUNT.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    work();
    ARMED.with(|a| a.set(false));
    COUNT.with(|c| c.get())
}

fn write_slab(path: &std::path::Path, records: &[Vec<u8>]) {
    let cfg = slabtastic::WriterConfig::new(4096, 4096, 1 << 20, false).unwrap();
    let mut w = slabtastic::SlabWriter::new(path, cfg).unwrap();
    for r in records {
        w.add_record(r).unwrap();
    }
    w.finish().unwrap();
}

fn open(dir: &std::path::Path, records: &[Vec<u8>]) -> RecordFacet {
    write_slab(&dir.join("metadata_content.slab"), records);
    std::fs::write(
        dir.join("dataset.yaml"),
        "name: v\nprofiles:\n  default:\n    metadata_content: metadata_content.slab\n",
    )
    .unwrap();
    let group = vectordata::TestDataGroup::load(dir.to_str().unwrap()).unwrap();
    group.profile("default").unwrap().open_facet_records("metadata_content").unwrap()
}

/// **A shared record has no lifetime.** It outlives the facet it was
/// read from, crosses a thread, and a clone is the same bytes.
#[test]
fn a_shared_record_outlives_the_read_and_crosses_threads() {
    fn lifetime_free<T: Clone + Send + Sync + 'static>() {}
    lifetime_free::<SharedBytes>();

    let mut n = MNode::new();
    n.insert("title".into(), MValue::Text("held past the read".into()));
    let tmp = tempfile::tempdir().unwrap();
    let record = {
        let facet = open(tmp.path(), &[n.to_bytes()]);
        facet.record_shared(0).unwrap()
        // The facet, and the view that opened it, are dropped here.
    };
    let copy = record.clone();
    let from_thread = std::thread::spawn(move || MNode::from_bytes(&record).unwrap()).join().unwrap();
    assert_eq!(from_thread, n);
    assert_eq!(MNode::from_bytes(&copy).unwrap(), n);
}

/// **A mapped record is read and bound without copying a byte or
/// allocating.** The handle is the mapping and a range; each field is
/// a view of that. Counted, because this is the claim the shared-owner
/// design exists for and it would regress silently.
#[test]
fn a_mapped_record_binds_without_allocating() {
    let rows: Vec<Vec<u8>> = (0..64i64)
        .map(|i| {
            let mut n = MNode::new();
            n.insert("id".into(), MValue::Int(i));
            n.insert("title".into(), MValue::Text(format!("title number {i}")));
            n.insert("blob".into(), MValue::Bytes(vec![i as u8; 8]));
            n.to_bytes()
        })
        .collect();
    let tmp = tempfile::tempdir().unwrap();
    let facet = open(tmp.path(), &rows);
    let layout = Layout::discover(&facet).unwrap();
    let binder = Binder::all(&layout);

    // Warm up: the page index is built on the first read.
    facet.record_shared(0).unwrap();

    let (mut ids, mut title_bytes, mut blob_bytes) = (0i64, 0usize, 0usize);
    let made = allocations(|| {
        for ordinal in 0..64u64 {
            let record = facet.record_shared(ordinal).unwrap();
            binder
                .bind_each(&record, |slot, field| match slot {
                    0 => ids += field.as_i64().unwrap(),
                    1 => title_bytes += field.as_str().unwrap().len(),
                    _ => blob_bytes += field.as_bytes().unwrap().len(),
                })
                .unwrap();
        }
    });
    assert_eq!(ids, (0..64).sum::<i64>());
    assert_eq!(title_bytes, (0..64).map(|i| format!("title number {i}").len()).sum::<usize>());
    assert_eq!(blob_bytes, 64 * 8);
    assert_eq!(
        made, 0,
        "reading and binding 64 mapped records allocated {made} times; the record handle is the \
         mapping and a range, and each field a view of it"
    );

    // And a field really is the mapping's bytes, not a copy of them.
    let record = facet.record_shared(5).unwrap();
    let whole = record.as_slice();
    let (start, end) = (whole.as_ptr() as usize, whole.as_ptr() as usize + whole.len());
    binder
        .bind_each(&record, |slot, field| {
            if slot == 1 {
                let title = field.as_str().unwrap().as_ptr() as usize;
                assert!((start..end).contains(&title), "the title lies inside the record's own bytes");
            }
        })
        .unwrap();
}

/// A shared record is the same bytes a borrowed read gives.
#[test]
fn a_shared_record_is_the_bytes_a_borrowed_read_gives() {
    let rows: Vec<Vec<u8>> = (0..300i64)
        .map(|i| {
            let mut n = MNode::new();
            n.insert("id".into(), MValue::Int(i));
            n.insert("pad".into(), MValue::Text("y".repeat(40)));
            n.to_bytes()
        })
        .collect();
    let tmp = tempfile::tempdir().unwrap();
    let facet = open(tmp.path(), &rows);
    for ordinal in [0u64, 1, 150, 299] {
        assert_eq!(&*facet.record_shared(ordinal).unwrap(), &*facet.record_bytes(ordinal).unwrap());
    }
    assert!(facet.record_shared(300).is_err(), "past the end");
}
