//! Compare two manifests by logical id. Payloads are not read.
//!
//! The 50,000-record pair has 2,500 content-id replacements. A changed vector
//! can still affect neighbours that stayed in place, so these counts are not a
//! claim that 95% of the graph edges can be kept.

use vectorforge::{LogicalRecord, Manifest, Metric, RecordChange};

fn content(id: u64, salt: f32) -> vectorforge::ContentId {
    vectorforge::ContentId::from_components(&[id as f32 + salt]).expect("content id")
}

fn record(id: u64, salt: f32) -> LogicalRecord {
    LogicalRecord {
        id,
        content_id: content(id, salt),
    }
}

fn main() {
    let earlier_records: Vec<_> = (0..50_000u64).map(|id| record(id, 0.0)).collect();
    let mut later_records = earlier_records.clone();
    for row in &mut later_records[..2_500] {
        row.content_id = content(row.id, 1.0);
    }
    let earlier = Manifest::try_from_records(1, Metric::Dot, earlier_records).expect("earlier");
    let later = Manifest::try_from_records(1, Metric::Dot, later_records).expect("later");
    let changes = later.compare(&earlier).expect("compatible");
    assert_eq!(changes.unchanged(), 47_500);
    assert_eq!(changes.modified(), 2_500);
    assert_eq!(changes.added(), 0);
    assert_eq!(changes.removed(), 0);
    let bytes = earlier.record_bytes() + later.record_bytes();
    println!(
        "replacement examined_records={} record_bytes={} unchanged={} modified={} added={} removed={}",
        changes.examined_records(),
        bytes,
        changes.unchanged(),
        changes.modified(),
        changes.added(),
        changes.removed()
    );

    let earlier = Manifest::try_from_records(
        1,
        Metric::Dot,
        vec![record(1, 0.0), record(2, 0.0), record(3, 0.0)],
    )
    .expect("small earlier");
    let later = Manifest::try_from_records(
        1,
        Metric::Dot,
        vec![record(3, 0.0), record(4, 0.0), record(2, 1.0)],
    )
    .expect("small later");
    let changes = later.compare(&earlier).expect("small");
    assert_eq!(changes.unchanged(), 1);
    assert_eq!(changes.modified(), 1);
    assert_eq!(changes.removed(), 1);
    assert_eq!(changes.added(), 1);
    assert_eq!(changes.moved_rows(), 2);
    assert!(matches!(
        changes.changes()[0],
        RecordChange::Removed { id: 1, .. }
    ));
    println!(
        "mixed examined_records={} record_bytes={} unchanged={} modified={} removed={} added={} moved_rows={}",
        changes.examined_records(),
        earlier.record_bytes() + later.record_bytes(),
        changes.unchanged(),
        changes.modified(),
        changes.removed(),
        changes.added(),
        changes.moved_rows()
    );
}
