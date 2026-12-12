//! Tests for P&M replay and ICT reads with CRC files.
//!
//! Each test sets up an in-memory Delta log with V2 checkpoint JSONs, commit files, and CRC files,
//! then verifies that Protocol & Metadata loading and ICT reads resolve correctly.

use std::collections::HashMap;
use std::sync::Arc;

use rstest::rstest;
use serde_json::{json, Value};
use test_utils::{assert_result_error_with_message, delta_path_for_version};
use url::Url;

use super::LogSegment;
use crate::actions::{DomainMetadata, Format, Metadata, Protocol, SetTransaction};
use crate::crc::{
    try_read_crc_file, try_write_crc_file, Crc, CrcDelta, DomainMetadataState, FileSizeHistogram,
    SetTransactionState,
};
use crate::engine::sync::SyncEngine;
use crate::metrics::{MeteredDeltaEngine, MetricEvent};
use crate::object_store::memory::InMemory;
use crate::object_store::ObjectStoreExt as _;
use crate::path::ParsedLogPath;
use crate::snapshot::{ChecksumWriteResult, IncrementalReplay, SnapshotBuilder, SnapshotRef};
use crate::utils::test_utils::{install_thread_local_metrics_reporter, CapturingReporter};
use crate::utils::FoldWithOption as _;
use crate::{DeltaResult, Engine, Error, Snapshot};

// ============================================================================
// Expected values
// ============================================================================

const SCHEMA_STRING: &str = r#"{"type":"struct","fields":[{"name":"id","type":"integer","nullable":true,"metadata":{}},{"name":"val","type":"string","nullable":true,"metadata":{}}]}"#;

const COMMIT_INFO_TIMESTAMP: i64 = 1587968586154;
const DEFAULT_OPERATION: &str = "TEST_OP";

fn protocol_a() -> Protocol {
    Protocol::try_new_modern(["v2Checkpoint"], ["v2Checkpoint"]).unwrap()
}

fn protocol_b() -> Protocol {
    Protocol::try_new_modern(
        ["v2Checkpoint", "deletionVectors"],
        ["v2Checkpoint", "deletionVectors"],
    )
    .unwrap()
}

fn protocol_c() -> Protocol {
    Protocol::try_new_modern(
        ["v2Checkpoint", "deletionVectors", "timestampNtz"],
        ["v2Checkpoint", "deletionVectors", "timestampNtz"],
    )
    .unwrap()
}

fn protocol_ict() -> Protocol {
    Protocol::try_new_modern(["v2Checkpoint"], ["v2Checkpoint", "inCommitTimestamp"]).unwrap()
}

fn metadata_a() -> Metadata {
    Metadata::new_unchecked(
        "aaa",
        None,
        None,
        Format::default(),
        SCHEMA_STRING,
        vec![],
        Some(1587968585495),
        HashMap::new(),
    )
}

fn metadata_b() -> Metadata {
    Metadata::new_unchecked(
        "bbb",
        None,
        None,
        Format::default(),
        SCHEMA_STRING,
        vec![],
        Some(1587968585495),
        HashMap::new(),
    )
}

fn metadata_ict() -> Metadata {
    Metadata::new_unchecked(
        "5fba94ed-9794-4965-ba6e-6ee3c0d22af9",
        None,
        None,
        Format::default(),
        SCHEMA_STRING,
        vec![],
        Some(1587968585495),
        HashMap::from([(
            "delta.enableInCommitTimestamps".to_string(),
            "true".to_string(),
        )]),
    )
}

// ============================================================================
// Action JSON helpers
// ============================================================================

fn create_table_actions() -> Vec<serde_json::Value> {
    vec![
        commit_info("CREATE", None),
        protocol(protocol_a()),
        metadata(metadata_a()),
    ]
}

fn create_table_actions_with_ict() -> Vec<serde_json::Value> {
    vec![
        commit_info("CREATE", None),
        protocol(protocol_ict()),
        metadata(metadata_a()),
    ]
}

/// A commitInfo action with the given operation and optional in-commit timestamp.
fn commit_info(op: &str, ict: Option<i64>) -> serde_json::Value {
    let mut obj = json!({"commitInfo": {"timestamp": COMMIT_INFO_TIMESTAMP, "operation": op}});
    if let Some(ict) = ict {
        obj["commitInfo"]["inCommitTimestamp"] = json!(ict);
    }
    obj
}

fn protocol(p: Protocol) -> serde_json::Value {
    json!({"protocol": serde_json::to_value(&p).unwrap()})
}

fn metadata(m: Metadata) -> serde_json::Value {
    json!({"metaData": serde_json::to_value(&m).unwrap()})
}

fn add(path: &str, size: i64) -> serde_json::Value {
    json!({"add": {
        "path": path,
        "size": size,
        "partitionValues": {},
        "modificationTime": 0,
        "dataChange": true,
    }})
}

fn remove(path: &str, size: Option<i64>) -> serde_json::Value {
    let mut obj = json!({"remove": {
        "path": path,
        "dataChange": true,
        "deletionTimestamp": 0,
    }});
    if let Some(s) = size {
        obj["remove"]["size"] = json!(s);
    }
    obj
}

fn domain_metadata(domain: &str, configuration: &str) -> serde_json::Value {
    json!({"domainMetadata": {
        "domain": domain,
        "configuration": configuration,
        "removed": false,
    }})
}

fn domain_metadata_tombstone(domain: &str) -> serde_json::Value {
    json!({"domainMetadata": {
        "domain": domain,
        "configuration": "",
        "removed": true,
    }})
}

fn set_txn(app_id: &str, version: i64, last_updated: Option<i64>) -> serde_json::Value {
    let mut obj = json!({"txn": {"appId": app_id, "version": version}});
    if let Some(lu) = last_updated {
        obj["txn"]["lastUpdated"] = json!(lu);
    }
    obj
}

fn crc_json(
    protocol: &Protocol,
    metadata: &Metadata,
    ict: Option<i64>,
    file_sizes: &[i64],
) -> serde_json::Value {
    let total_bytes: i64 = file_sizes.iter().sum();
    let num_files = file_sizes.len() as i64;
    let mut obj = json!({
        "tableSizeBytes": total_bytes,
        "numFiles": num_files,
        "numMetadata": 1,
        "numProtocol": 1,
        "metadata": serde_json::to_value(metadata).unwrap(),
        "protocol": serde_json::to_value(protocol).unwrap(),
    });
    if !file_sizes.is_empty() {
        let mut hist = FileSizeHistogram::create_default();
        for &s in file_sizes {
            hist.insert(s).unwrap();
        }
        obj["fileSizeHistogram"] = serde_json::to_value(&hist).unwrap();
    }
    if let Some(ict) = ict {
        obj["inCommitTimestampOpt"] = json!(ict);
    }
    obj
}

// ============================================================================
// CrcReadTest builder
// ============================================================================

/// Operations that can be applied to an in-memory Delta log.
enum Op {
    V2Checkpoint {
        version: u64,
        protocol: Protocol,
        metadata: Metadata,
    },
    Commit {
        version: u64,
        actions: Vec<serde_json::Value>,
    },
    Crc {
        version: u64,
        protocol: Protocol,
        metadata: Metadata,
        ict: Option<i64>,
        file_sizes: Vec<i64>,
    },
    CorruptCrc {
        version: u64,
    },
}

/// Declarative test builder: accumulate log operations, then build and assert.
struct CrcReadTest {
    ops: Vec<Op>,
}

impl CrcReadTest {
    fn new() -> Self {
        Self { ops: vec![] }
    }

    fn v2_checkpoint(mut self, version: u64, protocol: Protocol, metadata: Metadata) -> Self {
        self.ops.push(Op::V2Checkpoint {
            version,
            protocol,
            metadata,
        });
        self
    }

    /// Write a commit file containing exactly the given actions, in order.
    fn commit(
        mut self,
        version: u64,
        actions: impl IntoIterator<Item = serde_json::Value>,
    ) -> Self {
        let actions: Vec<serde_json::Value> = actions.into_iter().collect();
        self.ops.push(Op::Commit { version, actions });
        self
    }

    fn crc(
        self,
        version: u64,
        protocol: Protocol,
        metadata: Metadata,
        ict: impl Into<Option<i64>>,
    ) -> Self {
        self.crc_with_files(version, protocol, metadata, ict, &[])
    }

    /// Write a CRC file whose on-disk `fileSizeHistogram` is built from `file_sizes`.
    fn crc_with_files(
        mut self,
        version: u64,
        protocol: Protocol,
        metadata: Metadata,
        ict: impl Into<Option<i64>>,
        file_sizes: &[i64],
    ) -> Self {
        self.ops.push(Op::Crc {
            version,
            protocol,
            metadata,
            ict: ict.into(),
            file_sizes: file_sizes.to_vec(),
        });
        self
    }

    fn corrupt_crc(mut self, version: u64) -> Self {
        self.ops.push(Op::CorruptCrc { version });
        self
    }

    /// Execute all operations, returning a built test that can be asserted against.
    async fn build(self) -> BuiltCrcTest {
        Self::validate_ops(&self.ops);

        let store = Arc::new(InMemory::new());
        let url = Url::parse("memory:///").unwrap();
        let engine = SyncEngine::new_with_store(store.clone());

        for op in self.ops {
            match op {
                Op::Commit { version, actions } => {
                    let content = actions
                        .iter()
                        .map(|a| a.to_string())
                        .collect::<Vec<_>>()
                        .join("\n");
                    put(&store, version, "json", &content).await;
                }
                Op::Crc {
                    version,
                    ref protocol,
                    ref metadata,
                    ict,
                    ref file_sizes,
                } => {
                    put(
                        &store,
                        version,
                        "crc",
                        &crc_json(protocol, metadata, ict, file_sizes).to_string(),
                    )
                    .await;
                }
                Op::CorruptCrc { version } => {
                    put(&store, version, "crc", "CORRUPT_CRC_DATA").await;
                }
                Op::V2Checkpoint {
                    version,
                    protocol: p,
                    metadata: m,
                } => {
                    const V2_CKPT_SUFFIX: &str =
                        "checkpoint.00000000-0000-0000-0000-000000000000.json";
                    let content = format!(
                        "{}\n{}\n{}",
                        protocol(p),
                        metadata(m),
                        json!({"checkpointMetadata": {"version": 2}})
                    );
                    put(&store, version, V2_CKPT_SUFFIX, &content).await;
                }
            }
        }

        BuiltCrcTest { engine, url }
    }

    /// Asserts the accumulated ops are valid before `build()` writes anything.
    fn validate_ops(ops: &[Op]) {
        let mut prev: Option<u64> = None;
        for op in ops {
            if let Op::Commit { version, actions } = op {
                // Each commit must contain at least one action.
                assert!(
                    !actions.is_empty(),
                    "commit(v{version}, []): a commit must contain at least one action",
                );
                // Commit versions must be strictly increasing (and therefore unique).
                if let Some(p) = prev {
                    assert!(
                        *version > p,
                        "commit(v{version}): commits must be added in strictly increasing \
                         version order (previous commit was at v{p})",
                    );
                }
                prev = Some(*version);
            }
        }
    }
}

struct BuiltCrcTest {
    engine: SyncEngine,
    url: Url,
}

impl BuiltCrcTest {
    /// Construct a `LogSegment` directly from the store state (no `Snapshot`) and run
    /// `build_crc_from_base` against `base`.
    fn incrementally_build_crc(&self, base: &Crc) -> DeltaResult<Crc> {
        let storage = self.engine.storage_handler();
        let log_root = self.url.join("_delta_log/").unwrap();
        let log_segment =
            LogSegment::for_snapshot_impl(storage.as_ref(), log_root, vec![], None, None)?;
        log_segment.build_crc_from_base(&self.engine, base)
    }

    /// Read the on-disk CRC at `version` from this test's log.
    fn read_crc_at(&self, version: u64) -> DeltaResult<Crc> {
        try_read_crc_file(
            &self.engine,
            &ParsedLogPath::create_parsed_crc(&self.url, version),
        )
    }

    /// Build a snapshot at `version` (or latest if `None`) under `mode`, returning it
    /// alongside a human-readable label like `"v2"` or `"latest"`.
    fn snapshot_at_with_replay(
        &self,
        version: Option<u64>,
        mode: IncrementalReplay,
    ) -> (SnapshotRef, String) {
        let snapshot = Snapshot::builder_for(self.url.clone())
            .with_incremental_crc_replay(mode)
            .fold_with(version, SnapshotBuilder::at_version)
            .build(&self.engine)
            .unwrap();
        let label = version.map_or("latest".to_string(), |v| format!("v{v}"));
        (snapshot, label)
    }

    /// Build a snapshot at `version` with no incremental CRC replay (the `Disabled` default).
    fn snapshot_at(&self, version: Option<u64>) -> (SnapshotRef, String) {
        self.snapshot_at_with_replay(version, IncrementalReplay::Disabled)
    }

    fn snapshot_latest_with_replay(&self, mode: IncrementalReplay) -> SnapshotRef {
        self.snapshot_at_with_replay(None, mode).0
    }

    /// Build a snapshot at `from_version`, then incrementally advance it to latest under `mode`.
    fn snapshot_from(&self, from_version: u64, mode: IncrementalReplay) -> SnapshotRef {
        let base = Snapshot::builder_for(self.url.clone())
            .at_version(from_version)
            .build(&self.engine)
            .unwrap();
        Snapshot::builder_from(base)
            .with_incremental_crc_replay(mode)
            .build(&self.engine)
            .unwrap()
    }

    fn assert_p_m(
        &self,
        version: impl Into<Option<u64>>,
        expected_protocol: &Protocol,
        expected_metadata: &Metadata,
    ) {
        let version = version.into();
        // Protocol and Metadata must resolve identically regardless of the CRC replay budget
        // (no advance / bounded advance / unbounded advance), so assert across the spectrum.
        for mode in [
            IncrementalReplay::Disabled,
            IncrementalReplay::UpToCommits(2),
            IncrementalReplay::Unlimited,
        ] {
            let (snapshot, label) = self.snapshot_at_with_replay(version, mode);
            let table_config = snapshot.table_configuration();
            assert_eq!(
                table_config.protocol(),
                expected_protocol,
                "Protocol mismatch at {label} ({mode:?})"
            );
            assert_eq!(
                table_config.metadata(),
                expected_metadata,
                "Metadata mismatch at {label} ({mode:?})"
            );
        }
    }

    fn assert_ict(&self, version: impl Into<Option<u64>>, expected_ict: Option<i64>) {
        let (snapshot, label) = self.snapshot_at(version.into());
        let ict = snapshot.get_in_commit_timestamp(&self.engine).unwrap();
        assert_eq!(ict, expected_ict, "ICT mismatch at {label}");
    }
}

async fn put(store: &InMemory, version: u64, suffix: &str, content: &str) {
    store
        .put(
            &delta_path_for_version(version, suffix),
            content.as_bytes().to_vec().into(),
        )
        .await
        .unwrap();
}

// TODO: Time travel tests
// TODO: Log compaction tests
// TODO: build_from tests
// TODO: _last_checkpoint tests

// ============================================================================
// Tests: Baseline (no CRC)
// ============================================================================

#[tokio::test]
async fn test_get_p_m_from_delta_no_checkpoint() {
    CrcReadTest::new()
        .commit(
            0, // <-- P & M from here
            [
                commit_info(DEFAULT_OPERATION, None),
                protocol(protocol_a()),
                metadata(metadata_a()),
            ],
        )
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .build()
        .await
        .assert_p_m(None, &protocol_a(), &metadata_a());
}

#[tokio::test]
async fn test_get_p_and_m_from_different_deltas() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(
            1, // <-- P from here
            [commit_info(DEFAULT_OPERATION, None), protocol(protocol_b())],
        )
        .commit(
            2, // <-- M from here
            [commit_info(DEFAULT_OPERATION, None), metadata(metadata_b())],
        )
        .build()
        .await
        .assert_p_m(None, &protocol_b(), &metadata_b());
}

#[tokio::test]
async fn test_get_p_m_from_checkpoint() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a()) // <-- P & M from here
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .build()
        .await
        .assert_p_m(None, &protocol_a(), &metadata_a());
}

#[tokio::test]
async fn test_get_p_m_from_delta_after_checkpoint() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(
            1, // <-- P & M from here
            [
                commit_info(DEFAULT_OPERATION, None),
                protocol(protocol_b()),
                metadata(metadata_b()),
            ],
        )
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .build()
        .await
        .assert_p_m(None, &protocol_b(), &metadata_b());
}

// ============================================================================
// Tests: CRC at target version
// ============================================================================

#[rstest]
#[case::protocol("protocol")]
#[case::metadata("metaData")]
#[tokio::test]
async fn test_fresh_open_crc_cannot_supply_missing_log_action(
    #[case] missing: &str,
    #[values((0, Some(0)), (0, Some(1)), (0, None), (1, Some(1)), (1, None))] request: (
        u64,
        Option<u64>,
    ),
) {
    let (crc_version, at) = request;
    let file_sizes = if crc_version == 0 {
        &[][..]
    } else {
        &[100][..]
    };
    let mut damaged = create_table_actions();
    damaged.retain(|action| action.get(missing).is_none());
    let broken = CrcReadTest::new()
        .commit(0, damaged)
        .crc_with_files(crc_version, protocol_a(), metadata_a(), None, file_sizes)
        .commit(1, [add("a", 100)])
        .build()
        .await;
    let repaired = CrcReadTest::new()
        .commit(0, create_table_actions())
        .crc_with_files(crc_version, protocol_a(), metadata_a(), None, file_sizes)
        .commit(1, [add("a", 100)])
        .build()
        .await;

    // Before the anchor check, a target-version CRC bypassed P&M replay and a stale CRC seeded
    // it even with advancement disabled. Neither is evidence that commit zero has both actions.
    for mode in [IncrementalReplay::Disabled, IncrementalReplay::Unlimited] {
        let err = Snapshot::builder_for(broken.url.clone())
            .with_incremental_crc_replay(mode)
            .fold_with(at, SnapshotBuilder::at_version)
            .build(&broken.engine)
            .unwrap_err();
        assert!(
            matches!(
                (missing, &err),
                ("protocol", Error::MissingProtocol) | ("metaData", Error::MissingMetadata)
            ),
            "{at:?} {mode:?}: {err:?}"
        );
        let version = at.unwrap_or(1);
        let (snapshot, _) = repaired.snapshot_at_with_replay(at, mode);
        assert_eq!(snapshot.version(), version);
        assert_eq!(snapshot.table_configuration().protocol(), &protocol_a());
        assert_eq!(snapshot.table_configuration().metadata(), &metadata_a());
        assert_eq!(
            snapshot.crc().map(|c| c.version),
            (version == crc_version || mode == IncrementalReplay::Unlimited).then_some(version)
        );
    }
}

#[tokio::test]
async fn test_fresh_open_replays_tail_if_crc_anchor_is_incomplete() {
    CrcReadTest::new()
        .commit(0, [commit_info(DEFAULT_OPERATION, None)])
        .crc(0, protocol_a(), metadata_a(), None)
        .commit(1, [protocol(protocol_b()), metadata(metadata_b())])
        .build()
        .await
        .assert_p_m(None, &protocol_b(), &metadata_b());
}

#[rstest]
#[case::missing_protocol(Some(false))]
#[case::complete(Some(true))]
#[case::corrupt(None)]
#[tokio::test]
async fn test_refresh_checks_newer_disk_crc_against_selected_checkpoint(
    #[case] anchor: Option<bool>,
) {
    let store = Arc::new(InMemory::new());
    let engine = MeteredDeltaEngine::new(Arc::new(SyncEngine::new_with_store(store.clone())));
    let root = Url::parse("memory:///").unwrap();
    let write = commit_info("WRITE", None);
    let first = add("first.parquet", 10);
    let second = add("second.parquet", 20);
    let genesis = create_table_actions()
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    put(&store, 0, "json", &genesis).await;
    put(&store, 1, "json", &format!("{write}\n{first}")).await;
    put(&store, 2, "json", &format!("{write}\n{second}")).await;
    let control = Snapshot::builder_for(root.clone())
        .at_version(2)
        .build(&engine)
        .unwrap();
    let replay_only = Snapshot::builder_for(root.clone())
        .at_version(1)
        .build(&engine)
        .unwrap();
    put(
        &store,
        1,
        "crc",
        &crc_json(&protocol_a(), &metadata_a(), None, &[10]).to_string(),
    )
    .await;
    let accepted = Snapshot::builder_for(root.clone())
        .at_version(1)
        .build(&engine)
        .unwrap();
    assert_eq!(
        accepted
            .get_file_stats_if_present()
            .unwrap()
            .table_size_bytes(),
        10
    );

    // The checkpoint at the existing snapshot version arrives only after that snapshot is open.
    let mut checkpoint = format!(
        "{}\n{}\n{first}",
        json!({"checkpointMetadata": {"version": 1}}),
        metadata(metadata_a())
    );
    if let Some(complete) = anchor {
        if complete {
            checkpoint.push_str(&format!("\n{}", protocol(protocol_a())));
        }
        put(
            &store,
            1,
            "checkpoint.00000000-0000-0000-0000-000000000000.json",
            &checkpoint,
        )
        .await;
    } else {
        put(&store, 1, "checkpoint.parquet", "corrupt anchor").await;
        // The older CRC cannot advance or supply newer P&M, so it must not force an anchor read.
        let without_candidate = Snapshot::builder_from(replay_only)
            .at_version(2)
            .build(&engine)
            .unwrap();
        assert!(without_candidate.crc().is_none());
    }
    let file_sizes = if anchor == Some(true) {
        &[10, 20][..]
    } else {
        &[999][..]
    };
    put(
        &store,
        2,
        "crc",
        &crc_json(&protocol_a(), &metadata_a(), None, file_sizes).to_string(),
    )
    .await;

    let refresh = |snapshot, version, mode| {
        Snapshot::builder_from(snapshot)
            .at_version(version)
            .with_incremental_crc_replay(mode)
            .build(&engine)
    };
    match anchor {
        None => assert!(matches!(
            refresh(accepted, 2, IncrementalReplay::Unlimited),
            Err(Error::Parquet(_))
        )),
        Some(false) => {
            // Fresh open lacks the prior evidence. Refresh may instead use S1's in-memory CRC,
            // but must not import the newer disk CRC, even if advancement is disabled.
            let fresh = Snapshot::builder_for(root).at_version(2).build(&engine);
            assert!(matches!(fresh, Err(Error::MissingProtocol)));
            let disabled = refresh(accepted.clone(), 2, IncrementalReplay::Disabled).unwrap();
            assert_eq!(
                disabled
                    .get_file_stats_if_present()
                    .map(|s| s.table_size_bytes()),
                None
            );
            let refreshed = refresh(accepted, 2, IncrementalReplay::Unlimited).unwrap();
            assert_eq!(refreshed.log_segment().checkpoint_version, Some(1));
            assert_eq!(
                refreshed.table_configuration(),
                control.table_configuration()
            );
            let mut actual_bytes = 0;
            for batch in control
                .scan_builder()
                .build()
                .unwrap()
                .scan_metadata(&engine)
                .unwrap()
            {
                actual_bytes = batch
                    .unwrap()
                    .visit_scan_files(actual_bytes, |bytes, f| *bytes += f.size)
                    .unwrap();
            }
            assert_eq!(
                refreshed
                    .get_file_stats_if_present()
                    .unwrap()
                    .table_size_bytes(),
                actual_bytes
            );
        }
        Some(true) => {
            let reporter = Arc::new(CapturingReporter::default());
            let _guard = install_thread_local_metrics_reporter(reporter.clone());
            // A CRC at target works even with advancement disabled.
            let refreshed = refresh(accepted, 2, IncrementalReplay::Disabled).unwrap();
            assert_eq!(
                refreshed
                    .get_file_stats_if_present()
                    .unwrap()
                    .table_size_bytes(),
                30
            );
            let request_totals = || {
                reporter
                    .events()
                    .iter()
                    .fold((0, 0), |(files, bytes), event| match event {
                        MetricEvent::JsonReadCompleted(event) => {
                            (files + event.num_files, bytes + event.bytes_read)
                        }
                        _ => (files, bytes),
                    })
            };
            assert_eq!(request_totals(), (1, checkpoint.len() as u64));
            let third = add("third.parquet", 30);
            put(&store, 3, "json", &format!("{write}\n{third}")).await;
            put(
                &store,
                3,
                "crc",
                &crc_json(&protocol_a(), &metadata_a(), None, &[10, 20, 30]).to_string(),
            )
            .await;
            let refreshed = refresh(refreshed, 3, IncrementalReplay::Disabled).unwrap();
            assert_eq!(
                refreshed
                    .get_file_stats_if_present()
                    .unwrap()
                    .table_size_bytes(),
                60
            );
            assert_eq!(request_totals(), (1, checkpoint.len() as u64));
        }
    }
}

#[rstest]
#[case::outside_refresh_listing(0)]
#[case::relisted_on_refresh(1)]
#[tokio::test]
async fn test_rejected_crc_stays_rejected_on_refresh_and_write(
    #[case] rejected_version: u64,
    #[values(false, true)] missing_protocol: bool,
) {
    let store = Arc::new(InMemory::new());
    let built = BuiltCrcTest {
        engine: SyncEngine::new_with_store(store.clone()),
        url: Url::parse("memory:///").unwrap(),
    };
    let checkpoint_suffix = "checkpoint.00000000-0000-0000-0000-000000000000.json";
    let actual_protocol =
        Protocol::try_new_modern(["v2Checkpoint"], ["v2Checkpoint", "domainMetadata"]).unwrap();
    let checkpoint = |version, actions: &[Value]| {
        std::iter::once(json!({"checkpointMetadata": {"version": version}}))
            .chain(actions.iter().cloned())
            .map(|a| a.to_string())
            .collect::<Vec<_>>()
            .join("\n")
    };
    let checkpoint_file = add("checkpoint.parquet", 10);
    let domain = domain_metadata("fixture", "actual");
    let (present, repair) = if missing_protocol {
        (metadata(metadata_a()), protocol(actual_protocol.clone()))
    } else {
        (protocol(actual_protocol.clone()), metadata(metadata_a()))
    };
    put(
        &store,
        0,
        checkpoint_suffix,
        &checkpoint(0, &[present, domain.clone(), checkpoint_file.clone()]),
    )
    .await;
    let write = commit_info("WRITE", None);
    let first_add = add("first.parquet", 20);
    let second_add = add("second.parquet", 30);
    put(
        &store,
        1,
        "json",
        &format!("{write}\n{repair}\n{first_add}"),
    )
    .await;
    put(&store, 2, "json", &format!("{write}\n{second_add}")).await;
    let (control_v1, _) = built.snapshot_at(Some(1));
    let (control_v2, _) = built.snapshot_at(Some(2));

    let mut crc = crc_json(&actual_protocol, &metadata_a(), None, &[999]);
    crc["domainMetadata"] = json!([domain_metadata("fixture", "rejected")["domainMetadata"]]);
    let rejected_bytes = crc.to_string();
    put(&store, rejected_version, "crc", &rejected_bytes).await;

    let (fresh, _) = built.snapshot_at_with_replay(Some(1), IncrementalReplay::Unlimited);
    assert!(fresh.crc().is_none());
    let update = |snapshot, version| {
        Snapshot::builder_from(snapshot)
            .at_version(version)
            .with_incremental_crc_replay(IncrementalReplay::Unlimited)
            .build(&built.engine)
            .unwrap()
    };
    assert!(Arc::ptr_eq(&fresh, &update(fresh.clone(), 1)));
    let refreshed = update(fresh.clone(), 2);
    assert_eq!(
        refreshed
            .get_file_stats_if_present()
            .map(|s| s.table_size_bytes()),
        None
    );
    assert_eq!(
        refreshed
            .get_domain_metadata("fixture", &built.engine)
            .unwrap(),
        control_v2
            .get_domain_metadata("fixture", &built.engine)
            .unwrap()
    );

    let assert_written_matches_replay = |snapshot: &SnapshotRef, control: &SnapshotRef| {
        let (result, written) = snapshot.write_checksum(&built.engine).unwrap();
        assert!(matches!(result, ChecksumWriteResult::Written));
        let mut files = Vec::new();
        for batch in control
            .clone()
            .scan_builder()
            .build()
            .unwrap()
            .scan_metadata(&built.engine)
            .unwrap()
        {
            files = batch
                .unwrap()
                .visit_scan_files(files, |files, f| files.push(f.size))
                .unwrap();
        }
        let actual = built.read_crc_at(snapshot.version()).unwrap();
        assert_eq!(&actual.metadata, control.table_configuration().metadata());
        assert_eq!(&actual.protocol, control.table_configuration().protocol());
        let stats = written.get_file_stats_if_present().unwrap();
        assert_eq!(stats.table_size_bytes(), files.iter().sum::<i64>());
        assert_eq!(stats.num_files(), files.len() as i64);
        assert_eq!(actual.file_stats(), Some(&stats));
        assert_eq!(
            written
                .get_domain_metadata("fixture", &built.engine)
                .unwrap(),
            control
                .get_domain_metadata("fixture", &built.engine)
                .unwrap()
        );
        assert_eq!(
            actual.domain_metadata_state.expect_complete()["fixture"].configuration(),
            "actual"
        );
        written
    };
    if rejected_version == 1 {
        let (result, unchanged) = fresh.write_checksum(&built.engine).unwrap();
        assert!(matches!(result, ChecksumWriteResult::AlreadyExists));
        assert!(Arc::ptr_eq(&fresh, &unchanged));
        // A checkpoint at the existing version may relist the rejected CRC, but not revive it.
        put(
            &store,
            1,
            checkpoint_suffix,
            &checkpoint(
                1,
                &[
                    protocol(actual_protocol.clone()),
                    metadata(metadata_a()),
                    domain.clone(),
                    checkpoint_file.clone(),
                    first_add.clone(),
                ],
            ),
        )
        .await;
        assert!(update(fresh.clone(), 2)
            .get_file_stats_if_present()
            .is_none());
    } else {
        assert_written_matches_replay(&fresh, &control_v1);
    }
    let written = assert_written_matches_replay(&refreshed, &control_v2);
    assert_eq!(
        store
            .get(&delta_path_for_version(rejected_version, "crc"))
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap(),
        rejected_bytes.as_bytes()
    );

    // A different disk CRC cannot bypass the incomplete anchor. The case that published a
    // complete v1 checkpoint may use it. The writer's in-memory CRC can advance in either case.
    assert_eq!(
        update(fresh.clone(), 2)
            .get_file_stats_if_present()
            .map(|s| s.table_size_bytes()),
        (rejected_version == 1).then_some(60)
    );
    put(&store, 3, "json", &write.to_string()).await;
    let accepted = update(written, 3);
    assert_eq!(
        accepted
            .get_file_stats_if_present()
            .unwrap()
            .table_size_bytes(),
        60
    );

    // A checkpoint ahead of the original snapshot goes through fresh construction.
    put(
        &store,
        3,
        checkpoint_suffix,
        &checkpoint(
            3,
            &[
                protocol(actual_protocol.clone()),
                metadata(metadata_a()),
                domain,
                checkpoint_file,
                first_add,
                second_add,
            ],
        ),
    )
    .await;
    put(
        &store,
        3,
        "crc",
        &crc_json(&actual_protocol, &metadata_a(), None, &[10, 20, 30]).to_string(),
    )
    .await;
    let from_checkpoint = update(fresh, 3);
    assert_eq!(
        from_checkpoint
            .get_file_stats_if_present()
            .unwrap()
            .table_size_bytes(),
        60
    );
}

#[tokio::test]
async fn test_post_commit_preserves_rejected_crc_and_uses_commit_ict() {
    let built = CrcReadTest::new()
        .commit(0, [protocol(protocol_ict())])
        .commit(
            1,
            [metadata(metadata_ict()), commit_info("WRITE", Some(1000))],
        )
        .crc_with_files(0, protocol_ict(), metadata_ict(), 999, &[999])
        .commit(
            2,
            [commit_info("WRITE", Some(2000)), add("second.parquet", 20)],
        )
        .commit(
            3,
            [commit_info("WRITE", Some(3000)), add("third.parquet", 30)],
        )
        .build()
        .await;
    let (fresh, _) = built.snapshot_at(Some(1));
    let commit = ParsedLogPath::create_parsed_published_commit(&built.url, 2);
    // The actual commit exists in storage. With no in-memory CRC there is no delta to apply
    // during derivation, so the CRC delta's contents cannot affect this snapshot.
    let post_commit = Arc::new(fresh.new_post_commit(commit, CrcDelta::default()).unwrap());
    assert_eq!(post_commit.version(), 2);
    assert!(post_commit.crc().is_none());
    assert_eq!(
        post_commit.get_in_commit_timestamp(&built.engine).unwrap(),
        Some(2000)
    );

    let refreshed = Snapshot::builder_from(post_commit.clone())
        .with_incremental_crc_replay(IncrementalReplay::Unlimited)
        .build(&built.engine)
        .unwrap();
    assert_eq!(refreshed.version(), 3);
    assert!(refreshed.crc().is_none());
    assert_eq!(
        refreshed.get_in_commit_timestamp(&built.engine).unwrap(),
        Some(3000)
    );

    let (result, written) = post_commit.write_checksum(&built.engine).unwrap();
    assert!(matches!(result, ChecksumWriteResult::Written));
    assert_eq!(
        written
            .get_file_stats_if_present()
            .unwrap()
            .table_size_bytes(),
        20
    );
    assert_eq!(
        built.read_crc_at(2).unwrap().in_commit_timestamp_opt,
        Some(2000)
    );
    assert_eq!(
        built.read_crc_at(0).unwrap().in_commit_timestamp_opt,
        Some(999)
    );
}

#[rstest]
#[case::protocol("protocol")]
#[case::metadata("metaData")]
#[tokio::test]
async fn test_fresh_open_crc_cannot_supply_missing_checkpoint_action(
    #[case] missing: &str,
    #[values(1, 2)] crc_version: u64,
    #[values(false, true)] repair: bool,
) {
    let store = Arc::new(InMemory::new());
    let engine = SyncEngine::new_with_store(store.clone());
    let root = Url::parse("memory:///").unwrap();
    let checkpoint_protocol =
        Protocol::try_new_modern(["v2Checkpoint"], ["v2Checkpoint", "domainMetadata"]).unwrap();
    let actions = [
        protocol(checkpoint_protocol),
        metadata(metadata_a()),
        json!({"checkpointMetadata": {"version": 1}}),
        domain_metadata("fixture", "from-checkpoint"),
        add("checkpoint.parquet", 10),
    ];
    let checkpoint = actions
        .iter()
        .filter(|action| action.get(missing).is_none())
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    put(
        &store,
        1,
        "checkpoint.00000000-0000-0000-0000-000000000000.json",
        &checkpoint,
    )
    .await;
    let mut tail = add("tail.parquet", 20).to_string();
    if repair {
        let action = actions.iter().find(|a| a.get(missing).is_some()).unwrap();
        tail.push_str(&format!("\n{action}"));
    }
    put(&store, 2, "json", &tail).await;
    let open = |at, mode| {
        Snapshot::builder_for(root.clone())
            .with_incremental_crc_replay(mode)
            .fold_with(at, SnapshotBuilder::at_version)
            .build(&engine)
    };
    let control = repair.then(|| open(Some(2), IncrementalReplay::Disabled).unwrap());
    let mut crc = crc_json(&protocol_b(), &metadata_b(), None, &[999]);
    crc["domainMetadata"] = json!([domain_metadata("fixture", "from-checksum")["domainMetadata"]]);
    put(&store, crc_version, "crc", &crc.to_string()).await;
    let disk_crc = try_read_crc_file(
        &engine,
        &ParsedLogPath::create_parsed_crc(&root, crc_version),
    )
    .unwrap();
    assert_eq!(disk_crc.file_stats().unwrap().table_size_bytes(), 999);
    assert_eq!(
        disk_crc.domain_metadata_state.expect_complete()["fixture"].configuration(),
        "from-checksum"
    );

    for mode in [IncrementalReplay::Disabled, IncrementalReplay::Unlimited] {
        for at in [Some(1), Some(2), None] {
            let result = open(at, mode);
            if let Some(control) = control.as_ref().filter(|_| at != Some(1)) {
                let snapshot = result.unwrap();
                assert_eq!(snapshot.version(), 2);
                let p_m = snapshot.table_configuration();
                assert_eq!(p_m.protocol(), control.table_configuration().protocol());
                assert_eq!(p_m.metadata(), control.table_configuration().metadata());
                assert!(snapshot.crc().is_none());
                assert!(snapshot.get_file_stats_if_present().is_none());
                for snapshot in [control, &snapshot] {
                    assert_eq!(
                        snapshot
                            .get_domain_metadata("fixture", &engine)
                            .unwrap()
                            .as_deref(),
                        Some("from-checkpoint")
                    );
                    let mut files = Vec::new();
                    let scan = snapshot.clone().scan_builder().build().unwrap();
                    for batch in scan.scan_metadata(&engine).unwrap() {
                        files = batch
                            .unwrap()
                            .visit_scan_files(files, |files, f| {
                                files.push((f.path, f.size));
                            })
                            .unwrap();
                    }
                    files.sort();
                    assert_eq!(
                        files,
                        [
                            ("checkpoint.parquet".into(), 10),
                            ("tail.parquet".into(), 20)
                        ]
                    );
                }
            } else {
                let err = result.unwrap_err();
                assert!(
                    matches!(
                        (missing, &err),
                        ("protocol", Error::MissingProtocol) | ("metaData", Error::MissingMetadata)
                    ),
                    "{at:?} {mode:?}: {err:?}"
                );
            }
        }
    }
}

#[tokio::test]
async fn test_fresh_open_crc_propagates_corrupt_checkpoint_error() {
    let store = Arc::new(InMemory::new());
    put(&store, 1, "checkpoint.parquet", "not a parquet file").await;
    let commit = format!("{}\n{}", protocol(protocol_a()), metadata(metadata_a()));
    put(&store, 2, "json", &commit).await;
    let crc = crc_json(&protocol_a(), &metadata_a(), None, &[]).to_string();
    put(&store, 1, "crc", &crc).await;
    put(&store, 2, "crc", &crc).await;
    let engine = SyncEngine::new_with_store(store);
    for version in [1, 2] {
        let err = Snapshot::builder_for(Url::parse("memory:///").unwrap())
            .at_version(version)
            .build(&engine)
            .unwrap_err();
        assert!(matches!(err, Error::Parquet(_)), "{err:?}");
    }
}

#[tokio::test]
async fn test_fresh_open_crc_does_not_replace_missing_genesis() {
    let built = CrcReadTest::new()
        .commit(1, [add("a", 100)])
        .crc_with_files(1, protocol_a(), metadata_a(), None, &[100])
        .build()
        .await;
    for at in [Some(1), None] {
        let err = Snapshot::builder_for(built.url.clone())
            .fold_with(at, SnapshotBuilder::at_version)
            .build(&built.engine)
            .unwrap_err();
        assert!(
            matches!(err, Error::Generic(ref msg)
            if msg == "Expected snapshot history from version 0 without a checkpoint, found first commit at version 1"),
            "{err:?}"
        );
    }
}

#[rstest]
#[tokio::test]
async fn test_fresh_open_valid_crc_reads_one_genesis_file(#[values(false, true)] bad_hint: bool) {
    let store = Arc::new(InMemory::new());
    let genesis = create_table_actions()
        .iter()
        .map(Value::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    put(&store, 0, "json", &genesis).await;
    for v in 1..=32 {
        put(
            &store,
            v,
            "json",
            &add(&format!("{v}.parquet"), 100).to_string(),
        )
        .await;
    }
    put(
        &store,
        32,
        "crc",
        &crc_json(&protocol_a(), &metadata_a(), None, &[100; 32]).to_string(),
    )
    .await;
    if bad_hint {
        store
            .put(
                &"_delta_log/_last_checkpoint".into(),
                r#"{"version":999,"size":1}"#.into(),
            )
            .await
            .unwrap();
    }
    let engine = MeteredDeltaEngine::new(Arc::new(SyncEngine::new_with_store(store)));
    let reporter = Arc::new(CapturingReporter::default());
    let _guard = install_thread_local_metrics_reporter(reporter.clone());
    let builder = Snapshot::builder_for(Url::parse("memory:///").unwrap());
    // The contradictory hint is exercised through latest listing, not time travel.
    let snapshot = if bad_hint {
        builder
    } else {
        builder.at_version(32)
    }
    .build(&engine)
    .unwrap();
    assert_eq!(snapshot.version(), 32);
    assert_eq!(
        snapshot.get_file_stats_if_present().unwrap().num_files(),
        32
    );
    let requested = reporter
        .events()
        .iter()
        .fold((0, 0), |(files, bytes), event| match event {
            MetricEvent::JsonReadCompleted(event) => {
                (files + event.num_files, bytes + event.bytes_read)
            }
            _ => (files, bytes),
        });
    assert_eq!(requested, (1, genesis.len() as u64));
}

#[tokio::test]
async fn test_fresh_open_crc_with_retained_multipart_checkpoint() {
    let store = Arc::new(InMemory::new());
    for part in 1..=5 {
        let name = format!("00000000000000000001.checkpoint.{part:010}.0000000005.parquet");
        let path = format!("./tests/data/parquet_row_group_skipping/_delta_log/{name}");
        store
            .put(
                &format!("_delta_log/{name}").into(),
                std::fs::read(path).unwrap().into(),
            )
            .await
            .unwrap();
    }
    let engine = SyncEngine::new_with_store(store);
    let root = Url::parse("memory:///").unwrap();
    let control = Snapshot::builder_for(root.clone()).build(&engine).unwrap();
    let crc = control
        .log_segment()
        .build_crc_from_checkpoint(&engine, None)
        .unwrap()
        .unwrap();
    let crc_path = ParsedLogPath::create_parsed_crc(&root, 1);
    try_write_crc_file(&engine, &crc_path.location.location, &crc).unwrap();
    let snapshot = Snapshot::builder_for(root)
        .at_version(1)
        .build(&engine)
        .unwrap();
    assert_eq!(
        snapshot.table_configuration().protocol(),
        control.table_configuration().protocol()
    );
    assert_eq!(
        snapshot.table_configuration().metadata(),
        control.table_configuration().metadata()
    );
    let stats = snapshot.get_file_stats_if_present().unwrap();
    assert_eq!((stats.num_files(), stats.table_size_bytes()), (1, 4959));
}

#[tokio::test]
async fn test_fresh_open_crc_with_retained_classic_checkpoint() {
    let store = Arc::new(InMemory::new());
    store
        .put(
            &delta_path_for_version(2, "checkpoint.parquet"),
            include_bytes!("../../tests/data/with_checkpoint_no_last_checkpoint/_delta_log/00000000000000000002.checkpoint.parquet")
                .as_slice()
                .into(),
        )
        .await
        .unwrap();
    let built = BuiltCrcTest {
        engine: SyncEngine::new_with_store(store.clone()),
        url: Url::parse("memory:///").unwrap(),
    };
    let (checkpoint, _) = built.snapshot_at(Some(2));
    let crc = checkpoint
        .log_segment()
        .build_crc_from_checkpoint(&built.engine, None)
        .unwrap()
        .unwrap();
    let crc_path = ParsedLogPath::create_parsed_crc(&built.url, 2);
    try_write_crc_file(&built.engine, &crc_path.location.location, &crc).unwrap();
    put(&store, 3, "json", &add("tail", 100).to_string()).await;

    for (at, version) in [(Some(2), 2), (Some(3), 3), (None, 3)] {
        let (snapshot, _) = built.snapshot_at_with_replay(at, IncrementalReplay::Unlimited);
        assert_eq!(snapshot.version(), version);
        assert_eq!(snapshot.table_configuration().protocol(), &crc.protocol);
        assert_eq!(snapshot.table_configuration().metadata(), &crc.metadata);
        assert_eq!(snapshot.crc().map(|c| c.version), Some(version));
    }
}

#[tokio::test]
async fn test_get_p_m_from_crc_at_target() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .crc(2, protocol_b(), metadata_b(), None) // <-- P & M from here
        .build()
        .await
        .assert_p_m(None, &protocol_b(), &metadata_b());
}

#[tokio::test]
async fn test_crc_preferred_over_delta_at_target() {
    // The P & M for the 002.crc and 002.json should NOT be different in practice.
    // We only do this for this test so we can differentiate which P & M is used.
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .commit(
            2, // <-- P from here
            [
                commit_info(DEFAULT_OPERATION, None),
                protocol(protocol_b()),
                metadata(metadata_a()),
            ],
        )
        .crc(2, protocol_c(), metadata_b(), None) // <-- P & M from here
        .build()
        .await
        .assert_p_m(None, &protocol_c(), &metadata_b());
}

#[tokio::test]
async fn test_corrupt_crc_at_target_falls_back() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a()) // <-- P & M from here
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .corrupt_crc(2) // <-- Corrupt! Fall back to replay.
        .build()
        .await
        .assert_p_m(None, &protocol_a(), &metadata_a());
}

#[tokio::test]
async fn test_crc_wins_over_checkpoint() {
    // The P & M for the 002.crc and the v2 checkpoint should NOT be different in practice.
    // We only do this for this test so we can differentiate which P & M is used.
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .v2_checkpoint(2, protocol_a(), metadata_a())
        .crc(2, protocol_b(), metadata_b(), None) // <-- P & M from here
        .build()
        .await
        .assert_p_m(None, &protocol_b(), &metadata_b());
}

#[tokio::test]
async fn test_checkpoint_on_corrupt_crc() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .v2_checkpoint(2, protocol_a(), metadata_a()) // <-- P & M from here
        .corrupt_crc(2) // <-- Corrupt! Fall back to replay.
        .build()
        .await
        .assert_p_m(None, &protocol_a(), &metadata_a());
}

// ============================================================================
// Tests: CRC at version < target
// ============================================================================

#[tokio::test]
async fn test_crc_at_earlier_version() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .crc(1, protocol_b(), metadata_b(), None) // <-- P & M from here
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .build()
        .await
        .assert_p_m(None, &protocol_b(), &metadata_b());
}

#[tokio::test]
async fn test_get_p_from_newer_delta_over_older_crc() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .crc(1, protocol_b(), metadata_b(), None) // <-- M from here
        .commit(
            2,
            [commit_info(DEFAULT_OPERATION, None), protocol(protocol_c())],
        )
        .build()
        .await
        .assert_p_m(None, &protocol_c(), &metadata_b());
}

#[tokio::test]
async fn test_get_m_from_newer_delta_over_older_crc() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .crc(1, protocol_b(), metadata_b(), None) // <-- P from here
        .commit(
            2, // <-- M from here
            [commit_info(DEFAULT_OPERATION, None), metadata(metadata_a())],
        )
        .build()
        .await
        .assert_p_m(None, &protocol_b(), &metadata_a());
}

#[tokio::test]
async fn test_corrupt_crc_at_non_target_version_falls_back() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a()) // <-- P & M from here
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .corrupt_crc(1) // <-- Corrupt! Fall back to replay.
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .build()
        .await
        .assert_p_m(None, &protocol_a(), &metadata_a());
}

#[tokio::test]
async fn test_crc_before_checkpoint_is_ignored() {
    CrcReadTest::new()
        .commit(
            0,
            [
                commit_info(DEFAULT_OPERATION, None),
                protocol(protocol_a()),
                metadata(metadata_a()),
            ],
        )
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .crc(1, protocol_c(), metadata_b(), None)
        .v2_checkpoint(2, protocol_b(), metadata_a()) // <-- P & M from here
        .commit(3, [commit_info(DEFAULT_OPERATION, None)])
        .build()
        .await
        .assert_p_m(None, &protocol_b(), &metadata_a());
}

// ============================================================================
// Tests: ICT from CRC
// ============================================================================

#[tokio::test]
async fn test_ict_from_crc_at_snapshot_version() {
    CrcReadTest::new()
        .v2_checkpoint(0, protocol_ict(), metadata_ict())
        .commit(1, [commit_info(DEFAULT_OPERATION, Some(2000))])
        .crc(1, protocol_ict(), metadata_ict(), 1000) // <-- ICT from here
        .build()
        .await
        .assert_ict(None, Some(1000));
}

#[tokio::test]
async fn test_ict_errors_when_crc_has_no_ict() {
    let setup = CrcReadTest::new()
        .v2_checkpoint(0, protocol_ict(), metadata_ict())
        .commit(1, [commit_info(DEFAULT_OPERATION, Some(2000))])
        .crc(1, protocol_ict(), metadata_ict(), None)
        .build()
        .await;

    let (snapshot, _) = setup.snapshot_at(None);
    let result = snapshot.get_in_commit_timestamp(&setup.engine);

    assert_result_error_with_message(
        result,
        "In-Commit Timestamp not found in CRC file at version 1",
    );
}

// ============================================================================
// Tests: CrcReadTest framework itself
// ============================================================================

/// Build a `CrcReadTest` containing one commit per version, in the given order.
async fn build_with_commit_versions(versions: &[u64]) -> BuiltCrcTest {
    let mut t = CrcReadTest::new();
    for &v in versions {
        t = t.commit(v, [commit_info(DEFAULT_OPERATION, None)]);
    }
    t.build().await
}

#[rstest::rstest]
#[case::single(&[0])]
#[case::consecutive(&[0, 1, 2])]
#[case::with_gaps(&[0, 5, 88, 1000])]
#[tokio::test]
async fn test_commit_versions_strictly_increasing_succeeds(#[case] versions: &[u64]) {
    build_with_commit_versions(versions).await;
}

#[rstest::rstest]
#[case::immediate_duplicate(&[0, 0])]
#[case::later_duplicate(&[0, 1, 1])]
#[case::immediate_decrease(&[5, 3])]
#[case::later_decrease(&[0, 5, 4])]
#[case::decrease_to_zero(&[2, 0])]
#[tokio::test]
#[should_panic(expected = "strictly increasing")]
async fn test_commit_versions_not_increasing_panics(#[case] versions: &[u64]) {
    build_with_commit_versions(versions).await;
}

#[tokio::test]
#[should_panic(expected = "at least one action")]
async fn test_commit_empty_actions_panics() {
    CrcReadTest::new().commit(0, []).build().await;
}

// ============================================================================
// Integration tests for incremental CRC replay
// ============================================================================

fn crc_with_dm_and_txn_states(dm: DomainMetadataState, txn: SetTransactionState) -> Crc {
    Crc {
        domain_metadata_state: dm,
        set_transaction_state: txn,
        ..Default::default()
    }
}

fn crc_complete_empty_dm_set_txn() -> Crc {
    crc_with_dm_and_txn_states(
        DomainMetadataState::Complete(HashMap::new()),
        SetTransactionState::Complete(HashMap::new()),
    )
}

fn dm_entry(domain: &str, configuration: &str) -> (String, DomainMetadata) {
    (
        domain.to_string(),
        DomainMetadata::new(domain.to_string(), configuration.to_string()),
    )
}

fn txn_entry(app_id: &str, version: i64, last_updated: Option<i64>) -> (String, SetTransaction) {
    (
        app_id.to_string(),
        SetTransaction::new(app_id.to_string(), version, last_updated),
    )
}

// === Protocol / metadata ===

#[rstest]
#[case::newest_p_wins(vec![protocol(protocol_b()), commit_info("WRITE", None)], protocol_b(), metadata_a())]
#[case::newest_m_wins(vec![metadata(metadata_b()), commit_info("WRITE", None)], protocol_a(), metadata_b())]
#[case::base_preserved_when_segment_has_none(vec![commit_info("WRITE", None)], protocol_a(), metadata_a())]
#[tokio::test]
async fn test_p_m_propagation(
    #[case] v1_actions: Vec<Value>,
    #[case] expected_p: Protocol,
    #[case] expected_m: Metadata,
) {
    let base = Crc {
        protocol: protocol_a(),
        metadata: metadata_a(),
        ..crc_complete_empty_dm_set_txn()
    };
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(1, v1_actions)
        .build()
        .await
        .incrementally_build_crc(&base)
        .unwrap();
    assert_eq!(crc.protocol, expected_p);
    assert_eq!(crc.metadata, expected_m);
}

// === ICT ===

#[rstest]
#[case::captures_newest(vec![commit_info("WRITE", Some(2000))], Some(2000))]
#[case::none_when_newest_has_no_commit_info(vec![set_txn("app", 1, None)], None)]
#[tokio::test]
async fn test_ict_from_newest_commit_only_replaces_base(
    #[case] v2_actions: Vec<Value>,
    #[case] expected_ict: Option<i64>,
) {
    // Base carries an ICT so each case proves the delta's ICT replaces the base's
    let base = Crc {
        in_commit_timestamp_opt: Some(500),
        ..crc_complete_empty_dm_set_txn()
    };
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions_with_ict())
        .commit(1, [commit_info("WRITE", Some(1000))])
        .commit(2, v2_actions)
        .build()
        .await
        .incrementally_build_crc(&base)
        .unwrap();
    assert_eq!(crc.in_commit_timestamp_opt, expected_ict);
}

// === Domain metadata ===

#[rstest]
#[case::complete_base(DomainMetadataState::Complete(
    HashMap::from([dm_entry("a", "base_a"), dm_entry("b", "base_b")])
))]
#[case::partial_base(DomainMetadataState::Partial(
    HashMap::from([dm_entry("a", "base_a"), dm_entry("b", "base_b")])
))]
#[tokio::test]
async fn test_dm_overrides_base_and_preserves_completeness(#[case] base_dm: DomainMetadataState) {
    let base = crc_with_dm_and_txn_states(base_dm, SetTransactionState::Complete(HashMap::new()));
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(
            1, // <-- updates "a"; "b" stays at base value
            [commit_info("WRITE", None), domain_metadata("a", "new_a")],
        )
        .build()
        .await
        .incrementally_build_crc(&base)
        .unwrap();
    // Variant preservation: `expect_*` panics if the base's variant did not survive.
    let map = match &base.domain_metadata_state {
        DomainMetadataState::Complete(_) => crc.domain_metadata_state.expect_complete(),
        DomainMetadataState::Partial(_) => crc.domain_metadata_state.expect_partial(),
    };
    assert_eq!(map["a"].configuration(), "new_a");
    assert_eq!(map["b"].configuration(), "base_b");
}

#[rstest]
#[case::complete_base(DomainMetadataState::Complete(
    HashMap::from([dm_entry("a", "base_a"), dm_entry("b", "base_b")])
))]
#[case::partial_base(DomainMetadataState::Partial(
    HashMap::from([dm_entry("a", "base_a"), dm_entry("b", "base_b")])
))]
#[tokio::test]
async fn test_dm_tombstone_removes_entry_from_base(#[case] base_dm: DomainMetadataState) {
    let base = crc_with_dm_and_txn_states(base_dm, SetTransactionState::Complete(HashMap::new()));
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(
            1, // <-- tombstone removes "a" from the base map
            [commit_info("WRITE", None), domain_metadata_tombstone("a")],
        )
        .build()
        .await
        .incrementally_build_crc(&base)
        .unwrap();
    let map = match &base.domain_metadata_state {
        DomainMetadataState::Complete(_) => crc.domain_metadata_state.expect_complete(),
        DomainMetadataState::Partial(_) => crc.domain_metadata_state.expect_partial(),
    };
    assert!(!map.contains_key("a"));
    assert_eq!(map["b"].configuration(), "base_b"); // <-- untouched entry preserved
}

#[tokio::test]
async fn test_dm_newer_commit_wins_over_older_commit_for_same_domain() {
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(1, [commit_info("WRITE", None), domain_metadata("d", "old")])
        .commit(
            2, // <-- same domain in two commits; newest wins
            [commit_info("WRITE", None), domain_metadata("d", "new")],
        )
        .build()
        .await
        .incrementally_build_crc(&crc_complete_empty_dm_set_txn())
        .unwrap();
    let map = crc.domain_metadata_state.expect_complete();
    assert_eq!(map["d"].configuration(), "new");
}

// === SetTransaction ===

#[rstest]
#[case::complete_base(SetTransactionState::Complete(HashMap::from([
    txn_entry("app_a", 1, Some(100)),
    txn_entry("app_b", 2, Some(200)),
])))]
#[case::partial_base(SetTransactionState::Partial(HashMap::from([
    txn_entry("app_a", 1, Some(100)),
    txn_entry("app_b", 2, Some(200)),
])))]
#[tokio::test]
async fn test_txn_overrides_base_and_preserves_completeness(#[case] base_txn: SetTransactionState) {
    let base = crc_with_dm_and_txn_states(DomainMetadataState::Complete(HashMap::new()), base_txn);
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(
            1,
            [set_txn("app_a", 42, Some(999)), commit_info("WRITE", None)],
        )
        .build()
        .await
        .incrementally_build_crc(&base)
        .unwrap();
    let map = match &base.set_transaction_state {
        SetTransactionState::Complete(_) => crc.set_transaction_state.expect_complete(),
        SetTransactionState::Partial(_) => crc.set_transaction_state.expect_partial(),
    };
    assert_eq!(map["app_a"].version, 42);
    assert_eq!(map["app_a"].last_updated, Some(999));
    assert_eq!(map["app_b"].version, 2);
    assert_eq!(map["app_b"].last_updated, Some(200));
}

#[tokio::test]
async fn test_txn_newer_commit_wins_over_older_commit_for_same_app() {
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(
            1,
            [set_txn("app", 1, Some(100)), commit_info("WRITE", None)],
        )
        .commit(
            2, // <-- same app in two commits; newest wins
            [set_txn("app", 42, Some(999)), commit_info("WRITE", None)],
        )
        .build()
        .await
        .incrementally_build_crc(&crc_complete_empty_dm_set_txn())
        .unwrap();
    let map = crc.set_transaction_state.expect_complete();
    assert_eq!(map["app"].version, 42);
    assert_eq!(map["app"].last_updated, Some(999));
}

// === File stats (in-memory base) ===

#[tokio::test]
async fn test_adds_and_removes_accumulate() {
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(1, [commit_info("WRITE", None), add("a", 100)])
        .commit(2, [commit_info("WRITE", None), add("b", 200)])
        .commit(3, [commit_info("WRITE", None), add("c", 300)])
        .commit(4, [remove("a", Some(100)), commit_info("WRITE", None)])
        .commit(5, [commit_info("WRITE", None), add("d", 400)])
        .commit(6, [remove("b", Some(200)), commit_info("WRITE", None)])
        .build()
        .await
        .incrementally_build_crc(&crc_complete_empty_dm_set_txn())
        .unwrap();
    assert!(crc.file_stats_state().is_complete());
    let stats = crc.file_stats().unwrap();
    assert_eq!(stats.num_files(), 2); // a and b removed; c and d remain
    assert_eq!(stats.table_size_bytes(), 700); // c (300) + d (400)
}

// === Indeterminate trips ===

// Three distinct ways a single commit can lose incremental safety.
#[rstest]
#[case::remove_no_size(vec![commit_info("WRITE", None), remove("orphan", None)])]
#[case::add_with_unsafe_op(vec![commit_info("ANALYZE STATS", None), add("a", 100)])]
#[case::add_with_no_commit_info(vec![add("a", 100)])]
#[tokio::test]
async fn test_trips_indeterminate(#[case] v1_actions: Vec<Value>) {
    // Base carries DM + txn entries so we can verify the indeterminate trip is scoped
    // to file stats and leaves other state alone.
    let base = crc_with_dm_and_txn_states(
        DomainMetadataState::Complete(HashMap::from([dm_entry("d", "base_d")])),
        SetTransactionState::Complete(HashMap::from([txn_entry("app", 5, Some(100))])),
    );
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(1, v1_actions)
        .build()
        .await
        .incrementally_build_crc(&base)
        .unwrap();
    assert!(crc.file_stats_state().is_indeterminate());
    assert_eq!(
        crc.domain_metadata_state.expect_complete()["d"].configuration(),
        "base_d",
    );
    assert_eq!(
        crc.set_transaction_state.expect_complete()["app"].version,
        5
    );
}

// === On-disk base CRC (exercises serde round-trip) ===

#[tokio::test]
async fn test_from_disk_advances_file_stats() {
    let built = CrcReadTest::new()
        .commit(0, create_table_actions())
        // Base CRC: a (100 B, bin 0) + b (10_000 B, bin 1).
        .crc_with_files(0, protocol_a(), metadata_a(), None, &[100, 10_000])
        .commit(1, [commit_info("WRITE", None), add("c", 20_000)]) // c lands in bin 2
        .commit(2, [remove("a", Some(100)), commit_info("WRITE", None)]) // a removed from bin 0
        .build()
        .await;
    let base = built.read_crc_at(0).unwrap();
    let crc = built.incrementally_build_crc(&base).unwrap();
    assert!(crc.file_stats_state().is_complete());
    let stats = crc.file_stats().unwrap();
    assert_eq!(stats.num_files(), 2);
    assert_eq!(stats.table_size_bytes(), 30_000); // b (10_000) + c (20_000)

    let hist = stats.file_size_histogram().unwrap();
    assert_eq!(hist.file_counts()[0], 0); // a was removed
    assert_eq!(hist.file_counts()[1], 1); // b
    assert_eq!(hist.total_bytes()[1], 10_000);
    assert_eq!(hist.file_counts()[2], 1); // c
    assert_eq!(hist.total_bytes()[2], 20_000);
}

#[tokio::test]
async fn test_from_disk_no_histogram_means_no_result_histogram() {
    // Empty file_sizes => no histogram persisted on disk.
    let built = CrcReadTest::new()
        .commit(0, create_table_actions())
        .crc(0, protocol_a(), metadata_a(), None)
        .commit(1, [commit_info("WRITE", None), add("a", 100)])
        .build()
        .await;
    let base = built.read_crc_at(0).unwrap();
    let crc = built.incrementally_build_crc(&base).unwrap();
    assert!(crc.file_stats().unwrap().file_size_histogram().is_none());
}

#[tokio::test]
async fn test_from_disk_with_non_zero_crc_version() {
    // Stale CRC is at v2, not v0. Replay covers (2, 3].
    let built = CrcReadTest::new()
        .commit(0, create_table_actions())
        .commit(1, [commit_info("WRITE", None), add("a", 100)])
        .commit(2, [commit_info("WRITE", None), add("b", 200)])
        .crc_with_files(2, protocol_a(), metadata_a(), None, &[100, 200])
        .commit(3, [commit_info("WRITE", None), add("c", 300)])
        .build()
        .await;
    let base = built.read_crc_at(2).unwrap();
    let crc = built.incrementally_build_crc(&base).unwrap();
    assert!(crc.file_stats_state().is_complete());
    let stats = crc.file_stats().unwrap();
    // Base CRC at v=2 has a (100), b (200); replay over (2, 3] adds c (300).
    assert_eq!(stats.num_files(), 3); // a, b, c
    assert_eq!(stats.table_size_bytes(), 600); // a (100) + b (200) + c (300)
}

#[tokio::test]
async fn test_full_replay_across_two_commits_propagates_all_state() {
    // Realistic shape: a table evolves over two commits. v=1 initial activity; v=2 adds
    // more, removes an older file, updates metadata, and stamps an ICT. The create_table_actions
    // (and the base) use an ICT-enabled protocol so the v=2 ICT is well-formed.
    let base = Crc {
        protocol: protocol_ict(),
        metadata: metadata_a(),
        ..crc_complete_empty_dm_set_txn()
    };
    let crc = CrcReadTest::new()
        .commit(0, create_table_actions_with_ict())
        .commit(
            1,
            [
                commit_info("WRITE", None),
                add("a", 100),
                domain_metadata("kept", "v1_value"),
                set_txn("app_a", 1, Some(100)),
            ],
        )
        .commit(
            2,
            [
                commit_info("WRITE", Some(9999)),
                metadata(metadata_b()),
                add("b", 200),
                remove("a", Some(100)),
                domain_metadata("d", "x"),
                set_txn("app_b", 5, Some(200)),
            ],
        )
        .build()
        .await
        .incrementally_build_crc(&base)
        .unwrap();

    // Newest commit's M and ICT win; protocol stays at create_table_actions's ICT-enabled choice.
    assert_eq!(crc.protocol, protocol_ict());
    assert_eq!(crc.metadata, metadata_b());
    assert_eq!(crc.in_commit_timestamp_opt, Some(9999));

    // File stats accumulated across both commits: a added then removed; b remains.
    assert!(crc.file_stats_state().is_complete());
    let stats = crc.file_stats().unwrap();
    assert_eq!(stats.num_files(), 1); // only b remains
    assert_eq!(stats.table_size_bytes(), 200); // b (200)

    // DM and txn entries from BOTH commits land in the result map.
    let dm = crc.domain_metadata_state.expect_complete();
    assert_eq!(dm["kept"].configuration(), "v1_value");
    assert_eq!(dm["d"].configuration(), "x");
    let txn = crc.set_transaction_state.expect_complete();
    assert_eq!(txn["app_a"].version, 1);
    assert_eq!(txn["app_b"].version, 5);
}

// ============================================================================
// Tests: incremental-replay budget gate
// ============================================================================

// Commits 0-3 (target v3) with a CRC at `crc_version`, so distance = 3 - crc_version.
#[rstest]
// CRC already at the target (distance 0): used regardless of mode, even Disabled.
#[case::at_target_disabled(3, IncrementalReplay::Disabled, Some(3))]
// Stale CRC (distance >= 1): advancement depends on the budget.
#[case::disabled_stale(1, IncrementalReplay::Disabled, None)]
#[case::up_to_zero(1, IncrementalReplay::UpToCommits(0), None)]
#[case::interior(2, IncrementalReplay::UpToCommits(5), Some(3))] // distance 1 < 5
#[case::at_budget(1, IncrementalReplay::UpToCommits(2), Some(3))] // distance 2 == 2
#[case::over_budget(1, IncrementalReplay::UpToCommits(1), None)] // distance 2 > 1
#[case::unlimited(0, IncrementalReplay::Unlimited, Some(3))] // distance 3
#[tokio::test]
async fn test_stale_crc_advanced_only_within_replay_budget(
    #[case] crc_version: u64,
    #[case] mode: IncrementalReplay,
    #[case] expected_crc_version: Option<u64>,
) {
    let built = CrcReadTest::new()
        .v2_checkpoint(0, protocol_a(), metadata_a())
        .commit(1, [commit_info(DEFAULT_OPERATION, None)])
        .commit(2, [commit_info(DEFAULT_OPERATION, None)])
        .commit(3, [commit_info(DEFAULT_OPERATION, None)])
        .crc(crc_version, protocol_a(), metadata_a(), None)
        .build()
        .await;
    let snapshot = built.snapshot_latest_with_replay(mode);
    assert_eq!(snapshot.version(), 3);
    assert_eq!(snapshot.crc().map(|c| c.version), expected_crc_version);
}

// ============================================================================
// Tests: incremental build (builder_from) reads P&M from the CRC
// ============================================================================

// `builder_from` (incremental snapshot) Protocol resolution.
// - CRC layouts: no new CRC / CRC below a json change / CRC above a json change / CRC at latest.
// - Replay modes: normal CRC replay / incremental CRC replay (Unlimited).
// The JSON protocol change is `protocol_b`; the CRC carries `protocol_c`, which matches no JSON
// version, so the result traces its source. The newer JSON change wins when it is above the CRC;
// otherwise the CRC supersedes it.
#[rstest]
#[case::no_crc(6, None, protocol_b())] // change found by replay
#[case::crc_below_change(8, Some(6), protocol_b())] // newer JSON change wins
#[case::crc_above_change(6, Some(8), protocol_c())] // CRC supersedes the change
#[case::crc_at_latest(6, Some(10), protocol_c())] // CRC at end version
#[tokio::test]
async fn test_incremental_build_from_reads_protocol_from_crc(
    #[case] protocol_change_version: u64,
    #[case] crc_version: Option<u64>,
    #[case] expected_protocol: Protocol,
    // Protocol & Metadata must resolve identically regardless of the CRC replay strategy or
    // budget.
    #[values(
        IncrementalReplay::Disabled,
        IncrementalReplay::UpToCommits(2),
        IncrementalReplay::Unlimited
    )]
    mode: IncrementalReplay,
) {
    // ====== GIVEN =====
    // v0 sets protocol_a; v5 is the "from" Snapshot version.
    let mut setup = CrcReadTest::new().commit(
        0,
        [
            commit_info(DEFAULT_OPERATION, None),
            protocol(protocol_a()),
            metadata(metadata_a()),
        ],
    );
    // `protocol_change_version` has a JSON commit changing the protocol to protocol_b.
    for v in 1..=10 {
        let mut actions = vec![commit_info(DEFAULT_OPERATION, None)];
        if v == protocol_change_version {
            actions.push(protocol(protocol_b()));
        }
        setup = setup.commit(v, actions);
    }
    if let Some(v) = crc_version {
        // Hack: the CRC carries protocol_c, matching no JSON version.
        setup = setup.crc(v, protocol_c(), metadata_a(), None);
    }
    let built = setup.build().await;

    // ====== WHEN =====
    let snapshot = built.snapshot_from(5, mode);

    // ====== THEN =====
    assert_eq!(snapshot.version(), 10);
    assert_eq!(
        snapshot.table_configuration().protocol(),
        &expected_protocol,
        "protocol_change@{protocol_change_version} crc={crc_version:?} mode={mode:?}"
    );
}
