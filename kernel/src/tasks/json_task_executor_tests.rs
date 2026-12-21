//! End-to-end JSON operation-task runs through the real `AsyncOperationDriver`. The host lists a
//! local `_delta_log` and executes admitted P&M plans with the sync plan executor, so the snapshot
//! state machine runs to completion. The data read oracle uses the sync Parquet reader.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use serde_json::json;
use url::Url;

use super::*;
use crate::arrow::array::{Array, ArrayRef, Int64Array, RecordBatch};
use crate::engine::arrow_data::ArrowEngineData;
use crate::engine::sync::SyncEngine;
use crate::engine_data::RowVisitor;
use crate::expressions::{ArrayData, ColumnName};
use crate::parquet::arrow::ArrowWriter;
use crate::plans::Operation;
use crate::schema::SchemaRef;
use crate::snapshot::{Snapshot, SnapshotRef};
use crate::{DeltaResult, Engine, EngineData};

const PROTOCOL_LINE: &str = r#"{"protocol":{"minReaderVersion":1,"minWriterVersion":2}}"#;

fn schema(fields: &[(&str, bool)]) -> String {
    json!({
        "type": "struct",
        "fields": fields
            .iter()
            .map(|(name, nullable)| json!({"name": name, "type": "long", "nullable": nullable, "metadata": {}}))
            .collect::<Vec<_>>(),
    })
    .to_string()
}

fn metadata_line(schema_string: &str) -> String {
    json!({"metaData": {
        "id": "table-id",
        "format": {"provider": "parquet", "options": {}},
        "schemaString": schema_string,
        "partitionColumns": [],
        "configuration": {},
        "createdTime": 0,
    }})
    .to_string()
}

fn write_log(root: &std::path::Path, commits: &[String]) {
    let log = root.join("_delta_log");
    std::fs::create_dir_all(&log).unwrap();
    for (version, body) in commits.iter().enumerate() {
        std::fs::write(log.join(format!("{version:020}.json")), body).unwrap();
    }
}

/// Wraps one executor batch as an admitted page. Accounting is a fixed per-batch bound.
struct Page(Box<dyn EngineData>);

impl EngineData for Page {
    fn visit_rows(&self, columns: &[ColumnName], visitor: &mut dyn RowVisitor) -> DeltaResult<()> {
        self.0.visit_rows(columns, visitor)
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn append_columns(
        &self,
        schema: SchemaRef,
        columns: Vec<ArrayData>,
    ) -> DeltaResult<Box<dyn EngineData>> {
        self.0.append_columns(schema, columns)
    }
    fn apply_selection_vector(
        self: Box<Self>,
        selection_vector: Vec<bool>,
    ) -> DeltaResult<Box<dyn EngineData>> {
        self.0.apply_selection_vector(selection_vector)
    }
    fn has_field(&self, name: &ColumnName) -> bool {
        self.0.has_field(name)
    }
}

impl AccountedEngineData for Page {
    fn accounted_bytes(&self) -> Result<usize, ResourceExhausted> {
        Ok(4096 + 64 * self.0.len())
    }
}

/// Serves one directory listing and runs EvaluationStart plans on local JSON commits. Records the
/// request kinds it served so tests can assert which effects a task issued.
struct LocalHost {
    requests: Arc<Mutex<Vec<&'static str>>>,
    pages: VecDeque<Box<dyn AccountedEngineData>>,
}

impl LocalHost {
    fn new(requests: Arc<Mutex<Vec<&'static str>>>) -> Self {
        Self {
            requests,
            pages: VecDeque::new(),
        }
    }

    fn record(&self, kind: &'static str) {
        self.requests.lock().unwrap().push(kind);
    }

    /// Lists the immediate children of a `file://` log root. Paths are URL strings, matching the
    /// manifest's log root, and entries are sorted by path.
    fn list(
        root: &str,
        continuation: Option<&str>,
        entries: usize,
    ) -> Result<AdmittedListingPage, OperationFailure> {
        let dir = Url::parse(root)
            .ok()
            .and_then(|url| url.to_file_path().ok())
            .ok_or_else(OperationFailure::malformed_response)?;
        let mut files = Vec::new();
        for item in std::fs::read_dir(&dir).map_err(|e| engine_failure(e.to_string()))? {
            let item = item.map_err(|e| engine_failure(e.to_string()))?;
            let metadata = item.metadata().map_err(|e| engine_failure(e.to_string()))?;
            if !metadata.is_file() {
                continue;
            }
            let name = item.file_name().to_string_lossy().into_owned();
            let path = format!("{root}{name}");
            let mut bytes = [0u8; 32];
            bytes[..name.len().min(32)].copy_from_slice(&name.as_bytes()[..name.len().min(32)]);
            files.push(FileDescriptor {
                path,
                size: metadata.len(),
                modification_time: 0,
                identity: ObjectIdentity::new(bytes),
            });
        }
        files.sort_by(|a, b| a.path.cmp(&b.path));
        if let Some(after) = continuation {
            files.retain(|file| file.path.as_str() > after);
        }
        let more = files.len() > entries;
        files.truncate(entries);
        let continuation = more
            .then(|| files.last().map(|file| file.path.clone()))
            .flatten();
        let binding = continuation.clone();
        Ok(AdmittedListingPage {
            files,
            continuation,
            binding,
        })
    }
}

fn engine_failure(message: impl Into<String>) -> OperationFailure {
    OperationFailure::new(FailureKind::Engine, crate::Error::generic(message.into()))
}

impl AdmittedAsyncHost for LocalHost {
    fn complete<'a>(
        &'a mut self,
        request: &'a TaskRequestV1,
        _expected_identity: Option<ObjectIdentity>,
        _usage: EvaluationUsage,
        work: PendingWork<'a>,
    ) -> Pin<Box<dyn Future<Output = Result<AdmittedAsyncEffect, OperationFailure>> + 'a>> {
        Box::pin(async move {
            work.charge(1)?;
            match request {
                TaskRequestV1::List {
                    root,
                    continuation,
                    entries,
                    ..
                } => {
                    self.record("List");
                    let page = Self::list(root, continuation.as_deref(), *entries)?;
                    Ok(AdmittedAsyncEffect::Io(AdmittedIoEffect::Listing(page)))
                }
                TaskRequestV1::EvaluationStart {
                    evaluation,
                    plan,
                    limits,
                } => {
                    self.record("EvaluationStart");
                    let executor = SyncEngine::new()
                        .plan_executor()
                        .ok_or_else(OperationFailure::malformed_response)?;
                    let batches = executor
                        .execute_op(Operation::QueryPlan(plan.plan().clone()))
                        .and_then(|result| result.into_data())
                        .map_err(|e| OperationFailure::new(FailureKind::Engine, e))?;
                    self.pages = batches
                        .map(|batch| -> DeltaResult<Box<dyn AccountedEngineData>> {
                            Ok(Box::new(Page(batch?)))
                        })
                        .collect::<DeltaResult<VecDeque<_>>>()
                        .map_err(|e| OperationFailure::new(FailureKind::Engine, e))?;
                    let page = self.next_page(*evaluation, limits.page())?;
                    Ok(page)
                }
                TaskRequestV1::Evaluation { evaluation, limits } => {
                    self.record("Evaluation");
                    self.next_page(*evaluation, *limits)
                }
                _ => Err(OperationFailure::malformed_response()),
            }
        })
    }

    fn cancel(&mut self) {
        self.pages.clear();
    }
}

impl LocalHost {
    fn next_page(
        &mut self,
        evaluation: EvaluationKey,
        limits: EvaluationPageLimits,
    ) -> Result<AdmittedAsyncEffect, OperationFailure> {
        let page = match self.pages.pop_front() {
            Some(batch) => Some(EvaluationPage::try_new(vec![batch], limits)?),
            None => None,
        };
        Ok(AdmittedAsyncEffect::Evaluation { evaluation, page })
    }
}

fn cpu() -> CpuSlice {
    CpuSlice::new(1024, 1 << 20, 256).unwrap()
}

/// Drives one operation task to its output through the real async driver.
async fn drive<T: OperationTask>(
    driver: &mut AsyncOperationDriver<LocalHost>,
    task: &mut T,
) -> Result<T::Output, OperationFailure> {
    let mut step = task.start(cpu()).unwrap();
    loop {
        step = match step {
            TaskStep::Execute(request) => {
                let key = driver.dispatch(request).unwrap();
                driver
                    .complete_effect(task.pending_work().unwrap())
                    .await
                    .unwrap();
                let response = driver.take_response(key).unwrap();
                task.resume(key, response, cpu()).unwrap()
            }
            TaskStep::Yield => task.progress(cpu()).unwrap(),
            TaskStep::Complete(output) => return Ok(output),
            TaskStep::Failed(failure) => return Err(failure),
            TaskStep::Cancelled => panic!("unexpected cancellation"),
        };
    }
}

/// Loads the latest snapshot of `root` and returns the outcome with the effect kinds served.
async fn load_snapshot(
    root: &std::path::Path,
) -> (Result<SnapshotRef, OperationFailure>, Vec<&'static str>) {
    load_snapshot_at(root, None).await
}

/// Loads the snapshot of `root` at `version` (or the latest when `None`) through the task.
async fn load_snapshot_at(
    root: &std::path::Path,
    version: Option<u64>,
) -> (Result<SnapshotRef, OperationFailure>, Vec<&'static str>) {
    let table_root = Url::from_directory_path(root).unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let (id, mut driver) = AsyncOperationDriver::allocate(
        LocalHost::new(requests.clone()),
        TaskLimits::qualification(),
    )
    .unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut task = SnapshotLoadTask::try_new(
        id,
        evaluation,
        &table_root,
        version,
        TaskLimits::qualification(),
    )
    .unwrap();
    let outcome = drive(&mut driver, &mut task).await;
    let served = requests.lock().unwrap().clone();
    (outcome, served)
}

#[tokio::test]
async fn exact_version_zero_snapshot_completes_through_local_task_executor() {
    let dir = tempfile::tempdir().unwrap();
    write_log(
        dir.path(),
        &[format!(
            "{PROTOCOL_LINE}\n{}",
            metadata_line(&schema(&[("id", true)]))
        )],
    );

    let (outcome, requests) = load_snapshot(dir.path()).await;

    let snapshot = outcome.expect("version-0 snapshot completes");
    assert_eq!(snapshot.version(), 0);
    assert_eq!(snapshot.schema().num_fields(), 1);
    assert_eq!(requests, vec!["List", "EvaluationStart", "Evaluation"]);
}

#[tokio::test]
async fn additive_latest_metadata_snapshot_completes_with_evolved_schema() {
    let dir = tempfile::tempdir().unwrap();
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}",
                metadata_line(&schema(&[("id", true)]))
            ),
            metadata_line(&schema(&[("id", true), ("added", true)])),
        ],
    );

    let (outcome, requests) = load_snapshot(dir.path()).await;

    let snapshot = outcome.expect("additive latest snapshot completes");
    assert_eq!(snapshot.version(), 1);
    assert_eq!(snapshot.schema().num_fields(), 2);
    assert!(snapshot.schema().field("added").is_some());
    assert_eq!(requests, vec!["List", "EvaluationStart", "Evaluation"]);
}

#[tokio::test]
async fn non_additive_metadata_is_refused_before_any_further_effect() {
    let dir = tempfile::tempdir().unwrap();
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}",
                metadata_line(&schema(&[("id", true), ("value", true)]))
            ),
            metadata_line(&schema(&[("added_at_v1", true)])),
        ],
    );

    let (outcome, requests) = load_snapshot(dir.path()).await;

    let failure = outcome.expect_err("dropped base fields are not additive");
    assert!(matches!(
        failure.into_error(),
        crate::Error::Unsupported(message) if message.contains("metadata evolution")
    ));
    // The refusal is decided on the admitted P&M page; no storage effect follows it.
    assert_eq!(requests, vec!["List", "EvaluationStart", "Evaluation"]);
}

#[tokio::test]
async fn checkpoint_history_with_later_metadata_completes_through_original_plan() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("_delta_log");
    write_log(
        dir.path(),
        &[format!(
            "{PROTOCOL_LINE}
{}",
            metadata_line(&schema(&[("id", true)]))
        )],
    );
    // A JSON checkpoint at version 1 carries the winning P&M; version 2 is a tail commit.
    std::fs::write(
        log.join(format!(
            "{:020}.checkpoint.0a1b2c3d-0000-4000-8000-000000000001.json",
            1
        )),
        format!(
            "{PROTOCOL_LINE}
{}",
            metadata_line(&schema(&[("id", true), ("added", true)]))
        ),
    )
    .unwrap();
    std::fs::write(
        log.join(format!("{:020}.json", 2)),
        r#"{"commitInfo":{"operation":"WRITE"}}"#,
    )
    .unwrap();

    let (outcome, requests) = load_snapshot(dir.path()).await;

    let snapshot = outcome.expect("checkpointed snapshot completes");
    assert_eq!(snapshot.version(), 2);
    assert!(snapshot.schema().field("added").is_some());
    assert_eq!(requests, vec!["List", "EvaluationStart", "Evaluation"]);
}

fn add_line(path: &str) -> String {
    add_line_with_size(path, 10)
}

fn add_line_with_size(path: &str, size: u64) -> String {
    json!({"add": {
        "path": path,
        "partitionValues": {},
        "size": size,
        "modificationTime": 0,
        "dataChange": true,
    }})
    .to_string()
}

/// Active file paths through the regular, non-task scan of the same table.
fn active_paths_regular(root: &std::path::Path) -> Vec<String> {
    let engine = SyncEngine::new();
    let url = Url::from_directory_path(root).unwrap();
    let snapshot = Snapshot::builder_for(url.as_str()).build(&engine).unwrap();
    let scan = snapshot.scan_builder().build().unwrap();
    let mut paths = Vec::new();
    for metadata in scan.scan_metadata(&engine).unwrap() {
        paths = metadata
            .unwrap()
            .visit_scan_files(paths, |paths, file| paths.push(file.path))
            .unwrap();
    }
    paths.sort();
    paths
}

/// Active file paths through the admitted scan task over a task-built snapshot.
async fn active_paths_task(snapshot: SnapshotRef) -> Result<Vec<String>, OperationFailure> {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let (id, mut driver) =
        AsyncOperationDriver::allocate(LocalHost::new(requests), TaskLimits::qualification())
            .unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut task =
        ScanMetadataTask::try_new(id, evaluation, snapshot, TaskLimits::qualification())?;
    let batches = drive(&mut driver, &mut task).await?;
    let mut paths = Vec::new();
    for batch in batches.iter() {
        paths = batch
            .visit_scan_files(paths, |paths, file| paths.push(file.path))
            .unwrap();
    }
    paths.sort();
    Ok(paths)
}

#[tokio::test]
async fn additive_evolution_keeps_old_data_active_with_task_regular_scan_parity() {
    let dir = tempfile::tempdir().unwrap();
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}\n{}",
                metadata_line(&schema(&[("id", true)])),
                add_line("part-old.parquet")
            ),
            format!(
                "{}\n{}",
                metadata_line(&schema(&[("id", true), ("added", true)])),
                add_line("part-new.parquet")
            ),
        ],
    );

    let (outcome, _) = load_snapshot(dir.path()).await;
    let snapshot = outcome.expect("additive snapshot completes");
    let task_paths = active_paths_task(snapshot).await.expect("scan completes");

    let regular = active_paths_regular(dir.path());
    assert_eq!(task_paths, regular);
    assert_eq!(task_paths, vec!["part-new.parquet", "part-old.parquet"]);
}

#[tokio::test]
async fn version_zero_scan_matches_regular_scan() {
    let dir = tempfile::tempdir().unwrap();
    write_log(
        dir.path(),
        &[format!(
            "{PROTOCOL_LINE}\n{}\n{}",
            metadata_line(&schema(&[("id", true)])),
            add_line("part-old.parquet")
        )],
    );

    let (outcome, _) = load_snapshot(dir.path()).await;
    let task_paths = active_paths_task(outcome.unwrap()).await.unwrap();

    assert_eq!(task_paths, active_paths_regular(dir.path()));
    assert_eq!(task_paths, vec!["part-old.parquet"]);
}

fn remove_line(path: &str) -> String {
    json!({"remove": {"path": path, "deletionTimestamp": 0, "dataChange": true}}).to_string()
}

fn schema_names(schema: &crate::schema::StructType) -> Vec<String> {
    schema
        .fields()
        .map(|field| field.name().to_string())
        .collect()
}

/// Version, ordered schema names and sorted active files from the regular, non-task replay.
fn regular_replay(root: &std::path::Path, version: Option<u64>) -> (u64, Vec<String>, Vec<String>) {
    let engine = SyncEngine::new();
    let url = Url::from_directory_path(root).unwrap();
    let mut builder = Snapshot::builder_for(url.as_str());
    if let Some(version) = version {
        builder = builder.at_version(version);
    }
    let snapshot = builder.build(&engine).unwrap();
    let names = schema_names(&snapshot.schema());
    let scan = snapshot.clone().scan_builder().build().unwrap();
    let mut paths = Vec::new();
    for metadata in scan.scan_metadata(&engine).unwrap() {
        paths = metadata
            .unwrap()
            .visit_scan_files(paths, |paths, file| paths.push(file.path))
            .unwrap();
    }
    paths.sort();
    (snapshot.version(), names, paths)
}

#[tokio::test]
async fn pinned_and_latest_requests_match_regular_replay_over_one_evolved_history() {
    let dir = tempfile::tempdir().unwrap();
    let write_data = |path, id: i64, added: Option<i64>| {
        let mut columns = vec![("id", Arc::new(Int64Array::from(vec![id])) as ArrayRef)];
        if let Some(value) = added {
            columns.push(("added", Arc::new(Int64Array::from(vec![value]))));
        }
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let file = dir.path().join(path);
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(&file).unwrap(), batch.schema(), None)
                .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        add_line_with_size(path, std::fs::metadata(file).unwrap().len())
    };
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}\n{}\n{}",
                metadata_line(&schema(&[("id", true)])),
                write_data("part-a.parquet", 1, None),
                write_data("part-b.parquet", 2, None)
            ),
            format!(
                "{}\n{}\n{}",
                metadata_line(&schema(&[("id", true), ("added", true)])),
                remove_line("part-b.parquet"),
                write_data("part-c.parquet", 3, Some(30))
            ),
        ],
    );

    for (version, expected_version, expected_names, expected_files, expected_rows) in [
        (
            Some(0),
            0,
            vec!["id"],
            vec!["part-a.parquet", "part-b.parquet"],
            vec![(1, None), (2, None)],
        ),
        (
            None,
            1,
            vec!["id", "added"],
            vec!["part-a.parquet", "part-c.parquet"],
            vec![(1, None), (3, Some(30))],
        ),
    ] {
        let (outcome, _) = load_snapshot_at(dir.path(), version).await;
        let snapshot = outcome.expect("snapshot completes");
        let task_files = active_paths_task(snapshot.clone()).await.unwrap();
        let (regular_version, regular_names, regular_files) = regular_replay(dir.path(), version);

        assert_eq!(snapshot.version(), expected_version);
        assert_eq!(snapshot.version(), regular_version);
        assert_eq!(schema_names(&snapshot.schema()), expected_names);
        assert_eq!(schema_names(&snapshot.schema()), regular_names);
        assert_eq!(task_files, expected_files);
        assert_eq!(task_files, regular_files);

        let scan = snapshot.scan_builder().build().unwrap();
        let mut rows = Vec::new();
        for data in scan.execute(Arc::new(SyncEngine::new())).unwrap() {
            let batch: RecordBatch = ArrowEngineData::try_from_engine_data(data.unwrap())
                .unwrap()
                .into();
            assert_eq!(batch.num_columns(), expected_names.len());
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let added = batch
                .column_by_name("added")
                .map(|array| array.as_any().downcast_ref::<Int64Array>().unwrap());
            for row in 0..batch.num_rows() {
                rows.push((
                    ids.value(row),
                    added
                        .filter(|values| values.is_valid(row))
                        .map(|values| values.value(row)),
                ));
            }
        }
        rows.sort_unstable();
        assert_eq!(rows, expected_rows);
    }
}

#[tokio::test]
async fn duplicate_version_zero_metadata_is_malformed_for_pinned_and_latest_requests() {
    // A version holds at most one Metadata action, so the duplicate pair is malformed for the
    // pinned version-0 request as well as for latest, where it also meets a third action.
    let dir = tempfile::tempdir().unwrap();
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}\n{}\n{}",
                metadata_line(&schema(&[("id", true)])),
                metadata_line(&schema(&[("id", true)])),
                add_line("part-a.parquet")
            ),
            metadata_line(&schema(&[("id", true), ("added", true)])),
        ],
    );

    let (pinned, _) = load_snapshot_at(dir.path(), Some(0)).await;
    let failure = pinned.expect_err("duplicate version-0 metadata is malformed");
    assert_eq!(failure.kind(), FailureKind::MalformedResponse);

    let (latest, _) = load_snapshot(dir.path()).await;
    let failure = latest.expect_err("duplicate version-0 metadata is refused for latest");
    assert!(matches!(
        failure.into_error(),
        crate::Error::Unsupported(message) if message.contains("metadata evolution")
    ));
}

#[tokio::test]
async fn valid_version_zero_request_is_unaffected_by_the_duplicate_guard() {
    // The same history without the duplicate still replays version 0 through the task.
    let dir = tempfile::tempdir().unwrap();
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}\n{}",
                metadata_line(&schema(&[("id", true)])),
                add_line("part-a.parquet")
            ),
            metadata_line(&schema(&[("id", true), ("added", true)])),
        ],
    );

    let (pinned, _) = load_snapshot_at(dir.path(), Some(0)).await;
    let snapshot = pinned.expect("valid pinned version 0 completes");
    assert_eq!(snapshot.version(), 0);
    let task_files = active_paths_task(snapshot.clone()).await.unwrap();
    let (regular_version, regular_names, regular_files) = regular_replay(dir.path(), Some(0));
    assert_eq!(snapshot.version(), regular_version);
    assert_eq!(schema_names(&snapshot.schema()), regular_names);
    assert_eq!(task_files, regular_files);
    assert_eq!(task_files, vec!["part-a.parquet"]);
}

fn metadata_line_with_options(schema_string: &str, options: serde_json::Value) -> String {
    json!({"metaData": {
        "id": "table-id",
        "format": {"provider": "parquet", "options": options},
        "schemaString": schema_string,
        "partitionColumns": [],
        "configuration": {},
        "createdTime": 0,
    }})
    .to_string()
}

/// Format options with `count` entries whose keys share a `prefix_len`-byte prefix.
fn options_with_entries(count: usize, prefix_len: usize) -> serde_json::Value {
    let mut options = serde_json::Map::new();
    for index in 0..count {
        options.insert(format!("{}{index:03}", "k".repeat(prefix_len)), json!("v"));
    }
    serde_json::Value::Object(options)
}

#[tokio::test]
async fn stable_nonempty_format_options_complete_through_task_driver() {
    let dir = tempfile::tempdir().unwrap();
    let options = json!({"compression": "snappy", "rowGroupSize": "128"});
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}\n{}",
                metadata_line_with_options(&schema(&[("id", true)]), options.clone()),
                add_line("part-a.parquet")
            ),
            format!(
                "{}\n{}",
                metadata_line_with_options(&schema(&[("id", true), ("added", true)]), options),
                add_line("part-b.parquet")
            ),
        ],
    );

    let (outcome, _) = load_snapshot(dir.path()).await;
    let snapshot = outcome.expect("stable nonempty format options are admitted");
    assert_eq!(snapshot.version(), 1);
    assert_eq!(schema_names(&snapshot.schema()), ["id", "added"]);
    let task_files = active_paths_task(snapshot.clone()).await.unwrap();
    let (regular_version, regular_names, regular_files) = regular_replay(dir.path(), None);
    assert_eq!(snapshot.version(), regular_version);
    assert_eq!(schema_names(&snapshot.schema()), regular_names);
    assert_eq!(task_files, regular_files);
    assert_eq!(task_files, vec!["part-a.parquet", "part-b.parquet"]);
}

#[tokio::test]
async fn changed_format_options_are_refused_through_task_driver() {
    let dir = tempfile::tempdir().unwrap();
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}",
                metadata_line_with_options(
                    &schema(&[("id", true)]),
                    json!({"compression": "snappy"})
                )
            ),
            metadata_line_with_options(
                &schema(&[("id", true), ("added", true)]),
                json!({"compression": "zstd"}),
            ),
        ],
    );

    let (outcome, _) = load_snapshot(dir.path()).await;
    let failure = outcome.expect_err("changed format options are refused");
    assert!(matches!(
        failure.into_error(),
        crate::Error::Unsupported(message) if message.contains("metadata evolution")
    ));
}

#[tokio::test]
async fn hostile_format_option_prefixes_refuse_at_work_budget_through_task_driver() {
    let dir = tempfile::tempdir().unwrap();
    let options = options_with_entries(64, 190);
    write_log(
        dir.path(),
        &[
            format!(
                "{PROTOCOL_LINE}\n{}",
                metadata_line_with_options(&schema(&[("id", true)]), options.clone())
            ),
            metadata_line_with_options(&schema(&[("id", true), ("added", true)]), options),
        ],
    );

    let (outcome, _) = load_snapshot(dir.path()).await;
    let failure = outcome.expect_err("hostile option prefixes exceed the work budget");
    assert!(
        matches!(failure.kind(), FailureKind::ResourceExhausted(e) if e.resource == Resource::WorkUnits),
        "{:?}",
        failure.kind()
    );
}
