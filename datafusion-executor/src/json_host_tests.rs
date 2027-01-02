use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use datafusion::execution::config::SessionConfig;
use datafusion::execution::context::SessionContext;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::session_state::SessionStateBuilder;
use delta_kernel::schema::DataType;
use delta_kernel::tasks::*;

use crate::projection_fixture::browser_open_limits;
use crate::qualification_fixture::{FixtureStore, LogVariant, V0, V1};
use crate::JsonTaskHost;

fn caller(store: Arc<FixtureStore>, pool_bytes: usize) -> (SessionContext, Arc<GreedyMemoryPool>) {
    let pool = Arc::new(GreedyMemoryPool::new(pool_bytes));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool.clone())
        .build_arc()
        .unwrap();
    let config =
        crate::qualification_fixture::register(store, SessionConfig::new(), runtime.as_ref());
    // A minimal caller does not warm the default global builtin registries.
    let state = SessionStateBuilder::new()
        .with_config(config)
        .with_runtime_env(runtime)
        .build();
    (SessionContext::new_with_state(state), pool)
}
async fn drive<T: OperationTask>(
    task: &mut T,
    driver: &mut AsyncOperationDriver<JsonTaskHost<'_>>,
) -> Result<T::Output, OperationFailure> {
    let cpu = CpuSlice::new(1024, 1 << 20, 256).unwrap();
    drive_with_cpu(task, driver, cpu).await
}

async fn drive_with_cpu<T: OperationTask>(
    task: &mut T,
    driver: &mut AsyncOperationDriver<JsonTaskHost<'_>>,
    cpu: CpuSlice,
) -> Result<T::Output, OperationFailure> {
    let mut step = task.start(cpu).unwrap();
    for _ in 0..1000 {
        step = match step {
            TaskStep::Yield => task.progress(cpu).unwrap(),
            TaskStep::Execute(request) => {
                let key = driver.dispatch(request).unwrap();
                driver
                    .complete_effect(task.pending_work().unwrap())
                    .await
                    .unwrap();
                task.resume(key, driver.take_response(key).unwrap(), cpu)
                    .unwrap()
            }
            TaskStep::Complete(output) => return Ok(output),
            TaskStep::Failed(error) => return Err(error),
            TaskStep::Cancelled => panic!("unexpected cancellation"),
        };
    }
    panic!("bounded fixture task did not terminate")
}

#[tokio::test]
async fn concrete_host_latest_and_v0_use_actual_driver_pages_and_caller_pool() {
    for (version, expected_version, expected_paths) in [
        (None, 1, vec!["part-a.parquet"]),
        (Some(0), 0, vec!["part-a.parquet", "part-b.parquet"]),
    ] {
        let store = Arc::new(FixtureStore::new(LogVariant::Valid));
        let (session, pool) = caller(store.clone(), 128 << 20);
        let origin = ObjectStoreUrl::parse("memory:///").unwrap();
        let root = url::Url::parse("memory:///table/").unwrap();
        let limits = browser_open_limits().with_limit(Resource::ListingEntries, 1);
        let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
        let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
        let evaluation = driver.allocate_evaluation().unwrap();
        let mut load = SnapshotLoadTask::try_new(id, evaluation, &root, version, limits).unwrap();
        let snapshot = drive(&mut load, &mut driver).await.unwrap();
        println!(
            "ADMITTED_HOST snapshot version={} work={} pages={}",
            snapshot.version(),
            load.accounting().usage(Resource::WorkUnits).consumed(),
            driver.evaluation_usage().pages()
        );
        assert_eq!(snapshot.version(), expected_version);
        assert_eq!(snapshot.schema().num_fields(), 9);
        drop(driver);
        assert_eq!(pool.reserved(), 0);
        let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
        let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
        let evaluation = driver.allocate_evaluation().unwrap();
        let mut scan = ScanMetadataTask::try_new(id, evaluation, snapshot, limits).unwrap();
        let metadata = drive(&mut scan, &mut driver).await.unwrap();
        println!(
            "ADMITTED_HOST scan version={} work={} pages={} batches={}",
            expected_version,
            scan.accounting().usage(Resource::WorkUnits).consumed(),
            driver.evaluation_usage().pages(),
            metadata.len()
        );
        drop(driver);
        assert!(
            pool.reserved() > 0,
            "retained pages keep their shared reservation"
        );
        let mut paths = Vec::new();
        for batch in &metadata {
            paths = batch
                .visit_scan_files(paths, |paths, file| {
                    assert_eq!(file.size, 3029);
                    assert!(!file.dv_info.has_vector());
                    assert!(file.partition_values.is_empty());
                    assert!(file.transform.is_none());
                    paths.push(file.path);
                })
                .unwrap();
        }
        paths.sort();
        assert_eq!(paths, expected_paths);
        drop(metadata);
        assert_eq!(pool.reserved(), 0);
        assert_eq!(
            store.lists.load(Ordering::SeqCst),
            if version.is_none() { 3 } else { 1 }
        );
        assert_eq!(store.reads[0].load(Ordering::SeqCst), 2);
        assert_eq!(
            store.reads[1].load(Ordering::SeqCst),
            if version.is_none() { 2 } else { 0 }
        );
        assert_eq!(
            store.ordinary_gets.load(Ordering::SeqCst),
            0,
            "ordinary store is empty; no log fallback"
        );
        assert_eq!(store.pending.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn concrete_host_generic_profile_refuses_full_fixture_at_work_limit() {
    let store = Arc::new(FixtureStore::new(LogVariant::Valid));
    let (session, pool) = caller(store.clone(), 64 << 20);
    let origin = ObjectStoreUrl::parse("memory:///").unwrap();
    let root = url::Url::parse("memory:///table/").unwrap();
    let limits = TaskLimits::qualification().with_limit(Resource::ListingEntries, 1);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut load = SnapshotLoadTask::try_new(id, evaluation, &root, None, limits).unwrap();
    let error = drive(&mut load, &mut driver).await.unwrap_err();
    let FailureKind::ResourceExhausted(ResourceExhausted {
        resource: Resource::WorkUnits,
        limit,
        observed,
    }) = error.kind()
    else {
        panic!("expected the generic work ceiling, got {error:?}");
    };
    assert_eq!(limit, 1_000_000);
    assert!(observed > limit);
    println!("generic full fixture work: {observed} exceeds {limit}");
    assert_eq!(store.ordinary_gets.load(Ordering::SeqCst), 0);
    drop(driver);
    drop(error);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn concrete_host_rejects_replacement_and_releases_after_error_owner_drop() {
    let store = Arc::new(FixtureStore::new(LogVariant::Valid));
    store.replace_reads.store(true, Ordering::SeqCst);
    let (session, pool) = caller(store.clone(), 64 << 20);
    let origin = ObjectStoreUrl::parse("memory:///").unwrap();
    let limits = TaskLimits::qualification().with_limit(Resource::ListingEntries, 1);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut load = SnapshotLoadTask::try_new(
        id,
        evaluation,
        &url::Url::parse("memory:///table/").unwrap(),
        None,
        limits,
    )
    .unwrap();
    let error = drive(&mut load, &mut driver).await.unwrap_err();
    assert_eq!(error.kind(), FailureKind::MalformedResponse);
    assert_eq!(
        store.allocations.load(Ordering::SeqCst),
        3,
        "only admitted listing pages allocated"
    );
    assert_eq!(store.reads[0].load(Ordering::SeqCst), 1);
    assert_eq!(store.reads[1].load(Ordering::SeqCst), 0);
    assert_eq!(store.ordinary_gets.load(Ordering::SeqCst), 0);
    drop(driver);
    assert!(
        pool.reserved() > 0,
        "typed error owns its reservation until released"
    );
    drop(error);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn concrete_host_dropped_listing_future_cancels_without_producer_allocations() {
    let store = Arc::new(FixtureStore::new(LogVariant::Valid));
    let (session, pool) = caller(store.clone(), 64 << 20);
    let origin = ObjectStoreUrl::parse("memory:///").unwrap();
    let limits = TaskLimits::qualification().with_limit(Resource::ListingEntries, 1);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut load = SnapshotLoadTask::try_new(
        id,
        evaluation,
        &url::Url::parse("memory:///table/").unwrap(),
        None,
        limits,
    )
    .unwrap();
    let TaskStep::Execute(request) = load
        .start(CpuSlice::new(1024, 1 << 20, 256).unwrap())
        .unwrap()
    else {
        panic!("listing expected")
    };
    let key = driver.dispatch(request).unwrap();
    {
        let mut completion = Box::pin(driver.complete_effect(load.pending_work().unwrap()));
        assert!(futures::poll!(completion.as_mut()).is_pending());
        assert_eq!(store.pending.load(Ordering::SeqCst), 1);
    }
    assert_eq!(store.pending.load(Ordering::SeqCst), 0);
    assert_eq!(store.cancellations.load(Ordering::SeqCst), 1);
    assert_eq!(store.allocations.load(Ordering::SeqCst), 0);
    driver.cancel(Some(key)).unwrap();
    load.cancel(CancelReason::Caller);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn concrete_host_prepays_full_cover_and_cancels_during_projected_replay() {
    let store = Arc::new(FixtureStore::new(LogVariant::Valid));
    let (session, pool) = caller(store.clone(), 64 << 20);
    let origin = ObjectStoreUrl::parse("memory:///").unwrap();
    let root = url::Url::parse("memory:///table/").unwrap();
    let limits = TaskLimits::qualification().with_limit(Resource::ListingEntries, 1);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let mut load = SnapshotLoadTask::try_new(
        id,
        driver.allocate_evaluation().unwrap(),
        &root,
        None,
        limits,
    )
    .unwrap();
    let cpu = CpuSlice::new(1024, 1 << 20, 256).unwrap();
    let mut step = load.start(cpu).unwrap();
    let request = loop {
        step = match step {
            TaskStep::Yield => load.progress(cpu).unwrap(),
            TaskStep::Execute(request) => {
                if matches!(request.operation, TaskRequestV1::EvaluationStart { .. }) {
                    break request;
                }
                let key = driver.dispatch(request).unwrap();
                driver
                    .complete_effect(load.pending_work().unwrap())
                    .await
                    .unwrap();
                load.resume(key, driver.take_response(key).unwrap(), cpu)
                    .unwrap()
            }
            _ => panic!("evaluation request expected"),
        };
    };
    let TaskRequestV1::EvaluationStart { plan, .. } = &request.operation else {
        unreachable!()
    };
    let used = |load: &SnapshotLoadTask| load.accounting().usage(Resource::WorkUnits).consumed();
    let facts = crate::closed_plan_facts::ClosedPlanFacts::inspect(plan, limits).unwrap();
    let prepaid = used(&load)
        + plan.json_host_inspection_work(&limits).unwrap()
        + crate::evaluation_work::preparation(&facts, limits).unwrap()
        + crate::qualification_fixture::V0.len().div_ceil(16)
        + crate::qualification_fixture::V1.len().div_ceil(16);
    let allocations = store.allocations.load(Ordering::SeqCst);
    let key = driver.dispatch(request).unwrap();
    {
        let mut completion = Box::pin(driver.complete_effect(load.pending_work().unwrap()));
        assert!(futures::poll!(completion.as_mut()).is_pending());
        assert_eq!(used(&load), prepaid);
        assert_eq!(store.reads[0].load(Ordering::SeqCst), 1);
        assert_eq!(store.allocations.load(Ordering::SeqCst), allocations);
        assert!(futures::poll!(completion.as_mut()).is_pending());
        assert!(used(&load) > prepaid);
        assert_eq!(store.reads[1].load(Ordering::SeqCst), 1);
        assert_eq!(store.pending.load(Ordering::SeqCst), 1);
    }
    let charged = used(&load);
    driver.cancel(Some(key)).unwrap();
    load.cancel(CancelReason::Caller);
    assert_eq!(used(&load), charged);
    assert_eq!(store.pending.load(Ordering::SeqCst), 0);
    assert_eq!(store.cancellations.load(Ordering::SeqCst), 1);
    assert_eq!(store.allocations.load(Ordering::SeqCst), allocations + 1);
    assert_eq!(store.ordinary_gets.load(Ordering::SeqCst), 0);
    assert_eq!(driver.evaluation_usage().rows(), 0);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn winning_v1_metadata_schema_change_is_unsupported_before_parquet_io() {
    let store = Arc::new(FixtureStore::new(LogVariant::MetadataSchemaChange));
    let (session, pool) = caller(store.clone(), 128 << 20);
    let origin = ObjectStoreUrl::parse("memory:///").unwrap();
    let limits = browser_open_limits().with_limit(Resource::ListingEntries, 1);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut load = SnapshotLoadTask::try_new(
        id,
        evaluation,
        &url::Url::parse("memory:///table/").unwrap(),
        None,
        limits,
    )
    .unwrap();
    let error = drive(&mut load, &mut driver).await.unwrap_err();
    assert_eq!(error.kind(), FailureKind::Engine);
    let mut cause: &dyn std::error::Error = &error;
    loop {
        if matches!(
            cause.downcast_ref::<delta_kernel::Error>(),
            Some(delta_kernel::Error::Unsupported(_))
        ) {
            break;
        }
        cause = cause
            .source()
            .expect("typed Kernel Unsupported must survive task failure");
    }
    assert_eq!(store.reads[0].load(Ordering::SeqCst), 1);
    assert_eq!(store.reads[1].load(Ordering::SeqCst), 1);
    assert_eq!(
        store.ordinary_gets.load(Ordering::SeqCst),
        0,
        "no Parquet or ordinary-store read before rejection"
    );
    assert!(store.ordinary_reads.lock().unwrap().is_empty());
    drop(load);
    drop(driver);
    drop(error);
    assert_eq!(pool.reserved(), 0);
}

fn additive_logs(base_options: &str, winner_options: &str) -> [String; 2] {
    let replace_options = |source: &str, options: &str| {
        let marker = r#""options":{}"#;
        assert_eq!(source.matches(marker).count(), 1);
        source.replacen(marker, &format!(r#""options":{options}"#), 1)
    };
    let base = std::str::from_utf8(V0).unwrap();
    let winner = include_str!("../tests/data/phase_d/additive-00000000000000000001.json");
    assert_eq!(winner.lines().count(), 1);
    assert!(winner.starts_with(r#"{"metaData":"#));
    [
        replace_options(base, base_options),
        replace_options(winner, winner_options),
    ]
}

#[rstest::rstest]
#[case::pinned_base(Some(0), 0, vec!["part-a.parquet", "part-b.parquet"])]
#[case::pinned_winner(Some(1), 1, vec!["part-a.parquet", "part-c.parquet"])]
#[case::latest(None, 1, vec!["part-a.parquet", "part-c.parquet"])]
#[tokio::test]
async fn projected_additive_replay_retains_equal_options_and_exact_active_files(
    #[case] version: Option<u64>,
    #[case] expected_version: u64,
    #[case] expected_paths: Vec<&str>,
) {
    let [base, mut winner] = additive_logs(
        r#"{"compression":"snappy","rowGroupSize":"128"}"#,
        r#"{"rowGroupSize":"128","compress\u0069on":"snappy"}"#,
    );
    let remove = std::str::from_utf8(V1).unwrap();
    assert_eq!(remove.lines().count(), 1);
    assert!(remove.starts_with(r#"{"remove":{"path":"part-b.parquet","#));
    winner.push_str(remove);
    winner.push_str(
        r#"{"add":{"path":"part-c.parquet","partitionValues":{},"size":3029,"modificationTime":1,"dataChange":true}}"#,
    );
    winner.push('\n');
    assert_eq!(winner.lines().count(), 3);
    let store = Arc::new(FixtureStore::new(LogVariant::AdditiveMetadata).with_logs([base, winner]));
    let (session, pool) = caller(store.clone(), 128 << 20);
    let origin = ObjectStoreUrl::parse("memory:///").unwrap();
    let root = url::Url::parse("memory:///table/").unwrap();
    let limits = browser_open_limits().with_limit(Resource::ListingEntries, 1);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut load = SnapshotLoadTask::try_new(id, evaluation, &root, version, limits).unwrap();
    let snapshot = drive(&mut load, &mut driver).await.unwrap();
    assert_eq!(snapshot.version(), expected_version);
    let mut expected_fields = vec![
        ("order_id", &DataType::LONG, false),
        ("customer_id", &DataType::LONG, false),
        ("order_date", &DataType::STRING, false),
        ("customer_tier", &DataType::STRING, false),
        ("status", &DataType::STRING, false),
        ("amount_cents", &DataType::LONG, false),
        ("discount_cents", &DataType::LONG, true),
        ("is_priority", &DataType::BOOLEAN, true),
        ("region", &DataType::STRING, true),
    ];
    if expected_version == 1 {
        expected_fields.push(("promo_code", &DataType::STRING, true));
    }
    assert_eq!(
        snapshot
            .schema()
            .fields()
            .map(|field| (
                field.name().as_str(),
                field.data_type(),
                field.is_nullable()
            ))
            .collect::<Vec<_>>(),
        expected_fields,
    );
    drop(driver);
    assert_eq!(pool.reserved(), 0);

    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut scan = ScanMetadataTask::try_new(id, evaluation, snapshot, limits).unwrap();
    let metadata = drive(&mut scan, &mut driver).await.unwrap();
    let mut paths = Vec::new();
    for batch in &metadata {
        paths = batch
            .visit_scan_files(paths, |paths, file| paths.push(file.path))
            .unwrap();
    }
    paths.sort();
    assert_eq!(paths, expected_paths);
    drop(metadata);
    drop(driver);
    assert_eq!(pool.reserved(), 0);
    assert_eq!(store.reads[0].load(Ordering::SeqCst), 2);
    assert_eq!(
        store.reads[1].load(Ordering::SeqCst),
        if expected_version == 1 { 2 } else { 0 }
    );
    assert_eq!(store.ordinary_gets.load(Ordering::SeqCst), 0);
    assert!(store.ordinary_reads.lock().unwrap().is_empty());
}

#[rstest::rstest]
#[case::changed_value(
    r#"{"compression":"snappy"}"#,
    r#"{"compression":"zstd"}"#,
    false,
    FailureKind::Engine
)]
#[case::duplicate_option(
    r#"{"compression":"snappy","compress\u0069on":"snappy"}"#,
    r#"{"compression":"snappy","compress\u0069on":"snappy"}"#,
    false,
    FailureKind::Engine
)]
#[case::duplicate_version_zero(
    r#"{"compression":"snappy"}"#,
    r#"{"compression":"snappy"}"#,
    true,
    FailureKind::MalformedResponse
)]
#[tokio::test]
async fn projected_additive_replay_refuses_invalid_evidence_before_data_reads(
    #[case] base_options: &str,
    #[case] winner_options: &str,
    #[case] duplicate_metadata: bool,
    #[case] expected_kind: FailureKind,
) {
    let [mut base, winner] = additive_logs(base_options, winner_options);
    if duplicate_metadata {
        let metadata = base.lines().nth(1).unwrap().to_owned();
        base.push_str(&metadata);
        base.push('\n');
    }
    let store = Arc::new(FixtureStore::new(LogVariant::AdditiveMetadata).with_logs([base, winner]));
    let (session, pool) = caller(store.clone(), 128 << 20);
    let origin = ObjectStoreUrl::parse("memory:///").unwrap();
    let root = url::Url::parse("memory:///table/").unwrap();
    let limits = browser_open_limits().with_limit(Resource::ListingEntries, 1);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut load = SnapshotLoadTask::try_new(
        id,
        evaluation,
        &root,
        duplicate_metadata.then_some(0),
        limits,
    )
    .unwrap();
    let error = drive(&mut load, &mut driver).await.unwrap_err();
    assert_eq!(error.kind(), expected_kind, "{error:?}");
    assert_eq!(store.reads[0].load(Ordering::SeqCst), 1);
    assert_eq!(
        store.reads[1].load(Ordering::SeqCst),
        usize::from(!duplicate_metadata)
    );
    assert_eq!(store.ordinary_gets.load(Ordering::SeqCst), 0);
    assert!(store.ordinary_reads.lock().unwrap().is_empty());
    drop(driver);
    drop(error);
    assert_eq!(pool.reserved(), 0);
}

const UUID_SIDECAR: &str = "80a8e0f1-402f-4d30-8918-3a0a48ea9ed7.parquet";
const SPARK_SIDECAR: &str =
    "00000000000000000005.checkpoint.0000000001.0000000001.80a8e0f1-402f-4d30-8918-3a0a48ea9ed7.parquet";

#[derive(Clone, Copy, PartialEq)]
enum CheckpointFault {
    MissingMarker,
    WrongExtension,
    IdentityMismatch,
}

#[tokio::test]
async fn checkpoint_tail_scan_cancels_pending_sidecar_probe_through_registered_host() {
    checkpoint_tail_scan(&[], None, Layout::default()).await;
}

#[rstest::rstest]
#[case::uuid(&[UUID_SIDECAR], None)]
#[case::arbitrary(&["part_a-7.parquet"], None)]
#[case::spark(&[SPARK_SIDECAR], None)]
#[case::mixed(&[UUID_SIDECAR, "part_a-7.parquet", SPARK_SIDECAR], None)]
#[case::wrong_extension(&["part.orc"], Some(CheckpointFault::WrongExtension))]
#[case::identity_mismatch(&[UUID_SIDECAR], Some(CheckpointFault::IdentityMismatch))]
#[case::manifest_without_marker(&[], Some(CheckpointFault::MissingMarker))]
#[tokio::test]
async fn checkpoint_sidecar_names(#[case] names: &[&str], #[case] fault: Option<CheckpointFault>) {
    checkpoint_tail_scan(names, fault, Layout::default()).await;
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
enum Top {
    #[default]
    Single,
    Multipart,
    Json,
    Parquet,
}

#[derive(Default, Clone, Copy, Debug)]
struct Layout {
    top: Top,
    own_commit: bool,
    no_tail: bool,
    by_version: bool,
}

const UUIDS: [&str; 3] = [
    UUID_SIDECAR,
    "fd84834f-a138-42ed-92cf-003b52143aee.parquet",
    "78bfb8ca-75e7-4144-9033-dee903826281.parquet",
];

#[rstest::rstest]
#[case::valid(Top::Parquet)]
#[case::malformed(Top::Multipart)]
#[tokio::test]
async fn retained_latest_sidecars(#[case] top: Top) {
    checkpoint_tail_scan(
        &UUIDS[..2],
        None,
        Layout {
            top,
            own_commit: true,
            no_tail: true,
            by_version: true,
        },
    )
    .await;
}

#[rstest::rstest]
#[case::json_0(Top::Json, 0)]
#[case::json_1(Top::Json, 1)]
#[case::json_2(Top::Json, 2)]
#[case::json_3(Top::Json, 3)]
#[case::parquet_0(Top::Parquet, 0)]
#[case::parquet_1(Top::Parquet, 1)]
#[case::parquet_2(Top::Parquet, 2)]
#[case::parquet_3(Top::Parquet, 3)]
#[case::single_0(Top::Single, 0)]
#[case::multipart_0(Top::Multipart, 0)]
#[tokio::test]
async fn checkpoint_matrix(
    #[case] top: Top,
    #[case] n: usize,
    #[values(false, true)] own_commit: bool,
    #[values(false, true)] no_tail: bool,
    #[values(false, true)] by_version: bool,
) {
    let layout = Layout {
        top,
        own_commit,
        no_tail,
        by_version,
    };
    checkpoint_tail_scan(&UUIDS[..n], None, layout).await;
}

async fn checkpoint_tail_scan(names: &[&str], fault: Option<CheckpointFault>, layout: Layout) {
    use datafusion_datasource_parquet::{
        DefaultParquetFileReaderFactory, ParquetFileReaderFactory, ParquetFileReaderFactoryResolver,
    };
    use delta_kernel::engine::arrow_conversion::TryFromArrow;
    use futures::future;
    use object_store::path::Path;
    use object_store::ObjectStoreExt;
    use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
    use parquet::file::metadata::{ParquetMetaDataLimits, ParquetMetaDataOptions};
    use sha2::{Digest, Sha256};

    use crate::log_storage::{
        AdmittedJsonLogStorage, AdmittedParquetInput, JsonLogReadLimits, JsonLogStorageRegistry,
        LogStorageFuture,
    };

    const LOG_ROOT: &str = "memory:///table/_delta_log/";
    const OBJECTS: [(&str, &[u8]); 3] = [
        (
            "00000000000000000005.checkpoint.parquet",
            include_bytes!("../tests/data/checkpoint_tail/00000000000000000005.checkpoint.parquet"),
        ),
        (
            "00000000000000000006.json",
            include_bytes!("../tests/data/checkpoint_tail/00000000000000000006.json"),
        ),
        (
            "00000000000000000007.json",
            include_bytes!("../tests/data/checkpoint_tail/00000000000000000007.json"),
        ),
    ];

    use bytes::Bytes;
    type Object = (String, Bytes);
    struct CheckpointCapability {
        objects: Vec<Object>,
        sidecars: Vec<Object>,
        fault: Option<CheckpointFault>,
        pending_probe: AtomicBool,
        probe_started: AtomicUsize,
        probe_dropped: AtomicUsize,
    }
    struct ProbeDrop<'a>(&'a AtomicUsize);
    impl Drop for ProbeDrop<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    fn identity(bytes: &[u8]) -> ObjectIdentity {
        let digest = Sha256::digest(bytes);
        let mut hash = [0; 32];
        hash.copy_from_slice(&digest);
        ObjectIdentity::new(hash)
    }
    fn descriptor((name, bytes): &Object) -> FileDescriptor {
        FileDescriptor {
            path: format!("{LOG_ROOT}{name}"),
            size: bytes.len() as u64,
            modification_time: 0,
            identity: identity(bytes),
        }
    }
    fn checkpoint_metadata(
        bytes: &Bytes,
        limits: FooterLimits,
    ) -> Result<ArrowReaderMetadata, OperationFailure> {
        if bytes.len() > limits.footer_bytes {
            return Err(OperationFailure::malformed_response());
        }
        let parquet_limits = ParquetMetaDataLimits::builder()
            .with_footer_bytes(limits.footer_bytes)
            .with_schema_elements(limits.schema_nodes)
            .with_schema_depth(limits.schema_depth)
            .with_row_groups(limits.row_groups)
            .with_column_chunks_per_row_group(limits.column_chunks)
            .with_column_chunks(limits.column_chunks)
            .with_collection_elements(limits.metadata_allocated_bytes)
            .with_variable_width_bytes(limits.metadata_allocated_bytes)
            .with_total_variable_width_bytes(limits.metadata_allocated_bytes)
            .with_decoded_bytes(limits.metadata_allocated_bytes)
            .with_page_index_bytes(limits.page_index_bytes)
            .with_page_index_entries(limits.page_index_entries)
            .build()
            .map_err(crate::json_host::engine_error)?;
        let options = ArrowReaderOptions::new()
            .with_skip_arrow_metadata(true)
            .with_metadata_options(ParquetMetaDataOptions::new().with_limits(parquet_limits));
        ArrowReaderMetadata::load(bytes, options).map_err(crate::json_host::engine_error)
    }
    impl AdmittedJsonLogStorage for CheckpointCapability {
        fn list<'a>(
            &'a self,
            root: &'a str,
            continuation: Option<&'a str>,
            entries: usize,
            descriptor_bytes: usize,
            continuation_bytes: usize,
        ) -> LogStorageFuture<'a, AdmittedListingPage> {
            let result = (|| {
                if root != LOG_ROOT || entries == 0 {
                    return Err(OperationFailure::malformed_response());
                }
                let start = match continuation {
                    None => 0,
                    Some(path) => self
                        .objects
                        .iter()
                        .position(|(name, _)| path == format!("{LOG_ROOT}{name}"))
                        .map(|index| index + 1)
                        .ok_or_else(OperationFailure::malformed_response)?,
                };
                let count = entries.min(self.objects.len() - start);
                let backing = count * std::mem::size_of::<FileDescriptor>()
                    + self.objects[start..start + count]
                        .iter()
                        .map(|(name, _)| LOG_ROOT.len() + name.len())
                        .sum::<usize>();
                if backing > descriptor_bytes {
                    return Err(ResourceExhausted {
                        resource: Resource::ListingDescriptorBytes,
                        limit: descriptor_bytes,
                        observed: backing,
                    }
                    .into());
                }
                let mut files = (start..start + count)
                    .map(|i| descriptor(&self.objects[i]))
                    .collect::<Vec<_>>();
                if self.fault == Some(CheckpointFault::MissingMarker) && start == 0 {
                    files[0].path = format!("{LOG_ROOT}00000000000000000005.parquet");
                }
                let continuation = (count == entries).then(|| files.last().unwrap().path.clone());
                if continuation
                    .as_ref()
                    .is_some_and(|path| path.len() * 2 > continuation_bytes)
                {
                    return Err(ResourceExhausted {
                        resource: Resource::ContinuationBytes,
                        limit: continuation_bytes,
                        observed: continuation.as_ref().unwrap().len() * 2,
                    }
                    .into());
                }
                let binding = continuation.clone();
                Ok(AdmittedListingPage {
                    files,
                    continuation,
                    binding,
                })
            })();
            Box::pin(future::ready(result))
        }

        fn read_log<'a>(
            &'a self,
            file: &'a FileDescriptor,
            limits: JsonLogReadLimits,
        ) -> LogStorageFuture<'a, AdmittedRead> {
            let result = (|| {
                let index = self
                    .objects
                    .iter()
                    .position(|(name, _)| file.path == format!("{LOG_ROOT}{name}"))
                    .ok_or_else(OperationFailure::malformed_response)?;
                let (_, bytes) = &self.objects[index];
                if !file.path.ends_with(".json")
                    || file.identity != identity(bytes)
                    || file.size != bytes.len() as u64
                    || limits.exact_bytes != bytes.len()
                    || bytes.len() > limits.remaining_requested_bytes
                    || bytes.len() > limits.decoder_input_bytes
                    || bytes.len() + std::mem::size_of::<AdmittedRead>()
                        > limits.response_backing_bytes
                    || bytes.len() + std::mem::size_of::<AdmittedRead>() > limits.retained_log_bytes
                {
                    return Err(OperationFailure::malformed_response());
                }
                Ok(AdmittedRead {
                    identity: file.identity,
                    offset: 0,
                    bytes: bytes.to_vec(),
                    eof: true,
                })
            })();
            Box::pin(future::ready(result))
        }

        fn head<'a>(&'a self, path: &'a str) -> LogStorageFuture<'a, AdmittedHead> {
            let result = if path == descriptor(&self.objects[0]).path {
                Ok(AdmittedHead {
                    identity: identity(&self.objects[0].1),
                    size: self.objects[0].1.len() as u64,
                })
            } else {
                Err(OperationFailure::malformed_response())
            };
            Box::pin(future::ready(result))
        }

        fn footer<'a>(
            &'a self,
            path: &'a str,
            expected_identity: ObjectIdentity,
            size: u64,
            limits: FooterLimits,
        ) -> LogStorageFuture<'a, AdmittedFooter> {
            let result = (|| {
                let bytes = &self.objects[0].1;
                if path != descriptor(&self.objects[0]).path
                    || expected_identity != identity(bytes)
                    || size != bytes.len() as u64
                    || bytes.len() > limits.footer_bytes
                {
                    return Err(OperationFailure::malformed_response());
                }
                let metadata = checkpoint_metadata(bytes, limits)?;
                let mut schema =
                    delta_kernel::schema::StructType::try_from_arrow(metadata.schema().as_ref())
                        .map_err(crate::json_host::engine_error)?;
                if self.pending_probe.load(Ordering::SeqCst) || !self.sidecars.is_empty() {
                    use delta_kernel::schema::{DataType, StructField, StructType};
                    schema = StructType::try_new([
                        StructField::nullable("add", DataType::LONG),
                        StructField::nullable("sidecar", DataType::LONG),
                    ])
                    .map_err(crate::json_host::engine_error)?;
                }
                Ok(AdmittedFooter {
                    identity: expected_identity,
                    size,
                    footer: delta_kernel::ParquetFooter {
                        schema: Arc::new(schema),
                    },
                })
            })();
            Box::pin(future::ready(result))
        }

        fn probe_sidecar<'a>(
            &'a self,
            _path: &'a str,
            _expected_identity: ObjectIdentity,
            _size: u64,
            _limits: TaskLimits,
        ) -> LogStorageFuture<'a, Vec<FileDescriptor>> {
            Box::pin(async move {
                self.probe_started.fetch_add(1, Ordering::SeqCst);
                if !self.pending_probe.load(Ordering::SeqCst) {
                    return Ok(self.sidecars.iter().map(descriptor).collect());
                }
                let _drop = ProbeDrop(&self.probe_dropped);
                std::future::pending().await
            })
        }

        fn parquet_input<'a>(
            &'a self,
            file: &'a FileDescriptor,
            limits: TaskLimits,
        ) -> LogStorageFuture<'a, AdmittedParquetInput> {
            let result = (|| {
                let sidecar = self
                    .sidecars
                    .iter()
                    .any(|obj| descriptor(obj).path == file.path);
                let (_, bytes) = self
                    .objects
                    .iter()
                    .chain(&self.sidecars)
                    .find(|obj| descriptor(obj).path == file.path)
                    .ok_or_else(OperationFailure::malformed_response)?;
                if file.identity != identity(bytes) || file.size != bytes.len() as u64 {
                    return Err(OperationFailure::malformed_response());
                }
                let metadata = checkpoint_metadata(bytes, limits.footer_limits())?;
                let (rows, decoded_bytes) = metadata
                    .metadata()
                    .row_groups()
                    .iter()
                    .try_fold((0usize, 0usize), |(rows, bytes), group| {
                        Some((
                            rows.checked_add(usize::try_from(group.num_rows()).ok()?)?,
                            bytes.checked_add(usize::try_from(group.total_byte_size()).ok()?)?,
                        ))
                    })
                    .ok_or_else(OperationFailure::malformed_response)?;
                Ok(AdmittedParquetInput {
                    identity: if sidecar && self.fault == Some(CheckpointFault::IdentityMismatch) {
                        ObjectIdentity::new([0; 32])
                    } else {
                        file.identity
                    },
                    rows,
                    decoded_bytes,
                })
            })();
            Box::pin(future::ready(result))
        }
    }

    // Split the five adds across parts so a skipped part changes the exact result.
    use datafusion::arrow::array::{Array, BooleanArray};
    use datafusion::arrow::compute::filter_record_batch;
    use parquet::arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ArrowWriter};
    let source = Bytes::from_static(OBJECTS[0].1);
    let batch = ParquetRecordBatchReaderBuilder::try_new(source.clone())
        .unwrap()
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let adds = batch.column_by_name("add").unwrap();
    let part = |index: usize, count: usize, include_metadata: bool| {
        let mut next = 0;
        let mask = BooleanArray::from_iter((0..batch.num_rows()).map(|row| {
            if adds.is_null(row) {
                return include_metadata;
            }
            let selected = next % count == index;
            next += 1;
            selected
        }));
        let filtered = filter_record_batch(&batch, &mask).unwrap();
        let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None).unwrap();
        writer.write(&filtered).unwrap();
        Bytes::from(writer.into_inner().unwrap())
    };
    let multipart = layout.top == Top::Multipart;
    let mut objects = match layout.top {
        Top::Single => vec![(OBJECTS[0].0.to_owned(), source.clone())],
        Top::Multipart => vec![
            (
                "00000000000000000005.checkpoint.0000000001.0000000002.parquet".into(),
                part(0, 2, true),
            ),
            (
                "00000000000000000005.checkpoint.0000000002.0000000002.parquet".into(),
                part(1, 2, false),
            ),
        ],
        Top::Parquet => vec![(
            "00000000000000000005.checkpoint.11111111-1111-1111-1111-111111111111.parquet".into(),
            if names.is_empty() {
                source.clone()
            } else {
                part(1, 1, true)
            },
        )],
        Top::Json => vec![(
            "00000000000000000005.checkpoint.11111111-1111-1111-1111-111111111111.json".into(),
            if names.is_empty() {
                Bytes::from_static(V0)
            } else {
                // The capability supplies sidecar references. Keep only protocol and metadata inline.
                let mut lines = V0.split_inclusive(|byte| *byte == b'\n');
                Bytes::from([lines.next().unwrap(), lines.next().unwrap()].concat())
            },
        )],
    };
    if layout.own_commit {
        objects.push((
            "00000000000000000005.json".into(),
            Bytes::from_static(b"{\"commitInfo\":{}}\n"),
        ));
    }
    if !layout.no_tail {
        objects.extend(
            OBJECTS[1..]
                .iter()
                .map(|(name, bytes)| (name.to_string(), Bytes::from_static(bytes))),
        );
    }
    let sidecars: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            // In the malformed multipart case only the first part's adds are referenced.
            let bytes = if multipart {
                part(2 * i, 4, false)
            } else {
                part(i, names.len(), false)
            };
            (format!("_sidecars/{name}"), bytes)
        })
        .collect();
    let store = Arc::new(object_store::memory::InMemory::new());
    for (name, bytes) in objects.iter().chain(&sidecars) {
        store
            .put(
                &Path::from(format!("table/_delta_log/{name}")),
                bytes.clone().into(),
            )
            .await
            .unwrap();
    }
    // Tail replay with three sidecars or two V1 parts exceeds the 96 MiB browser budget.
    let budget = match (layout.no_tail, names.len(), layout.top) {
        (false, 3, _) => 112 << 20,
        (false, 0, Top::Multipart) => 108 << 20,
        _ => 96 << 20,
    };
    let turn_bytes = 8 << 20;
    let pool = Arc::new(GreedyMemoryPool::new(2 * budget));
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool.clone())
        .build_arc()
        .unwrap();
    let origin = ObjectStoreUrl::parse("memory:///").unwrap();
    runtime.register_object_store(origin.as_ref(), store.clone());
    let reader: Arc<dyn ParquetFileReaderFactory> =
        Arc::new(DefaultParquetFileReaderFactory::new(store.clone()));
    let mut registry = JsonLogStorageRegistry::default();
    let capability = Arc::new(CheckpointCapability {
        objects,
        sidecars,
        fault,
        pending_probe: AtomicBool::new(false),
        probe_started: AtomicUsize::new(0),
        probe_dropped: AtomicUsize::new(0),
    });
    registry.register(origin.clone(), store, capability.clone());
    let config = SessionConfig::new()
        .with_batch_size(256)
        .with_extension(Arc::new(registry))
        .with_extension(Arc::new(ParquetFileReaderFactoryResolver::new(reader)));
    let state = SessionStateBuilder::new()
        .with_config(config)
        .with_runtime_env(runtime)
        .build();
    let session = SessionContext::new_with_state(state);
    let root = url::Url::parse("memory:///table/").unwrap();
    let limits = TaskLimits::qualification()
        .with_limit(Resource::TurnInputBytes, turn_bytes)
        .with_limit(Resource::TaskStateBytes, budget)
        .with_limit(Resource::MetadataAllocatedBytes, budget)
        .with_limit(Resource::WorkUnits, 4_000_000);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let version = if layout.no_tail { 5 } else { 7 };
    let mut load = SnapshotLoadTask::try_new(
        id,
        evaluation,
        &root,
        layout.by_version.then_some(version),
        limits,
    )
    .unwrap();
    let cpu = CpuSlice::new(
        limits.limit(Resource::TurnRecords),
        turn_bytes,
        limits.limit(Resource::TurnPlanNodes),
    )
    .unwrap();
    let snapshot = drive_with_cpu(&mut load, &mut driver, cpu).await;
    if fault == Some(CheckpointFault::MissingMarker) {
        // Discovery excludes the unmarked file, leaving a tail without a base.
        assert!(matches!(
            snapshot.unwrap_err().into_error(),
            delta_kernel::Error::MissingVersion
        ));
        return;
    }
    let snapshot = snapshot.unwrap();
    assert_eq!(snapshot.version(), version);
    assert_eq!(
        snapshot.schema().num_fields(),
        if layout.top == Top::Json { 9 } else { 2 }
    );
    drop(driver);
    assert_eq!(pool.reserved(), 0);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut scan = ScanMetadataTask::try_new(id, evaluation, snapshot.clone(), limits).unwrap();
    let metadata = drive_with_cpu(&mut scan, &mut driver, cpu).await;
    if fault.is_some() || (multipart && !names.is_empty()) {
        assert_eq!(
            metadata.err().unwrap().kind(),
            FailureKind::MalformedResponse
        );
        return;
    }

    let metadata = metadata.unwrap();
    let mut paths = Vec::new();
    for batch in &metadata {
        paths = batch
            .visit_scan_files(paths, |paths, file| {
                assert!(!file.dv_info.has_vector());
                paths.push(file.path);
            })
            .unwrap();
    }
    paths.sort();
    let ids = [
        "09ac7369-06f6-48dd-99ac-5a97ff6b8cb8",
        "1b98908c-7430-4b7c-af27-ac1452047ed1",
        "54d78e6d-3c0d-402d-97cf-b6b46ab54533",
        "ca7dba04-ea61-4e38-882e-ff6ee82f0d46",
        "f993c7d8-518a-4056-a77c-7f0d06a6e07e",
    ];
    let expected = ids
        .iter()
        .enumerate()
        .filter(|(i, _)| layout.no_tail || *i != 1)
        .map(|(_, id)| format!("test%25file%25prefix-part-00000-{id}-c000.snappy.parquet"))
        .collect::<Vec<_>>();
    if layout.top == Top::Json && names.is_empty() {
        let mut inline = vec!["part-a.parquet".to_string(), "part-b.parquet".to_string()];
        if !layout.no_tail {
            inline.push(expected.last().unwrap().clone());
        }
        assert_eq!(paths, inline, "{layout:?}");
    } else {
        assert_eq!(paths, expected, "{layout:?}");
    }
    drop(metadata);
    drop(driver);
    assert_eq!(pool.reserved(), 0);

    if !names.is_empty()
        || layout.top != Top::Single
        || layout.no_tail
        || layout.own_commit
        || layout.by_version
    {
        return;
    }
    capability.pending_probe.store(true, Ordering::SeqCst);
    let host = JsonTaskHost::new(&session, &origin, limits).unwrap();
    let (id, mut driver) = AsyncOperationDriver::allocate(host, limits).unwrap();
    let evaluation = driver.allocate_evaluation().unwrap();
    let mut scan = ScanMetadataTask::try_new(id, evaluation, snapshot, limits).unwrap();
    let TaskStep::Execute(head) = scan.start(cpu).unwrap() else {
        panic!("checkpoint HEAD expected");
    };
    let key = driver.dispatch(head).unwrap();
    driver
        .complete_effect(scan.pending_work().unwrap())
        .await
        .unwrap();
    let TaskStep::Execute(footer) = scan
        .resume(key, driver.take_response(key).unwrap(), cpu)
        .unwrap()
    else {
        panic!("checkpoint footer expected");
    };
    let key = driver.dispatch(footer).unwrap();
    driver
        .complete_effect(scan.pending_work().unwrap())
        .await
        .unwrap();
    let TaskStep::Execute(probe) = scan
        .resume(key, driver.take_response(key).unwrap(), cpu)
        .unwrap()
    else {
        panic!("sidecar probe expected");
    };
    assert!(matches!(
        probe.operation,
        TaskRequestV1::SidecarProbe { .. }
    ));
    let key = driver.dispatch(probe).unwrap();
    {
        let mut completion = Box::pin(driver.complete_effect(scan.pending_work().unwrap()));
        assert!(futures::poll!(completion.as_mut()).is_pending());
        assert_eq!(capability.probe_started.load(Ordering::SeqCst), 1);
        assert!(pool.reserved() > 0);
    }
    assert_eq!(capability.probe_dropped.load(Ordering::SeqCst), 1);
    driver.cancel(Some(key)).unwrap();
    assert_eq!(
        scan.cancel(CancelReason::Caller),
        CancelDisposition::Cancelled(Some(key))
    );
    assert!(matches!(
        driver.take_response(key),
        Err(TaskProtocolError::Terminal)
    ));
    assert!(matches!(scan.start(cpu), Ok(TaskStep::Cancelled)));
    drop(scan);
    drop(driver);
    assert_eq!(pool.reserved(), 0);
}
