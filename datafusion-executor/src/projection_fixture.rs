//! The same content-identified JSON replay fixture for native and browser drivers.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use datafusion::execution::context::SessionContext;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::prelude::SessionConfig;
use delta_kernel::tasks::*;

use crate::log_storage::{
    AdmittedJsonLogStorage, JsonLogReadLimits, JsonLogStorageRegistry, LogStorageFuture,
};
use crate::JsonTaskHost;

const ROOT: &str = "memory:///table/_delta_log/";
const ZERO: &[u8] = br#"{"protocol":{"minReaderVersion":1,"minWriterVersion":2}}
{"metaData":{"id":"4d563966-0d74-453c-b5e1-e3a27fbb6345","format":{"provider":"parquet","options":{}},"configuration":{},"partitionColumns":[],"schemaString":"{\"type\":\"struct\",\"fields\":[{\"name\":\"id\",\"type\":\"long\",\"nullable\":true,\"metadata\":{}},{\"name\":\"value\",\"type\":\"string\",\"nullable\":true,\"metadata\":{}}]}"}}
{"add":{"path":"data.parquet","size":128,"modificationTime":1,"partitionValues":{},"dataChange":true}}
"#;

struct ContentLogs {
    files: Vec<FileDescriptor>,
    tail: Vec<u8>,
    digest: fn(&[u8]) -> [u8; 32],
    replaced: AtomicBool,
    read_bytes: AtomicUsize,
}

impl AdmittedJsonLogStorage for ContentLogs {
    fn list<'a>(
        &'a self,
        root: &'a str,
        cursor: Option<&'a str>,
        entries: usize,
        descriptor_bytes: usize,
        continuation_bytes: usize,
    ) -> LogStorageFuture<'a, AdmittedListingPage> {
        Box::pin(std::future::ready({
            assert_eq!(root, ROOT);
            let start = cursor.map_or(0, |path| {
                self.files
                    .iter()
                    .position(|file| file.path == path)
                    .unwrap()
                    + 1
            });
            let end = (start + entries).min(self.files.len());
            let files = &self.files[start..end];
            assert!(
                files
                    .iter()
                    .map(|file| file.path.len() + size_of::<FileDescriptor>())
                    .sum::<usize>()
                    <= descriptor_bytes
            );
            let last = (files.len() == entries).then(|| files.last().unwrap().path.as_str());
            assert!(last.is_none_or(|path| 2 * path.len() <= continuation_bytes));
            Ok(AdmittedListingPage {
                files: files
                    .iter()
                    .map(|file| FileDescriptor {
                        path: file.path.clone(),
                        size: file.size,
                        modification_time: file.modification_time,
                        identity: file.identity,
                    })
                    .collect(),
                continuation: last.map(str::to_owned),
                binding: last.map(str::to_owned),
            })
        }))
    }

    fn read_log<'a>(
        &'a self,
        file: &'a FileDescriptor,
        bounds: JsonLogReadLimits,
    ) -> LogStorageFuture<'a, AdmittedRead> {
        Box::pin(async move {
            super::qualification_fixture::yield_once().await;
            let index = self
                .files
                .iter()
                .position(|entry| entry.path == file.path)
                .unwrap();
            let source = if index == 0 { ZERO } else { &self.tail };
            assert_eq!(source.len(), bounds.exact_bytes);
            assert!(source.len() <= bounds.remaining_requested_bytes);
            assert!(source.len() <= bounds.decoder_input_bytes);
            assert!(source.len() <= bounds.response_backing_bytes);
            let mut bytes = source.to_vec();
            if index == self.files.len() - 1 && self.replaced.load(Ordering::Relaxed) {
                let last_value_byte = bytes.len() - 5;
                // Change only ignored userMetadata. The size and path still match.
                bytes[last_value_byte] = b'y';
            }
            self.read_bytes.fetch_add(bytes.len(), Ordering::Relaxed);
            let identity = ObjectIdentity::new((self.digest)(&bytes));
            if identity != file.identity {
                return Err(OperationFailure::malformed_response());
            }
            Ok(AdmittedRead {
                identity,
                bytes,
                offset: 0,
                eof: true,
            })
        })
    }
}

async fn drive<T: OperationTask>(
    task: &mut T,
    host: &mut AsyncOperationDriver<JsonTaskHost<'_>>,
) -> Result<T::Output, OperationFailure> {
    let cpu = CpuSlice::new(1024, 8 << 20, 256).unwrap();
    let mut step = task.start(cpu).unwrap();
    for _ in 0..1000 {
        step = match step {
            TaskStep::Yield => task.progress(cpu).unwrap(),
            TaskStep::Execute(request) => {
                let key = host.dispatch(request).unwrap();
                host.complete_effect(task.pending_work().unwrap())
                    .await
                    .unwrap();
                task.resume(key, host.take_response(key).unwrap(), cpu)
                    .unwrap()
            }
            TaskStep::Complete(output) => return Ok(output),
            TaskStep::Failed(error) => return Err(error),
            TaskStep::Cancelled => panic!("unexpected cancellation"),
        };
    }
    panic!("bounded fixture task did not terminate")
}

pub(crate) fn browser_open_limits() -> TaskLimits {
    TaskLimits::qualification()
        .with_limit(Resource::TurnInputBytes, 8 << 20)
        .with_limit(Resource::TaskStateBytes, 96 << 20)
        .with_limit(Resource::MetadataAllocatedBytes, 96 << 20)
        .with_limit(Resource::WorkUnits, 4_000_000)
}

/// Runs the small and 38-tail-commit regressions under Axon's existing open
/// limits. The caller provides SHA-256 over the complete response body.
pub async fn assert_content_identified_projection_replay(digest: fn(&[u8]) -> [u8; 32]) {
    for (version, payload) in [(1, 7), (38, 900 * 1024)] {
        let tail = format!(
            "{{\"commitInfo\":{{\"operation\":\"WRITE\",\"userMetadata\":\"{}\"}}}}\n",
            "x".repeat(payload),
        )
        .into_bytes();
        let total = ZERO.len() + version as usize * tail.len();
        let zero_id = ObjectIdentity::new(digest(ZERO));
        let tail_id = ObjectIdentity::new(digest(&tail));
        let logs = Arc::new(ContentLogs {
            files: (0..=version)
                .map(|v| FileDescriptor {
                    path: format!("{ROOT}{v:020}.json"),
                    size: if v == 0 { ZERO.len() } else { tail.len() } as u64,
                    modification_time: 0,
                    identity: if v == 0 { zero_id } else { tail_id },
                })
                .collect(),
            tail,
            digest,
            replaced: AtomicBool::new(false),
            read_bytes: AtomicUsize::new(0),
        });
        let limits = browser_open_limits();
        // The host leases the task ceiling. DataFusion's aggregate uses a separate reservation
        // in the same caller pool.
        let pool = Arc::new(GreedyMemoryPool::new(128 << 20));
        #[cfg(test)]
        assert!(matches!(
            pool.memory_limit(),
            datafusion::execution::memory_pool::MemoryLimit::Finite(bytes) if bytes == 128 << 20
        ));
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool.clone())
            .build_arc()
            .unwrap();
        let origin = ObjectStoreUrl::parse("memory:///").unwrap();
        let store = Arc::new(object_store::memory::InMemory::new());
        runtime.register_object_store(origin.as_ref(), store.clone());
        let mut registry = JsonLogStorageRegistry::default();
        registry.register(origin.clone(), store, logs.clone());
        let session = SessionContext::new_with_state(
            SessionStateBuilder::new()
                .with_config(SessionConfig::new().with_extension(Arc::new(registry)))
                .with_runtime_env(runtime)
                .build(),
        );
        let root = url::Url::parse("memory:///table/").unwrap();
        let allocate = || {
            AsyncOperationDriver::allocate(
                JsonTaskHost::new(&session, &origin, limits).unwrap(),
                limits,
            )
            .unwrap()
        };
        let (id, mut driver) = allocate();
        let mut load = SnapshotLoadTask::try_new(
            id,
            driver.allocate_evaluation().unwrap(),
            &root,
            None,
            limits,
        )
        .unwrap();
        let snapshot = drive(&mut load, &mut driver).await.unwrap();
        assert_eq!(snapshot.version(), version);
        assert_eq!(
            snapshot
                .schema()
                .fields()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            ["id", "value"]
        );
        assert_eq!(logs.read_bytes.load(Ordering::Relaxed), total);
        let load_work = load.accounting().usage(Resource::WorkUnits).consumed();
        drop(driver);
        let (id, mut driver) = allocate();
        let mut scan = ScanMetadataTask::try_new(
            id,
            driver.allocate_evaluation().unwrap(),
            snapshot.clone(),
            limits,
        )
        .unwrap();
        let metadata = drive(&mut scan, &mut driver).await.unwrap();
        let mut rows = Vec::new();
        for batch in &metadata {
            rows = batch
                .visit_scan_files(rows, |rows, file| {
                    assert!(!file.dv_info.has_vector());
                    assert!(file.partition_values.is_empty());
                    rows.push((file.path, file.size));
                })
                .unwrap();
        }
        assert_eq!(rows, [("data.parquet".to_owned(), 128)]);
        assert_eq!(logs.read_bytes.load(Ordering::Relaxed), 2 * total);
        let scan_work = scan.accounting().usage(Resource::WorkUnits).consumed();
        println!("projected replay v{version}, {total} source bytes, {load_work} load work, {scan_work} scan work");
        drop(metadata);
        drop(driver);
        assert_eq!(pool.reserved(), 0);
        logs.replaced.store(true, Ordering::Relaxed);
        let (id, mut driver) = allocate();
        let mut scan =
            ScanMetadataTask::try_new(id, driver.allocate_evaluation().unwrap(), snapshot, limits)
                .unwrap();
        let error = drive(&mut scan, &mut driver)
            .await
            .err()
            .expect("same-size replacement must fail");
        assert_eq!(error.kind(), FailureKind::MalformedResponse);
        assert_eq!(logs.read_bytes.load(Ordering::Relaxed), 3 * total);
        drop(error);
        drop(driver);
        assert_eq!(pool.reserved(), 0);
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[tokio::test]
async fn content_identified_projection_replays_small_and_large_histories() {
    use sha2::{Digest, Sha256};

    let generic = TaskLimits::qualification();
    let browser = browser_open_limits();
    for (resource, generic_limit, browser_limit) in [
        (Resource::WorkUnits, 1_000_000, 4_000_000),
        (Resource::TaskStateBytes, 32 << 20, 96 << 20),
        (Resource::MetadataAllocatedBytes, 32 << 20, 96 << 20),
        (Resource::TurnInputBytes, 1 << 20, 8 << 20),
        (Resource::InputBytes, 256 << 20, 256 << 20),
        (Resource::RequestedReadBytes, 256 << 20, 256 << 20),
    ] {
        assert_eq!(generic.limit(resource), generic_limit, "{resource:?}");
        assert_eq!(browser.limit(resource), browser_limit, "{resource:?}");
    }
    assert_content_identified_projection_replay(|bytes| Sha256::digest(bytes).into()).await;
}
