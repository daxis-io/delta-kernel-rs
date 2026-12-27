//! Whole-log ownership before creating a JSON decoder or execution stream.

use std::future::{poll_fn, Future};
use std::mem::size_of;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;

use delta_kernel::schema::StructType;
use delta_kernel::tasks::{
    AdmittedRead, FileDescriptor, LogIdentityManifest, OperationFailure, Resource,
    ResourceExhausted, TaskLimits,
};

use futures::future::{maybe_done, MaybeDone};

use crate::json_framing::{self, JsonFraming};
use crate::log_storage::{AdmittedJsonLogStorage, JsonLogReadLimits, LogStorageFuture};

const MAX_READS: usize = 4;
const MAX_PARALLEL_FILE_BYTES: usize = 256 * 1024;
type Flight<'a> = MaybeDone<LogStorageFuture<'a, AdmittedRead>>;

/// Select a prefix of consecutive ordinary commit files. No checkpoint, sidecar
/// or oversized file is pulled ahead of its turn. Each slot can simultaneously
/// hold a source body and an exact output copy. The provider must bound all
/// additional scratch against the same share or refuse before allocation.
fn window_width<'a>(
    files: impl Iterator<Item = &'a FileDescriptor>,
    requested: usize,
    backing: usize,
    descriptors: usize,
) -> usize {
    if requested <= 1 {
        return 1;
    }
    let mut width = 1;
    let mut largest = 0;
    let mut longest = 0;
    for (index, file) in files.take(requested.min(MAX_READS)).enumerate() {
        let name = file.path.rsplit('/').next().unwrap_or_default();
        if !name
            .strip_suffix(".json")
            .is_some_and(|stem| stem.len() == 20 && stem.bytes().all(|byte| byte.is_ascii_digit()))
        {
            break;
        }
        let Some(needed) = usize::try_from(file.size)
            .ok()
            .filter(|bytes| *bytes <= MAX_PARALLEL_FILE_BYTES)
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| bytes.checked_add(size_of::<AdmittedRead>()))
            .and_then(|bytes| bytes.checked_add(file.path.len()))
            .and_then(|bytes| {
                bytes.checked_add(size_of::<
                    futures::future::Ready<Result<AdmittedRead, OperationFailure>>,
                >())
            })
        else {
            break;
        };
        largest = largest.max(needed);
        longest = longest.max(file.path.len());
        // Leave at least half of each slice for provider futures, transport
        // headers and scratch, even when all reads complete simultaneously.
        if largest > backing / (index + 1) / 2 || longest > descriptors / (index + 1) {
            break;
        }
        width = index + 1;
    }
    width
}

/// Drive later reads while the head is waiting. Only the head can be consumed,
/// including failures. A projection error drops the rest of this window without
/// waiting for their bodies. No tasks, channels or heap queues outlive the host.
async fn read_head(flights: &mut [Flight<'_>]) -> Result<AdmittedRead, OperationFailure> {
    let (head, rest) = flights
        .split_first_mut()
        .ok_or_else(OperationFailure::malformed_response)?;
    poll_fn(|cx| {
        let mut head = Pin::new(&mut *head);
        if head.as_mut().poll(cx).is_ready() {
            return Poll::Ready(
                head.take_output()
                    .unwrap_or_else(|| Err(OperationFailure::malformed_response())),
            );
        }
        for flight in rest.iter_mut() {
            let _ = Pin::new(flight).poll(cx);
        }
        Poll::Pending
    })
    .await
}

/// Admitted, identity-checked owners; no decoder has been constructed yet.
pub(crate) struct LogInput {
    pub manifest: Arc<LogIdentityManifest>,
    pub reads: Vec<AdmittedRead>,
    pub framing: JsonFraming,
    pub checkpoint_json_records: usize,
    pub checkpoint_json_bytes: usize,
    pub retained_bytes: usize,
}

impl LogInput {
    /// Preflights the full selected history, then reads each exact observed version once.
    /// `other_retained` includes the task plan and other simultaneous host-owned state.
    pub(crate) async fn load<'a>(
        manifest: Arc<LogIdentityManifest>,
        storage: &dyn AdmittedJsonLogStorage,
        limits: TaskLimits,
        other_retained: usize,
        schema: impl Fn(bool) -> Option<&'a StructType>,
        charge: &dyn Fn(usize) -> Result<(), OperationFailure>,
    ) -> Result<Self, OperationFailure> {
        let overflow = || exhausted(Resource::TaskStateBytes, limits, usize::MAX);
        let json_files = manifest
            .files()
            .iter()
            .filter(|file| file.path.ends_with(".json"));
        let count = json_files.clone().count();
        let slots = count
            .checked_mul(size_of::<AdmittedRead>())
            .ok_or_else(overflow)?;
        let mut retained = other_retained
            .checked_add(manifest.retained_bytes())
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .and_then(|n| n.checked_add(slots))
            .ok_or_else(overflow)?;
        check(Resource::TaskStateBytes, limits, retained)?;
        let mut total = 0usize;
        let mut lexical_words = 0usize;
        for file in json_files.clone() {
            let bounds = JsonLogReadLimits::try_new(file, limits, total, total, retained)?;
            total = total.checked_add(bounds.exact_bytes).ok_or_else(overflow)?;
            lexical_words = lexical_words
                .checked_add(json_framing::word_work(bounds.exact_bytes))
                .ok_or_else(overflow)?;
            retained = retained
                .checked_add(bounds.exact_bytes)
                .ok_or_else(overflow)?;
        }
        // Lexical work is admitted for all selected bytes before any provider read.
        charge(lexical_words)?;
        let final_retained = retained;
        retained -= total;
        let mut reads = Vec::with_capacity(count);
        let mut requested = 0usize;
        let mut framing = JsonFraming::default();
        let mut checkpoint_json_records = 0usize;
        let mut checkpoint_json_bytes = 0usize;
        let max_width = storage.parallel_read_width();
        let mut json_files = json_files;
        while reads.len() < count {
            let backing = limits.limit(Resource::ReadPayloadBytes).min(
                limits
                    .limit(Resource::TaskStateBytes)
                    .checked_sub(retained)
                    .ok_or_else(overflow)?,
            );
            let descriptors = limits.limit(Resource::ListingDescriptorBytes);
            let width = window_width(json_files.clone(), max_width, backing, descriptors);
            // The host's completion_layout covers these inline slots. Its single
            // ReadPayloadBytes reservation covers the sum of all active responses,
            // including completed bodies waiting for an earlier descriptor.
            let mut flights: [Flight<'_>; MAX_READS] = [const { MaybeDone::Gone }; MAX_READS];
            for (slot, file) in flights[..width].iter_mut().zip(json_files.clone()) {
                let mut bounds =
                    JsonLogReadLimits::try_new(file, limits, requested, requested, retained)?;
                requested = requested
                    .checked_add(bounds.exact_bytes)
                    .ok_or_else(overflow)?;
                retained = retained
                    .checked_add(bounds.exact_bytes)
                    .ok_or_else(overflow)?;
                if width > 1 {
                    let share = backing / width;
                    bounds.response_backing_bytes = bounds.response_backing_bytes.min(share);
                    bounds.retained_log_bytes = bounds.retained_log_bytes.min(share);
                    bounds.identity_path_bytes = bounds
                        .identity_path_bytes
                        .min(share)
                        .min(descriptors / width);
                }
                *slot = maybe_done(storage.read_log(file, bounds));
            }
            for (index, file) in json_files.by_ref().take(width).enumerate() {
                let mut read = read_head(&mut flights[index..width]).await?;
                if read.identity != file.identity
                    || read.offset != 0
                    || !read.eof
                    || u64::try_from(read.bytes.len()) != Ok(file.size)
                    || read.bytes.capacity() != read.bytes.len()
                {
                    return Err(OperationFailure::malformed_response());
                }
                let checkpoint = file
                    .path
                    .rsplit('/')
                    .next()
                    .is_some_and(|name| name.contains(".checkpoint."));
                let observed =
                    json_framing::project(&mut read.bytes, schema(checkpoint), limits, charge)?;
                if checkpoint {
                    checkpoint_json_records = checkpoint_json_records
                        .checked_add(observed.records)
                        .ok_or_else(overflow)?;
                    checkpoint_json_bytes = checkpoint_json_bytes
                        .checked_add(read.bytes.len())
                        .ok_or_else(overflow)?;
                }
                if !checkpoint {
                    framing.empty_objects = framing
                        .empty_objects
                        .checked_add(observed.empty_objects)
                        .ok_or_else(overflow)?;
                }
                framing.records = framing
                    .records
                    .checked_add(observed.records)
                    .ok_or_else(overflow)?;
                framing.tokens = framing
                    .tokens
                    .checked_add(observed.tokens)
                    .ok_or_else(overflow)?;
                check(Resource::Records, limits, framing.records)?;
                check(Resource::WorkUnits, limits, framing.tokens)?;
                framing.max_record_bytes = framing.max_record_bytes.max(observed.max_record_bytes);
                framing.max_depth = framing.max_depth.max(observed.max_depth);
                reads.push(read);
            }
        }
        Ok(Self {
            manifest,
            reads,
            framing,
            checkpoint_json_records,
            checkpoint_json_bytes,
            retained_bytes: final_retained,
        })
    }
}

fn check(resource: Resource, limits: TaskLimits, observed: usize) -> Result<(), OperationFailure> {
    if observed > limits.limit(resource) {
        return Err(exhausted(resource, limits, observed));
    }
    Ok(())
}

fn exhausted(resource: Resource, limits: TaskLimits, observed: usize) -> OperationFailure {
    ResourceExhausted {
        resource,
        limit: limits.limit(resource),
        observed,
    }
    .into()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use delta_kernel::tasks::{
        AdmittedListingPage, CpuSlice, EvaluationKey, ObjectIdentity, OperationTask,
        SnapshotLoadTask, TaskId, TaskRequestV1, TaskResponseV1, TaskStep,
    };
    use object_store::path::Path;
    use object_store::{GetOptions, ObjectStore};

    use super::*;

    struct TailOnly;
    impl AdmittedJsonLogStorage for TailOnly {
        fn list<'a>(
            &'a self,
            _: &'a str,
            _: Option<&'a str>,
            _: usize,
            _: usize,
            _: usize,
        ) -> LogStorageFuture<'a, AdmittedListingPage> {
            panic!("discovery already completed")
        }
        fn read_log<'a>(
            &'a self,
            file: &'a FileDescriptor,
            _: JsonLogReadLimits,
        ) -> LogStorageFuture<'a, AdmittedRead> {
            assert!(
                file.path.ends_with(".json"),
                "checkpoint Parquet must not be framed"
            );
            Box::pin(std::future::ready(Ok(AdmittedRead {
                identity: file.identity,
                offset: 0,
                bytes: b"{}\n".to_vec(),
                eof: true,
            })))
        }
    }

    fn checkpoint_manifest(end: u64) -> Arc<LogIdentityManifest> {
        let limits = TaskLimits::qualification();
        let root = url::Url::parse("memory:///table/").unwrap();
        let log_root = root.join("_delta_log/").unwrap();
        let files = std::iter::once("00000000000000000005.checkpoint.parquet".to_owned())
            .chain((6..=end).map(|version| format!("{version:020}.json")))
            .enumerate()
            .map(|(index, name)| FileDescriptor {
                path: log_root.join(&name).unwrap().to_string(),
                size: 3,
                modification_time: 0,
                identity: ObjectIdentity::new([index as u8; 32]),
            })
            .collect();
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let mut task = SnapshotLoadTask::try_new(id, evaluation, &root, Some(end), limits).unwrap();
        let cpu = CpuSlice::new(1024, 1 << 20, 256).unwrap();
        let TaskStep::Execute(list) = task.start(cpu).unwrap() else {
            panic!("listing")
        };
        let TaskStep::Execute(request) = task
            .resume(
                list.key,
                Ok(TaskResponseV1::Listing {
                    files,
                    continuation: None,
                }),
                cpu,
            )
            .unwrap()
        else {
            panic!("evaluation")
        };
        let TaskRequestV1::EvaluationStart { plan, .. } = request.operation else {
            panic!("evaluation plan")
        };
        plan.log_identity_manifest().unwrap().clone()
    }

    #[tokio::test]
    async fn checkpoint_parquet_is_not_read_as_json() {
        assert_eq!(TailOnly.parallel_read_width(), 1);
        let limits = TaskLimits::qualification();
        let manifest = checkpoint_manifest(7);
        let accounting = delta_kernel::tasks::TaskAccounting::new(limits);
        let charge = |units| Ok(accounting.charge(Resource::WorkUnits, units)?);
        let input = LogInput::load(manifest, &TailOnly, limits, 0, |_| None, &charge)
            .await
            .unwrap();
        assert_eq!(input.reads.len(), 2);
        assert_eq!(input.framing.records, 2);
        let store = crate::log_store::AdmittedLogStore::try_new(input, 2, limits).unwrap();
        for version in [6, 7] {
            let path = Path::from(format!("table/_delta_log/{version:020}.json"));
            let bytes = store
                .get_opts(&path, GetOptions::default())
                .await
                .unwrap()
                .bytes()
                .await
                .unwrap();
            assert_eq!(bytes.as_ref(), b"{}\n");
        }
    }

    #[derive(Default)]
    struct Probe {
        block_siblings: bool,
        live: Arc<()>,
        calls: Mutex<Vec<JsonLogReadLimits>>,
        completed: Mutex<Vec<usize>>,
    }

    impl AdmittedJsonLogStorage for Probe {
        fn list<'a>(
            &'a self,
            _: &'a str,
            _: Option<&'a str>,
            _: usize,
            _: usize,
            _: usize,
        ) -> LogStorageFuture<'a, AdmittedListingPage> {
            panic!("already listed")
        }

        fn parallel_read_width(&self) -> usize {
            usize::MAX
        }

        fn read_log<'a>(
            &'a self,
            file: &'a FileDescriptor,
            bounds: JsonLogReadLimits,
        ) -> LogStorageFuture<'a, AdmittedRead> {
            let index = {
                let mut calls = self.calls.lock().unwrap();
                calls.push(bounds);
                calls.len() - 1
            };
            let live = Arc::clone(&self.live);
            Box::pin(async move {
                let _lease = live;
                if index == 0 {
                    tokio::task::yield_now().await;
                } else if self.block_siblings {
                    std::future::pending::<()>().await;
                }
                self.completed.lock().unwrap().push(index);
                Ok(AdmittedRead {
                    identity: file.identity,
                    offset: 0,
                    bytes: if self.block_siblings { b"bad" } else { b"{}\n" }.to_vec(),
                    eof: true,
                })
            })
        }
    }

    #[tokio::test]
    async fn commit_windows_split_backing_and_consume_in_manifest_order() {
        let manifest = checkpoint_manifest(10);
        let probe = Probe::default();
        let limits = TaskLimits::qualification()
            .with_limit(Resource::ReadPayloadBytes, 65536)
            .with_limit(Resource::RequestedReadBytes, 15)
            .with_limit(Resource::InputBytes, 15);
        let input = LogInput::load(manifest.clone(), &probe, limits, 0, |_| None, &|_| Ok(()))
            .await
            .unwrap();
        assert_eq!(*probe.completed.lock().unwrap(), [1, 2, 3, 0, 4]);
        assert!(input.reads.iter().map(|read| read.identity).eq(manifest
            .files()
            .iter()
            .filter(|file| file.path.ends_with(".json"))
            .map(|file| file.identity)));
        let calls = probe.calls.lock().unwrap();
        for (i, bounds) in calls.iter().enumerate() {
            assert_eq!(bounds.remaining_requested_bytes, 15 - 3 * i);
            assert_eq!(bounds.decoder_input_bytes, 15 - 3 * i);
            assert_eq!(
                bounds.response_backing_bytes,
                if i < 4 { 16384 } else { 65536 }
            );
            if i < 4 {
                assert_eq!(bounds.retained_log_bytes, 16384);
            }
        }
    }

    #[tokio::test]
    async fn preflight_rejects_before_io_and_drop_releases_pending_reads() {
        let manifest = checkpoint_manifest(10);
        let probe = Probe {
            block_siblings: true,
            ..Probe::default()
        };
        let limits = TaskLimits::qualification();
        let tight = limits.with_limit(Resource::RequestedReadBytes, 14);
        assert!(
            LogInput::load(manifest.clone(), &probe, tight, 0, |_| None, &|_| Ok(()))
                .await
                .is_err()
        );
        assert!(probe.calls.lock().unwrap().is_empty());
        let mut load = Box::pin(LogInput::load(
            manifest.clone(),
            &probe,
            limits,
            0,
            |_| None,
            &|_| Ok(()),
        ));
        assert!(futures::poll!(&mut load).is_pending());
        assert_eq!(Arc::strong_count(&probe.live), 5);
        drop(load);
        assert_eq!(Arc::strong_count(&probe.live), 1);

        let failing = Probe {
            block_siblings: true,
            ..Probe::default()
        };
        let mut load = Box::pin(LogInput::load(
            manifest,
            &failing,
            limits,
            0,
            |_| None,
            &|_| Ok(()),
        ));
        assert!(futures::poll!(&mut load).is_pending());
        assert!(matches!(futures::poll!(&mut load), Poll::Ready(Err(_))));
        assert_eq!(failing.calls.lock().unwrap().len(), 4);
        assert_eq!(Arc::strong_count(&failing.live), 1);
    }

    #[test]
    fn parallel_width_respects_file_size_and_scratch_headroom() {
        let mut file = FileDescriptor {
            path: "00000000000000000006.json".into(),
            size: MAX_PARALLEL_FILE_BYTES as u64,
            modification_time: 0,
            identity: ObjectIdentity::new([0; 32]),
        };
        let width = |file: &FileDescriptor, budget| {
            window_width(std::iter::repeat(file), 10, budget, usize::MAX)
        };
        assert_eq!(width(&file, 4 << 20), 3);
        assert_eq!(width(&file, 8 << 20), 4);
        file.size += 1;
        assert_eq!(width(&file, 8 << 20), 1);
        file.size = 1;
        file.path = "00000000000000000006.checkpoint.json".into();
        assert_eq!(width(&file, 8 << 20), 1);
    }
}
