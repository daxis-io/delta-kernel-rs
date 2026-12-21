//! Whole-log ownership before creating a JSON decoder or execution stream.

use std::mem::size_of;
use std::sync::Arc;

use delta_kernel::schema::StructType;
use delta_kernel::tasks::{
    AdmittedRead, LogIdentityManifest, OperationFailure, Resource, ResourceExhausted, TaskLimits,
};

use crate::json_framing::{self, JsonFraming};
use crate::log_storage::{AdmittedJsonLogStorage, JsonLogReadLimits};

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
        for file in json_files {
            let bounds = JsonLogReadLimits::try_new(file, limits, requested, requested, retained)?;
            requested += bounds.exact_bytes;
            let mut read = storage.read_log(file, bounds).await?;
            if read.identity != file.identity
                || read.offset != 0
                || !read.eof
                || read.bytes.len() != bounds.exact_bytes
                || read.bytes.capacity() != bounds.exact_bytes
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
            retained += bounds.exact_bytes;
            reads.push(read);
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
    use delta_kernel::tasks::{
        AdmittedListingPage, CpuSlice, EvaluationKey, FileDescriptor, ObjectIdentity,
        OperationTask, SnapshotLoadTask, TaskId, TaskRequestV1, TaskResponseV1, TaskStep,
    };
    use object_store::path::Path;
    use object_store::{GetOptions, ObjectStore};

    use super::*;
    use crate::log_storage::LogStorageFuture;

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

    #[tokio::test]
    async fn checkpoint_parquet_is_not_read_as_json() {
        let limits = TaskLimits::qualification();
        let root = url::Url::parse("memory:///table/").unwrap();
        let log_root = root.join("_delta_log/").unwrap();
        let files = [
            "00000000000000000005.checkpoint.parquet",
            "00000000000000000006.json",
            "00000000000000000007.json",
        ]
        .into_iter()
        .enumerate()
        .map(|(index, name)| FileDescriptor {
            path: log_root.join(name).unwrap().to_string(),
            size: 3,
            modification_time: 0,
            identity: ObjectIdentity::new([index as u8; 32]),
        })
        .collect();
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let mut task = SnapshotLoadTask::try_new(id, evaluation, &root, Some(7), limits).unwrap();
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
        let manifest = plan.log_identity_manifest().unwrap().clone();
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
}
