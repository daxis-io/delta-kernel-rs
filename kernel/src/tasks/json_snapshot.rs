use std::mem::size_of;
use std::sync::Arc;

use url::Url;

use super::json_materialization::{
    check, checkpoint_reader_feature, checkpoint_writer_feature, engine, exhausted, preflight_pm,
    protocol_admitted, ProtocolFacts,
};
use super::log_manifest::{checkpoint_version, commit_version};
use super::plan_admission::JsonPlanBudget;
use super::*;
use crate::actions::Metadata;
use crate::log_segment::protocol_metadata_replay::{
    task_format_options_work_from_plan_output, task_metadata_evolution_from_plan_output,
    task_pm_from_plan_output, MetadataEvolution, PmCandidate,
};
use crate::log_segment::LogSegment;
use crate::snapshot::{Snapshot, SnapshotRef};
use crate::table_configuration::TableConfiguration;
use crate::table_properties::ENABLE_CHANGE_DATA_FEED;

/// Bounded snapshot discovery and projected protocol/metadata replay. The host supplies
/// an independent task/evaluation identity and owns every external effect. Successful snapshots
/// retain immutable discovery provenance for a later independent `ScanMetadataTask`.
///
/// This narrow task accepts primitive fields with empty field metadata.
/// Even otherwise harmless field metadata such as a comment is rejected as unsupported;
/// it is never silently discarded.
pub struct SnapshotLoadTask {
    machine: TaskMachine<SnapshotState>,
}

impl SnapshotLoadTask {
    /// Admits task storage before cloning the canonical URL or reserving descriptor slots.
    pub fn try_new(
        id: TaskId,
        evaluation: EvaluationKey,
        table_root: &Url,
        version: Option<u64>,
        limits: TaskLimits,
    ) -> Result<Self, OperationFailure> {
        if evaluation.task_id() != id.get()
            || table_root.query().is_some()
            || table_root.fragment().is_some()
            || table_root.cannot_be_a_base()
        {
            return Err(OperationFailure::malformed_response());
        }
        if cfg!(feature = "adaptive-metadata-in-dev") {
            return Err(engine(crate::Error::unsupported(
                "adaptive metadata is outside JSON operation tasks",
            )));
        }
        let slots = limits.limit(Resource::LogDescriptors);
        if version.is_some_and(|v| v > i64::MAX as u64) {
            return Err(OperationFailure::malformed_response());
        }
        let roots = root_owner_peak(table_root.as_str().len())
            .ok_or_else(|| exhausted(Resource::TaskStateBytes, &limits))?;
        let allocation = slots
            .checked_mul(size_of::<FileDescriptor>())
            .and_then(|n| n.checked_add(roots))
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .and_then(|n| n.checked_add(size_of::<SnapshotState>()))
            .ok_or_else(|| exhausted(Resource::TaskStateBytes, &limits))?;
        check(Resource::TaskStateBytes, allocation, &limits)?;
        let mut table_root = table_root.clone();
        if !table_root.path().ends_with('/') {
            table_root
                .path_segments_mut()
                .map_err(|_| OperationFailure::malformed_response())?
                .push("");
        }
        let log_root: String = table_root
            .join("_delta_log/")
            .map_err(|_| OperationFailure::malformed_response())?
            .into();
        let mut files = Vec::new();
        files
            .try_reserve_exact(slots)
            .map_err(|e| engine(crate::Error::generic_err(e)))?;
        let state = SnapshotState {
            table_root,
            log_root,
            roots,
            version,
            evaluation,
            limits,
            files,
            file_path_capacity: 0,
            listing_path_capacity: 0,
            listing: Vec::new(),
            listing_index: 0,
            continuation: None,
            discovery_done: false,
            manifest: None,
            segment: None,
            segment_bytes: 0,
            plan: None,
            evaluating: false,
            page: None,
            page_index: 0,
            candidate: None,
            evolution: None,
            materialized_bytes: 0,
            host_retained_bytes: 0,
            evaluation_done: false,
        };
        Ok(Self {
            machine: TaskMachine::new(id, state, limits)?,
        })
    }
    /// Borrows cumulative and peak accounting after terminal cleanup.
    pub fn accounting(&self) -> TaskUsage<'_> {
        self.machine.accounting()
    }
}

/// url 2.5.8 Url has one owned serialization String. Clone retains the
/// canonical host; no IDNA/host parser runs again. PathSegmentsMut takes that
/// String by move, with an empty after_path owner because queries/fragments
/// were rejected above. Appending the empty segment adds at most one slash.
/// The fixed relative join copies the base serialization then appends only
/// ASCII `_delta_log/`; parse_relative/parse_file use no other heap owner on
/// this branch. Converting the resulting Url into String moves serialization.
/// Include old/new RawVec relocation for both simultaneous String owners.
fn root_owner_peak(bytes: usize) -> Option<usize> {
    use super::json_schema_shape::vector_peak;
    let canonical = bytes.checked_add(1)?;
    let log = canonical.checked_add("_delta_log/".len())?;
    vector_peak::<u8>(canonical)?.checked_add(vector_peak::<u8>(log)?)
}

impl OperationTask for SnapshotLoadTask {
    fn pending_work(&self) -> Result<PendingWork<'_>, TaskProtocolError> {
        self.machine.pending_work()
    }
    type Output = SnapshotRef;
    fn start(&mut self, cpu: CpuSlice) -> Result<TaskStep<Self::Output>, TaskProtocolError> {
        self.machine.start(cpu)
    }
    fn progress(&mut self, cpu: CpuSlice) -> Result<TaskStep<Self::Output>, TaskProtocolError> {
        self.machine.progress(cpu)
    }
    fn resume(
        &mut self,
        key: RequestKey,
        response: Result<TaskResponseV1, OperationFailure>,
        cpu: CpuSlice,
    ) -> Result<TaskStep<Self::Output>, TaskProtocolError> {
        self.machine.resume(key, response, cpu)
    }
    fn cancel(&mut self, reason: CancelReason) -> CancelDisposition {
        self.machine.cancel(reason)
    }
}

struct SnapshotState {
    table_root: Url,
    log_root: String,
    roots: usize,
    version: Option<u64>,
    evaluation: EvaluationKey,
    limits: TaskLimits,
    files: Vec<FileDescriptor>,
    file_path_capacity: usize,
    listing_path_capacity: usize,
    listing: Vec<FileDescriptor>,
    listing_index: usize,
    continuation: Option<String>,
    discovery_done: bool,
    manifest: Option<Arc<LogIdentityManifest>>,
    segment: Option<LogSegment>,
    segment_bytes: usize,
    plan: Option<AdmittedPlan>,
    evaluating: bool,
    page: Option<EvaluationPage>,
    page_index: usize,
    candidate: Option<PmCandidate>,
    evolution: Option<MetadataEvolution>,
    materialized_bytes: usize,
    host_retained_bytes: usize,
    evaluation_done: bool,
}

impl SnapshotState {
    fn admit_extra(
        &self,
        accounting: &TaskAccounting,
        extra: usize,
    ) -> Result<(), OperationFailure> {
        let current = self
            .retained_bytes()?
            .checked_add(size_of::<TaskMachine<Self>>())
            .ok_or_else(|| exhausted(Resource::TaskStateBytes, &self.limits))?
            .max(accounting.usage(Resource::TaskStateBytes).live());
        let total = current
            .checked_add(extra)
            .ok_or_else(|| exhausted(Resource::TaskStateBytes, &self.limits))?;
        accounting.check(Resource::TaskStateBytes, total)?;
        if self.host_retained_bytes != 0 {
            accounting.check(Resource::MetadataAllocatedBytes, total)?;
        }
        Ok(())
    }
    fn finish_discovery(
        &mut self,
        accounting: &TaskAccounting,
        cpu: CpuSlice,
    ) -> Result<(), OperationFailure> {
        if self.files.is_empty() {
            return Err(engine(crate::Error::MissingVersion));
        }
        if cpu.plan_nodes() < 8 {
            return Err(exhausted(Resource::TurnPlanNodes, &self.limits));
        }
        let producer_work =
            JsonPlanBudget::producer_work(self.files.len(), self.file_path_capacity, &self.limits)
                .map_err(OperationFailure::from)?;
        let manifest_work = super::json_producer_shape::manifest_work(
            self.files.len(),
            self.log_root.len(),
            self.file_path_capacity,
        )
        .ok_or_else(|| exhausted(Resource::WorkUnits, &self.limits))?;
        let work = producer_work
            .checked_add(manifest_work)
            .ok_or_else(|| exhausted(Resource::WorkUnits, &self.limits))?;
        accounting.charge(Resource::WorkUnits, work)?;
        self.admit_extra(
            accounting,
            self.log_root.len() + size_of::<LogIdentityManifest>() + 2 * size_of::<usize>(),
        )?;
        let mut manifest = LogIdentityManifest::try_new(
            self.log_root.clone(),
            std::mem::take(&mut self.files),
            &self.limits,
        )?;
        self.file_path_capacity = 0; // ownership moved into the manifest
        let budget =
            JsonPlanBudget::preflight(&manifest, &self.limits).map_err(OperationFailure::from)?;
        let segment_bytes = manifest.segment_owner_peak(&self.limits)?;
        let simultaneous = manifest
            .retained_bytes()
            .checked_add(segment_bytes)
            .and_then(|n| n.checked_add(budget.backing))
            .ok_or_else(|| exhausted(Resource::TaskStateBytes, &self.limits))?;
        self.admit_extra(accounting, simultaneous)?;
        let segment = manifest.select_log_segment(&self.table_root, self.version, &self.limits)?;
        let manifest = Arc::new(manifest);
        let plan = AdmittedPlan::try_snapshot_json(&segment, manifest.clone(), &self.limits)
            .map_err(OperationFailure::from)?;
        self.segment_bytes = segment_bytes;
        self.manifest = Some(manifest);
        self.segment = Some(segment);
        self.plan = Some(plan);
        self.evaluating = true;
        Ok(())
    }

    /// Admits a JSON-only Metadata that replaces the version-0 schema when the bounded history
    /// proves the change is additive: exactly one base and one winning Metadata action, with the
    /// same partitioning, format provider, configuration and format options, and every base field
    /// kept as an ordered prefix of the winner.
    ///
    /// Equal format options are admitted because normal replay never reads them: the visitor
    /// drops `format.options` and `Metadata::try_new` writes an empty map. Unequal or oversized
    /// options are refused, because their equality cannot be proven within the bound.
    fn admit_json_metadata_evolution(
        &self,
        accounting: &TaskAccounting,
        evidence: Option<MetadataEvolution>,
        winner: &Metadata,
        winner_shape: &super::json_schema_shape::PrimitiveSchemaShape,
    ) -> Result<(), OperationFailure> {
        let outside = || {
            engine(crate::Error::unsupported(
                "metadata evolution is outside JSON operation tasks",
            ))
        };
        let evidence = evidence.ok_or_else(OperationFailure::malformed_response)?;
        // Discovery lists the JSON history from version 0, so two Metadata actions leave no
        // unseen intermediate state. Any other count is refused.
        if evidence.metadata_count != 2 || evidence.base_version != Some(0) {
            return Err(outside());
        }
        let base = evidence
            .base
            .ok_or_else(OperationFailure::malformed_response)?;
        if !evidence.format_options_equal
            || base.partition_columns() != winner.partition_columns()
            || base.format_provider() != winner.format_provider()
            || base.configuration() != winner.configuration()
        {
            return Err(outside());
        }
        let base_shape = super::json_schema_shape::PrimitiveSchemaShape::inspect(
            base.schema_string(),
            &self.limits,
            |scratch| self.admit_extra(accounting, scratch),
        )?;
        let exhausted_metadata = || exhausted(Resource::MetadataAllocatedBytes, &self.limits);
        let materialized = base_shape
            .materialization_bytes(base.schema_string().len())
            .and_then(|base_bytes| {
                winner_shape
                    .materialization_bytes(winner.schema_string().len())?
                    .checked_add(base_bytes)
            })
            .ok_or_else(exhausted_metadata)?;
        check(Resource::MetadataAllocatedBytes, materialized, &self.limits)?;
        self.admit_extra(accounting, materialized)?;
        let work = base_shape
            .fields
            .checked_mul(3)
            .ok_or_else(|| exhausted(Resource::WorkUnits, &self.limits))?;
        accounting.charge(Resource::WorkUnits, work)?;
        let base_schema = base.parse_schema_for_task().map_err(engine)?;
        let winner_schema = winner.parse_schema_for_task().map_err(engine)?;
        // Winner fields must begin with the base fields in order, unchanged. Appended fields must
        // be nullable: version-0 files lack them, and no default is admitted for a NOT NULL field.
        let base_len = base_schema.num_fields();
        if winner_schema.num_fields() < base_len
            || base_schema
                .fields()
                .zip(winner_schema.fields())
                .any(|(base_field, winner_field)| base_field != winner_field)
            || winner_schema
                .fields()
                .skip(base_len)
                .any(|field| !field.is_nullable())
        {
            return Err(outside());
        }
        Ok(())
    }

    fn finish_snapshot(
        &mut self,
        accounting: &TaskAccounting,
    ) -> Result<SnapshotRef, OperationFailure> {
        let candidate = self
            .candidate
            .take()
            .ok_or_else(|| engine(crate::Error::MissingMetadataAndProtocol))?;
        let evolution = self.evolution.take();
        let (metadata_version, metadata) = candidate
            .metadata
            .ok_or_else(|| engine(crate::Error::MissingMetadata))?;
        let (protocol_version, protocol) = candidate
            .protocol
            .ok_or_else(|| engine(crate::Error::MissingProtocol))?;
        let manifest = self
            .manifest
            .as_ref()
            .ok_or_else(OperationFailure::malformed_response)?;
        let has_checkpoint = self
            .segment
            .as_ref()
            .is_some_and(|segment| segment.checkpoint_version.is_some());
        if metadata_version < 0 || metadata_version as u64 > manifest.version() {
            return Err(OperationFailure::malformed_response());
        }
        // A version holds at most one Metadata action (Delta protocol, Delta Log Entries). With the
        // winner at version 0, the bounded count is exact, so any duplicate is malformed. Normal
        // replay breaks such a tie by batch order, which is not a defined choice.
        if metadata_version == 0 && evolution.as_ref().is_some_and(|e| e.metadata_count > 1) {
            return Err(OperationFailure::malformed_response());
        }
        if protocol_version < 0 || protocol_version as u64 > manifest.version() {
            return Err(OperationFailure::malformed_response());
        }
        let facts = ProtocolFacts {
            reader: Some(protocol.min_reader_version()),
            writer: Some(protocol.min_writer_version()),
            has_checkpoint,
            reader_features_empty: protocol.reader_features().is_none_or(<[_]>::is_empty),
            writer_features_empty: protocol.writer_features().is_none_or(<[_]>::is_empty),
            reader_features_allowed: protocol.reader_features().is_some_and(|features| {
                features
                    .iter()
                    .all(|feature| checkpoint_reader_feature(feature.as_ref()))
            }),
            writer_features_allowed: protocol.writer_features().is_some_and(|features| {
                features
                    .iter()
                    .all(|feature| checkpoint_writer_feature(feature.as_ref()))
            }),
        };
        if !protocol_admitted(&facts) {
            return Err(engine(crate::Error::unsupported(
                "table protocol/features are outside JSON operation tasks",
            )));
        }
        if metadata
            .configuration()
            .get("delta.columnMapping.mode")
            .is_some_and(|mode| mode != "none")
        {
            return Err(engine(crate::Error::unsupported(
                "column mapping is outside JSON operation tasks",
            )));
        }
        // Writer 4 admits changeDataFeed without a feature array; refuse it when enabled.
        if metadata
            .configuration()
            .get(ENABLE_CHANGE_DATA_FEED)
            .is_some_and(|enabled| enabled.eq_ignore_ascii_case("true"))
        {
            return Err(engine(crate::Error::unsupported(
                "change data feed is outside JSON operation tasks",
            )));
        }
        // Reject recursive/metadata-bearing schema materializers before entering serde's
        // ordinary Schema decoder. The inspection retains only counters and bounded scratch.
        let shape = super::json_schema_shape::PrimitiveSchemaShape::inspect(
            metadata.schema_string(),
            &self.limits,
            |scratch| self.admit_extra(accounting, scratch),
        )?;
        if !has_checkpoint && metadata_version != 0 {
            self.admit_json_metadata_evolution(accounting, evolution, &metadata, &shape)?;
        }
        if !metadata.partition_columns().is_empty() {
            let initial = shape
                .fields
                .checked_mul(3)
                .ok_or_else(|| exhausted(Resource::WorkUnits, &self.limits))?;
            let partition_work = metadata
                .partition_columns()
                .iter()
                .try_fold(initial, |n, name| {
                    n.checked_add(name.len().checked_mul(8)?.checked_add(6)?)
                })
                .ok_or_else(|| exhausted(Resource::WorkUnits, &self.limits))?;
            accounting.charge(Resource::WorkUnits, partition_work)?;
        }
        let feature_scratch = super::json_schema_shape::vector_peak::<
            crate::table_features::TableFeature,
        >(protocol.reader_features().map_or(0, <[_]>::len))
        .ok_or_else(|| exhausted(Resource::MetadataAllocatedBytes, &self.limits))?;
        let configuration_bytes = shape
            .configuration_bytes(&metadata, self.table_root.as_str().len())
            .and_then(|bytes| bytes.checked_add(feature_scratch))
            .ok_or_else(|| exhausted(Resource::MetadataAllocatedBytes, &self.limits))?;
        check(
            Resource::MetadataAllocatedBytes,
            configuration_bytes,
            &self.limits,
        )?;
        self.admit_extra(accounting, configuration_bytes)?;
        crate::table_features::ensure_table_can_be_read(&protocol).map_err(engine)?;
        let configuration = TableConfiguration::try_new_json_task(
            metadata,
            protocol,
            self.table_root.clone(),
            manifest.version(),
        )
        .map_err(engine)?;
        let logical_schema = configuration.logical_schema();
        for name in configuration.logical_partition_columns() {
            let field = logical_schema
                .field(name)
                .ok_or_else(OperationFailure::malformed_response)?;
            if field.data_type() != &crate::schema::DataType::STRING {
                return Err(engine(crate::Error::unsupported(
                    "only string partition columns are supported by JSON operation tasks",
                )));
            }
        }
        self.materialized_bytes = self
            .materialized_bytes
            .checked_add(configuration_bytes)
            .ok_or_else(|| exhausted(Resource::TaskStateBytes, &self.limits))?;
        for field in logical_schema.fields() {
            if !field.metadata().is_empty()
                || !matches!(field.data_type(), crate::schema::DataType::Primitive(_))
            {
                return Err(engine(crate::Error::unsupported(
                    "JSON operation tasks require plain primitive fields",
                )));
            }
            use crate::schema::PrimitiveType;
            if matches!(
                field.data_type(),
                crate::schema::DataType::Primitive(
                    PrimitiveType::Void
                        | PrimitiveType::IntervalYearMonth
                        | PrimitiveType::IntervalDayTime
                )
            ) {
                return Err(engine(crate::Error::unsupported(
                    "primitive type is outside JSON operation tasks",
                )));
            }
        }
        let output_bytes = self
            .materialized_bytes
            .checked_add(self.segment_bytes)
            .and_then(|n| n.checked_add(manifest.retained_bytes()))
            .ok_or_else(|| exhausted(Resource::OutputBytes, &self.limits))?;
        accounting.charge(Resource::OutputBytes, output_bytes)?;
        let mut snapshot = Snapshot::new_with_crc(
            self.segment
                .take()
                .ok_or_else(OperationFailure::malformed_response)?,
            configuration,
            None,
            self.version.is_none(),
        )
        .map_err(engine)?;
        snapshot.json_task_retained_bytes = output_bytes;
        snapshot.log_identity_manifest = self.manifest.take();
        Ok(Arc::new(snapshot))
    }
}

impl TaskState for SnapshotState {
    type Output = SnapshotRef;
    fn retained_bytes(&self) -> Result<usize, ResourceExhausted> {
        let bytes = [
            self.roots,
            self.files
                .capacity()
                .saturating_mul(size_of::<FileDescriptor>()),
            self.listing
                .capacity()
                .saturating_mul(size_of::<FileDescriptor>()),
            self.file_path_capacity,
            self.listing_path_capacity,
            self.continuation.as_ref().map_or(0, String::capacity),
            self.manifest.as_ref().map_or(0, |m| m.retained_bytes()),
            self.segment_bytes,
            self.plan.as_ref().map_or(0, AdmittedPlan::retained_bytes),
            self.page
                .as_ref()
                .map_or(0, EvaluationPage::accounted_bytes),
            self.materialized_bytes,
            self.host_retained_bytes,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
        .ok_or(ResourceExhausted {
            resource: Resource::TaskStateBytes,
            limit: self.limits.limit(Resource::TaskStateBytes),
            observed: usize::MAX,
        })?;
        Ok(bytes)
    }
    fn advance(
        &mut self,
        cpu: CpuSlice,
        accounting: &TaskAccounting,
    ) -> Result<TaskAction<Self::Output>, OperationFailure> {
        if !self.evaluating {
            let mut processed = 0;
            let mut bytes = 0usize;
            while self.listing_index < self.listing.len() && processed < cpu.records() {
                let file = &mut self.listing[self.listing_index];
                let next_bytes = bytes
                    .checked_add(file.path.len())
                    .ok_or_else(|| exhausted(Resource::TurnInputBytes, &self.limits))?;
                if next_bytes > cpu.bytes() {
                    if processed == 0 {
                        return Err(exhausted(Resource::TurnInputBytes, &self.limits));
                    }
                    break;
                }
                bytes = next_bytes;
                accounting.charge(Resource::Records, 1)?;
                // Borrow the relative suffix and validate a canonical commit name:
                // two prefix comparisons, then 20 digits and the five-byte suffix.
                let work = file
                    .path
                    .len()
                    .checked_mul(2)
                    .and_then(|n| n.checked_add(25 + 1))
                    .ok_or_else(|| exhausted(Resource::WorkUnits, &self.limits))?;
                accounting.charge(Resource::WorkUnits, work)?;
                let relative = file
                    .path
                    .strip_prefix(&self.log_root)
                    .ok_or_else(OperationFailure::malformed_response)?;
                let commit = commit_version(&self.log_root, &file.path);
                if let Some(version) =
                    commit.or_else(|| checkpoint_version(&self.log_root, &file.path))
                {
                    if self.version.is_some_and(|wanted| version > wanted) {
                        self.discovery_done = true;
                        self.listing_index = self.listing.len();
                        break;
                    }
                    if self.files.len() == self.files.capacity() {
                        return Err(exhausted(Resource::LogDescriptors, &self.limits));
                    }
                    accounting.charge(Resource::LogDescriptors, 1)?;
                    accounting.charge(
                        Resource::DescriptorBytes,
                        file.path.capacity() + size_of::<FileDescriptor>(),
                    )?;
                    self.file_path_capacity = self
                        .file_path_capacity
                        .checked_add(file.path.capacity())
                        .ok_or_else(|| exhausted(Resource::TaskStateBytes, &self.limits))?;
                    self.listing_path_capacity = self
                        .listing_path_capacity
                        .checked_sub(file.path.capacity())
                        .ok_or_else(OperationFailure::malformed_response)?;
                    self.files.push(FileDescriptor {
                        path: std::mem::take(&mut file.path),
                        size: file.size,
                        modification_time: file.modification_time,
                        identity: file.identity,
                    });
                    // Checkpoint names sort before a same-version commit. A commit therefore
                    // completes the requested version without dropping its checkpoint parts.
                    if commit.is_some() && self.version == Some(version) {
                        self.discovery_done = true;
                        self.listing_index = self.listing.len();
                        break;
                    }
                } else {
                    // str's two-way substring search is linear (at most two byte
                    // traversals); the two fixed prefix comparisons are separate.
                    let work = relative
                        .len()
                        .checked_mul(2)
                        .and_then(|n| n.checked_add("_sidecars/".len() + "_staged_commits/".len()))
                        .ok_or_else(|| exhausted(Resource::WorkUnits, &self.limits))?;
                    accounting.charge(Resource::WorkUnits, work)?;
                    if relative.contains(".checkpoint.")
                        || relative.starts_with("_sidecars/")
                        || relative.starts_with("_staged_commits/")
                    {
                        return Err(engine(crate::Error::unsupported(
                            "checkpoints and staged commits are outside JSON operation tasks",
                        )));
                    }
                }
                self.listing_index += 1;
                processed += 1;
            }
            if self.listing_index < self.listing.len() {
                return Ok(TaskAction::Yield);
            }
            self.listing = Vec::new();
            self.listing_path_capacity = 0;
            self.listing_index = 0;
            if !self.discovery_done {
                return Ok(TaskAction::Request);
            }
            self.finish_discovery(accounting, cpu)?;
            return Ok(TaskAction::Request);
        }
        if self.evaluation_done {
            return self.finish_snapshot(accounting).map(TaskAction::Complete);
        }
        if let Some(page) = &self.page {
            if self.page_index < page.batches().len() && cpu.records() == 0 {
                return Ok(TaskAction::Yield);
            }
            let mut processed = 0;
            while self.page_index < self.page.as_ref().map_or(0, |page| page.batches().len())
                && processed < cpu.records()
            {
                let batch = self
                    .page
                    .as_ref()
                    .and_then(|page| page.batches().get(self.page_index))
                    .ok_or_else(OperationFailure::malformed_response)?;
                if batch.len() != 0 {
                    if self.candidate.is_some() {
                        return Err(OperationFailure::malformed_response());
                    }
                    if batch.accounted_bytes()? > cpu.bytes() {
                        return Err(exhausted(Resource::TurnInputBytes, &self.limits));
                    }
                    let has_checkpoint = self
                        .segment
                        .as_ref()
                        .is_some_and(|segment| segment.checkpoint_version.is_some());
                    let charge =
                        preflight_pm(batch.as_ref(), &self.limits, has_checkpoint, |bytes| {
                            self.admit_extra(accounting, bytes)
                        })?;
                    accounting.charge(Resource::DecodedBytes, charge)?;
                    accounting.charge(Resource::WorkUnits, batch.accounted_bytes()?)?;
                    self.candidate =
                        Some(task_pm_from_plan_output(batch.as_ref()).map_err(engine)?);
                    // Only the JSON-only plan carries the evolution aggregates.
                    if !has_checkpoint {
                        // The format-option comparison is quadratic in entries and runs inside the
                        // evidence parse, so its bounded cost is charged before that parse.
                        let options_work =
                            task_format_options_work_from_plan_output(batch.as_ref())
                                .map_err(engine)?;
                        accounting.charge(Resource::WorkUnits, options_work)?;
                        self.evolution = Some(
                            task_metadata_evolution_from_plan_output(batch.as_ref())
                                .map_err(engine)?,
                        );
                    }
                    self.materialized_bytes = charge;
                }
                self.page_index += 1;
                processed += 1;
            }
            if self.page_index < self.page.as_ref().map_or(0, |page| page.batches().len()) {
                return Ok(TaskAction::Yield);
            }
            self.page = None;
            self.page_index = 0;
        }
        Ok(TaskAction::Request)
    }
    fn take_request(
        &mut self,
        accounting: &TaskAccounting,
    ) -> Result<TaskRequestV1, OperationFailure> {
        if !self.evaluating {
            self.admit_extra(
                accounting,
                self.log_root.len() + self.continuation.as_ref().map_or(0, String::len),
            )?;
            return Ok(TaskRequestV1::List {
                root: self.log_root.clone(),
                continuation: self.continuation.clone(),
                entries: self.limits.limit(Resource::ListingEntries),
                descriptor_bytes: self.limits.limit(Resource::ListingDescriptorBytes),
                continuation_bytes: self.limits.limit(Resource::ContinuationBytes),
            });
        }
        if let Some(plan) = self.plan.take() {
            Ok(TaskRequestV1::EvaluationStart {
                evaluation: self.evaluation,
                plan,
                limits: task_evaluation_limits(&self.limits)?,
            })
        } else {
            Ok(TaskRequestV1::Evaluation {
                evaluation: self.evaluation,
                limits: task_evaluation_limits(&self.limits)?.page(),
            })
        }
    }
    fn resume(
        &mut self,
        response: TaskResponseV1,
        cpu: CpuSlice,
        accounting: &TaskAccounting,
    ) -> Result<TaskAction<Self::Output>, OperationFailure> {
        match response {
            TaskResponseV1::Listing {
                files,
                continuation,
            } if !self.evaluating => {
                check(Resource::ListingEntries, files.len(), &self.limits)?;
                accounting.charge(Resource::WorkUnits, files.len())?; // capacity fold below
                let bytes = files
                    .capacity()
                    .checked_mul(size_of::<FileDescriptor>())
                    .and_then(|n| {
                        files
                            .iter()
                            .try_fold(n, |used, f| used.checked_add(f.path.capacity()))
                    })
                    .ok_or_else(|| exhausted(Resource::ListingDescriptorBytes, &self.limits))?;
                check(Resource::ListingDescriptorBytes, bytes, &self.limits)?;
                check(
                    Resource::ContinuationBytes,
                    continuation.as_ref().map_or(0, String::capacity),
                    &self.limits,
                )?;
                self.admit_extra(
                    accounting,
                    bytes + continuation.as_ref().map_or(0, String::capacity),
                )?;
                let mut previous = self.continuation.as_deref();
                for file in &files {
                    let work = file
                        .path
                        .len()
                        .checked_mul(2)
                        .and_then(|n| n.checked_add(1))
                        .ok_or_else(|| exhausted(Resource::WorkUnits, &self.limits))?;
                    // Prefix and predecessor comparison.
                    accounting.charge(Resource::WorkUnits, work)?;
                    if !file.path.starts_with(&self.log_root)
                        || previous.is_some_and(|p| p >= file.path.as_str())
                    {
                        return Err(OperationFailure::malformed_response());
                    }
                    previous = Some(&file.path);
                }
                let expected = (files.len() == self.limits.limit(Resource::ListingEntries))
                    .then(|| files.last().map(|f| f.path.as_str()))
                    .flatten();
                accounting.charge(
                    Resource::WorkUnits,
                    continuation.as_ref().map_or(0, String::len),
                )?;
                if continuation.as_deref() != expected {
                    return Err(OperationFailure::malformed_response());
                }
                self.discovery_done = continuation.is_none();
                self.continuation = continuation;
                self.listing_path_capacity = bytes - files.capacity() * size_of::<FileDescriptor>();
                self.listing = files;
            }
            TaskResponseV1::Evaluation { evaluation, page }
                if self.evaluating && evaluation == self.evaluation =>
            {
                accounting.charge(Resource::EvaluationPages, 1)?;
                if let Some(page) = page {
                    check(
                        Resource::EvaluationPageBatches,
                        page.batches().len(),
                        &self.limits,
                    )?;
                    check(Resource::EvaluationPageRows, page.num_rows(), &self.limits)?;
                    check(
                        Resource::EvaluationPageBytes,
                        page.accounted_bytes(),
                        &self.limits,
                    )?;
                    accounting.charge(Resource::EvaluationBatches, page.batches().len())?;
                    accounting.charge(Resource::EvaluationRows, page.num_rows())?;
                    accounting.charge(Resource::EvaluationBytes, page.accounted_bytes())?;
                    if page.num_rows() > 1 {
                        return Err(OperationFailure::malformed_response());
                    }
                    self.host_retained_bytes = self.host_retained_bytes.max(
                        page.batches()
                            .iter()
                            .map(|batch| batch.host_retained_bytes())
                            .max()
                            .unwrap_or(0),
                    );
                    self.admit_extra(accounting, page.accounted_bytes())?;
                    self.page = Some(page);
                } else {
                    self.evaluation_done = true;
                }
            }
            _ => return Err(OperationFailure::malformed_response()),
        }
        self.advance(cpu, accounting)
    }
}

pub(super) fn task_evaluation_limits(
    limits: &TaskLimits,
) -> Result<EvaluationLimits, OperationFailure> {
    let page = EvaluationPageLimits::new(
        limits.limit(Resource::EvaluationPageBatches),
        limits.limit(Resource::EvaluationPageRows),
        limits.limit(Resource::EvaluationPageBytes),
    )
    .map_err(|e| engine(crate::Error::generic_err(e)))?;
    Ok(EvaluationLimits::new(
        page,
        limits.limit(Resource::EvaluationPages),
        limits.limit(Resource::EvaluationBatches),
        limits.limit(Resource::EvaluationRows),
        limits.limit(Resource::EvaluationBytes),
    ))
}
#[cfg(test)]
pub(super) mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use rstest::rstest;

    use super::*;
    use crate::engine_data::{GetData, RowVisitor};
    use crate::expressions::{ArrayData, ColumnName};
    use crate::schema::SchemaRef;

    pub(crate) struct Batch {
        pub schema: String,
        pub bytes: usize,
        pub drops: Arc<AtomicUsize>,
        pub visits: Arc<AtomicUsize>,
    }
    impl Drop for Batch {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }
    impl<'a> GetData<'a> for Batch {
        fn get_str(&'a self, _: usize, _: &str) -> crate::DeltaResult<Option<&'a str>> {
            Ok(Some(&self.schema))
        }
    }
    impl crate::EngineData for Batch {
        fn len(&self) -> usize {
            1
        }
        fn visit_rows(
            &self,
            columns: &[ColumnName],
            visitor: &mut dyn RowVisitor,
        ) -> crate::DeltaResult<()> {
            match self.visits.fetch_add(1, Ordering::SeqCst) {
                0 => {
                    assert_eq!(columns.len(), 4, "borrowed protocol preflight expected");
                    visitor.visit(1, &[&(), &(), &(), &()])
                }
                1 => {
                    assert_eq!(columns.len(), 9, "borrowed metadata preflight expected");
                    visitor.visit(1, &[self, &(), &(), &(), &(), self, &(), &(), &()])
                }
                _ => panic!("owned action materialization must not run after rejected preflight"),
            }
        }
        fn append_columns(
            &self,
            _: SchemaRef,
            _: Vec<ArrayData>,
        ) -> crate::DeltaResult<Box<dyn crate::EngineData>> {
            Err(crate::Error::unsupported("test append"))
        }
        fn apply_selection_vector(
            self: Box<Self>,
            _: Vec<bool>,
        ) -> crate::DeltaResult<Box<dyn crate::EngineData>> {
            Ok(self)
        }
        fn has_field(&self, _: &ColumnName) -> bool {
            true
        }
    }
    impl AccountedEngineData for Batch {
        fn accounted_bytes(&self) -> Result<usize, ResourceExhausted> {
            Ok(self.bytes)
        }
    }
    #[test]
    #[cfg(feature = "adaptive-metadata-in-dev")]
    fn adaptive_metadata_build_rejects_json_snapshot_task() {
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let failure = SnapshotLoadTask::try_new(
            id,
            evaluation,
            &Url::parse("memory:///table/").unwrap(),
            None,
            TaskLimits::qualification(),
        )
        .err()
        .unwrap();
        assert_eq!(failure.kind(), FailureKind::Engine);
        assert!(failure
            .into_error()
            .to_string()
            .contains("adaptive metadata is outside JSON operation tasks"));
    }

    #[test]
    #[cfg(not(feature = "adaptive-metadata-in-dev"))]
    fn exact_version_does_not_consume_one_descriptor_per_prior_version() {
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let limits = TaskLimits::qualification().with_limit(Resource::LogDescriptors, 3);
        let task = SnapshotLoadTask::try_new(
            id,
            evaluation,
            &Url::parse("memory:///table/").unwrap(),
            Some(7),
            limits,
        );
        assert!(
            task.is_ok(),
            "requesting version 7 must not reserve eight log descriptors"
        );
    }

    #[test]
    #[cfg(not(feature = "adaptive-metadata-in-dev"))]
    fn checkpoint_and_tail_reach_evaluation_without_earlier_commits() {
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let root = Url::parse("memory:///table/").unwrap();
        let mut task =
            SnapshotLoadTask::try_new(id, evaluation, &root, Some(6), TaskLimits::qualification())
                .unwrap();
        let TaskStep::Execute(request) = task.start(cpu()).unwrap() else {
            panic!("expected log listing");
        };
        let log_root = root.join("_delta_log/").unwrap();
        let files = [
            "00000000000000000005.checkpoint.parquet",
            "00000000000000000006.json",
            "00000000000000000007.json",
        ]
        .into_iter()
        .map(|name| FileDescriptor {
            path: log_root.join(name).unwrap().to_string(),
            size: 1,
            modification_time: 0,
            identity: ObjectIdentity::new([1; 32]),
        })
        .collect();
        let step = task
            .resume(
                request.key,
                Ok(TaskResponseV1::Listing {
                    files,
                    continuation: None,
                }),
                cpu(),
            )
            .unwrap();
        match step {
            TaskStep::Execute(_) => {}
            TaskStep::Failed(error) => panic!("checkpoint discovery failed: {error:?}"),
            _ => panic!("checkpoint 5 and commit 6 must enter evaluation for exact version 6"),
        }
    }

    #[rstest]
    #[case::latest_missing_zero(None, &[1], FailureKind::Engine)]
    #[case::exact_missing_zero(Some(1), &[1], FailureKind::Engine)]
    #[case::latest_internal_gap(None, &[0, 2], FailureKind::Engine)]
    #[case::exact_internal_gap(Some(2), &[0, 2], FailureKind::Engine)]
    #[case::duplicate(None, &[0, 0], FailureKind::MalformedResponse)]
    #[case::out_of_order(None, &[1, 0], FailureKind::MalformedResponse)]
    #[case::out_of_range(None, &[i64::MAX as u64 + 1], FailureKind::MalformedResponse)]
    #[cfg(not(feature = "adaptive-metadata-in-dev"))]
    fn json_history_errors_remain_typed(
        #[case] version: Option<u64>,
        #[case] commits: &[u64],
        #[case] expected: FailureKind,
    ) {
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let root = Url::parse("memory:///table/").unwrap();
        let mut task =
            SnapshotLoadTask::try_new(id, evaluation, &root, version, TaskLimits::qualification())
                .unwrap();
        let TaskStep::Execute(request) = task.start(cpu()).unwrap() else {
            panic!("expected log listing");
        };
        let log_root = root.join("_delta_log/").unwrap();
        let files = commits
            .iter()
            .map(|version| FileDescriptor {
                path: log_root
                    .join(&format!("{version:020}.json"))
                    .unwrap()
                    .to_string(),
                size: 1,
                modification_time: 0,
                identity: ObjectIdentity::new([1; 32]),
            })
            .collect();
        let step = task
            .resume(
                request.key,
                Ok(TaskResponseV1::Listing {
                    files,
                    continuation: None,
                }),
                cpu(),
            )
            .unwrap();
        let TaskStep::Failed(failure) = step else {
            panic!("invalid JSON history must fail before evaluation");
        };
        assert_eq!(failure.kind(), expected);
        if expected == FailureKind::Engine {
            assert!(matches!(failure.into_error(), crate::Error::MissingVersion));
        }
    }

    const PROTOCOL_REFUSAL: &str = "table protocol/features are outside JSON operation tasks";
    const PAST_ADMISSION_GATES: &str = "Generic error: malformed task response";
    const PLAIN_SCHEMA: &str =
        r#"{"type":"struct","fields":[{"name":"id","type":"long","nullable":true,"metadata":{}}]}"#;
    const GENERATED_SCHEMA: &str = r#"{"type":"struct","fields":[{"name":"id","type":"long","nullable":true,"metadata":{"delta.generationExpression":"id + 1"}}]}"#;
    const IDENTITY_SCHEMA: &str = r#"{"type":"struct","fields":[{"name":"id","type":"long","nullable":true,"metadata":{"delta.identity.start":1}}]}"#;

    fn feature_names(names: Option<&[&str]>) -> Option<Vec<crate::table_features::TableFeature>> {
        names.map(|names| {
            names
                .iter()
                .map(|name| crate::table_features::TableFeature::from(name.to_string()))
                .collect()
        })
    }

    /// Runs the snapshot finish gate on a version-0 table and returns the refusal message.
    fn finish_snapshot_refusal(
        reader: i32,
        writer: i32,
        reader_features: Option<&[&str]>,
        writer_features: Option<&[&str]>,
        schema: &str,
        configuration: &[(&str, &str)],
    ) -> Option<String> {
        let limits = TaskLimits::qualification();
        let accounting = TaskAccounting::new(limits);
        let files = vec![FileDescriptor {
            path: "memory:///table/_delta_log/00000000000000000000.json".to_string(),
            size: 1,
            modification_time: 0,
            identity: ObjectIdentity::new([1; 32]),
        }];
        let manifest = crate::tasks::log_manifest::LogIdentityManifest::try_new(
            "memory:///table/_delta_log/".to_string(),
            files,
            &limits,
        )
        .unwrap();
        let protocol = crate::actions::Protocol::new_unchecked(
            reader,
            writer,
            feature_names(reader_features),
            feature_names(writer_features),
        );
        let metadata = crate::actions::Metadata::new_unchecked(
            "table-id",
            None,
            None,
            crate::actions::Format {
                provider: "parquet".to_string(),
                options: Default::default(),
            },
            schema,
            Vec::new(),
            None,
            configuration
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
        );
        let mut snapshot_state = state(limits, EvaluationKey::allocate(1).unwrap());
        snapshot_state.manifest = Some(Arc::new(manifest));
        snapshot_state.candidate = Some(PmCandidate {
            protocol: Some((0, protocol)),
            metadata: Some((0, metadata)),
        });
        snapshot_state
            .finish_snapshot(&accounting)
            .err()
            .map(|failure| failure.into_error().to_string())
    }

    #[rstest]
    #[case::legacy_writer_1(1, 1, None, None, &[], None)]
    #[case::legacy_writer_2(1, 2, None, None, &[], None)]
    #[case::legacy_writer_4_plain(1, 4, None, None, &[], None)]
    #[case::legacy_writer_4_cdf_disabled(1, 4, None, None, &[("delta.enableChangeDataFeed", "false")], None)]
    #[case::legacy_writer_4_empty_arrays(1, 4, Some(&[][..]), Some(&[][..]), &[], None)]
    #[case::legacy_writer_5_column_mapping_none(1, 5, None, None, &[("delta.columnMapping.mode", "none")], None)]
    #[case::legacy_writer_6_plain(1, 6, None, None, &[], None)]
    #[case::writer_3_checkconstraints_refused(1, 3, None, None, &[], Some(PROTOCOL_REFUSAL))]
    #[case::writer_7_without_arrays_refused(1, 7, None, None, &[], Some(PROTOCOL_REFUSAL))]
    #[case::reader_2_refused(2, 5, None, None, &[], Some(PROTOCOL_REFUSAL))]
    #[case::writer_4_with_change_data_feed_feature_refused(1, 4, None, Some(&["changeDataFeed"][..]), &[], Some(PROTOCOL_REFUSAL))]
    #[case::writer_5_with_unknown_feature_refused(1, 5, None, Some(&["unknownFeature"][..]), &[], Some(PROTOCOL_REFUSAL))]
    #[case::deletion_vectors_without_checkpoint_refused(3, 7, Some(&["deletionVectors"][..]), Some(&["deletionVectors"][..]), &[], Some(PROTOCOL_REFUSAL))]
    fn snapshot_gate_admits_legacy_writers_and_refuses_other_protocols(
        #[case] reader: i32,
        #[case] writer: i32,
        #[case] reader_features: Option<&'static [&'static str]>,
        #[case] writer_features: Option<&'static [&'static str]>,
        #[case] configuration: &'static [(&'static str, &'static str)],
        #[case] refusal: Option<&'static str>,
    ) {
        let outcome = finish_snapshot_refusal(
            reader,
            writer,
            reader_features,
            writer_features,
            PLAIN_SCHEMA,
            configuration,
        );
        match refusal {
            // The harness attaches no log segment, so an admitted table stops at the final
            // segment take in `finish_snapshot`, after every protocol and metadata gate.
            None => assert_eq!(
                outcome.as_deref(),
                Some(PAST_ADMISSION_GATES),
                "expected admission"
            ),
            Some(needle) => {
                let message = outcome.unwrap_or_else(|| panic!("expected refusal: {needle}"));
                assert!(message.contains(needle), "{message}");
            }
        }
    }

    #[rstest]
    #[case::change_data_feed_enabled(4, &[("delta.enableChangeDataFeed", "true")], PLAIN_SCHEMA, "change data feed is outside JSON operation tasks")]
    #[case::change_data_feed_enabled_uppercase(4, &[("delta.enableChangeDataFeed", "TRUE")], PLAIN_SCHEMA, "change data feed is outside JSON operation tasks")]
    #[case::generated_column(4, &[], GENERATED_SCHEMA, "JSON operation tasks require primitive fields with empty metadata")]
    #[case::identity_column(6, &[], IDENTITY_SCHEMA, "JSON operation tasks require primitive fields with empty metadata")]
    #[case::column_mapping_name_mode(5, &[("delta.columnMapping.mode", "name")], PLAIN_SCHEMA, "column mapping is outside JSON operation tasks")]
    fn snapshot_gate_refuses_features_implied_by_admitted_writers(
        #[case] writer: i32,
        #[case] configuration: &'static [(&'static str, &'static str)],
        #[case] schema: &'static str,
        #[case] needle: &'static str,
    ) {
        let message = finish_snapshot_refusal(1, writer, None, None, schema, configuration)
            .unwrap_or_else(|| panic!("expected refusal: {needle}"));
        assert!(message.contains(needle), "{message}");
    }

    fn state(limits: TaskLimits, evaluation: EvaluationKey) -> SnapshotState {
        SnapshotState {
            table_root: Url::parse("memory:///table/").unwrap(),
            log_root: String::new(),
            roots: 1024,
            version: None,
            evaluation,
            limits,
            files: Vec::new(),
            file_path_capacity: 0,
            listing_path_capacity: 0,
            listing: Vec::new(),
            listing_index: 0,
            continuation: None,
            discovery_done: true,
            manifest: None,
            segment: None,
            segment_bytes: 0,
            plan: None,
            evaluating: true,
            page: None,
            page_index: 0,
            candidate: None,
            evolution: None,
            materialized_bytes: 0,
            host_retained_bytes: 0,
            evaluation_done: false,
        }
    }
    fn cpu() -> CpuSlice {
        CpuSlice::new(1024, 1 << 20, 256).unwrap()
    }
    fn assert_resource(failure: &OperationFailure, resource: Resource) {
        assert!(
            matches!(failure.kind(), FailureKind::ResourceExhausted(e) if e.resource == resource),
            "{failure:?}"
        );
    }
    #[test]
    #[cfg(not(feature = "adaptive-metadata-in-dev"))]
    fn listing_path_validation_is_prepaid_at_exact_and_one_less_work() {
        let path = "memory:///table/_delta_log/00000000000000000000.json";
        let required = 1 + 1 + 2 * path.len(); // capacity fold, validation visit, two comparisons
        for available in [required - 1, required] {
            let limits = TaskLimits::qualification()
                .with_limit(Resource::ListingEntries, 2)
                .with_limit(Resource::WorkUnits, available);
            let id = TaskId::allocate().unwrap();
            let evaluation = EvaluationKey::allocate(id.get()).unwrap();
            let mut task = SnapshotLoadTask::try_new(
                id,
                evaluation,
                &Url::parse("memory:///table/").unwrap(),
                None,
                limits,
            )
            .unwrap();
            let TaskStep::Execute(request) = task.start(cpu()).unwrap() else {
                panic!("listing")
            };
            // One byte prevents advance from entering filename interpretation.
            let turn = CpuSlice::new(1, 1, 256).unwrap();
            let step = task
                .resume(
                    request.key,
                    Ok(TaskResponseV1::Listing {
                        files: vec![FileDescriptor {
                            path: path.into(),
                            size: 1,
                            modification_time: 0,
                            identity: ObjectIdentity::new([1; 32]),
                        }],
                        continuation: None,
                    }),
                    turn,
                )
                .unwrap();
            let TaskStep::Failed(error) = step else {
                panic!("bounded turn must refuse")
            };
            assert_resource(
                &error,
                if available == required {
                    Resource::TurnInputBytes
                } else {
                    Resource::WorkUnits
                },
            );
            assert_eq!(task.accounting().usage(Resource::Records).consumed(), 0);
            assert_eq!(
                task.accounting().usage(Resource::WorkUnits).consumed(),
                if available == required { required } else { 1 }
            );
        }
    }

    #[test]
    fn cached_path_capacities_follow_sliced_listing_cutoff_transfer_and_cancel() {
        let root = "memory:///table/_delta_log/";
        let limits = TaskLimits::qualification().with_limit(Resource::ListingEntries, 4);
        for cancel_after_partial in [true, false] {
            let id = TaskId::allocate().unwrap();
            let evaluation = EvaluationKey::allocate(id.get()).unwrap();
            let mut state = state(limits, evaluation);
            state.log_root = root.into();
            state.files = Vec::with_capacity(3);
            state.version = Some(1);
            state.evaluating = false;
            state.discovery_done = false;
            let listing: Vec<_> = (0..3)
                .map(|version| {
                    let mut path = format!("{root}{version:020}.json");
                    // Deliberately unequal spare capacities detect length-based
                    // accounting and subtraction of the wrong moved owner.
                    path.reserve(31 + version * 17);
                    FileDescriptor {
                        path,
                        size: 1,
                        modification_time: 0,
                        identity: ObjectIdentity::new([version as u8; 32]),
                    }
                })
                .collect();
            let capacities: Vec<_> = listing.iter().map(|f| f.path.capacity()).collect();
            let accounting = TaskAccounting::new(limits);
            let slice = CpuSlice::new(1, 1 << 20, 256).unwrap();
            assert!(matches!(
                state
                    .resume(
                        TaskResponseV1::Listing {
                            files: listing,
                            continuation: None
                        },
                        slice,
                        &accounting,
                    )
                    .unwrap(),
                TaskAction::Yield
            ));
            // The real accepted response has moved exactly one owner this turn.
            assert_eq!(state.files.len(), 1);
            assert_eq!(state.listing_index, 1);
            assert_eq!(state.file_path_capacity, capacities[0]);
            assert_eq!(state.listing_path_capacity, capacities[1] + capacities[2]);
            assert_eq!(
                state.file_path_capacity,
                state.files.iter().map(|f| f.path.capacity()).sum::<usize>()
            );
            assert_eq!(
                state.listing_path_capacity,
                state
                    .listing
                    .iter()
                    .map(|f| f.path.capacity())
                    .sum::<usize>()
            );
            if !cancel_after_partial {
                assert!(matches!(
                    state.advance(slice, &accounting).unwrap(),
                    TaskAction::Request
                ));
                // Version1 ends discovery: version2 is discarded, and accepted
                // version0/1 path owners transfer intact into the manifest.
                assert!(state.files.is_empty());
                assert!(state.listing.is_empty());
                assert_eq!(
                    state.file_path_capacity,
                    state.files.iter().map(|f| f.path.capacity()).sum::<usize>()
                );
                assert_eq!(
                    state.listing_path_capacity,
                    state
                        .listing
                        .iter()
                        .map(|f| f.path.capacity())
                        .sum::<usize>()
                );
                let files = state.manifest.as_ref().unwrap().files();
                assert_eq!(files.len(), 2);
                assert_eq!(
                    files.iter().map(|f| f.path.capacity()).sum::<usize>(),
                    capacities[0] + capacities[1]
                );
            }
            // Cancellation releases either partially moved listing state or
            // transferred manifest state through the actual machine lifecycle.
            let manifest = state.manifest.as_ref().map(Arc::downgrade);
            let mut machine = TaskMachine::new(id, state, limits).unwrap();
            let fixed = size_of::<TaskMachine<SnapshotState>>();
            assert!(machine.accounting().usage(Resource::TaskStateBytes).live() > fixed);
            assert!(matches!(
                machine.cancel(CancelReason::Caller),
                CancelDisposition::Cancelled(None)
            ));
            // The still-owned machine itself remains accounted after semantic
            // cleanup; no dynamic path or manifest owner may remain live.
            assert_eq!(
                machine.accounting().usage(Resource::TaskStateBytes).live(),
                fixed
            );
            assert!(
                machine
                    .accounting()
                    .usage(Resource::TaskStateBytes)
                    .peak_live()
                    > fixed
            );
            if let Some(manifest) = manifest {
                assert!(manifest.upgrade().is_none());
            }
        }
    }

    #[test]
    fn manifest_and_producer_work_is_prepaid_before_ownership_transfer() {
        let root = "memory:///table/_delta_log/";
        let profile = TaskLimits::qualification();
        for one_less in [true, false] {
            let id = TaskId::allocate().unwrap();
            let evaluation = EvaluationKey::allocate(id.get()).unwrap();
            let mut state = state(profile, evaluation);
            state.log_root = root.into();
            state.files = (0..64)
                .map(|version| FileDescriptor {
                    path: format!("{root}{version:020}.json"),
                    size: 1,
                    modification_time: 0,
                    identity: ObjectIdentity::new([version as u8; 32]),
                })
                .collect();
            state.file_path_capacity = state.files.iter().map(|f| f.path.capacity()).sum();
            let required = JsonPlanBudget::producer_work(64, state.file_path_capacity, &profile)
                .unwrap()
                + super::super::json_producer_shape::manifest_work(
                    64,
                    root.len(),
                    state.file_path_capacity,
                )
                .unwrap();
            let available = required - usize::from(one_less);
            let limits = profile.with_limit(Resource::WorkUnits, available);
            state.limits = limits;
            let accounting = TaskAccounting::new(limits);
            let result = state.finish_discovery(&accounting, cpu());
            if one_less {
                assert_resource(&result.unwrap_err(), Resource::WorkUnits);
                assert_eq!(
                    state.files.len(),
                    64,
                    "manifest must not take owners before admission"
                );
                assert!(state.manifest.is_none());
                assert!(state.plan.is_none());
                assert_eq!(accounting.usage(Resource::WorkUnits).consumed(), 0);
            } else {
                result.unwrap();
                assert!(state.files.is_empty());
                assert_eq!(state.file_path_capacity, 0);
                assert_eq!(state.manifest.as_ref().unwrap().files().len(), 64);
                assert!(state.plan.is_some());
                assert_eq!(accounting.usage(Resource::WorkUnits).consumed(), required);
            }
        }
    }

    #[test]
    #[cfg(not(feature = "adaptive-metadata-in-dev"))]
    fn json_task_root_owners_cover_canonical_join_and_boundary() {
        for input in [
            "memory:///table",
            "https://example.com/t%20able/",
            "file:///C:/table",
            "https://xn--bcher-kva.example/table",
        ] {
            let root = Url::parse(input).unwrap();
            let id = TaskId::allocate().unwrap();
            let evaluation = EvaluationKey::allocate(id.get()).unwrap();
            let limits = TaskLimits::qualification().with_limit(Resource::LogDescriptors, 1);
            let required = root_owner_peak(root.as_str().len()).unwrap()
                + size_of::<FileDescriptor>()
                + size_of::<SnapshotLoadTask>()
                + size_of::<SnapshotState>();
            let failure = SnapshotLoadTask::try_new(
                id,
                evaluation,
                &root,
                None,
                limits.with_limit(Resource::TaskStateBytes, required - 1),
            )
            .err()
            .unwrap();
            assert_resource(&failure, Resource::TaskStateBytes);
            let id = TaskId::allocate().unwrap();
            let evaluation = EvaluationKey::allocate(id.get()).unwrap();
            let task = SnapshotLoadTask::try_new(
                id,
                evaluation,
                &root,
                None,
                limits.with_limit(Resource::TaskStateBytes, required),
            )
            .unwrap();
            drop(task);
            let id = TaskId::allocate().unwrap();
            let evaluation = EvaluationKey::allocate(id.get()).unwrap();
            let mut task = SnapshotLoadTask::try_new(id, evaluation, &root, None, limits).unwrap();
            let TaskStep::Execute(request) = task.start(cpu()).unwrap() else {
                panic!("listing expected")
            };
            let TaskRequestV1::List { root: actual, .. } = request.operation else {
                panic!("listing expected")
            };
            let mut expected = root.clone();
            if !expected.path().ends_with('/') {
                expected.path_segments_mut().unwrap().push("");
            }
            assert_eq!(actual, expected.join("_delta_log/").unwrap().as_str());
            task.cancel(CancelReason::Caller);
        }
        assert_eq!(root_owner_peak(usize::MAX), None);
    }
    #[test]
    #[cfg(not(feature = "adaptive-metadata-in-dev"))]
    fn json_task_plan_and_constructor_exhaustion_preserve_category_and_cleanup() {
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let root = Url::parse("memory:///table/").unwrap();
        let failure = SnapshotLoadTask::try_new(
            id,
            evaluation,
            &root,
            None,
            TaskLimits::qualification().with_limit(Resource::TaskStateBytes, 1),
        )
        .err()
        .unwrap();
        assert_resource(&failure, Resource::TaskStateBytes);
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let mut task = SnapshotLoadTask::try_new(
            id,
            evaluation,
            &root,
            None,
            TaskLimits::qualification().with_limit(Resource::PlanNodes, 1),
        )
        .unwrap();
        let TaskStep::Execute(request) = task.start(cpu()).unwrap() else {
            panic!("listing expected")
        };
        let files = vec![FileDescriptor {
            path: "memory:///table/_delta_log/00000000000000000000.json".into(),
            size: 1,
            modification_time: 0,
            identity: ObjectIdentity::new([1; 32]),
        }];
        let TaskStep::Failed(failure) = task
            .resume(
                request.key,
                Ok(TaskResponseV1::Listing {
                    files,
                    continuation: None,
                }),
                cpu(),
            )
            .unwrap()
        else {
            panic!("failure expected")
        };
        assert_resource(&failure, Resource::PlanNodes);
        assert_eq!(
            task.accounting().usage(Resource::TaskStateBytes).live(),
            size_of::<TaskMachine<SnapshotState>>()
        );
        assert_eq!(
            task.progress(cpu()).err(),
            Some(TaskProtocolError::Terminal)
        );
    }
    #[test]
    fn json_task_schema_preflight_categories_survive_visitor_and_cleanup() {
        for resource in [
            Resource::SchemaDepth,
            Resource::SchemaNodes,
            Resource::PartialJsonBytes,
        ] {
            let limits = TaskLimits::qualification().with_limit(resource, 1);
            rejected_page(
                limits,
                "{\"type\":\"struct\",\"fields\":[]}",
                1024,
                Some(resource),
            );
        }
        rejected_page(TaskLimits::qualification(), "{\"unclosed\":", 1024, None);
    }
    #[test]
    fn json_task_incoming_page_and_materialization_must_fit_simultaneously() {
        let bytes = 100_000;
        let materialization = super::super::json_visitor_allocation::pm_evolution_fixed_peak()
            .unwrap()
            + 2 * "{}".len();
        let base = 1024 + size_of::<TaskMachine<SnapshotState>>();
        let page = bytes + size_of::<Box<dyn AccountedEngineData>>();
        let limit = base + materialization + page - 1;
        assert!(base + page < limit && base + materialization < limit);
        rejected_page(
            TaskLimits::qualification().with_limit(Resource::TaskStateBytes, limit),
            "{}",
            bytes,
            Some(Resource::TaskStateBytes),
        );
    }
    #[test]
    fn json_host_and_kernel_fixed_preflight_compose_at_exact_boundary() {
        struct EmptyPage {
            visits: Arc<AtomicUsize>,
        }
        impl crate::EngineData for EmptyPage {
            fn len(&self) -> usize {
                0
            }
            fn visit_rows(
                &self,
                columns: &[ColumnName],
                visitor: &mut dyn RowVisitor,
            ) -> crate::DeltaResult<()> {
                self.visits.fetch_add(1, Ordering::SeqCst);
                match columns.len() {
                    4 => visitor.visit(0, &[&() as &dyn GetData<'_>; 4]),
                    9 => visitor.visit(0, &[&() as &dyn GetData<'_>; 9]),
                    _ => unreachable!(),
                }
            }
            fn append_columns(
                &self,
                _: SchemaRef,
                _: Vec<ArrayData>,
            ) -> crate::DeltaResult<Box<dyn crate::EngineData>> {
                unreachable!()
            }
            fn apply_selection_vector(
                self: Box<Self>,
                _: Vec<bool>,
            ) -> crate::DeltaResult<Box<dyn crate::EngineData>> {
                unreachable!()
            }
            fn has_field(&self, _: &ColumnName) -> bool {
                true
            }
        }
        impl AccountedEngineData for EmptyPage {
            fn accounted_bytes(&self) -> Result<usize, ResourceExhausted> {
                Ok(0)
            }
        }
        let fixed = super::super::json_visitor_allocation::pm_evolution_fixed_peak().unwrap();
        let host = fixed * 2;
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let mut state = state(TaskLimits::qualification(), evaluation);
        state.host_retained_bytes = host;
        let kernel =
            state.retained_bytes().unwrap() - host + size_of::<TaskMachine<SnapshotState>>();
        let exact = kernel + host + fixed;
        assert!(kernel + fixed < exact - 1 && host < exact - 1);
        for resource in [Resource::TaskStateBytes, Resource::MetadataAllocatedBytes] {
            for (limit, expected) in [(exact, true), (exact - 1, false)] {
                state.limits = TaskLimits::qualification().with_limit(resource, limit);
                let accounting = TaskAccounting::new(state.limits);
                let visits = Arc::new(AtomicUsize::new(0));
                // Even an empty batch runs the protocol, winning-metadata and base-metadata
                // visitors. No dynamic action strings need materialization.
                let batch = EmptyPage {
                    visits: visits.clone(),
                };
                let first = preflight_pm(&batch, &state.limits, false, |bytes| {
                    state.admit_extra(&accounting, bytes)
                });
                assert_eq!(first.is_ok(), expected);
                if !expected {
                    assert_resource(&first.unwrap_err(), resource);
                    assert_eq!(visits.load(Ordering::SeqCst), 0);
                }
                if expected {
                    assert_eq!(visits.load(Ordering::SeqCst), 3);
                }
                drop(batch);
            }
        }
    }
    const EVOLUTION_REFUSAL: &str = "metadata evolution is outside JSON operation tasks";
    const MALFORMED_RESPONSE: &str = "Generic error: malformed task response";

    fn typed_schema(fields: &[(&str, &str)]) -> String {
        let fields: Vec<_> = fields
            .iter()
            .map(|(name, kind)| {
                serde_json::json!({"name": name, "type": kind, "nullable": true, "metadata": {}})
            })
            .collect();
        serde_json::json!({"type": "struct", "fields": fields}).to_string()
    }

    fn commit_file(version: u64) -> FileDescriptor {
        FileDescriptor {
            path: format!("memory:///table/_delta_log/{version:020}.json"),
            size: 1,
            modification_time: 0,
            identity: ObjectIdentity::new([version as u8 + 1; 32]),
        }
    }

    fn metadata_with(
        schema: &str,
        partitions: &[&str],
        configuration: &[(&str, &str)],
    ) -> Metadata {
        Metadata::new_unchecked(
            "table-id",
            None,
            None,
            crate::actions::Format {
                provider: "parquet".to_string(),
                options: Default::default(),
            },
            schema,
            partitions.iter().map(|name| name.to_string()).collect(),
            None,
            configuration
                .iter()
                .map(|(key, value)| (key.to_string(), value.to_string()))
                .collect(),
        )
    }

    /// Runs the finish gate on a JSON-only history listed through `listed_through` with the
    /// winning Metadata at `winner_version`. Returns the refusal, or the post-gate sentinel.
    fn evolution_outcome(
        listed_through: u64,
        winner_version: i64,
        winner: Metadata,
        evidence: Option<MetadataEvolution>,
    ) -> Option<String> {
        let limits = TaskLimits::qualification();
        let accounting = TaskAccounting::new(limits);
        let files: Vec<_> = (0..=listed_through).map(commit_file).collect();
        let manifest = crate::tasks::log_manifest::LogIdentityManifest::try_new(
            "memory:///table/_delta_log/".to_string(),
            files,
            &limits,
        )
        .unwrap();
        let protocol = crate::actions::Protocol::new_unchecked(1, 2, None, None);
        let mut snapshot_state = state(limits, EvaluationKey::allocate(1).unwrap());
        snapshot_state.manifest = Some(Arc::new(manifest));
        snapshot_state.evolution = evidence;
        snapshot_state.candidate = Some(PmCandidate {
            protocol: Some((0, protocol)),
            metadata: Some((winner_version, winner)),
        });
        snapshot_state
            .finish_snapshot(&accounting)
            .err()
            .map(|failure| failure.into_error().to_string())
    }

    #[rstest]
    #[case::exact_version_zero_metadata(
        0, 0, typed_schema(&[("id", "long")]),
        1, Some(0), typed_schema(&[("id", "long")]), None
    )]
    #[case::additive_winner_admitted(
        1, 1, typed_schema(&[("id", "long"), ("added", "long")]),
        2, Some(0), typed_schema(&[("id", "long")]), None
    )]
    #[case::non_additive_dropped_field_refused(
        1, 1, typed_schema(&[("added", "long")]),
        2, Some(0), typed_schema(&[("id", "long"), ("value", "long")]), Some(EVOLUTION_REFUSAL)
    )]
    #[case::retyped_base_field_refused(
        1, 1, typed_schema(&[("id", "string")]),
        2, Some(0), typed_schema(&[("id", "long")]), Some(EVOLUTION_REFUSAL)
    )]
    #[case::intermediate_metadata_refused(
        2, 2, typed_schema(&[("id", "long"), ("a", "long"), ("b", "long")]),
        3, Some(0), typed_schema(&[("id", "long")]), Some(EVOLUTION_REFUSAL)
    )]
    #[case::base_not_at_version_zero_refused(
        1, 1, typed_schema(&[("id", "long"), ("added", "long")]),
        2, Some(1), typed_schema(&[("id", "long")]), Some(EVOLUTION_REFUSAL)
    )]
    fn json_metadata_evolution_admits_only_provable_additive_history(
        #[case] listed_through: u64,
        #[case] winner_version: i64,
        #[case] winner_schema: String,
        #[case] metadata_count: i64,
        #[case] base_version: Option<i64>,
        #[case] base_schema: String,
        #[case] refusal: Option<&'static str>,
    ) {
        let evidence = MetadataEvolution {
            base_version,
            base: Some(metadata_with(&base_schema, &[], &[])),
            metadata_count,
            format_options_equal: true,
        };
        let winner = metadata_with(&winner_schema, &[], &[]);
        let outcome = evolution_outcome(listed_through, winner_version, winner, Some(evidence));
        match refusal {
            Some(refusal) => assert!(
                outcome
                    .as_deref()
                    .is_some_and(|message| message.contains(refusal)),
                "{outcome:?}"
            ),
            None => assert_eq!(outcome.as_deref(), Some(PAST_ADMISSION_GATES)),
        }
    }

    #[test]
    fn json_metadata_evolution_refuses_partition_or_configuration_change() {
        let base = typed_schema(&[("id", "long")]);
        let winner_schema = typed_schema(&[("id", "long"), ("added", "long")]);
        let base_evidence = || MetadataEvolution {
            base_version: Some(0),
            base: Some(metadata_with(&base, &[], &[])),
            metadata_count: 2,
            format_options_equal: true,
        };
        let partitioned = metadata_with(&winner_schema, &["id"], &[]);
        assert!(evolution_outcome(1, 1, partitioned, Some(base_evidence()))
            .is_some_and(|message| message.contains(EVOLUTION_REFUSAL)));
        let configured = metadata_with(&winner_schema, &[], &[("delta.appendOnly", "true")]);
        assert!(evolution_outcome(1, 1, configured, Some(base_evidence()))
            .is_some_and(|message| message.contains(EVOLUTION_REFUSAL)));
    }

    fn nullable_schema(fields: &[(&str, &str, bool)]) -> String {
        let fields: Vec<_> = fields
            .iter()
            .map(|(name, kind, nullable)| {
                serde_json::json!({"name": name, "type": kind, "nullable": nullable, "metadata": {}})
            })
            .collect();
        serde_json::json!({"type": "struct", "fields": fields}).to_string()
    }

    fn two_action_evidence(base_schema: &str, format_options_equal: bool) -> MetadataEvolution {
        MetadataEvolution {
            base_version: Some(0),
            base: Some(metadata_with(base_schema, &[], &[])),
            metadata_count: 2,
            format_options_equal,
        }
    }

    #[test]
    fn json_metadata_evolution_refuses_non_nullable_added_field() {
        let base = typed_schema(&[("id", "long")]);
        let winner = metadata_with(
            &nullable_schema(&[("id", "long", true), ("added", "long", false)]),
            &[],
            &[],
        );
        let outcome = evolution_outcome(1, 1, winner, Some(two_action_evidence(&base, true)));
        assert!(outcome.is_some_and(|message| message.contains(EVOLUTION_REFUSAL)));
    }

    #[test]
    fn json_metadata_evolution_refuses_reordered_base_fields() {
        let base = typed_schema(&[("id", "long"), ("value", "long")]);
        let winner = metadata_with(
            &typed_schema(&[("value", "long"), ("id", "long"), ("added", "long")]),
            &[],
            &[],
        );
        let outcome = evolution_outcome(1, 1, winner, Some(two_action_evidence(&base, true)));
        assert!(outcome.is_some_and(|message| message.contains(EVOLUTION_REFUSAL)));
    }

    #[test]
    fn json_metadata_evolution_refuses_format_options_drift() {
        let base = typed_schema(&[("id", "long")]);
        let winner = metadata_with(
            &typed_schema(&[("id", "long"), ("added", "long")]),
            &[],
            &[],
        );
        let outcome = evolution_outcome(1, 1, winner, Some(two_action_evidence(&base, false)));
        assert!(outcome.is_some_and(|message| message.contains(EVOLUTION_REFUSAL)));
    }

    #[test]
    fn json_metadata_duplicate_version_zero_metadata_is_malformed_without_a_winner_above_zero() {
        let base = typed_schema(&[("id", "long")]);
        let evidence = MetadataEvolution {
            base_version: Some(0),
            base: Some(metadata_with(&base, &[], &[])),
            metadata_count: 2,
            format_options_equal: true,
        };
        let outcome = evolution_outcome(0, 0, metadata_with(&base, &[], &[]), Some(evidence));
        assert_eq!(outcome.as_deref(), Some(MALFORMED_RESPONSE));
    }

    #[test]
    fn json_metadata_evolution_refuses_duplicate_version_zero_metadata() {
        let base = typed_schema(&[("id", "long")]);
        let winner = metadata_with(
            &typed_schema(&[("id", "long"), ("added", "long")]),
            &[],
            &[],
        );
        let evidence = MetadataEvolution {
            base_version: Some(0),
            base: Some(metadata_with(&base, &[], &[])),
            metadata_count: 3,
            format_options_equal: true,
        };
        let outcome = evolution_outcome(1, 1, winner, Some(evidence));
        assert!(outcome.is_some_and(|message| message.contains(EVOLUTION_REFUSAL)));
    }

    #[test]
    fn json_metadata_evolution_without_evidence_is_malformed() {
        let winner = metadata_with(&typed_schema(&[("id", "long")]), &[], &[]);
        let outcome = evolution_outcome(1, 1, winner, None);
        assert_eq!(outcome.as_deref(), Some(MALFORMED_RESPONSE));
    }

    #[test]
    fn json_metadata_winner_beyond_listed_history_is_malformed() {
        let winner = metadata_with(&typed_schema(&[("id", "long")]), &[], &[]);
        let evidence = MetadataEvolution {
            base_version: Some(0),
            base: Some(metadata_with(&typed_schema(&[("id", "long")]), &[], &[])),
            metadata_count: 2,
            format_options_equal: true,
        };
        let outcome = evolution_outcome(1, 2, winner, Some(evidence));
        assert_eq!(outcome.as_deref(), Some(MALFORMED_RESPONSE));
    }

    fn rejected_page(limits: TaskLimits, schema: &str, bytes: usize, resource: Option<Resource>) {
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let mut machine = TaskMachine::new(id, state(limits, evaluation), limits).unwrap();
        let TaskStep::Execute(request) = machine.start(cpu()).unwrap() else {
            panic!("evaluation expected")
        };
        let drops = Arc::new(AtomicUsize::new(0));
        let visits = Arc::new(AtomicUsize::new(0));
        let batch = Batch {
            schema: schema.into(),
            bytes,
            drops: drops.clone(),
            visits: visits.clone(),
        };
        let page = EvaluationPage::try_new(
            vec![Box::new(batch)],
            task_evaluation_limits(&limits).unwrap().page(),
        )
        .unwrap();
        let TaskStep::Failed(failure) = machine
            .resume(
                request.key,
                Ok(TaskResponseV1::Evaluation {
                    evaluation,
                    page: Some(page),
                }),
                cpu(),
            )
            .unwrap()
        else {
            panic!("preflight must fail")
        };
        if let Some(resource) = resource {
            assert_resource(&failure, resource);
        } else {
            assert_eq!(failure.kind(), FailureKind::MalformedResponse);
        }
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(visits.load(Ordering::SeqCst), 2);
        assert_eq!(
            machine.accounting().usage(Resource::TaskStateBytes).live(),
            size_of::<TaskMachine<SnapshotState>>()
        );
        assert_eq!(
            machine.progress(cpu()).err(),
            Some(TaskProtocolError::Terminal)
        );
    }
}
