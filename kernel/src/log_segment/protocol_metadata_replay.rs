//! Protocol and Metadata replay logic for [`LogSegment`].
//!
//! This module contains the methods that perform a lightweight log replay to extract the latest
//! Protocol and Metadata actions from a [`LogSegment`].

use std::sync::{Arc, LazyLock};

use tracing::{info, instrument};
use url::Url;

use super::LogSegment;
#[cfg(feature = "operation-tasks")]
use crate::actions::visitors::visit_metadata_at;
#[cfg(feature = "declarative-plans")]
use crate::actions::visitors::{
    BASE_METADATA_NAME, BASE_METADATA_VERSION_NAME, METADATA_COUNT_NAME,
};
#[cfg(all(feature = "adaptive-metadata-in-dev", feature = "declarative-plans"))]
use crate::actions::CHECKPOINT_ACTION_NAME;
#[cfg(feature = "adaptive-metadata-in-dev")]
use crate::actions::{CheckpointAction, CHECKPOINT_ACTION_FIELD};
use crate::actions::{Metadata, Protocol, METADATA_FIELD, PROTOCOL_FIELD};
#[cfg(feature = "declarative-plans")]
use crate::actions::{METADATA_NAME, PROTOCOL_NAME};
use crate::crc::Crc;
#[cfg(feature = "operation-tasks")]
use crate::engine_data::MapItem;
use crate::engine_data::{GetData, RowVisitor, TypedGetData as _};
use crate::log_replay::ActionsBatch;
use crate::metrics::ProtocolMetadataSource;
use crate::path::ParsedLogPath;
#[cfg(feature = "declarative-plans")]
use crate::plans::ir::nodes::Agg;
#[cfg(feature = "declarative-plans")]
use crate::plans::ir::nodes::FileType;
#[cfg(feature = "declarative-plans")]
use crate::plans::ir::plan::Plan;
#[cfg(feature = "declarative-plans")]
use crate::plans::{Operation, PlanBuilder, PlanExecutor};
#[cfg(feature = "operation-tasks")]
use crate::schema::ToSchema;
use crate::schema::{
    column_name, schema_ref, ColumnName, ColumnNamesAndTypes, DataType, MetadataColumnSpec,
    StructField, StructType,
};
use crate::{DeltaResult, Engine, EngineData, Error, Version};

impl LogSegment {
    /// Read the latest Protocol and Metadata from this log segment, using CRC when available.
    /// Returns an error if either is missing, and the [`ProtocolMetadataSource`] describing how
    /// P&M was resolved.
    ///
    /// This is the checked variant of [`Self::read_protocol_metadata_opt`], used for fresh
    /// snapshot creation where both Protocol and Metadata must exist.
    pub(crate) fn read_protocol_metadata(
        &self,
        engine: &dyn Engine,
        crc: Option<&Arc<Crc>>,
    ) -> DeltaResult<(Metadata, Protocol, ProtocolMetadataSource)> {
        match self.read_protocol_metadata_opt(engine, crc)? {
            (Some(m), Some(p), source) => Ok((m, p, source)),
            (None, Some(_), _) => Err(Error::MissingMetadata),
            (Some(_), None, _) => Err(Error::MissingProtocol),
            (None, None, _) => Err(Error::MissingMetadataAndProtocol),
        }
    }

    /// Read the latest Protocol and Metadata from this log segment, using CRC when available.
    /// Returns `None` for either if not found.
    ///
    /// This is the unchecked variant of [`Self::read_protocol_metadata`], used for incremental
    /// snapshot updates where the caller can fall back to an existing snapshot's Protocol and
    /// Metadata.
    ///
    /// The `crc` parameter is the CRC eagerly resolved by the caller; it is used to
    /// short-circuit or seed the replay.
    #[instrument(name = "log_seg.load_p_m", skip_all, err)]
    pub(crate) fn read_protocol_metadata_opt(
        &self,
        engine: &dyn Engine,
        crc: Option<&Arc<Crc>>,
    ) -> DeltaResult<(Option<Metadata>, Option<Protocol>, ProtocolMetadataSource)> {
        // Case 1: If CRC at target version, use it directly and exit early.
        if let Some(crc) = crc.filter(|c| c.version == self.end_version) {
            info!("P&M from CRC at target version {}", self.end_version);
            return Ok((
                Some(crc.metadata.clone()),
                Some(crc.protocol.clone()),
                ProtocolMetadataSource::CrcAtTarget,
            ));
        }

        // We didn't return above, so we need to do log replay to find P&M.
        //
        // Case 2: CRC exists at an earlier version => Prune the log segment to only replay
        //         commits *after* the CRC version.
        //   (a) If we find new P&M in the pruned replay, return it.
        //   (b) If we don't find new P&M, fall back to the CRC.
        //
        // Case 3: No CRC exists => Full P&M log replay.

        if let Some(crc) = crc.filter(|c| c.version < self.end_version) {
            // Case 2(a): Replay only commits after CRC version
            info!(
                "Pruning log segment to commits after CRC version {}",
                crc.version
            );
            let pruned = self.segment_after_version(crc.version);
            let PmCandidate {
                metadata: metadata_opt,
                protocol: protocol_opt,
            } = pruned.replay_for_pm(engine)?;
            // Ignore pruned P&M at or below the CRC version: a lagging AMT checkpoint action can
            // carry it, and the CRC's P&M is at least as new.
            let metadata_opt = metadata_opt
                .filter(|(v, _)| *v > crc.version as i64)
                .map(|(_, m)| m);
            let protocol_opt = protocol_opt
                .filter(|(v, _)| *v > crc.version as i64)
                .map(|(_, p)| p);

            if metadata_opt.is_some() && protocol_opt.is_some() {
                info!("Found P&M from pruned log replay");
                return Ok((
                    metadata_opt,
                    protocol_opt,
                    ProtocolMetadataSource::CrcSeededPmOnlyReplay,
                ));
            }

            // Case 2(b): P&M incomplete or older than the CRC, use the CRC.
            // Use `or_else` so any newer P or M found in the pruned replay takes priority
            // over the (older) CRC values.
            info!("P&M fallback to CRC (no P&M changes after CRC version)");
            return Ok((
                metadata_opt.or_else(|| Some(crc.metadata.clone())),
                protocol_opt.or_else(|| Some(crc.protocol.clone())),
                ProtocolMetadataSource::CrcSeededPmOnlyReplay,
            ));
        }

        // Case 3: Full P&M log replay.
        let PmCandidate {
            metadata: metadata_opt,
            protocol: protocol_opt,
        } = self.replay_for_pm(engine)?;
        Ok((
            metadata_opt.map(|(_, m)| m),
            protocol_opt.map(|(_, p)| p),
            ProtocolMetadataSource::FullReplay,
        ))
    }

    /// Replays the log segment for the latest Protocol and Metadata, each with its version.
    fn replay_for_pm(&self, engine: &dyn Engine) -> DeltaResult<PmCandidate> {
        #[cfg(feature = "declarative-plans")]
        if let Some(executor) = engine.plan_executor() {
            return resolve_pm_batches(self.read_pm_batches_via_plan(executor.as_ref())?);
        }
        resolve_pm_batches(self.read_pm_batches(engine)?)
    }

    /// Reads the P&M commit cover and checkpoint via the declarative plan, tagging each batch with
    /// its version.
    #[cfg(feature = "declarative-plans")]
    fn read_pm_batches_via_plan(
        &self,
        executor: &dyn PlanExecutor,
    ) -> DeltaResult<impl Iterator<Item = DeltaResult<VersionedBatch>> + Send> {
        let plan = self.protocol_metadata_plan()?;

        let batches = executor
            .execute_op(Operation::QueryPlan(plan))?
            .into_data()?
            .map(|batch| {
                // Mark as a log batch so the checkpoint action is read from it.
                let batch = ActionsBatch::new(batch?, true);
                let (protocol_version, metadata_version) =
                    pm_versions_from_plan_output(batch.actions.as_ref())?;
                Ok(VersionedBatch {
                    protocol_version,
                    metadata_version,
                    batch,
                })
            });
        Ok(batches)
    }

    /// Builds the shared projected protocol/metadata replay plan. Concrete task producers
    /// must admit all input and plan allocations before calling this helper.
    #[cfg(feature = "declarative-plans")]
    pub(crate) fn protocol_metadata_plan(&self) -> DeltaResult<Plan> {
        self.pm_plan(false)
    }

    /// The JSON operation-task plan: the shared replay plan plus the base-metadata evidence read
    /// by [`task_metadata_evolution_from_plan_output`].
    #[cfg(feature = "operation-tasks")]
    pub(crate) fn task_protocol_metadata_plan(&self) -> DeltaResult<Plan> {
        self.pm_plan(true)
    }

    #[cfg(feature = "declarative-plans")]
    fn pm_plan(&self, evolution: bool) -> DeltaResult<Plan> {
        #[cfg(feature = "adaptive-metadata-in-dev")]
        let versioned_schema = schema_ref! {
            (&PROTOCOL_FIELD),
            (&METADATA_FIELD),
            (&CHECKPOINT_ACTION_FIELD),
            not_null "version": LONG,
        };
        #[cfg(not(feature = "adaptive-metadata-in-dev"))]
        let versioned_schema = schema_ref! {
            (&PROTOCOL_FIELD),
            (&METADATA_FIELD),
            not_null "version": LONG,
        };

        let commit_files = self.commit_cover_version_tagged_scan_files()?;
        let commits = PlanBuilder::scan_json(commit_files, &["version"], versioned_schema.clone())?;

        // A checkpoint's parts share one format; scan them with the matching operator.
        let checkpoint = self
            .checkpoint_version_tagged_scan_files()?
            .map(|(file_type, checkpoint_files)| {
                let scan = match file_type {
                    FileType::Json => PlanBuilder::scan_json,
                    FileType::Parquet => PlanBuilder::scan_parquet,
                };
                scan(checkpoint_files, &["version"], versioned_schema.clone())
            })
            .transpose()?;

        PlanBuilder::union_all(std::iter::once(commits).chain(checkpoint))?
            .aggregate_ungrouped(|a| {
                let protocol = || column_name!(PROTOCOL_NAME);
                let metadata = || column_name!(METADATA_NAME);
                let version = || column_name!("version");
                // The version aggregates are aliased; unaliased both would be named `version`.
                let a = a
                    .max_non_null_by(protocol(), protocol(), version())
                    .max_non_null_by(metadata(), metadata(), version())
                    .aggregate_as(
                        Agg::max_non_null_by(version(), protocol(), version()),
                        "protocol_version",
                    )
                    .aggregate_as(
                        Agg::max_non_null_by(version(), metadata(), version()),
                        "metadata_version",
                    );
                #[cfg(feature = "adaptive-metadata-in-dev")]
                let a = a.max_non_null_by(
                    column_name!(CHECKPOINT_ACTION_NAME),
                    column_name!(CHECKPOINT_ACTION_NAME),
                    version(),
                );
                // Oldest Metadata, its version, and the Metadata action count bound the
                // JSON-only evolution check; the winner alone cannot prove intermediate history.
                let a = if evolution {
                    a.aggregate_as(
                        Agg::min_non_null_by(metadata(), metadata(), version()),
                        BASE_METADATA_NAME,
                    )
                    .aggregate_as(
                        Agg::min_non_null_by(version(), metadata(), version()),
                        BASE_METADATA_VERSION_NAME,
                    )
                    .aggregate_as(
                        Agg::count(metadata().join(&column_name!("id"))),
                        METADATA_COUNT_NAME,
                    )
                } else {
                    a
                };
                a
            })?
            .build()
    }

    /// Reads the P&M commit cover and checkpoint, tagging each batch with its version.
    fn read_pm_batches(
        &self,
        engine: &dyn Engine,
    ) -> DeltaResult<impl Iterator<Item = DeltaResult<VersionedBatch>> + Send> {
        let (commit_schema, checkpoint_schema) = pm_replay_schemas();
        // Commit schema only: `_file` in the checkpoint schema would break its skipping predicate.
        let file_column =
            StructField::create_metadata_column("_file", MetadataColumnSpec::FilePath);
        let commit_schema = Arc::new(StructType::try_new(
            commit_schema.fields().cloned().chain([file_column]),
        )?);
        let checkpoint_version = self.checkpoint_version.map(|v| v as i64);
        let batches = self
            .read_actions_with_projected_checkpoint_actions(
                engine,
                commit_schema,
                checkpoint_schema,
                None,
                None,
                None,
                None,
            )?
            .actions;
        Ok(batches.map(move |batch| {
            let batch = batch?;
            // A commit's version is parsed from its `_file`; a checkpoint batch uses the constant.
            let version = if batch.is_log_batch {
                batch_version(batch.actions.as_ref())? as i64
            } else {
                checkpoint_version
                    .ok_or_else(|| Error::internal_error("checkpoint batch without a version"))?
            };
            Ok(VersionedBatch {
                protocol_version: Some(version),
                metadata_version: Some(version),
                batch,
            })
        }))
    }
}

/// Protocol and Metadata, each tagged with the version it was found at. Holds both a single
/// batch's parse and the newest resolved across batches.
pub(crate) struct PmCandidate {
    pub(crate) protocol: Option<(i64, Protocol)>,
    pub(crate) metadata: Option<(i64, Metadata)>,
}

/// A P&M-projected batch with the versions to rank its Protocol and Metadata at.
struct VersionedBatch {
    protocol_version: Option<i64>,
    metadata_version: Option<i64>,
    batch: ActionsBatch,
}

/// The newest Protocol and Metadata across `batches`.
fn resolve_pm_batches(
    batches: impl Iterator<Item = DeltaResult<VersionedBatch>>,
) -> DeltaResult<PmCandidate> {
    let mut metadata: Option<(i64, Metadata)> = None;
    let mut protocol: Option<(i64, Protocol)> = None;
    for batch in batches {
        let VersionedBatch {
            protocol_version,
            metadata_version,
            batch,
        } = batch?;
        let batch_version = protocol_version.max(metadata_version);
        let candidate = pm_candidate(&batch, protocol_version, metadata_version)?;
        metadata = newer(metadata, candidate.metadata);
        protocol = newer(protocol, candidate.protocol);
        // A checkpoint action's P&M can be older than its commit, so check version not presence.
        if is_final(&protocol, batch_version) && is_final(&metadata, batch_version) {
            break;
        }
    }
    Ok(PmCandidate { protocol, metadata })
}

/// Parses the log version from a batch's `_file` metadata column.
fn batch_version(data: &dyn EngineData) -> DeltaResult<Version> {
    #[derive(Default)]
    struct FilePathVisitor {
        file: Option<String>,
    }
    impl RowVisitor for FilePathVisitor {
        fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
            static NAMES_AND_TYPES: LazyLock<ColumnNamesAndTypes> =
                LazyLock::new(|| (vec![column_name!("_file")], vec![DataType::STRING]).into());
            NAMES_AND_TYPES.as_ref()
        }
        fn visit<'a>(
            &mut self,
            row_count: usize,
            getters: &[&'a dyn GetData<'a>],
        ) -> DeltaResult<()> {
            if self.file.is_none() && row_count > 0 {
                self.file = getters[0].get_opt(0, "_file")?;
            }
            Ok(())
        }
    }
    let mut visitor = FilePathVisitor::default();
    visitor.visit_rows_of(data)?;
    let file = visitor
        .file
        .ok_or_else(|| Error::internal_error("commit batch missing _file column"))?;
    let url = Url::parse(&file)
        .map_err(|e| Error::internal_error(format!("batch has invalid _file {file}: {e}")))?;
    ParsedLogPath::try_from(url)?
        .map(|path| path.version)
        .ok_or_else(|| Error::internal_error(format!("batch from non-log file {file}")))
}

/// Whether `winner` is set at a version at least `batch_version`.
fn is_final<T>(winner: &Option<(i64, T)>, batch_version: Option<i64>) -> bool {
    match (winner, batch_version) {
        (Some((version, _)), Some(bv)) => *version >= bv,
        _ => false,
    }
}

/// The higher-versioned of `a` and `b`; on a tie, `b` wins.
fn newer<T>(a: Option<(i64, T)>, b: Option<(i64, T)>) -> Option<(i64, T)> {
    match (a, b) {
        (Some(a), Some(b)) => {
            if b.0 >= a.0 {
                Some(b)
            } else {
                Some(a)
            }
        }
        (a, b) => a.or(b),
    }
}

/// The commit and checkpoint read schemas for P&M replay; the commit schema also reads the AMT
/// `checkpoint` action.
fn pm_replay_schemas() -> (Arc<StructType>, Arc<StructType>) {
    let checkpoint_schema = schema_ref! {
        (&PROTOCOL_FIELD),
        (&METADATA_FIELD),
    };
    #[cfg(feature = "adaptive-metadata-in-dev")]
    let commit_schema = schema_ref! {
        (&PROTOCOL_FIELD),
        (&METADATA_FIELD),
        (&CHECKPOINT_ACTION_FIELD),
    };
    #[cfg(not(feature = "adaptive-metadata-in-dev"))]
    let commit_schema = checkpoint_schema.clone();
    (commit_schema, checkpoint_schema)
}

/// The Protocol and Metadata in `batch`, tagged with the given versions, plus any AMT checkpoint
/// action's nested P&M at its own version.
fn pm_candidate(
    batch: &ActionsBatch,
    protocol_version: Option<i64>,
    metadata_version: Option<i64>,
) -> DeltaResult<PmCandidate> {
    let actions = batch.actions.as_ref();
    let PmCandidate { protocol, metadata } =
        pm_from_data(actions, protocol_version, metadata_version)?;
    let (checkpoint_protocol, checkpoint_metadata) = match checkpoint_pm(batch)? {
        Some((version, p, m)) => (Some((version, p)), Some((version, m))),
        None => (None, None),
    };
    Ok(PmCandidate {
        protocol: newer(protocol, checkpoint_protocol),
        metadata: newer(metadata, checkpoint_metadata),
    })
}

/// Shares action materialization between legacy replay and admitted task completion. Task callers
/// preflight schema JSON and visitor backing allocations before entering this helper.
fn pm_from_data(
    actions: &dyn EngineData,
    protocol_version: Option<i64>,
    metadata_version: Option<i64>,
) -> DeltaResult<PmCandidate> {
    Ok(PmCandidate {
        protocol: protocol_version.zip(Protocol::try_new_from_data(actions)?),
        metadata: metadata_version.zip(Metadata::try_new_from_data(actions)?),
    })
}

#[cfg(feature = "operation-tasks")]
pub(crate) fn task_pm_from_plan_output(actions: &dyn EngineData) -> DeltaResult<PmCandidate> {
    let (protocol_version, metadata_version) = pm_versions_from_plan_output(actions)?;
    pm_from_data(actions, protocol_version, metadata_version)
}

/// Base-metadata evidence for JSON-only evolution: the oldest Metadata action in the bounded
/// cover, its version, and the number of Metadata actions the cover carries.
#[cfg(feature = "operation-tasks")]
#[derive(Debug, Default)]
pub(crate) struct MetadataEvolution {
    pub(crate) base_version: Option<i64>,
    pub(crate) base: Option<Metadata>,
    pub(crate) metadata_count: i64,
    /// True when the base and winning Metadata carry identical format options, compared
    /// entry-for-entry with duplicate keys rejected. The materialized [`Metadata`] keeps only the
    /// provider, so the comparison is made here.
    pub(crate) format_options_equal: bool,
}

/// Upper bound on format options compared per side. Larger maps fail closed.
#[cfg(feature = "operation-tasks")]
const MAX_FORMAT_OPTIONS: usize = 64;

/// The single value stored for `key`, or `None` when the key is absent or repeated.
#[cfg(feature = "operation-tasks")]
fn sole_value<'a>(
    mut entries: impl Iterator<Item = (&'a str, Option<&'a str>)>,
    key: &str,
) -> Option<Option<&'a str>> {
    let value = entries.find(|(stored, _)| *stored == key)?.1;
    entries.all(|(stored, _)| stored != key).then_some(value)
}

/// Whether two format-option maps hold the same entries. Absent and empty maps are equal. Duplicate
/// keys and maps above [`MAX_FORMAT_OPTIONS`] compare unequal, so the check fails closed.
#[cfg(feature = "operation-tasks")]
fn format_options_equal(winner: Option<&MapItem<'_>>, base: Option<&MapItem<'_>>) -> bool {
    let count = |map: Option<&MapItem<'_>>| map.map_or(0, |map| map.entry_count());
    let (winner_count, base_count) = (count(winner), count(base));
    if winner_count != base_count || winner_count > MAX_FORMAT_OPTIONS {
        return false;
    }
    match (winner, base) {
        (None, None) => true,
        (Some(winner), Some(base)) => base.entries().all(|(key, _)| {
            match (
                sole_value(base.entries(), key),
                sole_value(winner.entries(), key),
            ) {
                (Some(base_value), Some(winner_value)) => base_value == winner_value,
                _ => false,
            }
        }),
        // Equal counts with one side absent: the absent side holds no entries.
        _ => base_count == 0,
    }
}

/// Leaves of the evolution evidence row: the winning Metadata, the base Metadata, the base
/// version and the Metadata count.
#[cfg(feature = "operation-tasks")]
static EVOLUTION_LEAVES: LazyLock<ColumnNamesAndTypes> = LazyLock::new(|| {
    StructType::new_unchecked([
        StructField::nullable(METADATA_NAME, Metadata::to_schema()),
        StructField::nullable(BASE_METADATA_NAME, Metadata::to_schema()),
        StructField::nullable(BASE_METADATA_VERSION_NAME, DataType::LONG),
        StructField::not_null(METADATA_COUNT_NAME, DataType::LONG),
    ])
    .leaves(None)
});

/// Leaves per Metadata in the evolution row: the winning and the base Metadata each have nine.
#[cfg(feature = "operation-tasks")]
const EVOLUTION_METADATA_LEAVES: usize = 9;

/// Leaf index of `format.options` within a Metadata's leaves.
#[cfg(feature = "operation-tasks")]
const FORMAT_OPTIONS_LEAF: usize = 4;

/// Work units charged for comparing two format-option maps, before the comparison runs. The
/// comparison visits at most `2·b·(b+w) + (b+w)` entries for base count `b` and winner count `w`,
/// each costing at most two comparisons of the longest key or value. Refused maps cost nothing.
/// Overflow saturates, so the charge always fails rather than wrapping.
#[cfg(feature = "operation-tasks")]
fn format_options_work(winner: Option<&MapItem<'_>>, base: Option<&MapItem<'_>>) -> usize {
    let count = |map: Option<&MapItem<'_>>| map.map_or(0, |map| map.entry_count());
    let (winner_count, base_count) = (count(winner), count(base));
    if winner_count != base_count || winner_count > MAX_FORMAT_OPTIONS || base_count == 0 {
        return 0;
    }
    let mut longest = 0usize;
    for map in [winner, base].into_iter().flatten() {
        for (key, value) in map.entries() {
            longest = longest
                .max(key.len())
                .max(value.map_or(0, |value| value.len()));
        }
    }
    format_options_cost(base_count, winner_count, longest)
}

/// Exact cost bound for [`format_options_work`] from the counts and the longest key or value.
/// Every step is checked: any overflow saturates to `usize::MAX`, which a WorkUnits charge always
/// refuses, so no intermediate value wraps.
#[cfg(feature = "operation-tasks")]
fn format_options_cost(base_count: usize, winner_count: usize, longest: usize) -> usize {
    let Some(entries) = base_count.checked_add(winner_count) else {
        return usize::MAX;
    };
    let Some(per_visit) = longest.checked_add(1).and_then(|n| n.checked_mul(2)) else {
        return usize::MAX;
    };
    base_count
        .checked_mul(entries)
        .and_then(|pairs| pairs.checked_mul(2))
        .and_then(|visits| visits.checked_add(entries))
        .and_then(|visits| visits.checked_mul(per_visit))
        .unwrap_or(usize::MAX)
}

/// Work units the format-option comparison of a task plan output row will consume. The caller
/// charges this before calling [`task_metadata_evolution_from_plan_output`], which performs the
/// comparison. Rows without an evolution row cost nothing.
#[cfg(feature = "operation-tasks")]
pub(crate) fn task_format_options_work_from_plan_output(
    actions: &dyn EngineData,
) -> DeltaResult<usize> {
    #[derive(Default)]
    struct OptionsWorkVisitor {
        work: usize,
    }
    impl RowVisitor for OptionsWorkVisitor {
        fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
            EVOLUTION_LEAVES.as_ref()
        }
        fn visit<'a>(
            &mut self,
            row_count: usize,
            getters: &[&'a dyn GetData<'a>],
        ) -> DeltaResult<()> {
            if getters.len() != 2 * EVOLUTION_METADATA_LEAVES + 2 {
                return Err(Error::internal_error(format!(
                    "Wrong number of metadata evolution getters: {}",
                    getters.len()
                )));
            }
            if row_count == 0 {
                return Ok(());
            }
            let base = &getters[EVOLUTION_METADATA_LEAVES..2 * EVOLUTION_METADATA_LEAVES];
            let winner_options =
                getters[FORMAT_OPTIONS_LEAF].get_map(0, "metaData.format.options")?;
            let base_options =
                base[FORMAT_OPTIONS_LEAF].get_map(0, "base_metadata.format.options")?;
            self.work = format_options_work(winner_options.as_ref(), base_options.as_ref());
            Ok(())
        }
    }
    let mut visitor = OptionsWorkVisitor::default();
    visitor.visit_rows_of(actions)?;
    Ok(visitor.work)
}

/// Reads [`MetadataEvolution`] from a task plan output row. Plans built without the evolution
/// aggregates fail here rather than reporting an empty history. The format-option comparison runs
/// here, so callers charge [`task_format_options_work_from_plan_output`] first.
#[cfg(feature = "operation-tasks")]
pub(crate) fn task_metadata_evolution_from_plan_output(
    actions: &dyn EngineData,
) -> DeltaResult<MetadataEvolution> {
    #[derive(Default)]
    struct EvolutionVisitor {
        evidence: MetadataEvolution,
    }
    impl RowVisitor for EvolutionVisitor {
        fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
            EVOLUTION_LEAVES.as_ref()
        }
        fn visit<'a>(
            &mut self,
            row_count: usize,
            getters: &[&'a dyn GetData<'a>],
        ) -> DeltaResult<()> {
            // Winner Metadata leaves, base Metadata leaves, base version, then the count.
            if getters.len() != 2 * EVOLUTION_METADATA_LEAVES + 2 {
                return Err(Error::internal_error(format!(
                    "Wrong number of metadata evolution getters: {}",
                    getters.len()
                )));
            }
            if row_count == 0 {
                return Ok(());
            }
            let base = &getters[EVOLUTION_METADATA_LEAVES..2 * EVOLUTION_METADATA_LEAVES];
            // visit_metadata_at drops `format.options`, so the comparison reads it here.
            let winner_options =
                getters[FORMAT_OPTIONS_LEAF].get_map(0, "metaData.format.options")?;
            let base_options =
                base[FORMAT_OPTIONS_LEAF].get_map(0, "base_metadata.format.options")?;
            self.evidence.format_options_equal =
                format_options_equal(winner_options.as_ref(), base_options.as_ref());
            self.evidence.base = visit_metadata_at(0, base)?;
            self.evidence.base_version =
                getters[2 * EVOLUTION_METADATA_LEAVES].get_opt(0, BASE_METADATA_VERSION_NAME)?;
            self.evidence.metadata_count = getters[2 * EVOLUTION_METADATA_LEAVES + 1]
                .get_opt(0, METADATA_COUNT_NAME)?
                .unwrap_or(0);
            Ok(())
        }
    }
    let mut visitor = EvolutionVisitor::default();
    visitor.visit_rows_of(actions)?;
    Ok(visitor.evidence)
}

/// The Protocol and Metadata nested in `batch`'s `checkpoint` action, at the action's own
/// `checkpointMetadata.version`.
fn checkpoint_pm(batch: &ActionsBatch) -> DeltaResult<Option<(i64, Protocol, Metadata)>> {
    #[cfg(feature = "adaptive-metadata-in-dev")]
    {
        if !batch.is_log_batch {
            return Ok(None);
        }

        let checkpoint = CheckpointAction::try_new_from_data(batch.actions.as_ref())?;

        Ok(checkpoint.map(|checkpoint| {
            (
                checkpoint.version(),
                checkpoint.protocol().clone(),
                checkpoint.metadata().clone(),
            )
        }))
    }

    #[cfg(not(feature = "adaptive-metadata-in-dev"))]
    {
        let _ = batch;
        Ok(None)
    }
}

/// Reads the `protocol_version` and `metadata_version` columns the plan aggregate emits.
#[cfg(feature = "declarative-plans")]
fn pm_versions_from_plan_output(
    actions: &dyn EngineData,
) -> DeltaResult<(Option<i64>, Option<i64>)> {
    #[derive(Default)]
    struct PmVersionsVisitor {
        protocol: Option<i64>,
        metadata: Option<i64>,
    }
    impl RowVisitor for PmVersionsVisitor {
        fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
            static NAMES_AND_TYPES: LazyLock<ColumnNamesAndTypes> = LazyLock::new(|| {
                (
                    vec![
                        column_name!("protocol_version"),
                        column_name!("metadata_version"),
                    ],
                    vec![DataType::LONG, DataType::LONG],
                )
                    .into()
            });
            NAMES_AND_TYPES.as_ref()
        }
        fn visit<'a>(
            &mut self,
            row_count: usize,
            getters: &[&'a dyn GetData<'a>],
        ) -> DeltaResult<()> {
            if row_count > 0 {
                self.protocol = getters[0].get_opt(0, "protocol_version")?;
                self.metadata = getters[1].get_opt(0, "metadata_version")?;
            }
            Ok(())
        }
    }
    let mut visitor = PmVersionsVisitor::default();
    visitor.visit_rows_of(actions)?;
    Ok((visitor.protocol, visitor.metadata))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    #[cfg(feature = "declarative-plans")]
    use std::sync::Arc;

    use itertools::Itertools;
    use test_log::test;

    use crate::engine::sync::SyncEngine;
    #[cfg(feature = "declarative-plans")]
    use crate::engine::test_delegating::DelegatingEngine;
    #[cfg(feature = "declarative-plans")]
    use crate::plans::{Operation, PlanExecutor, PlanResult};
    use crate::Snapshot;
    #[cfg(feature = "declarative-plans")]
    use crate::{DeltaResult, Error};

    #[cfg(feature = "declarative-plans")]
    struct FailingPlanExecutor;

    #[cfg(feature = "declarative-plans")]
    impl PlanExecutor for FailingPlanExecutor {
        fn execute_op(&self, _op: Operation) -> DeltaResult<PlanResult> {
            Err(Error::generic("plan executor deliberately failed"))
        }
    }

    // NOTE: In addition to testing the meta-predicate for metadata replay, this test also verifies
    // that the parquet reader properly infers nullcount = rowcount for missing columns. The two
    // checkpoint part files that contain transaction app ids have truncated schemas that would
    // otherwise fail skipping due to their missing nullcount stat:
    //
    // Row group 0:  count: 1  total(compressed): 111 B total(uncompressed):107 B
    // --------------------------------------------------------------------------------
    //              type    nulls  min / max
    // txn.appId    BINARY  0      "3ae45b72-24e1-865a-a211-3..." / "3ae45b72-24e1-865a-a211-3..."
    // txn.version  INT64   0      "4390" / "4390"
    #[test]
    fn test_replay_for_metadata() {
        let path = std::fs::canonicalize(PathBuf::from("./tests/data/parquet_row_group_skipping/"));
        let url = url::Url::from_directory_path(path.unwrap()).unwrap();
        let engine = SyncEngine::new();

        let snapshot = Snapshot::builder_for(url).build(&engine).unwrap();
        let data: Vec<_> = snapshot
            .log_segment()
            .read_pm_batches(&engine)
            .unwrap()
            .try_collect()
            .unwrap();

        // The checkpoint has five parts, each containing one action:
        // 1. txn (physically missing P&M columns)
        // 2. metaData
        // 3. protocol
        // 4. add
        // 5. txn (physically missing P&M columns)
        //
        // The parquet reader should skip parts 1, 3, and 5. Note that the actual `read_metadata`
        // always skips parts 4 and 5 because it terminates the iteration after finding both P&M.
        //
        // NOTE: Each checkpoint part is a single-row file -- guaranteed to produce one row group.
        //
        // WARNING: https://github.com/delta-io/delta-kernel-rs/issues/434 -- We currently
        // read parts 1 and 5 (4 in all instead of 2) because row group skipping is disabled for
        // missing columns, but can still skip part 3 because has valid nullcount stats for P&M.
        assert_eq!(data.len(), 4);
    }

    // With the `declarative-plans` feature flag on, `SyncEngine` resolves P&M through the
    // declarative plan.
    //
    // This fixture's checkpoint names its map entry fields `entries` where kernel expects
    // `key_value`. Parquet takes that name from the writer's Arrow schema unless the writer sets
    // `WriterProperties::coerce_types`, which is off by default, and Arrow's own
    // `MapFieldNames::default()` is `entries`. So a writer that builds its maps from Arrow defaults
    // produces a file kernel must translate on read. Spark and kernel both write `key_value`,
    // covered by
    // `scan_plan::execution_tests::declarative_metadata_reconciles_checkpoint_with_later_commits`.
    #[test]
    fn test_snapshot_build_via_plan_over_parquet_checkpoint_with_entries_named_maps() {
        let path =
            std::fs::canonicalize(PathBuf::from("./tests/data/app-txn-checkpoint/")).unwrap();
        let url = url::Url::from_directory_path(path).unwrap();
        let engine = SyncEngine::new();

        let snapshot = Snapshot::builder_for(url).build(&engine).unwrap();

        assert_eq!(snapshot.version(), 1);
        assert_eq!(snapshot.schema().fields().count(), 3);
    }

    // The array counterpart of the test above. This fixture's checkpoint names its array element
    // fields `item` where kernel expects `element`, so it covers the other half of the naming
    // disagreement. `metaData.partitionColumns` is the array in question, and it is present in
    // every `metaData` action, so its element name is checked on every P&M replay.
    #[test]
    fn test_snapshot_build_via_plan_over_parquet_checkpoint_with_item_named_arrays() {
        let path = std::fs::canonicalize(PathBuf::from("./tests/data/parsed-stats/")).unwrap();
        let url = url::Url::from_directory_path(path).unwrap();
        let engine = SyncEngine::new();

        let snapshot = Snapshot::builder_for(url).build(&engine).unwrap();

        assert_eq!(snapshot.version(), 5);
        assert_eq!(snapshot.schema().fields().count(), 5);
    }

    #[cfg(feature = "declarative-plans")]
    #[test]
    fn test_snapshot_build_via_failing_plan_executor_surfaces_error_without_fallback() {
        let path =
            std::fs::canonicalize(PathBuf::from("./tests/data/app-txn-checkpoint/")).unwrap();
        let url = url::Url::from_directory_path(path).unwrap();
        let engine = DelegatingEngine::new(Arc::new(SyncEngine::new()))
            .with_plan_executor(Arc::new(FailingPlanExecutor));

        let result = Snapshot::builder_for(url).build(&engine);

        assert!(
            result.is_err(),
            "plan failure must surface, not fall back to legacy replay"
        );
    }
}

#[cfg(all(test, feature = "operation-tasks"))]
mod task_evolution_tests {
    use itertools::Itertools;
    use serde_json::json;

    use super::{
        format_options_cost, task_format_options_work_from_plan_output,
        task_metadata_evolution_from_plan_output, task_pm_from_plan_output,
    };
    use crate::engine::sync::SyncEngine;
    use crate::plans::Operation;
    use crate::{Engine, EngineData, Snapshot};

    const PROTOCOL_LINE: &str = r#"{"protocol":{"minReaderVersion":1,"minWriterVersion":2}}"#;

    fn schema(fields: &[&str]) -> String {
        json!({
            "type": "struct",
            "fields": fields
                .iter()
                .map(|name| json!({"name": name, "type": "long", "nullable": true, "metadata": {}}))
                .collect::<Vec<_>>(),
        })
        .to_string()
    }

    /// A commit's Metadata line whose schema has one long field per name in `fields`.
    fn metadata_line(fields: &[&str]) -> String {
        json!({"metaData": {
            "id": "table-id",
            "format": {"provider": "parquet", "options": {}},
            "schemaString": schema(fields),
            "partitionColumns": [],
            "configuration": {},
            "createdTime": 0,
        }})
        .to_string()
    }

    /// Writes one JSON commit per entry, versions counted from zero.
    fn write_log(root: &std::path::Path, commits: &[String]) {
        let log = root.join("_delta_log");
        std::fs::create_dir_all(&log).unwrap();
        for (version, body) in commits.iter().enumerate() {
            std::fs::write(log.join(format!("{version:020}.json")), body).unwrap();
        }
    }

    /// Runs the task P&M plan through the sync executor and reads both outputs from its row.
    fn run_task_plan(
        root: &std::path::Path,
        version: Option<u64>,
    ) -> (super::MetadataEvolution, super::PmCandidate) {
        let engine = SyncEngine::new();
        let url = url::Url::from_directory_path(root).unwrap();
        let mut builder = Snapshot::builder_for(url.as_str());
        if let Some(version) = version {
            builder = builder.at_version(version);
        }
        let snapshot = builder.build(&engine).unwrap();
        let plan = snapshot
            .log_segment()
            .task_protocol_metadata_plan()
            .unwrap();
        let executor = engine.plan_executor().unwrap();
        let batches: Vec<Box<dyn EngineData>> = executor
            .execute_op(Operation::QueryPlan(plan))
            .unwrap()
            .into_data()
            .unwrap()
            .try_collect()
            .unwrap();
        let row = batches.iter().find(|batch| !batch.is_empty()).unwrap();
        (
            task_metadata_evolution_from_plan_output(row.as_ref()).unwrap(),
            task_pm_from_plan_output(row.as_ref()).unwrap(),
        )
    }

    #[test]
    fn task_plan_reports_one_base_and_one_winner_for_additive_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let base = metadata_line(&["id"]);
        write_log(
            dir.path(),
            &[
                format!("{PROTOCOL_LINE}\n{base}"),
                metadata_line(&["id", "added_at"]),
            ],
        );

        let (evidence, candidate) = run_task_plan(dir.path(), None);

        assert_eq!(evidence.metadata_count, 2);
        assert_eq!(evidence.base_version, Some(0));
        let base = evidence.base.expect("version-0 metadata is the base");
        assert_eq!(base.schema_string(), &schema(&["id"]));
        let (winner_version, winner) = candidate.metadata.expect("winning metadata");
        assert_eq!(winner_version, 1);
        assert_eq!(winner.schema_string(), &schema(&["id", "added_at"]));
    }

    #[test]
    fn task_plan_counts_every_intermediate_metadata_action() {
        let dir = tempfile::tempdir().unwrap();
        write_log(
            dir.path(),
            &[
                format!("{PROTOCOL_LINE}\n{}", metadata_line(&["id"])),
                metadata_line(&["id", "a"]),
                metadata_line(&["id", "a", "b"]),
            ],
        );

        let (evidence, candidate) = run_task_plan(dir.path(), None);

        assert_eq!(evidence.metadata_count, 3);
        assert_eq!(evidence.base_version, Some(0));
        assert_eq!(candidate.metadata.map(|(version, _)| version), Some(2));
    }

    fn metadata_with_options(options: serde_json::Value) -> String {
        json!({"metaData": {
            "id": "table-id",
            "format": {"provider": "parquet", "options": options},
            "schemaString": schema(&["id"]),
            "partitionColumns": [],
            "configuration": {},
            "createdTime": 0,
        }})
        .to_string()
    }

    #[test]
    fn task_plan_accepts_equal_nonempty_format_options_as_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let options = json!({"compression": "snappy", "rowGroupSize": "128"});
        write_log(
            dir.path(),
            &[
                format!(
                    "{PROTOCOL_LINE}\n{}",
                    metadata_with_options(options.clone())
                ),
                metadata_with_options(options),
            ],
        );

        let (evidence, _) = run_task_plan(dir.path(), None);

        assert_eq!(evidence.metadata_count, 2);
        assert!(evidence.format_options_equal);
    }

    #[test]
    fn task_plan_rejects_changed_format_option_value_and_added_key() {
        for (base, winner) in [
            (
                json!({"compression": "snappy"}),
                json!({"compression": "zstd"}),
            ),
            (
                json!({"compression": "snappy"}),
                json!({"compression": "snappy", "rowGroupSize": "128"}),
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_log(
                dir.path(),
                &[
                    format!("{PROTOCOL_LINE}\n{}", metadata_with_options(base)),
                    metadata_with_options(winner),
                ],
            );

            let (evidence, _) = run_task_plan(dir.path(), None);

            assert_eq!(evidence.metadata_count, 2);
            assert!(!evidence.format_options_equal);
        }
    }

    /// Format options with `count` entries whose keys share a `prefix_len`-byte prefix.
    fn options_with_entries(count: usize, prefix_len: usize) -> serde_json::Value {
        let mut options = serde_json::Map::new();
        for index in 0..count {
            options.insert(format!("{}{index:03}", "k".repeat(prefix_len)), json!("v"));
        }
        serde_json::Value::Object(options)
    }

    /// The first non-empty task plan output row for the latest version of `root`.
    fn task_plan_row(root: &std::path::Path) -> Box<dyn EngineData> {
        let engine = SyncEngine::new();
        let url = url::Url::from_directory_path(root).unwrap();
        let snapshot = Snapshot::builder_for(url.as_str()).build(&engine).unwrap();
        let plan = snapshot
            .log_segment()
            .task_protocol_metadata_plan()
            .unwrap();
        let executor = engine.plan_executor().unwrap();
        let batches: Vec<Box<dyn EngineData>> = executor
            .execute_op(Operation::QueryPlan(plan))
            .unwrap()
            .into_data()
            .unwrap()
            .try_collect()
            .unwrap();
        batches.into_iter().find(|batch| !batch.is_empty()).unwrap()
    }

    #[test]
    fn hostile_format_option_prefixes_exceed_the_task_work_budget_before_comparison() {
        // 64 equal entries with 190-byte shared key prefixes: the comparison visits 2·64·128
        // entries of about 200 bytes each, far beyond the qualification WorkUnits ceiling.
        let dir = tempfile::tempdir().unwrap();
        let options = options_with_entries(64, 190);
        write_log(
            dir.path(),
            &[
                format!(
                    "{PROTOCOL_LINE}\n{}",
                    metadata_with_options(options.clone())
                ),
                metadata_with_options(options),
            ],
        );
        let row = task_plan_row(dir.path());

        let work = task_format_options_work_from_plan_output(row.as_ref()).unwrap();

        let limit =
            crate::tasks::TaskLimits::qualification().limit(crate::tasks::Resource::WorkUnits);
        assert!(
            work > limit,
            "work {work} must exceed the WorkUnits ceiling {limit}"
        );
        let accounting =
            crate::tasks::TaskAccounting::new(crate::tasks::TaskLimits::qualification());
        assert!(accounting
            .charge(crate::tasks::Resource::WorkUnits, work)
            .is_err());
    }

    #[test]
    fn format_option_cost_is_exact_and_saturates_on_every_overflow() {
        // 1 base and 1 winner entry: 2 entries, 4 pair visits plus 2 scans, 2 comparisons each.
        assert_eq!(format_options_cost(1, 1, 0), 12);
        // 64 and 64 entries of 100 bytes: 2*64*128 + 128 visits, each 2*(100+1) units.
        assert_eq!(format_options_cost(64, 64, 100), 3_335_424);
        assert_eq!(format_options_cost(0, 0, 100), 0);
        // Each overflow point saturates, and no wrapped value is returned.
        assert_eq!(format_options_cost(1, 1, usize::MAX), usize::MAX);
        assert_eq!(format_options_cost(1, 1, usize::MAX / 2), usize::MAX);
        assert_eq!(format_options_cost(usize::MAX, 1, 0), usize::MAX);
        assert_eq!(format_options_cost(usize::MAX / 2, 1, 0), usize::MAX);
        assert_eq!(
            format_options_cost(usize::MAX / 2, usize::MAX / 2, 0),
            usize::MAX
        );
        // A saturated cost is refused by every WorkUnits charge.
        let accounting =
            crate::tasks::TaskAccounting::new(crate::tasks::TaskLimits::qualification());
        assert!(accounting
            .charge(
                crate::tasks::Resource::WorkUnits,
                format_options_cost(usize::MAX, 1, 0)
            )
            .is_err());
    }

    #[test]
    fn ordinary_stable_format_options_charge_a_small_share_of_the_work_budget() {
        let dir = tempfile::tempdir().unwrap();
        let options = json!({"compression": "snappy", "rowGroupSize": "128"});
        write_log(
            dir.path(),
            &[
                format!(
                    "{PROTOCOL_LINE}\n{}",
                    metadata_with_options(options.clone())
                ),
                metadata_with_options(options),
            ],
        );
        let row = task_plan_row(dir.path());

        let work = task_format_options_work_from_plan_output(row.as_ref()).unwrap();
        let evidence = task_metadata_evolution_from_plan_output(row.as_ref()).unwrap();

        assert!(work < 1_000, "ordinary options charged {work}");
        assert!(evidence.format_options_equal);
    }

    #[test]
    fn oversized_equal_format_options_are_refused_without_comparison_work() {
        let dir = tempfile::tempdir().unwrap();
        let options = options_with_entries(65, 4);
        write_log(
            dir.path(),
            &[
                format!(
                    "{PROTOCOL_LINE}\n{}",
                    metadata_with_options(options.clone())
                ),
                metadata_with_options(options),
            ],
        );
        let row = task_plan_row(dir.path());

        assert_eq!(
            task_format_options_work_from_plan_output(row.as_ref()).unwrap(),
            0
        );
        assert!(
            !task_metadata_evolution_from_plan_output(row.as_ref())
                .unwrap()
                .format_options_equal
        );
    }

    #[test]
    fn task_plan_reports_format_option_drift_in_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let with_options = json!({"metaData": {
            "id": "table-id",
            "format": {"provider": "parquet", "options": {"compression": "snappy"}},
            "schemaString": schema(&["id"]),
            "partitionColumns": [],
            "configuration": {},
            "createdTime": 0,
        }})
        .to_string();
        write_log(
            dir.path(),
            &[
                format!("{PROTOCOL_LINE}\n{}", metadata_line(&["id"])),
                with_options,
            ],
        );

        let (evidence, _) = run_task_plan(dir.path(), None);

        assert_eq!(evidence.metadata_count, 2);
        assert!(!evidence.format_options_equal);
    }

    #[test]
    fn task_plan_counts_duplicate_version_zero_metadata_as_intermediate_action() {
        let dir = tempfile::tempdir().unwrap();
        write_log(
            dir.path(),
            &[
                format!(
                    "{PROTOCOL_LINE}\n{}\n{}",
                    metadata_line(&["id"]),
                    metadata_line(&["id"])
                ),
                metadata_line(&["id", "added_at"]),
            ],
        );

        let (evidence, candidate) = run_task_plan(dir.path(), None);

        assert_eq!(evidence.metadata_count, 3);
        assert_eq!(candidate.metadata.map(|(version, _)| version), Some(1));
    }

    #[test]
    fn json_only_task_plan_adds_evolution_aggregates_and_regular_plan_is_unchanged() {
        use crate::plans::ir::nodes::Operator;
        let dir = tempfile::tempdir().unwrap();
        write_log(
            dir.path(),
            &[format!("{PROTOCOL_LINE}\n{}", metadata_line(&["id"]))],
        );
        let engine = SyncEngine::new();
        let url = url::Url::from_directory_path(dir.path()).unwrap();
        let snapshot = Snapshot::builder_for(url.as_str()).build(&engine).unwrap();
        let aggregate_count = |plan: &crate::plans::ir::plan::Plan| {
            plan.nodes
                .iter()
                .find_map(|node| match &node.op {
                    Operator::Aggregate(aggregate) => Some(aggregate.aggs.len()),
                    _ => None,
                })
                .unwrap()
        };
        let task = snapshot
            .log_segment()
            .task_protocol_metadata_plan()
            .unwrap();
        let regular = snapshot.log_segment().protocol_metadata_plan().unwrap();
        assert_eq!(aggregate_count(&task), 7);
        assert_eq!(aggregate_count(&regular), 4);
    }

    #[test]
    fn task_plan_bounds_metadata_evidence_at_requested_version() {
        let dir = tempfile::tempdir().unwrap();
        write_log(
            dir.path(),
            &[
                format!("{PROTOCOL_LINE}\n{}", metadata_line(&["id"])),
                metadata_line(&["id", "added_at"]),
            ],
        );

        let (evidence, candidate) = run_task_plan(dir.path(), Some(0));

        assert_eq!(evidence.metadata_count, 1);
        assert_eq!(evidence.base_version, Some(0));
        assert_eq!(candidate.metadata.map(|(version, _)| version), Some(0));
    }
}
