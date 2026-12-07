//! This module encapsulates the state of a scan

use std::collections::HashMap;
use std::sync::LazyLock;

use derive_more::From;
use roaring::RoaringTreemap;
use serde::{Deserialize, Serialize};
use tracing::warn;

use super::ScanMetadata;
use super::log_replay::SCAN_ROW_SCHEMA;
use crate::actions::deletion_vector::{DeletionVectorDescriptor, deletion_treemap_to_bools};
use crate::actions::visitors::visit_deletion_vector_at;
use crate::engine_data::{FilteredRowVisitor, GetData, RowIndexIterator, TypedGetData};
use crate::scan::get_transform_for_row;
use crate::schema::{ColumnName, ColumnNamesAndTypes, DataType, Schema, SchemaRef};
use crate::utils::require;
use crate::{
    Engine, EngineData, EvaluationHandler, ExpressionRef, KernelError, KernelResult, Result,
};

/// Deletion-vector metadata used by an engine to materialize a selection vector.
///
/// Its serde representation supports transport between processes running the same Kernel version.
/// The serialized representation may change between Kernel versions.
#[derive(Default, Debug, Clone, PartialEq, Eq, From, Serialize, Deserialize)]
#[from(DeletionVectorDescriptor)]
pub struct DvInfo {
    pub(crate) deletion_vector: Option<DeletionVectorDescriptor>,
}

/// Give engines an easy way to consume stats
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Stats {
    /// For any file where the deletion vector is not present (see [`DvInfo::has_vector`]), the
    /// `num_records` statistic must be present and accurate, and must equal the number of records
    /// in the data file. In the presence of Deletion Vectors the statistics may be somewhat
    /// outdated, i.e. not reflecting deleted rows yet.
    pub num_records: u64,
}

impl DvInfo {
    /// Returns the file's deletion vector descriptor, or `None` if the file has no deletion vector.
    ///
    /// The descriptor carries the storage type, encoded location, offset, size and cardinality
    /// exactly as the Delta log recorded them; this does not read the deletion vector itself. Use
    /// [`DeletionVectorDescriptor::absolute_path`] with the table root to locate a stored vector.
    pub fn deletion_vector_descriptor(&self) -> Option<&DeletionVectorDescriptor> {
        self.deletion_vector.as_ref()
    }

    /// Returns the number of rows the deletion vector removes, or `None` if there is no deletion
    /// vector. This reads the descriptor metadata without loading the deletion vector.
    ///
    /// Returns [`KernelError::DeletionVector`] if the stored cardinality is negative.
    pub fn cardinality(&self) -> KernelResult<Option<u64>> {
        self.deletion_vector
            .as_ref()
            .map(|dv| {
                u64::try_from(dv.cardinality)
                    .map_err(|_| KernelError::deletion_vector("cardinality must be non-negative"))
            })
            .transpose()
    }

    /// Check if this DvInfo contains a Deletion Vector. This is mostly used to know if the
    /// associated [`Stats`] struct has fully accurate information or not.
    pub fn has_vector(&self) -> bool {
        self.deletion_vector.is_some()
    }

    pub(crate) fn get_treemap(
        &self,
        engine: &dyn Engine,
        table_root: &url::Url,
    ) -> Result<Option<RoaringTreemap>> {
        self.deletion_vector
            .as_ref()
            .map(|dv_descriptor| {
                let storage = engine.storage_handler();
                dv_descriptor.read(storage, table_root)
            })
            .transpose()
    }

    pub fn get_selection_vector(
        &self,
        engine: &dyn Engine,
        table_root: &url::Url,
    ) -> Result<Option<Vec<bool>>> {
        let dv_treemap = self.get_treemap(engine, table_root)?;
        Ok(dv_treemap.map(deletion_treemap_to_bools))
    }

    /// Returns a vector of row indexes that should be *removed* from the result set
    pub fn get_row_indexes(
        &self,
        engine: &dyn Engine,
        table_root: &url::Url,
    ) -> Result<Option<Vec<u64>>> {
        self.deletion_vector
            .as_ref()
            .map(|dv| {
                let storage = engine.storage_handler();
                dv.row_indexes(storage, table_root)
            })
            .transpose()
    }
}

/// utility function for applying a transform expression to convert data from physical to logical
/// format
///
/// Uses the engine's [`EvaluationHandler`]; see [`transform_to_logical_with_handler`]. Without a
/// transform, the engine is not consulted.
pub fn transform_to_logical(
    engine: &dyn Engine,
    physical_data: Box<dyn EngineData>,
    physical_schema: &SchemaRef,
    logical_schema: &Schema,
    transform: Option<ExpressionRef>,
) -> KernelResult<Box<dyn EngineData>> {
    let Some(transform) = transform else {
        return Ok(physical_data);
    };
    transform_to_logical_with_handler(
        engine.evaluation_handler().as_ref(),
        physical_data,
        physical_schema,
        logical_schema,
        Some(transform),
    )
}

/// Converts one batch of a data file from physical to logical form with an [`EvaluationHandler`]
/// alone, for readers that decode data files without a full [`Engine`].
///
/// `physical_data` must already be aligned to `physical_schema`, the scan's
/// [`physical_schema`](crate::scan::Scan::physical_schema): the requested physical columns in
/// order, with missing nullable columns filled with nulls. `engine::parquet_read_plan` (feature
/// `parquet-read-plan`) produces such batches from decoded Parquet. `transform` is the file's
/// transform from scan metadata ([`ScanFile::transform`]); it adds partition values and renames
/// physical columns to logical ones. `None` returns `physical_data` unchanged.
///
/// AXON(arrow-only): `transform_to_logical` without the `Engine` requirement.
pub fn transform_to_logical_with_handler(
    evaluation_handler: &dyn EvaluationHandler,
    physical_data: Box<dyn EngineData>,
    physical_schema: &SchemaRef,
    logical_schema: &Schema,
    transform: Option<ExpressionRef>,
) -> KernelResult<Box<dyn EngineData>> {
    match transform {
        Some(transform) => evaluation_handler
            .new_expression_evaluator(
                physical_schema.clone(),
                transform,
                logical_schema.share_selected_fields(|_| true).into(),
            )?
            .evaluate(physical_data.as_ref()),
        None => Ok(physical_data),
    }
}

/// A `ScanFile` represents information about one file that needs to be scanned to read a table.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanFile {
    /// Path to the file
    pub path: String,
    /// Size of the file
    pub size: i64,
    /// The time the file was created, as milliseconds since the epoch
    pub modification_time: i64,
    /// Statistics about the file
    pub stats: Option<Stats>,
    /// A [`DvInfo`] struct, which allows getting the selection vector for this file
    pub dv_info: DvInfo,
    /// An optional expression that, if present, _must_ be applied to physical data to convert it
    /// to the correct logical format
    pub transform: Option<ExpressionRef>,
    /// a `HashMap<String, String>` which map partition names to the value they have in this file
    pub partition_values: HashMap<String, String>,
}

impl ScanFile {
    /// Returns this file's deletion vector descriptor, or `None` if the file has no deletion
    /// vector. Equivalent to [`DvInfo::deletion_vector_descriptor`] on [`Self::dv_info`].
    pub fn deletion_vector_descriptor(&self) -> Option<&DeletionVectorDescriptor> {
        self.dv_info.deletion_vector_descriptor()
    }
}

pub type ScanCallback<T> = fn(context: &mut T, scan_file: ScanFile);

/// Request that the kernel call a callback on each valid file that needs to be read for the
/// scan.
///
/// The arguments to the callback are:
/// * `context`: an `&mut context` argument. this can be anything that engine needs to pass through
///   to each call
/// * `scan_file`: a [`ScanFile`] struct with all the information about the file. Its
///   [`ScanFile::deletion_vector_descriptor`] borrows the file's deletion vector descriptor.
///
/// ## Context
/// A note on the `context`. This can be any value the engine wants. This function takes ownership
/// of the passed arg, but then returns it, so the engine can repeatedly call `visit_scan_files`
/// with the same context.
///
/// ## Example
/// ```ignore
/// let mut context = [my context];
/// for res in scan_metadata_iter { // scan metadata iterator from scan.scan_metadata()
///     let scan_metadata = res?;
///     context = scan_metadata.visit_scan_files(
///        context,
///        my_callback,
///     )?;
/// }
/// ```
impl ScanMetadata {
    pub fn visit_scan_files<T>(&self, context: T, callback: ScanCallback<T>) -> KernelResult<T> {
        let mut visitor = ScanFileVisitor {
            callback,
            transforms: &self.scan_file_transforms,
            context,
        };
        visitor.visit_rows_of(&self.scan_files)?;
        Ok(visitor.context)
    }
}
// add some visitor magic for engines
struct ScanFileVisitor<'a, T> {
    callback: ScanCallback<T>,
    transforms: &'a [Option<ExpressionRef>],
    context: T,
}
impl<T> FilteredRowVisitor for ScanFileVisitor<'_, T> {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        static NAMES_AND_TYPES: LazyLock<ColumnNamesAndTypes> =
            LazyLock::new(|| SCAN_ROW_SCHEMA.leaves(None));
        NAMES_AND_TYPES.as_ref()
    }
    fn visit_filtered<'a>(
        &mut self,
        getters: &[&'a dyn GetData<'a>],
        rows: RowIndexIterator<'_>,
    ) -> KernelResult<()> {
        require!(
            getters.len() == 14,
            KernelError::InternalError(format!(
                "Wrong number of ScanFileVisitor getters: {}",
                getters.len()
            ))
        );
        for row_index in rows {
            // Since path column is required, use it to detect presence of an Add action
            if let Some(path) = getters[0].get_opt(row_index, "scanFile.path")? {
                let size = getters[1].get(row_index, "scanFile.size")?;
                let modification_time: i64 = getters[2].get(row_index, "add.modificationTime")?;
                let stats: Option<String> = getters[3].get_opt(row_index, "scanFile.stats")?;
                let stats: Option<Stats> =
                    stats.and_then(|json| match serde_json::from_str(json.as_str()) {
                        Ok(stats) => Some(stats),
                        Err(e) => {
                            warn!("Invalid stats string in Add file {json}: {}", e);
                            None
                        }
                    });

                let dv_index = SCAN_ROW_SCHEMA
                    .index_of("deletionVector")
                    .ok_or_else(|| KernelError::missing_column("deletionVector"))?;
                let deletion_vector = visit_deletion_vector_at(row_index, &getters[dv_index..])?;
                let dv_info = DvInfo { deletion_vector };
                let partition_values =
                    getters[9].get(row_index, "scanFile.fileConstantValues.partitionValues")?;
                let scan_file = ScanFile {
                    path,
                    size,
                    modification_time,
                    stats,
                    dv_info,
                    transform: get_transform_for_row(row_index, self.transforms),
                    partition_values,
                };
                (self.callback)(&mut self.context, scan_file)
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rstest::rstest;

    use crate::actions::deletion_vector::{DeletionVectorDescriptor, DeletionVectorStorageType};
    use crate::arrow::array::{AsArray as _, Int32Array, RecordBatch};
    use crate::arrow::datatypes::{
        DataType as ArrowDataType, Field as ArrowField, Int32Type, Schema as ArrowSchema,
    };
    use crate::engine::CountingEngine;
    use crate::engine::arrow_data::ArrowEngineData;
    use crate::engine::arrow_expression::ArrowEvaluationHandler;
    use crate::engine::sync::SyncEngine;
    use crate::expressions::{Expression, ExpressionStructPatchBuilder, lit};
    use crate::scan::COMMIT_READ_SCHEMA;
    use crate::scan::state::{
        DvInfo, ScanFile, transform_to_logical, transform_to_logical_with_handler,
    };
    use crate::scan::test_utils::{add_batch_simple, run_with_validate_callback};
    use crate::schema::{DataType, StructField, StructType};
    use crate::{EngineData, KernelError, KernelResult};

    /// Without a transform the physical batch is returned as is, and no engine handler operation
    /// runs.
    #[test]
    fn transform_to_logical_without_transform_does_not_touch_the_engine() {
        let engine = CountingEngine::new_no_io(Arc::new(SyncEngine::new()));
        let schema = ArrowSchema::new(vec![ArrowField::new("a", ArrowDataType::Int32, true)]);
        let column = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let batch = RecordBatch::try_new(schema.into(), vec![column]).unwrap();
        let physical_schema = Arc::new(StructType::new_unchecked([StructField::nullable(
            "a",
            DataType::INTEGER,
        )]));
        let data = transform_to_logical(
            &engine,
            Box::new(ArrowEngineData::new(batch.clone())),
            &physical_schema,
            &physical_schema,
            None,
        )
        .unwrap();
        let data = ArrowEngineData::try_from_engine_data(data).unwrap();
        assert_eq!(data.record_batch(), &batch);
        engine.assert_no_io();
    }

    /// A physical column `col-1` becomes logical `id`, and a partition literal is inserted after
    /// it, as a column-mapped, partitioned table's per-file transform does.
    #[rstest]
    fn transform_to_logical_with_handler_matches_engine_path(
        #[values(true, false)] with_transform: bool,
    ) {
        let physical_schema = Arc::new(StructType::new_unchecked([StructField::nullable(
            "col-1",
            DataType::INTEGER,
        )]));
        let (logical_schema, transform) = if with_transform {
            let schema = StructType::new_unchecked([
                StructField::nullable("id", DataType::INTEGER),
                StructField::nullable("part", DataType::INTEGER),
            ]);
            let patch = ExpressionStructPatchBuilder::new().insert_after("col-1", lit(7));
            (
                schema,
                Some(Arc::new(Expression::struct_patch(patch).unwrap())),
            )
        } else {
            (physical_schema.as_ref().clone(), None)
        };
        let physical_batch = || -> Box<dyn EngineData> {
            let schema =
                ArrowSchema::new(vec![ArrowField::new("col-1", ArrowDataType::Int32, true)]);
            let column = Arc::new(Int32Array::from(vec![1, 2, 3]));
            let batch = RecordBatch::try_new(schema.into(), vec![column]).unwrap();
            Box::new(ArrowEngineData::new(batch))
        };

        let with_handler = transform_to_logical_with_handler(
            &ArrowEvaluationHandler,
            physical_batch(),
            &physical_schema,
            &logical_schema,
            transform.clone(),
        )
        .unwrap();
        let with_engine = transform_to_logical(
            &SyncEngine::new(),
            physical_batch(),
            &physical_schema,
            &logical_schema,
            transform,
        )
        .unwrap();

        let with_handler = ArrowEngineData::try_from_engine_data(with_handler).unwrap();
        let with_engine = ArrowEngineData::try_from_engine_data(with_engine).unwrap();
        assert_eq!(with_handler.record_batch(), with_engine.record_batch());
        let batch = with_handler.record_batch();
        let names: Vec<_> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        let first: Vec<_> = batch.column(0).as_primitive::<Int32Type>().iter().collect();
        assert_eq!(first, [Some(1), Some(2), Some(3)]);
        if with_transform {
            assert_eq!(names, ["id", "part"]);
            let part: Vec<_> = batch.column(1).as_primitive::<Int32Type>().iter().collect();
            assert_eq!(part, [Some(7), Some(7), Some(7)]);
        } else {
            assert_eq!(names, ["col-1"]);
        }
    }

    #[rstest]
    #[case::negative(-1)]
    #[case::minimum(i64::MIN)]
    fn test_cardinality_rejects_negative_count(#[case] cardinality: i64) {
        let dv_info = DvInfo::from(DeletionVectorDescriptor {
            storage_type: DeletionVectorStorageType::Inline,
            path_or_inline_dv: String::new(),
            offset: None,
            size_in_bytes: 0,
            cardinality,
        });

        let error = dv_info.cardinality().unwrap_err();
        assert!(matches!(&error, KernelError::DeletionVector(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "Deletion Vector error: cardinality must be non-negative"
        );
    }

    #[test]
    fn deletion_vector_descriptor_is_none_without_vector() {
        let dv_info = DvInfo::default();
        assert_eq!(dv_info.deletion_vector_descriptor(), None);
    }

    #[rstest]
    #[case::inline(DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::Inline,
        "^Bg9^0rr910000000000iXQKl0rr91000005c8Xg##093",
        None,
        34,
        1,
    ))]
    #[case::relative_uuid(DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::PersistedRelative,
        "ab^-aqEH.-t@S}K{vb[*k^",
        Some(4),
        40,
        6,
    ))]
    #[case::absolute_path(DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::PersistedAbsolute,
        "s3://mytable/deletion_vector_d2c639aa-8816-431a-aaf6-d3fe2512ff61.bin",
        Some(1),
        36,
        2,
    ))]
    fn deletion_vector_descriptor_borrows_stored_descriptor(
        #[case] descriptor: KernelResult<DeletionVectorDescriptor>,
    ) {
        let descriptor = descriptor.unwrap();
        let dv_info = DvInfo::from(descriptor.clone());

        let borrowed = dv_info.deletion_vector_descriptor().unwrap();

        assert_eq!(borrowed, &descriptor);
        assert!(std::ptr::eq(
            borrowed,
            dv_info.deletion_vector.as_ref().unwrap()
        ));
        assert!(dv_info.has_vector());
        assert_eq!(
            dv_info.cardinality().unwrap(),
            Some(descriptor.cardinality as u64)
        );
    }

    #[test]
    fn dv_info_serde_json_round_trips() {
        // The absent case serializes as a `deletion_vector: null` wrapper and round-trips to None.
        let empty = DvInfo::default();
        let empty_json = serde_json::to_string(&empty).unwrap();
        assert_eq!(empty_json, r#"{"deletion_vector":null}"#);
        assert_eq!(serde_json::from_str::<DvInfo>(&empty_json).unwrap(), empty);

        // The present case pins the exact wire shape: snake_case wrapper, camelCase descriptor.
        let dv_info = DvInfo::from(DeletionVectorDescriptor {
            storage_type: DeletionVectorStorageType::PersistedAbsolute,
            path_or_inline_dv:
                "s3://mytable/deletion_vector_d2c639aa-8816-431a-aaf6-d3fe2512ff61.bin".to_string(),
            offset: Some(4),
            size_in_bytes: 40,
            cardinality: 6,
        });
        let json = serde_json::to_string(&dv_info).unwrap();
        assert_eq!(
            json,
            r#"{"deletion_vector":{"storageType":"p","pathOrInlineDv":"s3://mytable/deletion_vector_d2c639aa-8816-431a-aaf6-d3fe2512ff61.bin","offset":4,"sizeInBytes":40,"cardinality":6}}"#
        );
        assert_eq!(serde_json::from_str::<DvInfo>(&json).unwrap(), dv_info);
    }

    #[test]
    fn dv_info_deserialize_rejects_invalid_nested_descriptor() {
        // Validation runs through `DeletionVectorDescriptor::try_from`, so an inline descriptor
        // carrying an offset (forbidden by the protocol) must fail to deserialize.
        let invalid = r#"{"deletion_vector":{"storageType":"i","pathOrInlineDv":"","offset":1,"sizeInBytes":0,"cardinality":0}}"#;
        assert!(serde_json::from_str::<DvInfo>(invalid).is_err());
    }

    #[cfg(feature = "adaptive-metadata-in-dev")]
    #[test]
    fn dv_info_serde_json_round_trips_unencoded_relative() {
        let descriptor = DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::PersistedUnencodedRelative,
            "data/deletion_vector_x.bin",
            Some(1),
            4,
            2,
        )
        .unwrap();
        let dv_info = DvInfo::from(descriptor);
        let json = serde_json::to_string(&dv_info).unwrap();
        assert_eq!(serde_json::from_str::<DvInfo>(&json).unwrap(), dv_info);
    }

    #[derive(Clone)]
    struct TestContext {
        id: usize,
    }

    fn validate_visit(context: &mut TestContext, scan_file: ScanFile) {
        assert_eq!(
            scan_file.path,
            "part-00000-fae5310a-a37d-4e51-827b-c3d5516560ca-c000.snappy.parquet"
        );
        assert_eq!(scan_file.size, 635);
        assert_eq!(scan_file.modification_time, 1677811178336);
        assert!(scan_file.stats.is_some());
        assert_eq!(scan_file.stats.as_ref().unwrap().num_records, 10);
        assert_eq!(
            scan_file.partition_values.get("date"),
            Some(&"2017-12-10".to_string())
        );
        assert_eq!(scan_file.partition_values.get("non-existent"), None);
        assert_eq!(scan_file.dv_info.cardinality().unwrap(), Some(2_u64));
        assert!(scan_file.dv_info.deletion_vector.is_some());
        let descriptor = scan_file.deletion_vector_descriptor().unwrap();
        assert_eq!(
            descriptor.storage_type,
            DeletionVectorStorageType::PersistedRelative
        );
        assert_eq!(descriptor.path_or_inline_dv, "vBn[lx{q8@P<9BNH/isA");
        assert_eq!(descriptor.offset, Some(1));
        assert_eq!(descriptor.size_in_bytes, 36);
        assert_eq!(descriptor.cardinality, 2);
        assert!(std::ptr::eq(
            descriptor,
            scan_file.dv_info.deletion_vector.as_ref().unwrap()
        ));
        let dv = scan_file.dv_info.deletion_vector.unwrap();
        assert_eq!(dv.legacy_unique_id(), "uvBn[lx{q8@P<9BNH/isA@1");
        assert!(scan_file.transform.is_none());
        assert_eq!(context.id, 2);
    }

    #[test]
    fn test_simple_visit_scan_metadata() {
        let context = TestContext { id: 2 };
        run_with_validate_callback(
            vec![add_batch_simple(COMMIT_READ_SCHEMA.clone())],
            None, // not testing schema
            None, // not testing transform
            &[true, false],
            context,
            validate_visit,
        );
    }
}
