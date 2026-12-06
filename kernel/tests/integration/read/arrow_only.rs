//! Reads tables through the Arrow-only entry points an engine without the default engine uses
//! (scan metadata, a [`ParquetReadPlan`] over Parquet decoded outside kernel, and
//! [`transform_to_logical_with_handler`] with [`ArrowEvaluationHandler`]) and checks the rows equal
//! the default engine's [`Scan::execute`] output.
//!
//! [`Scan::execute`]: delta_kernel::scan::Scan::execute

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use delta_kernel::actions::deletion_vector::split_vector;
use delta_kernel::arrow::array::{BooleanArray, RecordBatch};
use delta_kernel::arrow::compute::{concat_batches, filter_record_batch};
use delta_kernel::arrow::datatypes::Schema as ArrowSchema;
use delta_kernel::engine::arrow_conversion::TryFromKernel as _;
use delta_kernel::engine::arrow_data::{ArrowEngineData, EngineDataArrowExt as _};
use delta_kernel::engine::arrow_expression::ArrowEvaluationHandler;
use delta_kernel::engine::parquet_read_plan::{ParquetFieldMatching, ParquetReadPlan};
use delta_kernel::parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ParquetRecordBatchReaderBuilder,
};
use delta_kernel::scan::state::{ScanFile, transform_to_logical_with_handler};
use delta_kernel::table_features::ColumnMappingMode;
use delta_kernel::{Engine, Snapshot};
use rstest::rstest;
use test_utils::load_test_data;
use url::Url;

/// Reads the latest snapshot with the default engine.
fn read_with_default_engine(engine: Arc<dyn Engine>, table_root: &Url) -> RecordBatch {
    let snapshot = Snapshot::builder_for(table_root.as_str())
        .build(engine.as_ref())
        .unwrap();
    let scan = snapshot.scan_builder().build().unwrap();
    let schema = Arc::new(ArrowSchema::try_from_kernel(scan.logical_schema().as_ref()).unwrap());
    let batches: Vec<RecordBatch> = scan
        .execute(engine)
        .unwrap()
        .map(|data| data.unwrap().try_into_record_batch().unwrap())
        .collect();
    concat_batches(&schema, &batches).unwrap()
}

/// Reads the latest snapshot as an Arrow-only reader does: kernel supplies the scan files, their
/// transforms and deletion vectors; the reader decodes each Parquet file itself and uses only
/// the Arrow-only APIs to produce logical rows.
fn read_with_arrow_only_apis(
    engine: &dyn Engine,
    table_root: &Url,
) -> (ColumnMappingMode, RecordBatch) {
    let snapshot = Snapshot::builder_for(table_root.as_str())
        .build(engine)
        .unwrap();
    let column_mapping_mode = snapshot.table_configuration().column_mapping_mode();
    let matching = ParquetFieldMatching::from(column_mapping_mode);
    let scan = snapshot.scan_builder().build().unwrap();
    let physical_schema = scan.physical_schema().clone();
    let logical_schema = scan.logical_schema().clone();

    let mut files: Vec<ScanFile> = Vec::new();
    for scan_metadata in scan.scan_metadata(engine).unwrap() {
        files = scan_metadata
            .unwrap()
            .visit_scan_files(files, |files, file| files.push(file))
            .unwrap();
    }

    let mut batches = Vec::new();
    for file in files {
        let location = table_root.join(&file.path).unwrap();
        let bytes = Bytes::from(std::fs::read(location.to_file_path().unwrap()).unwrap());
        let metadata =
            ArrowReaderMetadata::load(&bytes, ParquetReadPlan::arrow_reader_options()).unwrap();
        let plan = ParquetReadPlan::try_new(physical_schema.clone(), &metadata, matching).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes, metadata)
            .with_projection(plan.projection_mask())
            .build()
            .unwrap();
        let mut selection = file
            .dv_info
            .get_selection_vector(engine, table_root)
            .unwrap();
        for batch in reader {
            let physical = plan
                .fixup(batch.unwrap(), None, Some(location.as_str()))
                .unwrap();
            let num_rows = physical.record_batch().num_rows();
            let logical = transform_to_logical_with_handler(
                &ArrowEvaluationHandler,
                Box::new(physical),
                &physical_schema,
                &logical_schema,
                file.transform.clone(),
            )
            .unwrap();
            let logical: RecordBatch = ArrowEngineData::try_from_engine_data(logical)
                .unwrap()
                .record_batch()
                .clone();
            // As `Scan::execute` does: the head of the file's selection vector covers this batch,
            // and rows past its end are kept.
            let mut keep = selection.take();
            selection = split_vector(keep.as_mut(), num_rows, None);
            let logical = match keep {
                Some(mut keep) => {
                    keep.resize(num_rows, true);
                    filter_record_batch(&logical, &BooleanArray::from(keep)).unwrap()
                }
                None => logical,
            };
            batches.push(logical);
        }
    }
    let schema = Arc::new(ArrowSchema::try_from_kernel(logical_schema.as_ref()).unwrap());
    (
        column_mapping_mode,
        concat_batches(&schema, &batches).unwrap(),
    )
}

fn assert_same_rows(table_path: &Path, expected_mode: ColumnMappingMode) {
    let table_root = Url::from_directory_path(std::fs::canonicalize(table_path).unwrap()).unwrap();
    let engine = test_utils::create_default_engine(&table_root).unwrap();

    let expected = read_with_default_engine(engine.clone(), &table_root);
    let (mode, actual) = read_with_arrow_only_apis(engine.as_ref(), &table_root);

    assert_eq!(mode, expected_mode);
    assert!(expected.num_rows() > 0);
    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual, expected);
}

#[rstest]
#[case::column_mapping_name("table-with-columnmapping-mode-name", ColumnMappingMode::Name)]
#[case::column_mapping_id("table-with-columnmapping-mode-id", ColumnMappingMode::Id)]
#[case::partitioned_id("data-reader-timestamp_ntz-id-mode", ColumnMappingMode::Id)]
#[case::partitioned_name("data-reader-timestamp_ntz-name-mode", ColumnMappingMode::Name)]
#[case::nested_struct("data-reader-nested-struct", ColumnMappingMode::None)]
#[case::partition_value_types("data-reader-partition-values", ColumnMappingMode::None)]
#[case::dv_column_mapping_name("dv-with-columnmapping", ColumnMappingMode::Name)]
#[case::dv_partitioned("dv-partitioned-with-checkpoint", ColumnMappingMode::None)]
fn arrow_only_read_matches_default_engine_on_golden_table(
    #[case] table: &str,
    #[case] mode: ColumnMappingMode,
) {
    let dir = load_test_data("tests/golden_data", table).unwrap();
    assert_same_rows(&dir.path().join(table).join("delta"), mode);
}

#[rstest]
#[case::partitioned("basic_partitioned", ColumnMappingMode::None)]
#[case::partitioned_nulls("mixed-nulls", ColumnMappingMode::None)]
#[case::decimal_partitions("basic-decimal-table", ColumnMappingMode::None)]
#[case::timestamp_ntz_partitions("data-reader-timestamp_ntz", ColumnMappingMode::None)]
#[case::dv("table-with-dv-small", ColumnMappingMode::None)]
fn arrow_only_read_matches_default_engine_on_test_table(
    #[case] table: &str,
    #[case] mode: ColumnMappingMode,
) {
    assert_same_rows(&Path::new("./tests/data").join(table), mode);
}

#[rstest]
#[case::column_mapping_id("cdf-column-mapping-id-mode", ColumnMappingMode::Id)]
#[case::column_mapping_name("cdf-column-mapping-name-mode", ColumnMappingMode::Name)]
fn arrow_only_read_matches_default_engine_on_archived_test_table(
    #[case] table: &str,
    #[case] mode: ColumnMappingMode,
) {
    let dir = load_test_data("./tests/data", table).unwrap();
    assert_same_rows(&dir.path().join(table), mode);
}
