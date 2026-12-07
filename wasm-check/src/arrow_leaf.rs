//! Axon's scan leaf on kernel's Arrow-only pieces (`arrow-leaf` feature).
//!
//! The leaf decodes Parquet itself, then uses kernel for everything after decoding: the strict
//! [`ParquetReadPlan`] matches file fields and aligns batches to the scan's physical schema,
//! [`transform_to_logical_with_handler`] applies the per-file transform (partition values and
//! column mapping renames) with [`ArrowEvaluationHandler`], and the same handler evaluates the
//! residual predicate. None of this needs kernel's Parquet I/O, object_store, the default engine,
//! Tokio or TLS. `tests/arrow_leaf.rs` runs these functions natively and, through
//! `wasm-bindgen-test-runner`, on wasm32-unknown-unknown.

use std::collections::HashMap;
use std::sync::Arc;

use bytes::Bytes;
use delta_kernel::arrow::array::{
    Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray,
};
use delta_kernel::arrow::datatypes::{
    DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema,
};
use delta_kernel::engine::arrow_conversion::{TryFromArrow as _, TryIntoArrow as _};
use delta_kernel::engine::arrow_data::ArrowEngineData;
use delta_kernel::engine::arrow_expression::ArrowEvaluationHandler;
use delta_kernel::engine::parquet_read_plan::{ParquetFieldMatching, ParquetReadPlan};
use delta_kernel::expressions::{ColumnName, Expression, ExpressionStructPatchBuilder, Scalar};
use delta_kernel::parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ParquetRecordBatchReaderBuilder,
};
use delta_kernel::parquet::arrow::{ArrowSchemaConverter, ArrowWriter};
use delta_kernel::scan::state::transform_to_logical_with_handler;
use delta_kernel::schema::{
    ColumnMetadataKey, DataType, MetadataValue, SchemaRef, StructField, StructType,
};
use delta_kernel::{EngineData, EvaluationHandler as _, KernelError, KernelResult, Predicate};

/// The Arrow field metadata key that carries a Parquet field ID.
const PARQUET_FIELD_ID: &str = "PARQUET:field_id";
/// The partition value the transform inserts.
pub const PARTITION_VALUE: &str = "2026-12-06";

/// A column-mapped (`id` mode) table: the physical schema kernel requests from each file, and the
/// logical schema with a `part` partition column.
pub fn schemas() -> KernelResult<(SchemaRef, SchemaRef)> {
    let physical = StructType::try_new([
        with_field_id(StructField::nullable("col-id", DataType::LONG), 1),
        with_field_id(StructField::nullable("col-name", DataType::STRING), 2),
    ])?;
    let logical = StructType::try_new([
        StructField::nullable("id", DataType::LONG),
        StructField::nullable("part", DataType::STRING),
        StructField::nullable("name", DataType::STRING),
    ])?;
    Ok((Arc::new(physical), Arc::new(logical)))
}

/// The per-file transform kernel's scan metadata carries for this table: insert the partition
/// literal after `col-id`. The output schema renames the physical columns positionally.
pub fn partition_transform() -> KernelResult<Expression> {
    Expression::struct_patch(
        ExpressionStructPatchBuilder::new()
            .insert_after("col-id", Expression::literal(PARTITION_VALUE)),
    )
}

/// A physical batch aligned to [`schemas`]'s physical schema, converted to Arrow by kernel.
pub fn physical_batch(ids: &[i64], names: &[&str]) -> KernelResult<ArrowEngineData> {
    let (physical, _) = schemas()?;
    let arrow_schema: ArrowSchema = physical.as_ref().try_into_arrow()?;
    // Round-trip the converted schema to check both conversion directions.
    let round_trip = StructType::try_from_arrow(&arrow_schema)?;
    if round_trip.field_names().collect::<Vec<_>>() != physical.field_names().collect::<Vec<_>>() {
        return Err(KernelError::generic(
            "Arrow schema round trip changed field names",
        ));
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(ids.to_vec())),
        Arc::new(StringArray::from(names.to_vec())),
    ];
    Ok(ArrowEngineData::new(RecordBatch::try_new(
        Arc::new(arrow_schema),
        columns,
    )?))
}

/// Converts `physical` to logical rows with [`partition_transform`] and kernel's Arrow evaluator.
pub fn to_logical(physical: ArrowEngineData) -> KernelResult<RecordBatch> {
    let (physical_schema, logical_schema) = schemas()?;
    let logical = transform_to_logical_with_handler(
        &ArrowEvaluationHandler,
        Box::new(physical),
        &physical_schema,
        &logical_schema,
        Some(Arc::new(partition_transform()?)),
    )?;
    Ok(ArrowEngineData::try_from_engine_data(logical)?
        .record_batch()
        .clone())
}

/// Evaluates the residual predicate `id > 1 AND part = PARTITION_VALUE` on logical rows.
pub fn residual_filter(logical: RecordBatch) -> KernelResult<BooleanArray> {
    let (_, logical_schema) = schemas()?;
    let predicate = Predicate::and(
        Predicate::gt(
            Expression::column(ColumnName::new(["id"])),
            Expression::literal(1_i64),
        ),
        Predicate::eq(
            Expression::column(ColumnName::new(["part"])),
            Expression::literal(PARTITION_VALUE),
        ),
    );
    let evaluator =
        ArrowEvaluationHandler.new_predicate_evaluator(logical_schema, Arc::new(predicate))?;
    let result = evaluator.evaluate(&ArrowEngineData::new(logical))?;
    let result = ArrowEngineData::try_from_engine_data(result)?;
    result
        .record_batch()
        .column(0)
        .as_any()
        .downcast_ref::<BooleanArray>()
        .cloned()
        .ok_or_else(|| KernelError::generic("predicate result is not boolean"))
}

/// A constant column built with [`Scalar::to_array`], as a leaf materializes a partition value.
pub fn partition_column(num_rows: usize) -> KernelResult<ArrayRef> {
    Scalar::from(PARTITION_VALUE).to_array(num_rows)
}

/// The Arrow schema of a data file whose `col-name` carries `name_field_id` instead of the
/// table's ID 2.
pub fn file_schema(name_field_id: i32) -> ArrowSchema {
    let field = |name: &str, data_type, id: i32| {
        ArrowField::new(name, data_type, true).with_metadata(HashMap::from([(
            PARQUET_FIELD_ID.to_string(),
            id.to_string(),
        )]))
    };
    ArrowSchema::new(vec![
        field("col-id", ArrowDataType::Int64, 1),
        field("col-name", ArrowDataType::Utf8, name_field_id),
    ])
}

/// Plans a read of the physical schema from a synthetic file schema, without any file bytes.
pub fn plan_for_file_schema(
    file_schema: &ArrowSchema,
    matching: ParquetFieldMatching,
) -> KernelResult<ParquetReadPlan> {
    let (physical, _) = schemas()?;
    let parquet_schema = ArrowSchemaConverter::new().convert(file_schema)?;
    ParquetReadPlan::try_new_from_schemas(physical, file_schema, &parquet_schema, matching)
}

/// Writes one batch of `file_schema` as an in-memory Parquet file.
pub fn write_parquet(file_schema: ArrowSchema, ids: &[i64], names: &[&str]) -> KernelResult<Bytes> {
    let file_schema = Arc::new(file_schema);
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from(ids.to_vec())),
        Arc::new(StringArray::from(names.to_vec())),
    ];
    let batch = RecordBatch::try_new(file_schema.clone(), columns)?;
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, file_schema, None)?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(bytes.into())
}

/// Decodes `file` with the projection of a strict plan, aligns each batch to the physical schema
/// and converts it to logical rows: the leaf's whole per-file path after I/O.
pub fn read_logical(file: Bytes, matching: ParquetFieldMatching) -> KernelResult<Vec<RecordBatch>> {
    let (physical, _) = schemas()?;
    let metadata = ArrowReaderMetadata::load(&file, ParquetReadPlan::arrow_reader_options())?;
    let plan = ParquetReadPlan::try_new(physical, &metadata, matching)?;
    let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata)
        .with_projection(plan.projection_mask())
        .build()?;
    reader
        .map(|batch| to_logical(plan.fixup(batch?, None, None)?))
        .collect()
}

/// The values of string column `name` in `batch`; `None` for nulls.
pub fn strings(batch: &RecordBatch, name: &str) -> Vec<Option<String>> {
    let Some(column) = batch.column_by_name(name) else {
        return Vec::new();
    };
    let Some(column) = column.as_any().downcast_ref::<StringArray>() else {
        return Vec::new();
    };
    (0..column.len())
        .map(|i| column.is_valid(i).then(|| column.value(i).to_string()))
        .collect()
}

/// The values of `i64` column `name` in `batch`; `None` for nulls.
pub fn longs(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let Some(column) = batch.column_by_name(name) else {
        return Vec::new();
    };
    let Some(column) = column.as_any().downcast_ref::<Int64Array>() else {
        return Vec::new();
    };
    (0..column.len())
        .map(|i| column.is_valid(i).then(|| column.value(i)))
        .collect()
}

/// Keeps `EngineData` in the public surface this crate checks: the leaf hands kernel opaque data.
pub fn row_count(data: &dyn EngineData) -> usize {
    data.len()
}

fn with_field_id(field: StructField, id: i64) -> StructField {
    field.with_metadata([(
        ColumnMetadataKey::ParquetFieldId.as_ref(),
        MetadataValue::Number(id),
    )])
}
