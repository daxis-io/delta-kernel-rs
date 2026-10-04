//! Lower admitted checkpoint leaf files to the caller's Parquet reader.

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Schema};
use datafusion::common::{Column, DataFusionError, Result, ScalarValue};
use datafusion::datasource::provider_as_source;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::logical_expr::{Expr, LogicalPlan, LogicalPlanBuilder};
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource::{PartitionedFile, TableSchema};
use datafusion_datasource_parquet::source::ParquetSource;
use datafusion_datasource_parquet::ParquetFileReaderFactory;
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use delta_kernel::expressions::Scalar;
use delta_kernel::plans::ir::nodes::ScanParquet;
use delta_kernel::tasks::{FileDescriptor, LogIdentityManifest};

use crate::json_scan::{nullable_metadata_field, MetadataPlanTable};

pub(crate) fn lower_checkpoint_leaf(
    scan: &ScanParquet,
    manifest: &LogIdentityManifest,
    sidecars: &[FileDescriptor],
    reader: Arc<dyn ParquetFileReaderFactory>,
) -> Result<LogicalPlan> {
    let Some(first) = scan.files.first() else {
        return Err(DataFusionError::Plan(
            "checkpoint identity is missing".into(),
        ));
    };
    let [Scalar::Long(version)] = first.file_constants.as_slice() else {
        return Err(DataFusionError::Plan(
            "checkpoint version constant is missing".into(),
        ));
    };
    if scan.file_constant_columns != ["version"]
        || scan.schema.fields().any(|field| field.is_metadata_column())
    {
        return Err(DataFusionError::Plan(
            "checkpoint descriptor mismatch".into(),
        ));
    }
    let declared: Schema = scan.schema.as_ref().try_into_arrow()?;
    let version_field = declared.field_with_name("version")?;
    if version_field.data_type() != &DataType::Int64 {
        return Err(DataFusionError::Plan(
            "checkpoint version must be Int64".into(),
        ));
    }
    let file_schema = Arc::new(Schema::new(
        declared
            .fields()
            .iter()
            .filter(|field| field.name() != "version")
            .map(nullable_metadata_field)
            .collect::<Vec<_>>(),
    ));
    let table_schema = TableSchema::builder(file_schema)
        .with_table_partition_cols(vec![Arc::new(version_field.clone())])
        .build();
    let source =
        Arc::new(ParquetSource::new(table_schema).with_parquet_file_reader_factory(reader));
    let admitted = if sidecars.is_empty() {
        manifest.files()
    } else {
        sidecars
    };
    let mut admitted_files = admitted
        .iter()
        .filter(|file| file.path.ends_with(".parquet"));
    let selected_checkpoint_version = manifest
        .files()
        .iter()
        .find_map(|file| checkpoint_version(file.path.rsplit('/').next().unwrap_or_default()));
    let mut partitioned = Vec::with_capacity(scan.files.len());
    for file in &scan.files {
        let admitted = admitted_files
            .next()
            .ok_or_else(|| DataFusionError::Plan("checkpoint identity is missing".into()))?;
        let name = admitted.path.rsplit('/').next().unwrap_or_default();
        if (sidecars.is_empty() && checkpoint_version(name) != Some(*version))
            || (!sidecars.is_empty() && Some(*version) != selected_checkpoint_version)
            || file.file_constants.as_slice() != [Scalar::Long(*version)]
            || file.meta.location.as_str() != admitted.path
            || file.meta.size != admitted.size
            || file.meta.last_modified != admitted.modification_time
        {
            return Err(DataFusionError::Plan(
                "checkpoint descriptor mismatch".into(),
            ));
        }
        let mut part = PartitionedFile::new_from_meta(object_store::ObjectMeta {
            location: object_store::path::Path::from_url_path(file.meta.location.path())?,
            size: admitted.size,
            last_modified: chrono::DateTime::from_timestamp_millis(admitted.modification_time)
                .ok_or_else(|| DataFusionError::Plan("checkpoint timestamp range".into()))?,
            e_tag: None,
            version: None,
        });
        part.partition_values = vec![ScalarValue::Int64(Some(*version))];
        partitioned.push(part);
    }
    if admitted_files.next().is_some() {
        return Err(DataFusionError::Plan(
            "checkpoint descriptor count mismatch".into(),
        ));
    }
    let mut origin = first.meta.location.clone();
    origin.set_path("/");
    let config = FileScanConfigBuilder::new(ObjectStoreUrl::try_from_url(origin)?, source)
        .with_file_group(FileGroup::new(partitioned))
        .with_batch_size(Some(1))
        .build();
    let schema = Arc::clone(config.file_source.table_schema().table_schema());
    let provider = Arc::new(MetadataPlanTable { schema, config });
    LogicalPlanBuilder::scan("kernel_checkpoint", provider_as_source(provider), None)?
        .project(
            declared
                .fields()
                .iter()
                .map(|field| Expr::Column(Column::new_unqualified(field.name())))
                .collect::<Vec<_>>(),
        )?
        .build()
}

fn checkpoint_version(name: &str) -> Option<i64> {
    let (digits, suffix) = name.split_once(".checkpoint.")?;
    if digits.len() != 20 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    if suffix != "parquet" {
        let stem = suffix
            .strip_suffix(".parquet")
            .or_else(|| suffix.strip_suffix(".json"))?;
        if stem.len() == 36
            && stem.bytes().enumerate().all(|(index, byte)| {
                if [8, 13, 18, 23].contains(&index) {
                    byte == b'-'
                } else {
                    byte.is_ascii_hexdigit()
                }
            })
        {
            return digits.parse().ok();
        }
        let (part, total) = stem.split_once('.')?;
        if part.len() != 10
            || total.len() != 10
            || !part.bytes().all(|byte| byte.is_ascii_digit())
            || !total.bytes().all(|byte| byte.is_ascii_digit())
            || part.parse::<u32>().ok()? == 0
            || part.parse::<u32>().ok()? > total.parse::<u32>().ok()?
        {
            return None;
        }
    }
    digits.parse().ok()
}
