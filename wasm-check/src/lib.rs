//! Compile-only downstream consumer of `delta_kernel` for `wasm32-unknown-unknown`.
//!
//! This crate depends on kernel with `default-features = false`. Its default `coordinator` feature
//! adds kernel `internal-api`, the feature set of Axon's scan coordinator planning types; without
//! it, kernel builds with no features, as for Axon's scan leaf. It calls the APIs those components
//! rely on, so `cargo check --target wasm32-unknown-unknown` fails if any of them stops building
//! for that target. The `arrow-leaf` feature adds kernel's Arrow-only pieces in [`arrow_leaf`],
//! which `tests/arrow_leaf.rs` also runs. `AXON.md` at the repository root documents the commands.

#[cfg(feature = "arrow-leaf")]
pub mod arrow_leaf;

use delta_kernel::actions::deletion_vector::{DeletionVectorDescriptor, DeletionVectorStorageType};
use delta_kernel::expressions::{ColumnName, Expression, Scalar};
use delta_kernel::scan::state::{DvInfo, ScanFile};
use delta_kernel::schema::{DataType, MetadataColumnSpec, StructField, StructType};
#[cfg(feature = "coordinator")]
use delta_kernel::table_features::ColumnMappingMode;
use delta_kernel::{Engine, KernelResult, Predicate, SnapshotRef};
use url::Url;

/// A scan file's deletion vector descriptor, copied into an owned planning record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedDv {
    pub storage_type: DeletionVectorStorageType,
    pub path_or_inline_dv: String,
    pub offset: Option<i32>,
    pub size_in_bytes: i32,
    pub cardinality: i64,
    /// Where a stored deletion vector lives; `None` for an inline one.
    pub location: Option<Url>,
}

impl PlannedDv {
    /// Copies `descriptor` and resolves its location against `table_root`.
    pub fn new(descriptor: &DeletionVectorDescriptor, table_root: &Url) -> KernelResult<Self> {
        Ok(Self {
            storage_type: descriptor.storage_type,
            path_or_inline_dv: descriptor.path_or_inline_dv.clone(),
            offset: descriptor.offset,
            size_in_bytes: descriptor.size_in_bytes,
            cardinality: descriptor.cardinality,
            location: descriptor.absolute_path(table_root)?,
        })
    }
}

/// One file selected by a scan, as a coordinator plans it.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedFile {
    pub path: String,
    pub size: i64,
    pub num_records: Option<u64>,
    pub deletion_vector: Option<PlannedDv>,
    pub transform: Option<Expression>,
}

/// Plans every file of `snapshot` that may satisfy `predicate`, in a single visit of the scan
/// metadata.
pub fn plan_files(
    engine: &dyn Engine,
    snapshot: SnapshotRef,
    predicate: Option<Predicate>,
) -> delta_kernel::Result<Vec<PlannedFile>> {
    let table_root = snapshot.table_root().clone();
    let scan = snapshot
        .scan_builder()
        .with_predicate(predicate.map(Into::into))
        .build()?;

    let mut scan_files: Vec<ScanFile> = Vec::new();
    for scan_metadata in scan.scan_metadata(engine)? {
        scan_files = scan_metadata?.visit_scan_files(scan_files, |files, file| files.push(file))?;
    }
    let files = scan_files
        .into_iter()
        .map(|file| {
            let deletion_vector = file
                .deletion_vector_descriptor()
                .map(|descriptor| PlannedDv::new(descriptor, &table_root))
                .transpose()?;
            Ok(PlannedFile {
                path: file.path,
                size: file.size,
                num_records: file.stats.map(|stats| stats.num_records),
                deletion_vector,
                transform: file.transform.as_deref().cloned(),
            })
        })
        .collect::<KernelResult<_>>()?;
    Ok(files)
}

/// Borrows the descriptor from a [`DvInfo`] without going through a [`ScanFile`].
pub fn dv_info_descriptor(dv_info: &DvInfo) -> Option<&DeletionVectorDescriptor> {
    dv_info.deletion_vector_descriptor()
}

/// Loads the latest snapshot of the table at `location` and returns its column mapping mode. On
/// wasm32-unknown-unknown, local paths and `file://` URLs are rejected.
#[cfg(feature = "coordinator")]
pub fn open_table(
    engine: &dyn Engine,
    location: &str,
) -> delta_kernel::Result<(SnapshotRef, ColumnMappingMode)> {
    let table_root = delta_kernel::try_parse_uri(location)?;
    let snapshot = delta_kernel::Snapshot::builder_for(table_root.as_str()).build(engine)?;
    let column_mapping_mode = snapshot.table_configuration().column_mapping_mode();
    Ok((snapshot, column_mapping_mode))
}

/// Builds a leaf-side read schema with a row-index metadata column and a residual filter.
pub fn leaf_read_schema_and_filter(column: &str) -> KernelResult<(StructType, Predicate)> {
    let schema = StructType::try_new([
        StructField::nullable(column, DataType::LONG),
        StructField::create_metadata_column("_row_index", MetadataColumnSpec::RowIndex),
    ])?;
    let filter = Predicate::gt(
        Expression::column(ColumnName::new([column])),
        Expression::literal(Scalar::from(0_i64)),
    );
    Ok((schema, filter))
}
