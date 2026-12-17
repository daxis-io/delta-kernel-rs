//! Fixture-only staging of existing Parquet and deletion-vector objects at version zero.

use std::sync::{Arc, LazyLock};

use crate::actions::deletion_vector::{
    DeletionVectorDescriptor, DeletionVectorStorageType, DvDecodeError, DvDecodeLimit,
    DvDecodeLimits, DvFileFormat, decode_inline_deletion_vector, decode_stored_deletion_vector,
};
use crate::actions::{NUM_RECORDS, TIGHT_BOUNDS};
use crate::arrow::array::{Array, ArrayRef, AsArray, BooleanArray, StructArray};
use crate::arrow::datatypes::{DataType as ArrowDataType, Field, Schema};
use crate::arrow::record_batch::RecordBatch;
use crate::engine::arrow_data::ArrowEngineData;
use crate::engine_data::{GetData, TypedGetData as _};
use crate::expressions::{ColumnName, column_name};
use crate::file_uri::resolve_file_uri;
use crate::path_encoding::with_trailing_slash;
use crate::schema::schema_ref;
use crate::transaction::{CreateTable, Transaction};
use crate::uri_reference::scheme_len;
use crate::utils::require;
use crate::{DataType, Engine, FileMeta, KernelError, KernelResult, Result, RowVisitor};

// Limit one fixture DV frame without charging unrelated frames in a shared object.
const MAX_STAGED_DV_BYTES: usize = 16 * 1024 * 1024;

impl Transaction<CreateTable> {
    /// Stages one newly added Parquet file and its inline or table-relative Delta deletion vector.
    ///
    /// Requires a transaction from `build_with_staged_deletion_vectors`. Supply one row in
    /// the usual add-file metadata shape, with physical `stats.numRecords` and any file stats
    /// calculated before applying deletes. Kernel sets `tightBounds=false` and checks the
    /// Parquet row count and the DV payload. The opt-in allows up to 16 MiB per DV, including
    /// the Delta header and stored frame, or the padded inline payload. Use an Arrow engine
    /// that supports empty Parquet projections and exact range reads. Keep both objects
    /// immutable from staging through commit. The caller must supply valid min/max and null
    /// counts when present, as well as valid partition values.
    pub fn add_file_with_deletion_vector(
        &mut self,
        engine: &dyn Engine,
        metadata: RecordBatch,
        descriptor: DeletionVectorDescriptor,
    ) -> Result<()> {
        let staged = &mut self.staged_data_changes;
        let descriptors = staged.create_deletion_vectors.as_mut().ok_or_else(|| {
            KernelError::unsupported(
                "CREATE transaction has not opted into staged deletion vectors",
            )
        })?;
        let descriptor = DeletionVectorDescriptor::try_new(
            descriptor.storage_type,
            descriptor.path_or_inline_dv,
            descriptor.offset,
            descriptor.size_in_bytes,
            descriptor.cardinality,
        )?;
        require!(
            matches!(
                descriptor.storage_type,
                DeletionVectorStorageType::Inline | DeletionVectorStorageType::PersistedRelative
            ),
            KernelError::deletion_vector("CREATE requires an inline or table-relative Delta DV")
                .into()
        );
        let metadata = ArrowEngineData::new(with_wide_bounds(metadata)?);
        let mut row = AddRow::default();
        row.visit_rows_of(&metadata)?;
        require!(
            (0..=row.num_records).contains(&descriptor.cardinality),
            KernelError::deletion_vector("DV cardinality exceeds physical stats.numRecords").into()
        );

        let table_root = self.effective_table_config.table_root();
        if descriptor.storage_type == DeletionVectorStorageType::PersistedRelative {
            // Validate the wire path before URL normalization can hide navigation.
            let relative = descriptor.relative_path()?;
            require!(
                scheme_len(&relative).is_none(),
                KernelError::deletion_vector("Expected a table-relative DV path").into()
            );
            resolve_file_uri(table_root, &relative)?;
        }
        let stored = descriptor.stored_range(table_root)?;
        if let Some((path, range)) = &stored {
            require!(
                path.as_str().starts_with(&with_trailing_slash(table_root))
                    && path.query().is_none()
                    && path.fragment().is_none(),
                KernelError::deletion_vector(
                    "DV file must be under the CREATE table root and have no query or fragment"
                )
                .into()
            );
            // A Delta header is one byte. Check the requested range before the backend buffers it.
            require!(
                range.end - range.start < MAX_STAGED_DV_BYTES as u64,
                DvDecodeError::LimitExceeded(DvDecodeLimit::Bytes).into()
            );
        }
        let file = FileMeta {
            location: table_root.join(&row.path).map_err(KernelError::from)?,
            last_modified: row.modification_time,
            size: u64::try_from(row.size)
                .map_err(|_| KernelError::generic("Negative Add file size"))?,
        };
        // An empty projection asks the engine to count physical rows without reading columns.
        let physical_rows = engine
            .parquet_handler()
            .read_parquet_files(&[file], schema_ref! {}, None)?
            .try_fold(0u64, |count, batch| {
                count
                    .checked_add(batch?.len() as u64)
                    .ok_or_else(|| KernelError::generic("Parquet physical row count overflow"))
            })?;
        require!(
            physical_rows == row.num_records as u64,
            KernelError::stats_validation(format!(
                "stats.numRecords for '{}' is {}, but Parquet has {physical_rows} physical rows",
                row.path, row.num_records
            ))
            .into()
        );

        let limits = DvDecodeLimits::new(MAX_STAGED_DV_BYTES, physical_rows, physical_rows);
        if let Some((path, frame_range)) = stored {
            let storage = engine.storage_handler();
            let header = storage.read_small_file((
                path.clone(),
                descriptor.stored_header_range(DvFileFormat::Delta),
            ))?;
            let frame = storage.read_small_file((path, Some(frame_range)))?;
            decode_stored_deletion_vector(&header, &frame, &descriptor, &limits)?;
        } else {
            decode_inline_deletion_vector(&descriptor, &limits)?;
        }

        descriptors.insert(staged.add_files_metadata.len(), descriptor);
        self.add_files(Box::new(metadata));
        Ok(())
    }
}

#[derive(Default)]
struct AddRow {
    path: String,
    size: i64,
    modification_time: i64,
    num_records: i64,
}

impl RowVisitor for AddRow {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        static NAMES: LazyLock<[ColumnName; 4]> = LazyLock::new(|| {
            [
                column_name!("path"),
                column_name!("size"),
                column_name!("modificationTime"),
                column_name!("stats", NUM_RECORDS),
            ]
        });
        (
            &*NAMES,
            &[
                DataType::STRING,
                DataType::LONG,
                DataType::LONG,
                DataType::LONG,
            ],
        )
    }

    fn visit<'a>(&mut self, count: usize, getters: &[&'a dyn GetData<'a>]) -> KernelResult<()> {
        require!(
            count == 1,
            KernelError::generic("Expected one staged Add row per DV")
        );
        self.path = getters[0].get(0, "path")?;
        self.size = getters[1].get(0, "size")?;
        self.modification_time = getters[2].get(0, "modificationTime")?;
        self.num_records = getters[3].get(0, "stats.numRecords")?;
        require!(
            self.num_records >= 0,
            KernelError::stats_validation("stats.numRecords must be non-negative")
        );
        Ok(())
    }
}

fn with_wide_bounds(metadata: RecordBatch) -> KernelResult<RecordBatch> {
    let schema = metadata.schema();
    let index = schema.index_of("stats").map_err(KernelError::from)?;
    let stats = metadata.column(index).as_struct_opt().ok_or_else(|| {
        KernelError::stats_validation("Expected a stats struct on the staged Add")
    })?;
    require!(
        stats.null_count() == 0,
        KernelError::stats_validation("stats.numRecords requires a non-null stats struct")
    );
    let fields = stats
        .fields()
        .iter()
        .zip(stats.columns())
        .filter(|(field, _)| field.name() != TIGHT_BOUNDS)
        .map(|(field, column)| (field.clone(), column.clone()));
    let tight_bounds = Arc::new(BooleanArray::from(vec![false; stats.len()])) as ArrayRef;
    let (fields, columns): (Vec<_>, Vec<_>) = fields
        .chain([(
            Arc::new(Field::new(TIGHT_BOUNDS, ArrowDataType::Boolean, true)),
            tight_bounds,
        )])
        .unzip();
    let stats = StructArray::try_new(fields.into(), columns, stats.nulls().cloned())
        .map_err(KernelError::from)?;

    let mut columns = metadata.columns().to_vec();
    let mut fields = schema.fields().to_vec();
    fields[index] = Arc::new(
        fields[index]
            .as_ref()
            .clone()
            .with_data_type(stats.data_type().clone()),
    );
    columns[index] = Arc::new(stats);
    let schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
    RecordBatch::try_new(schema, columns).map_err(KernelError::from)
}
