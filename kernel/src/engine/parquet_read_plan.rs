//! Parquet field matching and post-decode fixup for engines that decode Parquet themselves.
//!
//! A [`ParquetReadPlan`] resolves kernel's requested physical schema for a data file (see
//! [`Scan::physical_schema`]) against the file's already-read footer. The plan supplies the
//! [`ProjectionMask`] to decode with, then [fixes up](ParquetReadPlan::fixup) each decoded batch:
//! it reorders columns into the requested order, casts compatible types, fills missing nullable
//! fields with nulls, materializes row index and file path metadata columns, and repairs nested
//! null masks. The result is aligned to the requested physical schema, ready for
//! [`transform_to_logical_with_handler`].
//!
//! The plan does no I/O and keeps no reference to the file. Under the `parquet-read-plan` feature
//! it needs only the `parquet` crate's `arrow` feature, so it builds for `wasm32-unknown-unknown`.
//!
//! [`ParquetFieldMatching`] chooses how requested fields resolve to file fields. The default
//! engine uses [`ParquetFieldMatching::IdOrName`]. A reader that must follow the table's column
//! mapping mode exactly passes `ParquetFieldMatching::from(column_mapping_mode)`.
//!
//! [`Scan::physical_schema`]: crate::scan::Scan::physical_schema
//! [`transform_to_logical_with_handler`]: crate::scan::state::transform_to_logical_with_handler

use std::borrow::Cow;
use std::sync::Arc;

use itertools::Itertools as _;

use crate::arrow::array::RecordBatch;
use crate::arrow::datatypes::{
    DataType as ArrowDataType, Field as ArrowField, FieldRef as ArrowFieldRef,
    Fields as ArrowFields, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef,
};
use crate::engine::arrow_conversion::PARQUET_FIELD_ID_META_KEY;
use crate::engine::arrow_data::ArrowEngineData;
use crate::engine::arrow_utils::{
    ReorderIndex, fixup_parquet_batch, ordering_needs_row_indexes, parquet_read_plan_with_matching,
};
use crate::parquet::arrow::ProjectionMask;
use crate::parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use crate::parquet::schema::types::SchemaDescriptor;
use crate::schema::{ColumnMetadataKey, SchemaRef, StructField};
use crate::table_features::ColumnMappingMode;
use crate::transforms::{SchemaTransform, transform_output_type};
use crate::{KernelError, KernelResult};

/// How a [`ParquetReadPlan`] resolves each requested field to a field of the Parquet file.
///
/// Matching happens at every struct level, including structs nested in lists and maps. A list's
/// element and a map's key and value are matched by position within their parent. A requested
/// field that matches no file field is filled with nulls if it is nullable; otherwise the plan
/// fails. File fields that match nothing are not read.
///
/// Under [`Id`](Self::Id) and [`Name`](Self::Name), a matched struct (or list or map of structs)
/// none of whose requested children are in the file keeps the file's validity, list lengths and
/// element validity, with every requested child null. To decode that validity the plan reads one
/// placeholder leaf of the struct (every leaf of one map's key/value group if all its leaves are in
/// maps). This bounds the number of columns read, not the bytes decoded: a large binary placeholder
/// is still decoded in full. A struct with no leaves in the file cannot be read this way, so it is
/// synthesized as a missing value (null, or a non-null struct of missing children if it is not
/// nullable). [`IdOrName`](Self::IdOrName) keeps the default engine's behavior of reading such a
/// column as entirely null.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParquetFieldMatching {
    /// Match by Parquet field ID when the file field has an ID that a requested field carries
    /// (`parquet.field.id`), and otherwise by name. This is the default engine's behavior. A file
    /// field with an unknown ID can match a requested field by name.
    IdOrName,
    /// Match only by Parquet field ID, as the `id` column mapping mode requires. Names are never
    /// compared: a file field with no ID, or with an ID no requested field carries, never matches,
    /// even if its name equals a requested name.
    ///
    /// The plan validates both whole schemas, whatever the projection reaches: every requested
    /// non-metadata struct field, at any depth, must carry a `parquet.field.id` that no other
    /// requested field carries, and every file field ID must parse and be unique across the file
    /// schema. The members of VARIANT, FILE and user-defined (`udt-in-dev`) columns carry no
    /// requested IDs: the column is matched by its ID and everything inside it by name.
    ///
    /// A file written without field IDs therefore matches nothing: its nullable columns read as
    /// nulls and its required columns fail the plan. Readers that must refuse such files should
    /// check for IDs themselves.
    ///
    /// The IDs of list elements and map keys and values are not checked. Reading a file this way
    /// establishes nothing about its conformance to a writer requirement such as IcebergCompatV2,
    /// which also requires those IDs.
    Id,
    /// Match only by name and ignore field IDs, as the `name` column mapping mode (physical names)
    /// and tables without column mapping (logical names) require. Two file fields with the same
    /// requested name fail the plan. Because IDs take no part, the fixed-up batches carry no
    /// Parquet field IDs.
    Name,
}

impl From<ColumnMappingMode> for ParquetFieldMatching {
    /// The strict matching that `mode` requires: [`Id`](Self::Id) for `id` mode and
    /// [`Name`](Self::Name) for `name` mode and for tables without column mapping.
    fn from(mode: ColumnMappingMode) -> Self {
        match mode {
            ColumnMappingMode::Id => Self::Id,
            ColumnMappingMode::Name | ColumnMappingMode::None => Self::Name,
        }
    }
}

/// The projection and post-decode fixup for reading kernel's requested physical schema from one
/// Parquet file. See the [module documentation](self).
#[derive(Debug)]
pub struct ParquetReadPlan {
    requested_schema: SchemaRef,
    /// The schema fixed-up batches are aligned to: `requested_schema`, without Parquet field IDs
    /// under [`ParquetFieldMatching::Name`].
    output_schema: SchemaRef,
    reorder: Vec<ReorderIndex>,
    projection: Option<ProjectionMask>,
    /// The file's Arrow schema reduced to the projected leaves: the schema decoded batches have.
    projected_file_schema: ArrowSchemaRef,
    matching: ParquetFieldMatching,
}

impl ParquetReadPlan {
    /// Plans a read of `requested_schema` from a file whose footer has been loaded as
    /// `file_metadata`.
    ///
    /// Decode the file with the same metadata (for example with
    /// `ParquetRecordBatchReaderBuilder::new_with_metadata`) and [`Self::projection_mask`]. Load
    /// the metadata with [`Self::arrow_reader_options`] to resolve types as the default engine
    /// does.
    ///
    /// Fails if a required field is missing from the file, if a matched field's type cannot be
    /// read as the requested type, or if `matching` rejects the file's fields. Dictionary-encoded
    /// primitive and byte-array leaves are matched by their value type and decoded to it; a
    /// dictionary of nested values anywhere in the file schema fails with
    /// [`KernelError::Unsupported`].
    pub fn try_new(
        requested_schema: SchemaRef,
        file_metadata: &ArrowReaderMetadata,
        matching: ParquetFieldMatching,
    ) -> KernelResult<Self> {
        Self::try_new_from_schemas(
            requested_schema,
            file_metadata.schema(),
            file_metadata.parquet_schema(),
            matching,
        )
    }

    /// Plans a read of `requested_schema` from a file's Arrow schema and Parquet schema
    /// descriptor, for callers that decode the footer without an [`ArrowReaderMetadata`].
    ///
    /// `file_arrow_schema` must be the schema the decoder produces for the whole file, with each
    /// field's Parquet field ID in its `PARQUET:field_id` metadata, as
    /// `parquet::arrow::parquet_to_arrow_schema` produces it. Errors are as for [`Self::try_new`].
    pub fn try_new_from_schemas(
        requested_schema: SchemaRef,
        file_arrow_schema: &ArrowSchema,
        file_parquet_schema: &SchemaDescriptor,
        matching: ParquetFieldMatching,
    ) -> KernelResult<Self> {
        reject_nested_dictionaries(file_arrow_schema.fields(), "")?;
        let (reorder, projection) = parquet_read_plan_with_matching(
            &requested_schema,
            file_arrow_schema,
            file_parquet_schema,
            matching,
        )?;
        let output_schema = match matching {
            ParquetFieldMatching::Name => {
                match StripParquetFieldIds.transform_struct(&requested_schema) {
                    Cow::Borrowed(_) => requested_schema.clone(),
                    Cow::Owned(schema) => schema.into(),
                }
            }
            ParquetFieldMatching::IdOrName | ParquetFieldMatching::Id => requested_schema.clone(),
        };
        let projected_file_schema =
            project_file_schema(file_arrow_schema, file_parquet_schema, projection.as_ref())?;
        Ok(Self {
            requested_schema,
            output_schema,
            reorder,
            projection,
            projected_file_schema,
            matching,
        })
    }

    /// The [`ArrowReaderOptions`] the default engine loads Parquet metadata with. They skip the
    /// embedded Arrow schema, so the kernel schema rather than the writer's Arrow types drives type
    /// resolution.
    pub fn arrow_reader_options() -> ArrowReaderOptions {
        crate::engine::reader_options()
    }

    /// The schema this plan reads, as passed to [`Self::try_new`].
    pub fn requested_schema(&self) -> &SchemaRef {
        &self.requested_schema
    }

    /// The field matching this plan was built with.
    pub fn matching(&self) -> ParquetFieldMatching {
        self.matching
    }

    /// The leaf columns to decode. Every leaf is selected when every file leaf is needed.
    pub fn projection_mask(&self) -> ProjectionMask {
        self.projection.clone().unwrap_or_else(ProjectionMask::all)
    }

    /// Whether the requested schema has a row index metadata column, so [`Self::fixup`] needs row
    /// indexes.
    pub fn needs_row_indexes(&self) -> bool {
        ordering_needs_row_indexes(&self.reorder)
    }

    /// Aligns one batch decoded with [`Self::projection_mask`] to the requested schema.
    ///
    /// `row_indexes` supplies the file-relative row index of each row of `batch`, in order. It is
    /// required when [`Self::needs_row_indexes`] is true, and the plan takes exactly
    /// `batch.num_rows()` values from it, so one iterator can serve consecutive batches.
    /// `file_location` fills a file path metadata column, if requested.
    ///
    /// `batch` must have exactly the projected file columns, in file order, at every nesting level:
    /// the same names and Arrow types and, under [`ParquetFieldMatching::Id`], the same Parquet
    /// field IDs where the batch carries them.
    ///
    /// Fails if `batch` does not, if row indexes or the file location are needed but absent, or if
    /// a required (non-nullable) value is null.
    pub fn fixup(
        &self,
        batch: RecordBatch,
        row_indexes: Option<&mut dyn Iterator<Item = i64>>,
        file_location: Option<&str>,
    ) -> KernelResult<ArrowEngineData> {
        // The reordering reads input columns by position and relabels them, so check the batch's
        // names, IDs and types at every level first.
        let expected = self.projected_file_schema.fields();
        let actual = batch.schema_ref().fields();
        reject_nested_dictionaries(actual, "")?;
        let check_ids = self.matching == ParquetFieldMatching::Id;
        if !fields_match(expected, actual, check_ids, false) {
            return Err(KernelError::generic(format!(
                "The decoded batch does not match the read plan's projection: expected [{}], got \
                 [{}]",
                describe_fields(expected),
                describe_fields(actual)
            )));
        }
        fixup_parquet_batch(
            batch,
            &self.reorder,
            row_indexes,
            file_location,
            Some(&self.output_schema),
        )
    }
}

/// Reduces `file_arrow_schema` to the leaves `projection` selects (all of them when `None`), as a
/// Parquet decoder does. Leaves are numbered in schema order, as in `file_parquet_schema`.
fn project_file_schema(
    file_arrow_schema: &ArrowSchema,
    file_parquet_schema: &SchemaDescriptor,
    projection: Option<&ProjectionMask>,
) -> KernelResult<ArrowSchemaRef> {
    fn project_field(
        field: &ArrowFieldRef,
        selected: &[bool],
        next_leaf: &mut usize,
    ) -> Option<ArrowFieldRef> {
        project_type(field.data_type(), selected, next_leaf)
            .map(|data_type| Arc::new(field.as_ref().clone().with_data_type(data_type)))
    }
    fn project_fields(
        fields: &ArrowFields,
        selected: &[bool],
        next_leaf: &mut usize,
    ) -> Vec<ArrowFieldRef> {
        // Visit every field, selected or not, so leaf numbering stays aligned.
        let projected: Vec<_> = fields
            .iter()
            .map(|field| project_field(field, selected, next_leaf))
            .collect();
        projected.into_iter().flatten().collect()
    }
    fn project_type(
        data_type: &ArrowDataType,
        selected: &[bool],
        next_leaf: &mut usize,
    ) -> Option<ArrowDataType> {
        match data_type {
            ArrowDataType::Struct(fields) => {
                let fields = project_fields(fields, selected, next_leaf);
                (!fields.is_empty()).then(|| ArrowDataType::Struct(fields.into()))
            }
            ArrowDataType::List(field) => {
                project_field(field, selected, next_leaf).map(ArrowDataType::List)
            }
            ArrowDataType::LargeList(field) => {
                project_field(field, selected, next_leaf).map(ArrowDataType::LargeList)
            }
            ArrowDataType::ListView(field) => {
                project_field(field, selected, next_leaf).map(ArrowDataType::ListView)
            }
            ArrowDataType::LargeListView(field) => {
                project_field(field, selected, next_leaf).map(ArrowDataType::LargeListView)
            }
            ArrowDataType::FixedSizeList(field, size) => project_field(field, selected, next_leaf)
                .map(|field| ArrowDataType::FixedSizeList(field, *size)),
            ArrowDataType::Map(field, sorted) => project_field(field, selected, next_leaf)
                .map(|field| ArrowDataType::Map(field, *sorted)),
            _ => {
                let leaf = *next_leaf;
                *next_leaf += 1;
                selected
                    .get(leaf)
                    .copied()
                    .unwrap_or(false)
                    .then(|| data_type.clone())
            }
        }
    }

    let num_leaves = file_parquet_schema.num_columns();
    let selected: Vec<bool> = (0..num_leaves)
        .map(|leaf| projection.is_none_or(|mask| mask.leaf_included(leaf)))
        .collect();
    let mut next_leaf = 0;
    let fields = project_fields(file_arrow_schema.fields(), &selected, &mut next_leaf);
    if next_leaf != num_leaves {
        return Err(KernelError::generic(format!(
            "The file's Arrow schema has {next_leaf} leaf columns, but its Parquet schema has \
             {num_leaves}"
        )));
    }
    Ok(Arc::new(ArrowSchema::new(fields)))
}

/// Fails if any field, at any depth, is a dictionary whose values are nested (struct, list, map,
/// union, dictionary or run-end encoded). The Parquet reader only dictionary-encodes primitive and
/// byte-array leaves; for nested values, Arrow type comparison ignores the names and field IDs
/// inside the dictionary and leaf numbering cannot follow them, so the plan fails closed.
fn reject_nested_dictionaries(fields: &ArrowFields, parent: &str) -> KernelResult<()> {
    for field in fields.iter() {
        let path = if parent.is_empty() {
            field.name().clone()
        } else {
            format!("{parent}.{}", field.name())
        };
        reject_nested_dictionary_type(field.data_type(), &path)?;
    }
    Ok(())
}

fn reject_nested_dictionary_type(data_type: &ArrowDataType, path: &str) -> KernelResult<()> {
    match data_type {
        ArrowDataType::Struct(fields) => reject_nested_dictionaries(fields, path),
        ArrowDataType::List(field)
        | ArrowDataType::LargeList(field)
        | ArrowDataType::ListView(field)
        | ArrowDataType::LargeListView(field)
        | ArrowDataType::FixedSizeList(field, _)
        | ArrowDataType::Map(field, _) => {
            reject_nested_dictionary_type(field.data_type(), &format!("{path}.{}", field.name()))
        }
        ArrowDataType::Dictionary(_, value)
            if matches!(
                value.as_ref(),
                ArrowDataType::Struct(_)
                    | ArrowDataType::List(_)
                    | ArrowDataType::LargeList(_)
                    | ArrowDataType::ListView(_)
                    | ArrowDataType::LargeListView(_)
                    | ArrowDataType::FixedSizeList(..)
                    | ArrowDataType::Map(..)
                    | ArrowDataType::Union(..)
                    | ArrowDataType::Dictionary(..)
                    | ArrowDataType::RunEndEncoded(..)
            ) =>
        {
            Err(KernelError::unsupported(format!(
                "dictionary-encoded nested types are not supported: field '{path}' is {data_type}"
            )))
        }
        _ => Ok(()),
    }
}

/// Whether `actual` has the same fields as `expected`, in order and at every nesting level: names,
/// Arrow types, nullability of nested fields and, if `check_ids`, the Parquet field IDs `actual`
/// carries.
fn fields_match(
    expected: &ArrowFields,
    actual: &ArrowFields,
    check_ids: bool,
    check_nullability: bool,
) -> bool {
    expected.len() == actual.len()
        && expected
            .iter()
            .zip(actual.iter())
            .all(|(expected, actual)| field_matches(expected, actual, check_ids, check_nullability))
}

fn field_matches(
    expected: &ArrowField,
    actual: &ArrowField,
    check_ids: bool,
    check_nullability: bool,
) -> bool {
    if expected.name() != actual.name()
        || (check_nullability && expected.is_nullable() != actual.is_nullable())
    {
        return false;
    }
    if check_ids
        && let Some(actual_id) = actual.metadata().get(PARQUET_FIELD_ID_META_KEY)
        && expected.metadata().get(PARQUET_FIELD_ID_META_KEY) != Some(actual_id)
    {
        return false;
    }
    match (expected.data_type(), actual.data_type()) {
        (ArrowDataType::Struct(expected), ArrowDataType::Struct(actual)) => {
            fields_match(expected, actual, check_ids, true)
        }
        (ArrowDataType::List(expected), ArrowDataType::List(actual))
        | (ArrowDataType::LargeList(expected), ArrowDataType::LargeList(actual))
        | (ArrowDataType::ListView(expected), ArrowDataType::ListView(actual))
        | (ArrowDataType::LargeListView(expected), ArrowDataType::LargeListView(actual)) => {
            field_matches(expected, actual, check_ids, true)
        }
        (
            ArrowDataType::FixedSizeList(expected, expected_size),
            ArrowDataType::FixedSizeList(actual, actual_size),
        ) => expected_size == actual_size && field_matches(expected, actual, check_ids, true),
        (
            ArrowDataType::Map(expected, expected_sorted),
            ArrowDataType::Map(actual, actual_sorted),
        ) => expected_sorted == actual_sorted && field_matches(expected, actual, check_ids, true),
        (expected, actual) => expected.equals_datatype(actual),
    }
}

fn describe_fields(fields: &ArrowFields) -> String {
    fields
        .iter()
        .map(|field| format!("{}: {}", field.name(), field.data_type()))
        .join(", ")
}

/// Removes the Parquet field IDs (`parquet.field.id` and the column mapping nested IDs) from every
/// field of a schema.
struct StripParquetFieldIds;

impl<'a> SchemaTransform<'a> for StripParquetFieldIds {
    transform_output_type!(|'a, T| Cow<'a, T>);

    fn transform_struct_field(&mut self, field: &'a StructField) -> Cow<'a, StructField> {
        let field = self.recurse_into_struct_field(field);
        let id_keys = [
            ColumnMetadataKey::ParquetFieldId,
            ColumnMetadataKey::ColumnMappingNestedIds,
        ];
        if !id_keys
            .iter()
            .any(|key| field.metadata.contains_key(key.as_ref()))
        {
            return field;
        }
        let mut field = field.into_owned();
        for key in id_keys {
            field.metadata.remove(key.as_ref());
        }
        Cow::Owned(field)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use bytes::Bytes;
    use rstest::rstest;

    use super::*;
    use crate::arrow::array::{
        Array, ArrayRef, AsArray as _, BinaryArray, DictionaryArray, GenericListViewArray,
        Int32Array, Int64Array, ListArray, MapArray, StringArray, StructArray,
    };
    use crate::arrow::buffer::{NullBuffer, OffsetBuffer};
    use crate::arrow::compute::concat_batches;
    use crate::arrow::datatypes::{
        DataType as ArrowDataType, Field as ArrowField, Fields as ArrowFields, Int32Type,
        Int64Type, SchemaRef as ArrowSchemaRef,
    };
    use crate::engine::arrow_conversion::{PARQUET_FIELD_ID_META_KEY, TryFromArrow as _};
    use crate::parquet::arrow::ArrowWriter;
    use crate::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use crate::schema::{
        ArrayType, DataType, MapType, MetadataColumnSpec, MetadataValue, StructType,
    };

    // === Helpers ===

    /// An Arrow field carrying Parquet field ID `id`, if any.
    fn file_field(name: &str, data_type: ArrowDataType, id: Option<i32>) -> ArrowField {
        let field = ArrowField::new(name, data_type, true);
        match id {
            Some(id) => field.with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                id.to_string(),
            )])),
            None => field,
        }
    }

    /// A requested kernel field carrying `parquet.field.id` `id`, if any.
    fn requested(
        name: &str,
        data_type: impl Into<DataType>,
        nullable: bool,
        id: Option<i64>,
    ) -> StructField {
        let field = StructField::new(name, data_type, nullable);
        match id {
            Some(id) => field.with_metadata([(
                ColumnMetadataKey::ParquetFieldId.as_ref(),
                MetadataValue::Number(id),
            )]),
            None => field,
        }
    }

    fn ints(values: &[i32]) -> ArrayRef {
        Arc::new(Int32Array::from(values.to_vec()))
    }

    /// Writes one batch of `fields`/`columns` as an in-memory Parquet file.
    fn parquet_file(fields: Vec<ArrowField>, columns: Vec<ArrayRef>) -> Bytes {
        let schema: ArrowSchemaRef = Arc::new(ArrowSchema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let mut bytes = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut bytes, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        bytes.into()
    }

    /// Reads `file` through a [`ParquetReadPlan`] for `requested_schema`, as an engine that decodes
    /// Parquet itself would.
    fn read(
        file: Bytes,
        requested_schema: StructType,
        matching: ParquetFieldMatching,
    ) -> KernelResult<RecordBatch> {
        let metadata = ArrowReaderMetadata::load(&file, ParquetReadPlan::arrow_reader_options())?;
        let plan = ParquetReadPlan::try_new(requested_schema.into(), &metadata, matching)?;
        let reader = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata)
            .with_projection(plan.projection_mask())
            .build()?;
        let mut row_indexes = 0_i64..;
        let batches = reader
            .map(|batch| {
                let row_indexes = plan
                    .needs_row_indexes()
                    .then_some(&mut row_indexes as &mut dyn Iterator<Item = i64>);
                Ok(plan.fixup(batch?, row_indexes, Some("f.parquet"))?.into())
            })
            .collect::<KernelResult<Vec<RecordBatch>>>()?;
        let schema = batches
            .first()
            .map(|batch| batch.schema())
            .unwrap_or_else(|| Arc::new(ArrowSchema::empty()));
        Ok(concat_batches(&schema, &batches)?)
    }

    fn int_column(batch: &RecordBatch, name: &str) -> Vec<Option<i32>> {
        batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("no column {name}"))
            .as_primitive::<Int32Type>()
            .iter()
            .collect()
    }

    const NULLS: [Option<i32>; 3] = [None, None, None];

    // === Matching modes ===

    #[test]
    fn matching_follows_column_mapping_mode() {
        assert_eq!(
            ParquetFieldMatching::from(ColumnMappingMode::Id),
            ParquetFieldMatching::Id
        );
        assert_eq!(
            ParquetFieldMatching::from(ColumnMappingMode::Name),
            ParquetFieldMatching::Name
        );
        assert_eq!(
            ParquetFieldMatching::from(ColumnMappingMode::None),
            ParquetFieldMatching::Name
        );
    }

    /// The file's `a` has ID 2; the requested `a` has ID 1. ID matching never falls back to the
    /// coincident name, name matching ignores the IDs, and the default engine's matching falls
    /// back to the name and then rejects the conflicting IDs.
    #[rstest]
    #[case::id(ParquetFieldMatching::Id, Some(NULLS.to_vec()))]
    #[case::name(ParquetFieldMatching::Name, Some(vec![Some(1), Some(2), Some(3)]))]
    #[case::id_or_name(ParquetFieldMatching::IdOrName, None)]
    fn same_name_wrong_id(
        #[case] matching: ParquetFieldMatching,
        #[case] expected: Option<Vec<Option<i32>>>,
    ) {
        let file = parquet_file(
            vec![file_field("a", ArrowDataType::Int32, Some(2))],
            vec![ints(&[1, 2, 3])],
        );
        let schema = StructType::new_unchecked([requested("a", DataType::INTEGER, true, Some(1))]);
        let result = read(file, schema, matching);
        match expected {
            Some(expected) => assert_eq!(int_column(&result.unwrap(), "a"), expected),
            None => assert!(result.unwrap_err().to_string().contains("conflicts")),
        }
    }

    #[test]
    fn id_matching_rejects_missing_required_field_despite_coincident_name() {
        let file = parquet_file(
            vec![file_field("a", ArrowDataType::Int32, Some(2))],
            vec![ints(&[1, 2, 3])],
        );
        let schema = StructType::new_unchecked([requested("a", DataType::INTEGER, false, Some(1))]);
        let err = read(file, schema, ParquetFieldMatching::Id).unwrap_err();
        assert!(err.to_string().contains("not nullable"), "{err}");
    }

    /// The file's `a` has ID 1 and `b` has ID 2; the requested names are swapped relative to
    /// the IDs.
    #[rstest]
    #[case::id(ParquetFieldMatching::Id, [1, 2, 3], [10, 20, 30])]
    #[case::id_or_name(ParquetFieldMatching::IdOrName, [1, 2, 3], [10, 20, 30])]
    #[case::name(ParquetFieldMatching::Name, [10, 20, 30], [1, 2, 3])]
    fn swapped_names(
        #[case] matching: ParquetFieldMatching,
        #[case] expected_b: [i32; 3],
        #[case] expected_a: [i32; 3],
    ) {
        let file = parquet_file(
            vec![
                file_field("a", ArrowDataType::Int32, Some(1)),
                file_field("b", ArrowDataType::Int32, Some(2)),
            ],
            vec![ints(&[1, 2, 3]), ints(&[10, 20, 30])],
        );
        let schema = StructType::new_unchecked([
            requested("b", DataType::INTEGER, true, Some(1)),
            requested("a", DataType::INTEGER, true, Some(2)),
        ]);
        let batch = read(file, schema, matching).unwrap();
        assert_eq!(
            batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.name())
                .collect::<Vec<_>>(),
            ["b", "a"]
        );
        assert_eq!(int_column(&batch, "b"), expected_b.map(Some));
        assert_eq!(int_column(&batch, "a"), expected_a.map(Some));
    }

    /// A file written without field IDs: ID matching finds nothing, the other modes use names.
    #[rstest]
    #[case::id_nullable(ParquetFieldMatching::Id, true, Some(NULLS.to_vec()))]
    #[case::id_required(ParquetFieldMatching::Id, false, None)]
    #[case::name(ParquetFieldMatching::Name, false, Some(vec![Some(1), Some(2), Some(3)]))]
    #[case::id_or_name(ParquetFieldMatching::IdOrName, false, Some(vec![Some(1), Some(2), Some(3)]))]
    fn file_without_ids(
        #[case] matching: ParquetFieldMatching,
        #[case] nullable: bool,
        #[case] expected: Option<Vec<Option<i32>>>,
    ) {
        let file = parquet_file(
            vec![file_field("a", ArrowDataType::Int32, None)],
            vec![ints(&[1, 2, 3])],
        );
        let schema =
            StructType::new_unchecked([requested("a", DataType::INTEGER, nullable, Some(1))]);
        let result = read(file, schema, matching);
        match expected {
            Some(expected) => assert_eq!(int_column(&result.unwrap(), "a"), expected),
            None => assert!(result.unwrap_err().to_string().contains("not nullable")),
        }
    }

    /// The file has `s {x, y}` with IDs 1 {2, 3}. The request renames and reorders the struct and
    /// its children, adds a missing nullable child (ID 4), and gives a child the file's name `x`
    /// with an ID the file does not have (ID 5).
    #[test]
    fn id_matching_resolves_renamed_nested_fields() {
        let child_fields = ArrowFields::from(vec![
            file_field("x", ArrowDataType::Int32, Some(2)),
            file_field("y", ArrowDataType::Int32, Some(3)),
        ]);
        let s = StructArray::new(
            child_fields.clone(),
            vec![ints(&[1, 2, 3]), ints(&[10, 20, 30])],
            None,
        );
        let file = parquet_file(
            vec![file_field(
                "s",
                ArrowDataType::Struct(child_fields),
                Some(1),
            )],
            vec![Arc::new(s)],
        );
        let schema = StructType::new_unchecked([requested(
            "s_renamed",
            StructType::new_unchecked([
                requested("y_renamed", DataType::INTEGER, true, Some(3)),
                requested("x_renamed", DataType::INTEGER, true, Some(2)),
                requested("added", DataType::INTEGER, true, Some(4)),
                requested("x", DataType::INTEGER, true, Some(5)),
            ]),
            true,
            Some(1),
        )]);

        let batch = read(file.clone(), schema.clone(), ParquetFieldMatching::Id).unwrap();
        let s = batch.column_by_name("s_renamed").unwrap().as_struct();
        let child = |name| -> Vec<Option<i32>> {
            s.column_by_name(name)
                .unwrap()
                .as_primitive::<Int32Type>()
                .iter()
                .collect()
        };
        assert_eq!(child("y_renamed"), [Some(10), Some(20), Some(30)]);
        assert_eq!(child("x_renamed"), [Some(1), Some(2), Some(3)]);
        assert_eq!(child("added"), NULLS);
        assert_eq!(child("x"), NULLS);

        // By name, the renamed struct is missing from the file.
        let batch = read(file, schema, ParquetFieldMatching::Name).unwrap();
        assert_eq!(batch.column_by_name("s_renamed").unwrap().null_count(), 3);
    }

    /// Struct fields inside a list element still match by ID; the element itself matches by
    /// position.
    #[test]
    fn id_matching_resolves_fields_of_list_elements() {
        let element_fields =
            ArrowFields::from(vec![file_field("x", ArrowDataType::Int64, Some(2))]);
        let element = Arc::new(ArrowField::new(
            "element",
            ArrowDataType::Struct(element_fields.clone()),
            true,
        ));
        let values = StructArray::new(
            element_fields,
            vec![Arc::new(Int64Array::from(vec![1, 2, 3]))],
            None,
        );
        let list = ListArray::new(
            element.clone(),
            OffsetBuffer::from_lengths([2, 0, 1]),
            Arc::new(values),
            None,
        );
        let file = parquet_file(
            vec![file_field("l", ArrowDataType::List(element), Some(1))],
            vec![Arc::new(list)],
        );
        let schema = StructType::new_unchecked([requested(
            "l_renamed",
            ArrayType::new(
                StructType::new_unchecked([requested("x_renamed", DataType::LONG, true, Some(2))]),
                true,
            ),
            true,
            Some(1),
        )]);
        let batch = read(file, schema, ParquetFieldMatching::Id).unwrap();
        let list = batch.column_by_name("l_renamed").unwrap().as_list::<i32>();
        assert_eq!(list.value_offsets(), &[0, 2, 2, 3]);
        let x: Vec<_> = list
            .values()
            .as_struct()
            .column_by_name("x_renamed")
            .unwrap()
            .as_primitive::<Int64Type>()
            .iter()
            .collect();
        assert_eq!(x, [Some(1), Some(2), Some(3)]);
    }

    // === Fail-closed cases ===

    #[rstest]
    #[case::duplicate_file_ids(
        vec![
            file_field("a", ArrowDataType::Int32, Some(1)),
            file_field("b", ArrowDataType::Int32, Some(1)),
        ],
        vec![requested("a", DataType::INTEGER, true, Some(1))],
        "Parquet field ID 1 appears more than once in the file schema"
    )]
    #[case::requested_field_without_id(
        vec![file_field("a", ArrowDataType::Int32, Some(1))],
        vec![requested("a", DataType::INTEGER, true, None)],
        "has no Parquet field ID"
    )]
    #[case::duplicate_requested_ids(
        vec![file_field("a", ArrowDataType::Int32, Some(1))],
        vec![
            requested("a", DataType::INTEGER, true, Some(1)),
            requested("b", DataType::INTEGER, true, Some(1)),
        ],
        "more than one field with Parquet field ID 1"
    )]
    fn id_matching_fails_closed(
        #[case] file_fields: Vec<ArrowField>,
        #[case] requested_fields: Vec<StructField>,
        #[case] message: &str,
    ) {
        let columns = file_fields.iter().map(|_| ints(&[1, 2, 3])).collect();
        let file = parquet_file(file_fields, columns);
        let schema = StructType::new_unchecked(requested_fields);
        let err = read(file, schema, ParquetFieldMatching::Id).unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    }

    #[test]
    fn id_matching_rejects_unparsable_file_id() {
        let file_schema = ArrowSchema::new(vec![
            ArrowField::new("a", ArrowDataType::Int32, true).with_metadata(HashMap::from([(
                PARQUET_FIELD_ID_META_KEY.to_string(),
                "not-a-number".to_string(),
            )])),
        ]);
        let parquet_schema = crate::parquet::arrow::ArrowSchemaConverter::new()
            .convert(&file_schema)
            .unwrap();
        let schema = StructType::new_unchecked([requested("a", DataType::INTEGER, true, Some(1))]);
        let err = ParquetReadPlan::try_new_from_schemas(
            schema.into(),
            &file_schema,
            &parquet_schema,
            ParquetFieldMatching::Id,
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid field ID"), "{err}");
    }

    // === Projection and metadata columns ===

    #[test]
    fn plan_projects_only_requested_leaves_and_fills_row_indexes() {
        let file = parquet_file(
            vec![
                file_field("a", ArrowDataType::Int32, Some(1)),
                file_field("unused", ArrowDataType::Int32, Some(2)),
            ],
            vec![ints(&[1, 2, 3]), ints(&[0, 0, 0])],
        );
        let metadata =
            ArrowReaderMetadata::load(&file, ParquetReadPlan::arrow_reader_options()).unwrap();
        let schema = Arc::new(StructType::new_unchecked([
            requested("a", DataType::INTEGER, true, Some(1)),
            StructField::create_metadata_column("row_index", MetadataColumnSpec::RowIndex),
        ]));
        let plan =
            ParquetReadPlan::try_new(schema.clone(), &metadata, ParquetFieldMatching::Id).unwrap();
        assert_eq!(plan.requested_schema(), &schema);
        assert_eq!(plan.matching(), ParquetFieldMatching::Id);
        assert!(plan.needs_row_indexes());
        assert!(plan.projection_mask().leaf_included(0));
        assert!(!plan.projection_mask().leaf_included(1));

        let batch = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata)
            .with_projection(plan.projection_mask())
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        assert!(plan.fixup(batch.clone(), None, None).is_err());
        let mut row_indexes = 100_i64..;
        let batch: RecordBatch = plan
            .fixup(batch, Some(&mut row_indexes), None)
            .unwrap()
            .into();
        assert_eq!(int_column(&batch, "a"), [Some(1), Some(2), Some(3)]);
        let row_index: Vec<_> = batch
            .column_by_name("row_index")
            .unwrap()
            .as_primitive::<Int64Type>()
            .iter()
            .collect();
        assert_eq!(row_index, [Some(100), Some(101), Some(102)]);
        assert_eq!(row_indexes.next(), Some(103));
    }

    #[test]
    fn name_matching_output_has_no_field_ids() {
        let file = parquet_file(
            vec![file_field("a", ArrowDataType::Int32, Some(7))],
            vec![ints(&[1, 2, 3])],
        );
        let schema = StructType::new_unchecked([requested("a", DataType::INTEGER, true, Some(1))]);
        let batch = read(file, schema, ParquetFieldMatching::Name).unwrap();
        assert!(batch.schema().field(0).metadata().is_empty());
    }

    // === Regression tests with independent expected values ===

    fn int_values(array: &dyn Array) -> Vec<Option<i32>> {
        array.as_primitive::<Int32Type>().iter().collect()
    }

    fn validity(array: &dyn Array) -> Vec<bool> {
        (0..array.len()).map(|i| array.is_valid(i)).collect()
    }

    fn struct_type(fields: Vec<ArrowField>) -> ArrowDataType {
        ArrowDataType::Struct(fields.into())
    }

    /// `items` (ID 1) is a list of structs with one child `old` (ID 2). Rows: `[{old: 7}]`, a null
    /// list, an empty list, and a list holding one null element. The request keeps the list and
    /// asks only for a new nullable child `new` (ID 3).
    #[rstest]
    fn matched_list_with_all_requested_children_missing_keeps_structure(
        #[values(ParquetFieldMatching::Id, ParquetFieldMatching::Name)]
        matching: ParquetFieldMatching,
    ) {
        let old = file_field("old", ArrowDataType::Int32, Some(2));
        let element = Arc::new(ArrowField::new(
            "element",
            struct_type(vec![old.clone()]),
            true,
        ));
        let elements = StructArray::new(
            vec![old].into(),
            vec![Arc::new(Int32Array::from(vec![Some(7), None]))],
            Some(NullBuffer::from(vec![true, false])),
        );
        let items = ListArray::new(
            element.clone(),
            OffsetBuffer::new(vec![0, 1, 1, 1, 2].into()),
            Arc::new(elements),
            Some(NullBuffer::from(vec![true, false, true, true])),
        );
        let file = parquet_file(
            vec![file_field("items", ArrowDataType::List(element), Some(1))],
            vec![Arc::new(items)],
        );
        let schema = StructType::new_unchecked([requested(
            "items",
            ArrayType::new(
                StructType::new_unchecked([requested("new", DataType::INTEGER, true, Some(3))]),
                true,
            ),
            true,
            Some(1),
        )]);

        let batch = read(file, schema, matching).unwrap();
        let items = batch.column_by_name("items").unwrap();
        assert_eq!(validity(items.as_ref()), [true, false, true, true]);
        let items = items.as_list::<i32>();
        assert_eq!(items.value_offsets(), &[0, 1, 1, 1, 2]);
        let elements = items.values().as_struct();
        assert_eq!(elements.column_names(), ["new"]);
        assert_eq!(validity(elements), [true, false]);
        assert_eq!(int_values(elements.column(0).as_ref()), [None, None]);
    }

    /// `s` (ID 1) has one child `old` (ID 2). Rows: `{old: 7}`, null, `{old: null}`. The request
    /// keeps `s` and asks only for a new nullable child `new` (ID 3).
    #[rstest]
    fn matched_struct_with_all_requested_children_missing_keeps_validity(
        #[values(ParquetFieldMatching::Id, ParquetFieldMatching::Name)]
        matching: ParquetFieldMatching,
    ) {
        let old = file_field("old", ArrowDataType::Int32, Some(2));
        let s = StructArray::new(
            vec![old.clone()].into(),
            vec![Arc::new(Int32Array::from(vec![Some(7), None, None]))],
            Some(NullBuffer::from(vec![true, false, true])),
        );
        let file = parquet_file(
            vec![file_field("s", struct_type(vec![old]), Some(1))],
            vec![Arc::new(s)],
        );
        let schema = StructType::new_unchecked([requested(
            "s",
            StructType::new_unchecked([requested("new", DataType::INTEGER, true, Some(3))]),
            true,
            Some(1),
        )]);

        let batch = read(file, schema, matching).unwrap();
        let s = batch.column_by_name("s").unwrap();
        assert_eq!(validity(s.as_ref()), [true, false, true]);
        let s = s.as_struct();
        assert_eq!(s.column_names(), ["new"]);
        assert_eq!(int_values(s.column(0).as_ref()), NULLS);
    }

    /// ID validation covers both whole schemas, whatever the projection matches.
    #[rstest]
    #[case::unrequested_duplicate_file_ids(
        vec![
            file_field("a", ArrowDataType::Int32, Some(1)),
            file_field("b", ArrowDataType::Int32, Some(9)),
            file_field("c", ArrowDataType::Int32, Some(9)),
        ],
        vec![requested("a", DataType::INTEGER, true, Some(1))],
        "Parquet field ID 9 appears more than once in the file schema"
    )]
    #[case::duplicate_file_ids_across_levels(
        vec![
            file_field("a", ArrowDataType::Int32, Some(1)),
            file_field(
                "s",
                struct_type(vec![file_field("x", ArrowDataType::Int32, Some(1))]),
                Some(2),
            ),
        ],
        vec![requested("a", DataType::INTEGER, true, Some(1))],
        "Parquet field ID 1 appears more than once in the file schema"
    )]
    #[case::requested_child_without_id_under_absent_parent(
        vec![file_field("a", ArrowDataType::Int32, Some(1))],
        vec![
            requested("a", DataType::INTEGER, true, Some(1)),
            requested(
                "s",
                StructType::new_unchecked([requested("x", DataType::INTEGER, true, None)]),
                true,
                Some(5),
            ),
        ],
        "Requested field 'x' has no Parquet field ID"
    )]
    #[case::duplicate_requested_ids_across_levels(
        vec![file_field("a", ArrowDataType::Int32, Some(1))],
        vec![
            requested("a", DataType::INTEGER, true, Some(1)),
            requested(
                "s",
                StructType::new_unchecked([requested("x", DataType::INTEGER, true, Some(1))]),
                true,
                Some(5),
            ),
        ],
        "more than one field with Parquet field ID 1"
    )]
    fn id_validation_does_not_depend_on_projection(
        #[case] file_fields: Vec<ArrowField>,
        #[case] requested_fields: Vec<StructField>,
        #[case] message: &str,
    ) {
        let columns = file_fields
            .iter()
            .map(|field| match field.data_type() {
                ArrowDataType::Struct(children) => Arc::new(StructArray::new(
                    children.clone(),
                    vec![ints(&[1, 2, 3])],
                    None,
                )) as ArrayRef,
                _ => ints(&[1, 2, 3]),
            })
            .collect();
        let file = parquet_file(file_fields, columns);
        let schema = StructType::new_unchecked(requested_fields);
        let err = read(file, schema, ParquetFieldMatching::Id).unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    }

    /// VARIANT and FILE columns match by their Delta column's ID; their canonical members carry no
    /// requested IDs and are read by name, whether or not the file gives them IDs.
    #[rstest]
    fn id_matching_reads_variant_and_file_members_by_layout(
        #[values(None, Some(100))] member_id_base: Option<i32>,
    ) {
        let member = |name: &str, data_type, nullable, offset: i32| {
            let field = ArrowField::new(name, data_type, nullable);
            match member_id_base {
                Some(base) => field.with_metadata(HashMap::from([(
                    PARQUET_FIELD_ID_META_KEY.to_string(),
                    (base + offset).to_string(),
                )])),
                None => field,
            }
        };
        let variant_members = vec![
            member("metadata", ArrowDataType::Binary, false, 0),
            member("value", ArrowDataType::Binary, false, 1),
        ];
        let variant = StructArray::new(
            variant_members.clone().into(),
            vec![
                Arc::new(BinaryArray::from(vec![&b"\x01\x00\x00"[..]])),
                Arc::new(BinaryArray::from(vec![&b"\x0c\x2a"[..]])),
            ],
            None,
        );
        let file_members = vec![
            member("uri", ArrowDataType::Utf8, true, 2),
            member("offset", ArrowDataType::Int64, true, 3),
            member("size", ArrowDataType::Int64, true, 4),
            member("content_type", ArrowDataType::Utf8, true, 5),
            member("checksum", ArrowDataType::Utf8, true, 6),
            member("inline", ArrowDataType::Binary, true, 7),
        ];
        let file_value = StructArray::new(
            file_members.clone().into(),
            vec![
                Arc::new(StringArray::from(vec![Some("_files/a.png")])),
                Arc::new(Int64Array::from(vec![None::<i64>])),
                Arc::new(Int64Array::from(vec![None::<i64>])),
                Arc::new(StringArray::from(vec![None::<&str>])),
                Arc::new(StringArray::from(vec![None::<&str>])),
                Arc::new(BinaryArray::from(vec![None::<&[u8]>])),
            ],
            None,
        );
        let file = parquet_file(
            vec![
                file_field("v", struct_type(variant_members), Some(1)),
                file_field("f", struct_type(file_members), Some(2)),
            ],
            vec![Arc::new(variant), Arc::new(file_value)],
        );
        let schema = StructType::new_unchecked([
            requested("v", DataType::unshredded_variant(), true, Some(1)),
            requested("f", DataType::file_type(), true, Some(2)),
        ]);

        let batch = read(file, schema, ParquetFieldMatching::Id).unwrap();
        let v = batch.column_by_name("v").unwrap().as_struct();
        let bytes = |name: &str| s_binary(v, name);
        assert_eq!(bytes("metadata"), [b"\x01\x00\x00".to_vec()]);
        assert_eq!(bytes("value"), [b"\x0c\x2a".to_vec()]);
        let f = batch.column_by_name("f").unwrap().as_struct();
        let uri: Vec<_> = f
            .column_by_name("uri")
            .unwrap()
            .as_string::<i32>()
            .iter()
            .collect();
        assert_eq!(uri, [Some("_files/a.png")]);
    }

    fn s_binary(s: &StructArray, name: &str) -> Vec<Vec<u8>> {
        s.column_by_name(name)
            .unwrap()
            .as_binary::<i32>()
            .iter()
            .map(|value| value.unwrap().to_vec())
            .collect()
    }

    /// `aa` (ID 1) is `array<array<struct<a (ID 2), b (ID 3)>>>` and the request reverses the
    /// struct's children. Rows: `[[{1, 2}, {3, 4}]]` and `[[{5, 6}], []]`.
    #[rstest]
    fn reordering_structs_inside_nested_lists(
        #[values(ParquetFieldMatching::IdOrName, ParquetFieldMatching::Id)]
        matching: ParquetFieldMatching,
    ) {
        let leaf_fields = vec![
            file_field("a", ArrowDataType::Int32, Some(2)),
            file_field("b", ArrowDataType::Int32, Some(3)),
        ];
        let structs = StructArray::new(
            leaf_fields.clone().into(),
            vec![ints(&[1, 3, 5]), ints(&[2, 4, 6])],
            None,
        );
        let inner_element = Arc::new(ArrowField::new("element", struct_type(leaf_fields), true));
        let inner = ListArray::new(
            inner_element.clone(),
            OffsetBuffer::new(vec![0, 2, 3, 3].into()),
            Arc::new(structs),
            None,
        );
        let outer_element = Arc::new(ArrowField::new(
            "element",
            ArrowDataType::List(inner_element),
            true,
        ));
        let outer = ListArray::new(
            outer_element.clone(),
            OffsetBuffer::new(vec![0, 1, 3].into()),
            Arc::new(inner),
            None,
        );
        let file = parquet_file(
            vec![file_field(
                "aa",
                ArrowDataType::List(outer_element),
                Some(1),
            )],
            vec![Arc::new(outer)],
        );
        let leaf = StructType::new_unchecked([
            requested("b", DataType::INTEGER, true, Some(3)),
            requested("a", DataType::INTEGER, true, Some(2)),
        ]);
        let schema = StructType::new_unchecked([requested(
            "aa",
            ArrayType::new(ArrayType::new(leaf, true), true),
            true,
            Some(1),
        )]);

        let batch = read(file, schema, matching).unwrap();
        let outer = batch.column_by_name("aa").unwrap().as_list::<i32>();
        assert_eq!(outer.value_offsets(), &[0, 1, 3]);
        let inner = outer.values().as_list::<i32>();
        assert_eq!(inner.value_offsets(), &[0, 2, 3, 3]);
        let structs = inner.values().as_struct();
        assert_eq!(structs.column_names(), ["b", "a"]);
        assert_eq!(
            int_values(structs.column(0).as_ref()),
            [Some(2), Some(4), Some(6)]
        );
        assert_eq!(
            int_values(structs.column(1).as_ref()),
            [Some(1), Some(3), Some(5)]
        );
    }

    /// `m` (ID 1) is a nullable `map<int, struct<a (ID 2), b (ID 3)>>` whose second row is null,
    /// and the request reverses the value struct's children.
    #[rstest]
    fn reordering_map_values_keeps_null_map_rows(
        #[values(ParquetFieldMatching::IdOrName, ParquetFieldMatching::Id)]
        matching: ParquetFieldMatching,
    ) {
        let value_fields = vec![
            file_field("a", ArrowDataType::Int32, Some(2)),
            file_field("b", ArrowDataType::Int32, Some(3)),
        ];
        let entry_fields = vec![
            ArrowField::new("key", ArrowDataType::Int32, false),
            ArrowField::new("value", struct_type(value_fields.clone()), true),
        ];
        let values = StructArray::new(value_fields.into(), vec![ints(&[1]), ints(&[2])], None);
        let entries = StructArray::new(
            entry_fields.clone().into(),
            vec![ints(&[10]), Arc::new(values)],
            None,
        );
        let entries_field = Arc::new(ArrowField::new(
            "key_value",
            struct_type(entry_fields),
            false,
        ));
        let map = MapArray::new(
            entries_field.clone(),
            OffsetBuffer::new(vec![0, 1, 1].into()),
            entries,
            Some(NullBuffer::from(vec![true, false])),
            false,
        );
        let file = parquet_file(
            vec![file_field(
                "m",
                ArrowDataType::Map(entries_field, false),
                Some(1),
            )],
            vec![Arc::new(map)],
        );
        let value = StructType::new_unchecked([
            requested("b", DataType::INTEGER, true, Some(3)),
            requested("a", DataType::INTEGER, true, Some(2)),
        ]);
        let schema = StructType::new_unchecked([requested(
            "m",
            MapType::new(DataType::INTEGER, value, true),
            true,
            Some(1),
        )]);

        let batch = read(file, schema, matching).unwrap();
        let m = batch.column_by_name("m").unwrap();
        assert!(batch.schema().field_with_name("m").unwrap().is_nullable());
        assert_eq!(validity(m.as_ref()), [true, false]);
        let m = m.as_map();
        assert_eq!(m.value_offsets(), &[0, 1, 1]);
        assert_eq!(int_values(m.keys().as_ref()), [Some(10)]);
        let values = m.values().as_struct();
        assert_eq!(values.column_names(), ["b", "a"]);
        assert_eq!(int_values(values.column(0).as_ref()), [Some(2)]);
        assert_eq!(int_values(values.column(1).as_ref()), [Some(1)]);
    }

    /// A batch that lacks a projected column is rejected, whether or not the plan reorders.
    #[rstest]
    #[case::identity_order(["a", "b"])]
    #[case::reordered(["b", "a"])]
    fn fixup_rejects_batch_that_does_not_match_projection(#[case] requested_order: [&str; 2]) {
        let file = parquet_file(
            vec![
                file_field("a", ArrowDataType::Int32, Some(1)),
                file_field("b", ArrowDataType::Int32, Some(2)),
            ],
            vec![ints(&[1, 2, 3]), ints(&[4, 5, 6])],
        );
        let metadata =
            ArrowReaderMetadata::load(&file, ParquetReadPlan::arrow_reader_options()).unwrap();
        let id = |name: &str| if name == "a" { 1 } else { 2 };
        let schema = StructType::new_unchecked(
            requested_order.map(|name| requested(name, DataType::INTEGER, true, Some(id(name)))),
        );
        let plan =
            ParquetReadPlan::try_new(schema.into(), &metadata, ParquetFieldMatching::Id).unwrap();
        let only_a = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![file_field(
                "a",
                ArrowDataType::Int32,
                Some(1),
            )])),
            vec![ints(&[1, 2, 3])],
        )
        .unwrap();
        let Err(err) = plan.fixup(only_a, None, None) else {
            panic!("fixup accepted a batch without column b");
        };
        assert!(err.to_string().contains("does not match"), "{err}");
    }

    /// The caller drops deleted rows before fixup and supplies the surviving file positions; the
    /// row index column carries exactly those positions across batches.
    #[test]
    fn row_indexes_of_prefiltered_batches_cross_batch_boundaries() {
        let file = parquet_file(
            vec![file_field("a", ArrowDataType::Int32, Some(1))],
            vec![ints(&[1, 2, 3])],
        );
        let metadata =
            ArrowReaderMetadata::load(&file, ParquetReadPlan::arrow_reader_options()).unwrap();
        let schema = Arc::new(StructType::new_unchecked([
            requested("a", DataType::INTEGER, true, Some(1)),
            StructField::create_metadata_column("row_index", MetadataColumnSpec::RowIndex),
        ]));
        let plan = ParquetReadPlan::try_new(schema, &metadata, ParquetFieldMatching::Id).unwrap();
        let batch = |values: &[i32]| {
            RecordBatch::try_new(
                Arc::new(ArrowSchema::new(vec![file_field(
                    "a",
                    ArrowDataType::Int32,
                    Some(1),
                )])),
                vec![ints(values)],
            )
            .unwrap()
        };
        // File positions 101 and 102 were deleted: the first batch keeps 99 and 100, the second
        // keeps 103.
        let mut surviving = [99_i64, 100, 103].into_iter();
        let row_index = |batch: RecordBatch| -> Vec<Option<i64>> {
            batch
                .column_by_name("row_index")
                .unwrap()
                .as_primitive::<Int64Type>()
                .iter()
                .collect()
        };
        let first: RecordBatch = plan
            .fixup(batch(&[1, 2]), Some(&mut surviving), None)
            .unwrap()
            .into();
        let second: RecordBatch = plan
            .fixup(batch(&[5]), Some(&mut surviving), None)
            .unwrap()
            .into();
        assert_eq!(row_index(first), [Some(99), Some(100)]);
        assert_eq!(row_index(second), [Some(103)]);
        assert_eq!(surviving.next(), None);
    }

    // === Round 2 regression tests ===

    /// Builds a column for `field`: `Int32` leaves get `values`, structs get one such column per
    /// child.
    fn column_for(field: &ArrowField, values: &[i32]) -> ArrayRef {
        match field.data_type() {
            ArrowDataType::Struct(children) => Arc::new(StructArray::new(
                children.clone(),
                children
                    .iter()
                    .map(|child| column_for(child, values))
                    .collect(),
                None,
            )),
            _ => ints(values),
        }
    }

    fn batch_of(fields: Vec<ArrowField>) -> RecordBatch {
        let columns = fields
            .iter()
            .map(|field| column_for(field, &[1, 2, 3]))
            .collect();
        RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap()
    }

    fn plain(name: &str) -> ArrowField {
        ArrowField::new(name, ArrowDataType::Int32, true)
    }

    /// A batch whose columns have the planned types but not the planned order or identity would be
    /// relabeled positionally into wrong values, so `fixup` rejects it. The plan reads `a` (ID 1)
    /// and `b` (ID 2), or `s` (ID 1) with `x` (ID 2) and `y` (ID 3).
    #[rstest]
    #[case::name_swapped_columns(
        ParquetFieldMatching::Name,
        vec![
            file_field("a", ArrowDataType::Int32, Some(1)),
            file_field("b", ArrowDataType::Int32, Some(2)),
        ],
        vec![
            file_field("b", ArrowDataType::Int32, Some(2)),
            file_field("a", ArrowDataType::Int32, Some(1)),
        ]
    )]
    #[case::id_swapped_columns_without_ids(
        ParquetFieldMatching::Id,
        vec![
            file_field("a", ArrowDataType::Int32, Some(1)),
            file_field("b", ArrowDataType::Int32, Some(2)),
        ],
        vec![plain("b"), plain("a")]
    )]
    #[case::id_swapped_ids(
        ParquetFieldMatching::Id,
        vec![
            file_field("a", ArrowDataType::Int32, Some(1)),
            file_field("b", ArrowDataType::Int32, Some(2)),
        ],
        vec![
            file_field("a", ArrowDataType::Int32, Some(2)),
            file_field("b", ArrowDataType::Int32, Some(1)),
        ]
    )]
    #[case::name_swapped_nested_columns(
        ParquetFieldMatching::Name,
        vec![file_field(
            "s",
            struct_type(vec![
                file_field("x", ArrowDataType::Int32, Some(2)),
                file_field("y", ArrowDataType::Int32, Some(3)),
            ]),
            Some(1),
        )],
        vec![file_field("s", struct_type(vec![plain("y"), plain("x")]), Some(1))]
    )]
    fn fixup_rejects_batch_with_planned_types_in_wrong_order(
        #[case] matching: ParquetFieldMatching,
        #[case] file_fields: Vec<ArrowField>,
        #[case] batch_fields: Vec<ArrowField>,
    ) {
        let file_batch = batch_of(file_fields);
        let file = parquet_file(
            file_batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.as_ref().clone())
                .collect(),
            file_batch.columns().to_vec(),
        );
        let metadata =
            ArrowReaderMetadata::load(&file, ParquetReadPlan::arrow_reader_options()).unwrap();
        let requested = StructType::try_from_arrow(metadata.schema().as_ref()).unwrap();
        let plan = ParquetReadPlan::try_new(requested.into(), &metadata, matching).unwrap();
        let err = match plan.fixup(batch_of(batch_fields), None, None) {
            Ok(data) => panic!(
                "fixup relabeled an out-of-order batch: {:?}",
                data.record_batch()
            ),
            Err(err) => err.to_string(),
        };
        assert!(
            err.contains("does not match the read plan's projection"),
            "{err}"
        );
    }

    /// `s` (ID 1) holds only `old: map<int, int>` (ID 2), the request asks only for a new child.
    /// The placeholder read must be a projection the Parquet reader can decode.
    #[rstest]
    fn placeholder_for_struct_of_map_is_readable(
        #[values(ParquetFieldMatching::Id, ParquetFieldMatching::Name)]
        matching: ParquetFieldMatching,
    ) {
        let entry_fields = vec![
            ArrowField::new("key", ArrowDataType::Int32, false),
            ArrowField::new("value", ArrowDataType::Int32, true),
        ];
        let entries_field = Arc::new(ArrowField::new(
            "key_value",
            struct_type(entry_fields.clone()),
            false,
        ));
        let entries = StructArray::new(entry_fields.into(), vec![ints(&[1]), ints(&[10])], None);
        let old = file_field(
            "old",
            ArrowDataType::Map(entries_field.clone(), false),
            Some(2),
        );
        let map = MapArray::new(
            entries_field,
            OffsetBuffer::new(vec![0, 1, 1].into()),
            entries,
            Some(NullBuffer::from(vec![true, false])),
            false,
        );
        let s = StructArray::new(
            vec![old.clone()].into(),
            vec![Arc::new(map)],
            Some(NullBuffer::from(vec![true, false])),
        );
        let file = parquet_file(
            vec![file_field("s", struct_type(vec![old]), Some(1))],
            vec![Arc::new(s)],
        );
        let schema = StructType::new_unchecked([requested(
            "s",
            StructType::new_unchecked([requested("new", DataType::INTEGER, true, Some(5))]),
            true,
            Some(1),
        )]);

        let batch = read(file, schema, matching).unwrap();
        let s = batch.column_by_name("s").unwrap();
        assert_eq!(validity(s.as_ref()), [true, false]);
        assert_eq!(int_values(s.as_struct().column(0).as_ref()), [None, None]);
    }

    /// The file's Arrow schema has a leafless struct between `a` and `s`, so `s.old` is Parquet
    /// leaf 1, not 2.
    #[rstest]
    #[case::id_placeholder(ParquetFieldMatching::Id, "new", Some(4))]
    #[case::name_placeholder(ParquetFieldMatching::Name, "new", Some(4))]
    #[case::id_or_name_present_child(ParquetFieldMatching::IdOrName, "old", Some(3))]
    fn leafless_struct_does_not_shift_leaf_indices(
        #[case] matching: ParquetFieldMatching,
        #[case] child: &str,
        #[case] child_id: Option<i64>,
    ) {
        let old = file_field("old", ArrowDataType::Int32, Some(3));
        let a = file_field("a", ArrowDataType::Int32, Some(1));
        let s = file_field("s", struct_type(vec![old.clone()]), Some(2));
        let empty = file_field("empty", struct_type(vec![]), Some(9));
        let parquet_schema = crate::parquet::arrow::ArrowSchemaConverter::new()
            .convert(&ArrowSchema::new(vec![a.clone(), s.clone()]))
            .unwrap();
        assert_eq!(parquet_schema.num_columns(), 2);
        let file_schema = ArrowSchema::new(vec![a, empty, s.clone()]);
        let schema = StructType::new_unchecked([requested(
            "s",
            StructType::new_unchecked([requested(child, DataType::INTEGER, true, child_id)]),
            true,
            Some(2),
        )]);

        let plan = ParquetReadPlan::try_new_from_schemas(
            schema.into(),
            &file_schema,
            &parquet_schema,
            matching,
        )
        .unwrap();
        let mask = plan.projection_mask();
        assert!(!mask.leaf_included(0));
        assert!(mask.leaf_included(1));

        let decoded = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![s.clone()])),
            vec![Arc::new(StructArray::new(
                vec![old].into(),
                vec![ints(&[7, 8, 9])],
                Some(NullBuffer::from(vec![true, false, true])),
            ))],
        )
        .unwrap();
        let batch: RecordBatch = plan.fixup(decoded, None, None).unwrap().into();
        let s = batch.column_by_name("s").unwrap();
        assert_eq!(validity(s.as_ref()), [true, false, true]);
        let expected = if child == "old" {
            vec![Some(7), None, Some(9)]
        } else {
            vec![None, None, None]
        };
        assert_eq!(int_values(s.as_struct().column(0).as_ref()), expected);
    }

    /// A `ListView<struct<a, b>>` column has two leaves, like the equivalent `List`.
    #[test]
    fn list_view_of_struct_projects_and_reorders_both_leaves() {
        let leaf_fields = vec![
            file_field("a", ArrowDataType::Int32, Some(2)),
            file_field("b", ArrowDataType::Int32, Some(3)),
        ];
        let element = Arc::new(ArrowField::new(
            "element",
            struct_type(leaf_fields.clone()),
            true,
        ));
        let parquet_schema = crate::parquet::arrow::ArrowSchemaConverter::new()
            .convert(&ArrowSchema::new(vec![file_field(
                "l",
                ArrowDataType::List(element.clone()),
                Some(1),
            )]))
            .unwrap();
        assert_eq!(parquet_schema.num_columns(), 2);
        let l = file_field("l", ArrowDataType::ListView(element.clone()), Some(1));
        let file_schema = ArrowSchema::new(vec![l.clone()]);
        let schema = StructType::new_unchecked([requested(
            "l",
            ArrayType::new(
                StructType::new_unchecked([
                    requested("b", DataType::INTEGER, true, Some(3)),
                    requested("a", DataType::INTEGER, true, Some(2)),
                ]),
                true,
            ),
            true,
            Some(1),
        )]);

        let plan = ParquetReadPlan::try_new_from_schemas(
            schema.into(),
            &file_schema,
            &parquet_schema,
            ParquetFieldMatching::Id,
        )
        .unwrap();
        assert!(plan.projection_mask().leaf_included(0));
        assert!(plan.projection_mask().leaf_included(1));

        let values = StructArray::new(leaf_fields.into(), vec![ints(&[1, 3]), ints(&[2, 4])], None);
        let list_view = GenericListViewArray::<i32>::try_new(
            element,
            vec![0, 1].into(),
            vec![1, 1].into(),
            Arc::new(values),
            None,
        )
        .unwrap();
        let decoded =
            RecordBatch::try_new(Arc::new(file_schema), vec![Arc::new(list_view)]).unwrap();
        let batch: RecordBatch = plan.fixup(decoded, None, None).unwrap().into();
        let l = batch.column_by_name("l").unwrap().as_list_view::<i32>();
        let structs = l.values().as_struct();
        assert_eq!(structs.column_names(), ["b", "a"]);
        assert_eq!(int_values(structs.column(0).as_ref()), [Some(2), Some(4)]);
        assert_eq!(int_values(structs.column(1).as_ref()), [Some(1), Some(3)]);
    }

    /// A UDT's `sqlType` members carry no column mapping IDs: ID validation stops at the UDT, an
    /// absent nullable UDT column reads as nulls, and a present one reads its members by name.
    #[cfg(feature = "udt-in-dev")]
    #[rstest]
    #[case::absent(false, NULLS.to_vec())]
    #[case::present(true, vec![Some(1), Some(2), Some(3)])]
    fn id_matching_stops_at_user_defined_types(
        #[case] present: bool,
        #[case] expected_x: Vec<Option<i32>>,
    ) {
        use crate::schema::UserDefinedType;

        let mut fields = vec![file_field("a", ArrowDataType::Int32, Some(1))];
        if present {
            fields.push(file_field(
                "u",
                struct_type(vec![ArrowField::new("x", ArrowDataType::Int32, true)]),
                Some(7),
            ));
        }
        let file_batch = batch_of(fields);
        let file = parquet_file(
            file_batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.as_ref().clone())
                .collect(),
            file_batch.columns().to_vec(),
        );
        let udt = UserDefinedType::try_new(
            StructType::new_unchecked([StructField::nullable("x", DataType::INTEGER)]),
            HashMap::new(),
        )
        .unwrap();
        let schema = StructType::new_unchecked([
            requested("a", DataType::INTEGER, true, Some(1)),
            requested("u", udt, true, Some(7)),
        ]);

        let batch = read(file, schema, ParquetFieldMatching::Id).unwrap();
        let u = batch.column_by_name("u").unwrap();
        if present {
            assert_eq!(int_values(u.as_struct().column(0).as_ref()), expected_x);
        } else {
            assert_eq!(u.null_count(), 3);
        }
    }

    // === Dictionaries of nested values (fail closed) ===

    fn dictionary_of(value: ArrowDataType) -> ArrowDataType {
        ArrowDataType::Dictionary(Box::new(ArrowDataType::Int32), Box::new(value))
    }

    fn converted_parquet_schema(fields: Vec<ArrowField>) -> SchemaDescriptor {
        crate::parquet::arrow::ArrowSchemaConverter::new()
            .convert(&ArrowSchema::new(fields))
            .unwrap()
    }

    fn assert_unsupported_nested_dictionary(err: &KernelError) {
        assert!(
            matches!(err.without_backtrace(), KernelError::Unsupported(_)),
            "{err:?}"
        );
        assert!(
            err.to_string()
                .contains("dictionary-encoded nested types are not supported"),
            "{err}"
        );
    }

    fn int_map_field(name: &str, value: ArrowDataType, id: Option<i32>) -> ArrowField {
        let entries = ArrowField::new(
            "key_value",
            struct_type(vec![
                ArrowField::new("key", ArrowDataType::Int32, false),
                ArrowField::new("value", value, true),
            ]),
            false,
        );
        file_field(name, ArrowDataType::Map(Arc::new(entries), false), id)
    }

    /// An external decoder's schema holds `d: Dictionary<Int32, Struct<x, y>>`. Comparing Arrow
    /// types inside the dictionary ignores child names and IDs, so a batch with the children
    /// swapped would be relabeled into wrong values; the plan refuses the schema instead.
    #[test]
    fn nested_dictionary_with_swapped_children_is_rejected() {
        let children = |order: [&str; 2]| {
            order
                .map(|name| file_field(name, ArrowDataType::Int32, None))
                .to_vec()
        };
        let parquet_schema = converted_parquet_schema(vec![file_field(
            "d",
            struct_type(children(["x", "y"])),
            None,
        )]);
        let file_schema = ArrowSchema::new(vec![file_field(
            "d",
            dictionary_of(struct_type(children(["x", "y"]))),
            None,
        )]);
        let schema = StructType::new_unchecked([requested(
            "d",
            StructType::new_unchecked([
                requested("x", DataType::INTEGER, true, None),
                requested("y", DataType::INTEGER, true, None),
            ]),
            true,
            None,
        )]);
        let plan = match ParquetReadPlan::try_new_from_schemas(
            schema.into(),
            &file_schema,
            &parquet_schema,
            ParquetFieldMatching::Name,
        ) {
            Err(err) => return assert_unsupported_nested_dictionary(&err),
            Ok(plan) => plan,
        };
        // Reached only if the plan accepted the schema: show what a swapped batch turns into.
        let swapped = StructArray::new(
            children(["y", "x"]).into(),
            vec![ints(&[10, 20]), ints(&[1, 2])],
            None,
        );
        let dictionary =
            DictionaryArray::<Int32Type>::try_new(vec![0, 1].into(), Arc::new(swapped)).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![file_field(
                "d",
                dictionary.data_type().clone(),
                None,
            )])),
            vec![Arc::new(dictionary)],
        )
        .unwrap();
        match plan.fixup(batch, None, None) {
            Ok(data) => panic!(
                "plan accepted the schema and relabeled: {:?}",
                data.record_batch()
            ),
            Err(err) => panic!("plan accepted the schema; fixup failed with {err}"),
        }
    }

    /// `s.old` is `Dictionary<Int32, Map<int, int>>` and only a new child of `s` is requested. The
    /// placeholder for a map inside a dictionary would be its key leaf alone, which is not
    /// decodable; the plan refuses the schema instead.
    #[test]
    fn map_inside_dictionary_is_rejected_instead_of_key_only_placeholder() {
        let map = int_map_field("old", ArrowDataType::Int32, Some(2));
        let parquet_schema = converted_parquet_schema(vec![file_field(
            "s",
            struct_type(vec![map.clone()]),
            Some(1),
        )]);
        let old = file_field("old", dictionary_of(map.data_type().clone()), Some(2));
        let file_schema = ArrowSchema::new(vec![file_field("s", struct_type(vec![old]), Some(1))]);
        let schema = StructType::new_unchecked([requested(
            "s",
            StructType::new_unchecked([requested("new", DataType::INTEGER, true, Some(5))]),
            true,
            Some(1),
        )]);
        match ParquetReadPlan::try_new_from_schemas(
            schema.into(),
            &file_schema,
            &parquet_schema,
            ParquetFieldMatching::Id,
        ) {
            Err(err) => assert_unsupported_nested_dictionary(&err),
            Ok(plan) => {
                let mask = plan.projection_mask();
                let leaves: Vec<_> = (0..parquet_schema.num_columns())
                    .filter(|&leaf| mask.leaf_included(leaf))
                    .collect();
                panic!("plan accepted the schema and selects leaves {leaves:?}");
            }
        }
    }

    /// An unrequested `Dictionary<Int32, Struct<a, b>>` precedes the requested scalar `c`.
    #[test]
    fn unrequested_nested_dictionary_before_requested_scalar_is_rejected() {
        let children = vec![
            file_field("a", ArrowDataType::Int32, Some(2)),
            file_field("b", ArrowDataType::Int32, Some(3)),
        ];
        let c = file_field("c", ArrowDataType::Int32, Some(4));
        let parquet_schema = converted_parquet_schema(vec![
            file_field("d", struct_type(children.clone()), Some(1)),
            c.clone(),
        ]);
        let file_schema = ArrowSchema::new(vec![
            file_field("d", dictionary_of(struct_type(children)), Some(1)),
            c,
        ]);
        let schema = StructType::new_unchecked([requested("c", DataType::INTEGER, true, Some(4))]);
        match ParquetReadPlan::try_new_from_schemas(
            schema.into(),
            &file_schema,
            &parquet_schema,
            ParquetFieldMatching::Id,
        ) {
            Err(err) => assert_unsupported_nested_dictionary(&err),
            Ok(plan) => panic!("plan accepted the schema: {plan:?}"),
        }
    }

    /// A decoded batch holding a dictionary of nested values is refused before any relabeling.
    #[test]
    fn fixup_rejects_batch_with_nested_dictionary() {
        let children = vec![
            file_field("x", ArrowDataType::Int32, Some(2)),
            file_field("y", ArrowDataType::Int32, Some(3)),
        ];
        let file = parquet_file(
            vec![file_field("s", struct_type(children.clone()), Some(1))],
            vec![column_for(
                &file_field("s", struct_type(children.clone()), Some(1)),
                &[1, 2],
            )],
        );
        let metadata =
            ArrowReaderMetadata::load(&file, ParquetReadPlan::arrow_reader_options()).unwrap();
        let requested_schema = StructType::try_from_arrow(metadata.schema().as_ref()).unwrap();
        let plan =
            ParquetReadPlan::try_new(requested_schema.into(), &metadata, ParquetFieldMatching::Id)
                .unwrap();
        let values = StructArray::new(children.into(), vec![ints(&[1]), ints(&[2])], None);
        let dictionary =
            DictionaryArray::<Int32Type>::try_new(vec![0, 0].into(), Arc::new(values)).unwrap();
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![file_field(
                "s",
                dictionary.data_type().clone(),
                Some(1),
            )])),
            vec![Arc::new(dictionary)],
        )
        .unwrap();
        let Err(err) = plan.fixup(batch, None, None) else {
            panic!("fixup accepted a dictionary of structs");
        };
        assert_unsupported_nested_dictionary(&err);
    }

    /// Dictionaries of strings, which the Parquet reader produces when the file's embedded Arrow
    /// schema asks for them, keep working.
    #[rstest]
    fn dictionary_encoded_strings_still_read(
        #[values(ParquetFieldMatching::Id, ParquetFieldMatching::Name)]
        matching: ParquetFieldMatching,
    ) {
        let values = StringArray::from(vec!["x", "y"]);
        let dictionary =
            DictionaryArray::<Int32Type>::try_new(vec![0, 1, 0].into(), Arc::new(values)).unwrap();
        let file = parquet_file(
            vec![file_field("t", dictionary.data_type().clone(), Some(1))],
            vec![Arc::new(dictionary)],
        );
        // Keep the embedded Arrow schema so the reader decodes a dictionary.
        let metadata = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).unwrap();
        assert!(matches!(
            metadata.schema().field(0).data_type(),
            ArrowDataType::Dictionary(..)
        ));
        let schema = StructType::new_unchecked([requested("t", DataType::STRING, true, Some(1))]);
        let plan = ParquetReadPlan::try_new(schema.into(), &metadata, matching).unwrap();
        let batch = ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata)
            .with_projection(plan.projection_mask())
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let batch: RecordBatch = plan.fixup(batch, None, None).unwrap().into();
        let t = crate::arrow::compute::cast(batch.column(0), &ArrowDataType::Utf8).unwrap();
        let t: Vec<_> = t.as_string::<i32>().iter().collect();
        assert_eq!(t, [Some("x"), Some("y"), Some("x")]);
    }

    /// `l` (ID 1) is `array<map<int, struct<a (ID 2), b (ID 3)>>>` and the request reverses the
    /// value struct's children: reordering descends through the list into the map.
    #[rstest]
    fn reordering_map_values_inside_lists(
        #[values(ParquetFieldMatching::IdOrName, ParquetFieldMatching::Id)]
        matching: ParquetFieldMatching,
    ) {
        let value_fields = vec![
            file_field("a", ArrowDataType::Int32, Some(2)),
            file_field("b", ArrowDataType::Int32, Some(3)),
        ];
        let map = int_map_field("element", struct_type(value_fields.clone()), None);
        let ArrowDataType::Map(entries_field, _) = map.data_type() else {
            unreachable!()
        };
        let ArrowDataType::Struct(entry_fields) = entries_field.data_type() else {
            unreachable!()
        };
        let values = StructArray::new(
            value_fields.into(),
            vec![ints(&[1, 3]), ints(&[2, 4])],
            None,
        );
        let entries = StructArray::new(
            entry_fields.clone(),
            vec![ints(&[10, 11]), Arc::new(values)],
            None,
        );
        let maps = MapArray::new(
            entries_field.clone(),
            OffsetBuffer::new(vec![0, 1, 2].into()),
            entries,
            None,
            false,
        );
        let element = Arc::new(map.with_nullable(true));
        let list = ListArray::new(
            element.clone(),
            OffsetBuffer::new(vec![0, 2].into()),
            Arc::new(maps),
            None,
        );
        let file = parquet_file(
            vec![file_field("l", ArrowDataType::List(element), Some(1))],
            vec![Arc::new(list)],
        );
        let value = StructType::new_unchecked([
            requested("b", DataType::INTEGER, true, Some(3)),
            requested("a", DataType::INTEGER, true, Some(2)),
        ]);
        let schema = StructType::new_unchecked([requested(
            "l",
            ArrayType::new(MapType::new(DataType::INTEGER, value, true), true),
            true,
            Some(1),
        )]);

        let batch = read(file, schema, matching).unwrap();
        let l = batch.column_by_name("l").unwrap().as_list::<i32>();
        assert_eq!(l.value_offsets(), &[0, 2]);
        let maps = l.values().as_map();
        assert_eq!(int_values(maps.keys().as_ref()), [Some(10), Some(11)]);
        let values = maps.values().as_struct();
        assert_eq!(values.column_names(), ["b", "a"]);
        assert_eq!(int_values(values.column(0).as_ref()), [Some(2), Some(4)]);
        assert_eq!(int_values(values.column(1).as_ref()), [Some(1), Some(3)]);
    }
}
