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

use crate::KernelResult;
use crate::arrow::array::RecordBatch;
use crate::arrow::datatypes::Schema as ArrowSchema;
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

/// How a [`ParquetReadPlan`] resolves each requested field to a field of the Parquet file.
///
/// Matching happens at every struct level, including structs nested in lists and maps. A list's
/// element and a map's key and value are matched by position within their parent. A requested
/// field that matches no file field is filled with nulls if it is nullable; otherwise the plan
/// fails. File fields that match nothing are not read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParquetFieldMatching {
    /// Match by Parquet field ID when the file field has an ID that a requested field carries
    /// (`parquet.field.id`), and otherwise by name. This is the default engine's behavior. A file
    /// field with an unknown ID can match a requested field by name.
    IdOrName,
    /// Match only by Parquet field ID, as the `id` column mapping mode requires. Names are never
    /// compared: a file field with no ID, or with an ID no requested field carries, never matches,
    /// even if its name equals a requested name. Every requested non-metadata struct field must
    /// carry a distinct `parquet.field.id`. A file field ID that does not parse, or two file fields
    /// with the same requested ID, fail the plan.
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
    /// read as the requested type, or if `matching` rejects the file's fields.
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
        Ok(Self {
            requested_schema,
            output_schema,
            reorder,
            projection,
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
    /// Fails if `batch` does not have the projected file columns, if row indexes or the file
    /// location are needed but absent, or if a required (non-nullable) value is null.
    pub fn fixup(
        &self,
        batch: RecordBatch,
        row_indexes: Option<&mut dyn Iterator<Item = i64>>,
        file_location: Option<&str>,
    ) -> KernelResult<ArrowEngineData> {
        fixup_parquet_batch(
            batch,
            &self.reorder,
            row_indexes,
            file_location,
            Some(&self.output_schema),
        )
    }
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
        Array, ArrayRef, AsArray as _, Int32Array, Int64Array, ListArray, StructArray,
    };
    use crate::arrow::buffer::OffsetBuffer;
    use crate::arrow::compute::concat_batches;
    use crate::arrow::datatypes::{
        DataType as ArrowDataType, Field as ArrowField, Fields as ArrowFields, Int32Type,
        Int64Type, SchemaRef as ArrowSchemaRef,
    };
    use crate::engine::arrow_conversion::PARQUET_FIELD_ID_META_KEY;
    use crate::parquet::arrow::ArrowWriter;
    use crate::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use crate::schema::{ArrayType, DataType, MetadataColumnSpec, MetadataValue, StructType};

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
        "More than one Parquet field matches"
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
}
