//! Integration tests for the CreateTable API

mod clustering;
mod column_mapping;
mod ctas;
mod file;
mod iceberg_compat;
mod iceberg_native_v4;
mod ict;
mod interval;
mod partitioned;
mod row_tracking;
mod timestamp_ntz;
mod variant;

use std::sync::Arc;

use delta_kernel::actions::deletion_vector::{DeletionVectorDescriptor, DeletionVectorStorageType};
use delta_kernel::actions::deletion_vector_writer::{
    KernelDeletionVector, StreamingDeletionVectorWriter,
};
use delta_kernel::arrow::array::{ArrayRef, BooleanArray, Int64Array, StringArray, StructArray};
use delta_kernel::arrow::record_batch::RecordBatch;
use delta_kernel::committer::FileSystemCommitter;
use delta_kernel::engine::PanicEngine;
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use delta_kernel::engine::arrow_data::EngineDataArrowExt;
use delta_kernel::parquet::arrow::ArrowWriter;
use delta_kernel::schema::{
    ColumnMetadataKey, DataType, MetadataValue, StructField, StructType, schema_ref,
};
use delta_kernel::snapshot::Snapshot;
use delta_kernel::table_features::{
    TABLE_FEATURES_MIN_READER_VERSION, TABLE_FEATURES_MIN_WRITER_VERSION, TableFeature,
};
use delta_kernel::table_properties::{ParquetCompressionCodec, TableProperties};
use delta_kernel::transaction::create_table::{CreateTableTransaction, create_table};
use delta_kernel::transaction::data_layout::DataLayout;
use delta_kernel::{KernelError, KernelResult};
use rstest::rstest;
use serde_json::Value;
use test_utils::{
    assert_result_error_with_message, create_add_files_metadata, read_actions_from_commit,
    read_scan, test_table_setup, test_table_setup_mt,
};
use uuid::Uuid;

/// Helper to create a simple two-column schema for tests.
/// Shared with sub-modules.
pub(crate) fn simple_schema() -> KernelResult<Arc<StructType>> {
    Ok(schema_ref! {
        nullable "id": INTEGER,
        nullable "value": STRING,
    })
}

/// Helper to create a three-column schema for partition tests (id, date, value).
/// Shared with sub-modules.
pub(crate) fn partition_test_schema() -> KernelResult<Arc<StructType>> {
    Ok(schema_ref! {
        nullable "id": INTEGER,
        nullable "date": DATE,
        nullable "value": STRING,
    })
}

#[tokio::test]
async fn test_create_simple_table() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    // Create schema for an events table
    let schema = schema_ref! {
        nullable "event_id": LONG,
        nullable "user_id": LONG,
        nullable "event_type": STRING,
        nullable "timestamp": TIMESTAMP,
        nullable "properties": STRING,
    };

    // Create table using new API
    let _ = create_table(&table_path, schema.clone(), "DeltaKernel-RS/0.17.0", true)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?;

    // Verify table was created
    let table_url = delta_kernel::try_parse_uri(&table_path)?;
    let snapshot = Snapshot::builder_for(table_url).build(engine.as_ref())?;

    assert_eq!(snapshot.version(), 0);
    assert_eq!(snapshot.schema().fields().len(), 5);

    // Verify protocol versions via snapshot
    let protocol = snapshot.table_configuration().protocol();
    assert_eq!(
        protocol.min_reader_version(),
        TABLE_FEATURES_MIN_READER_VERSION
    );
    assert_eq!(
        protocol.min_writer_version(),
        TABLE_FEATURES_MIN_WRITER_VERSION
    );
    // Verify no reader/writer features are set (empty for table features mode)
    assert!(protocol.reader_features().is_some_and(|f| f.is_empty()));
    assert!(protocol.writer_features().is_some_and(|f| f.is_empty()));

    // Verify no table properties are set via public API
    assert_eq!(snapshot.table_properties(), &TableProperties::default());

    // Verify schema field names
    let field_names: Vec<_> = snapshot
        .schema()
        .fields()
        .map(|f| f.name().to_string())
        .collect();
    assert!(field_names.contains(&"event_id".to_string()));
    assert!(field_names.contains(&"user_id".to_string()));
    assert!(field_names.contains(&"event_type".to_string()));
    assert!(field_names.contains(&"timestamp".to_string()));
    assert!(field_names.contains(&"properties".to_string()));

    Ok(())
}

#[rstest]
#[case::plain(None)]
#[case::inline(Some(DeletionVectorStorageType::Inline))]
#[case::packed_relative(Some(DeletionVectorStorageType::PersistedRelative))]
fn deterministic_create_metadata_reproduces_version_zero_with_data(
    #[case] storage_type: Option<DeletionVectorStorageType>,
) -> Result<(), Box<dyn std::error::Error>> {
    // GIVEN: A non-null dimension Parquet object with fixed table and commit identities.
    let schema = schema_ref! {
        not_null "id": LONG,
        not_null "name": STRING,
        not_null "group_id": LONG,
    };
    let batch = RecordBatch::try_new(
        Arc::new(schema.as_ref().try_into_arrow()?),
        vec![
            Arc::new(Int64Array::from(vec![7, 8, 42])),
            Arc::new(StringArray::from(vec!["alpha", "beta", "gamma"])),
            Arc::new(Int64Array::from(vec![1, 1, 2])),
        ],
    )?;
    let mut parquet = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut parquet, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;

    let table_id = Uuid::parse_str("910bd2ac-49b5-4b53-83a0-d7924972ac14")?;
    let commit_id = Uuid::parse_str("bc00d5f9-1f26-480c-91ed-2f6b341b1d02")?;
    let created_time = 1_700_000_000_000;
    let commit_timestamp = created_time + 1;
    let mut v0_logs = Vec::new();

    let mut packed_bytes = Vec::new();
    let packed_uuid = Uuid::from_u128(0xca77);
    let descriptor = match storage_type {
        Some(DeletionVectorStorageType::Inline) => {
            Some(DeletionVectorDescriptor::inline_from_positions([0])?)
        }
        Some(DeletionVectorStorageType::PersistedRelative) => {
            let mut writer = StreamingDeletionVectorWriter::new(&mut packed_bytes);
            let mut unrelated = KernelDeletionVector::new();
            unrelated.add_deleted_row_indexes([2]);
            writer.write_deletion_vector(unrelated)?;
            let mut deleted = KernelDeletionVector::new();
            deleted.add_deleted_row_indexes([0]);
            let frame = writer.write_deletion_vector(deleted)?;
            writer.finalize()?;
            assert!(frame.offset > 1);
            Some(DeletionVectorDescriptor::try_new(
                DeletionVectorStorageType::PersistedRelative,
                format!("dv{}", z85::encode(packed_uuid.as_bytes())),
                Some(frame.offset),
                frame.size_in_bytes,
                frame.cardinality,
            )?)
        }
        None => None,
        other => panic!("unexpected test storage type {other:?}"),
    };
    let expected = if descriptor.is_some() {
        batch.slice(1, 2)
    } else {
        batch.clone()
    };

    for _ in 0..2 {
        // WHEN: Identical objects and Add metadata are committed at independent table roots.
        let (temp_dir, table_path, engine) = test_table_setup()?;
        let table_url = delta_kernel::try_parse_uri(&table_path)?;
        std::fs::write(temp_dir.path().join("data.parquet"), &parquet)?;
        if !packed_bytes.is_empty() {
            let directory = temp_dir.path().join("dv");
            std::fs::create_dir(&directory)?;
            std::fs::write(
                directory.join(format!("deletion_vector_{packed_uuid}.bin")),
                &packed_bytes,
            )?;
        }
        let builder = create_table(&table_path, schema.clone(), "Test/1.0", true)
            .with_deterministic_create_metadata(
                table_id,
                created_time,
                commit_id,
                commit_timestamp,
            );
        let mut txn = if descriptor.is_some() {
            builder
                .with_table_properties([("delta.enableDeletionVectors", "true")])
                .build_with_staged_deletion_vectors(
                    engine.as_ref(),
                    Box::new(FileSystemCommitter::new()),
                )?
        } else {
            builder.build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        };
        // A plain Add before the packed Add must keep its independent action and row count.
        if !packed_bytes.is_empty() {
            std::fs::write(temp_dir.path().join("plain.parquet"), &parquet)?;
            txn.add_files(create_add_files_metadata(
                txn.add_files_schema(),
                vec![(
                    "plain.parquet",
                    i64::try_from(parquet.len())?,
                    created_time,
                    Some(3),
                )],
            )?);
        }
        let metadata = create_add_files_metadata(
            txn.add_files_schema(),
            vec![(
                "data.parquet",
                i64::try_from(parquet.len())?,
                created_time,
                Some(3),
            )],
        )?;
        if let Some(descriptor) = &descriptor {
            txn.add_file_with_deletion_vector(
                engine.as_ref(),
                fixture_add_with_column_stats(metadata.try_into_record_batch()?)?,
                descriptor.clone(),
            )?;
        } else {
            txn.add_files(metadata);
        }
        let returned = txn.commit(engine.as_ref())?.unwrap_post_commit_snapshot();

        // THEN: Both v0 snapshots retain the provenance and scan only the live typed rows.
        let read_back = Snapshot::builder_for(table_url.clone())
            .at_version(0)
            .build(engine.as_ref())?;
        assert_eq!(
            returned.table_configuration().metadata(),
            read_back.table_configuration().metadata()
        );
        for snapshot in [returned, read_back] {
            assert_eq!(snapshot.version(), 0);
            assert_eq!(snapshot.schema(), schema);
            let config = snapshot.table_configuration();
            let (readers, writers) = if descriptor.is_some() {
                (
                    vec![TableFeature::DeletionVectors],
                    vec![TableFeature::DeletionVectors, TableFeature::Invariants],
                )
            } else {
                (vec![], vec![TableFeature::Invariants])
            };
            assert_eq!(
                config.protocol().reader_features(),
                Some(readers.as_slice())
            );
            let actual = config.protocol().writer_features().unwrap();
            assert_eq!(actual.len(), writers.len());
            assert!(writers.iter().all(|feature| actual.contains(feature)));
            let metadata = config.metadata();
            assert_eq!(metadata.id(), table_id.to_string());
            assert_eq!(metadata.created_time(), Some(created_time));
            assert_eq!(
                snapshot.reader().get_in_commit_timestamp(engine.as_ref())?,
                None
            );
            assert!(snapshot.reader().get_timestamp(engine.as_ref())? > commit_timestamp);
            let scan = snapshot.clone().scan_builder().build()?;
            let mut files = Vec::new();
            for metadata in scan.scan_metadata(engine.as_ref())? {
                files = metadata?.visit_scan_files(files, Vec::push)?;
            }
            assert_eq!(files.len(), 1 + usize::from(!packed_bytes.is_empty()));
            let file = files
                .iter()
                .find(|file| file.path == "data.parquet")
                .unwrap();
            assert_eq!(file.deletion_vector_descriptor(), descriptor.as_ref());
            if let Some(descriptor) = &descriptor {
                assert_eq!(
                    file.deletion_vector_descriptor()
                        .unwrap()
                        .unique_id_for(&snapshot)?,
                    descriptor.unique_id_for(&snapshot)?
                );
            }
            let mut rows = read_scan(&scan, engine.clone())?;
            rows.sort_by_key(RecordBatch::num_rows);
            let expected_rows = if packed_bytes.is_empty() {
                vec![expected.clone()]
            } else {
                assert!(files.iter().any(|file| file.path == "plain.parquet"
                    && file.deletion_vector_descriptor().is_none()));
                vec![expected.clone(), batch.clone()]
            };
            assert_eq!(rows, expected_rows);
        }
        let adds = read_actions_from_commit(&table_url, 0, "add")?;
        assert_eq!(adds.len(), 1 + usize::from(!packed_bytes.is_empty()));
        let add = adds
            .iter()
            .find(|add| add["path"] == "data.parquet")
            .unwrap();
        let stats: Value = serde_json::from_str(add["stats"].as_str().unwrap())?;
        assert_eq!(stats["numRecords"], 3);
        assert_eq!(stats["tightBounds"], descriptor.is_none());
        if let Some(descriptor) = &descriptor {
            assert_eq!(stats["minValues"]["id"], 7);
            assert_eq!(stats["maxValues"]["id"], 42);
            assert_eq!(stats["nullCount"]["id"], 0);
            let logged = &add["deletionVector"];
            assert_eq!(logged["storageType"], descriptor.storage_type.to_string());
            assert_eq!(logged["pathOrInlineDv"], descriptor.path_or_inline_dv);
            assert_eq!(logged["offset"], serde_json::to_value(descriptor.offset)?);
            assert_eq!(logged["sizeInBytes"], descriptor.size_in_bytes);
            assert_eq!(logged["cardinality"], descriptor.cardinality);
        }
        assert!(read_actions_from_commit(&table_url, 0, "remove")?.is_empty());
        let info = read_actions_from_commit(&table_url, 0, "commitInfo")?;
        assert_eq!(info.len(), 1);
        assert_eq!(info[0]["timestamp"], commit_timestamp);
        assert_eq!(info[0]["txnId"], commit_id.to_string());
        assert!(info[0].get("inCommitTimestamp").is_none());
        v0_logs.push(std::fs::read(
            temp_dir.path().join("_delta_log/00000000000000000000.json"),
        )?);
    }

    assert_eq!(v0_logs[0], v0_logs[1]);
    Ok(())
}

fn fixture_add_with_column_stats(metadata: RecordBatch) -> KernelResult<RecordBatch> {
    let id_stat = |id| -> KernelResult<ArrayRef> {
        Ok(Arc::new(StructArray::from(RecordBatch::try_from_iter([
            ("id", Arc::new(Int64Array::from(vec![id])) as ArrayRef),
        ])?)))
    };
    let stats = Arc::new(StructArray::from(RecordBatch::try_from_iter([
        (
            "numRecords",
            Arc::new(Int64Array::from(vec![3])) as ArrayRef,
        ),
        ("minValues", id_stat(7)?),
        ("maxValues", id_stat(42)?),
        ("nullCount", id_stat(0)?),
        (
            "tightBounds",
            Arc::new(BooleanArray::from(vec![true])) as ArrayRef,
        ),
    ])?)) as ArrayRef;
    Ok(RecordBatch::try_from_iter(
        metadata
            .schema()
            .fields()
            .iter()
            .zip(metadata.columns())
            .map(|(field, column)| {
                let name = field.name();
                (
                    name,
                    if name == "stats" {
                        stats.clone()
                    } else {
                        column.clone()
                    },
                )
            }),
    )?)
}

#[rstest]
#[case::distinct(None)]
#[case::dv_after_plain(Some(("plain-a.parquet", true)))]
#[case::plain_after_dv(Some(("packed-a.parquet", false)))]
#[case::different_dv_same_path(Some(("packed-a.parquet", true)))]
fn staged_create_dv_mixed_batch_indexes_and_unique_paths(
    #[case] duplicate: Option<(&str, bool)>,
) -> Result<(), Box<dyn std::error::Error>> {
    // GIVEN: Two packed frames sharing an object, one inline DV, and a two-row plain Add batch.
    let (temp_dir, table_path, engine) = test_table_setup()?;
    let table_url = delta_kernel::try_parse_uri(&table_path)?;
    let schema = schema_ref! { not_null "id": LONG };
    let arrow_schema: Arc<delta_kernel::arrow::datatypes::Schema> =
        Arc::new(schema.as_ref().try_into_arrow()?);
    let uuid = Uuid::from_u128(0x30);
    let encoded = format!("nested/dv%20pack{}", z85::encode(uuid.as_bytes()));
    let mut bytes = Vec::new();
    let mut writer = StreamingDeletionVectorWriter::new(&mut bytes);
    let mut descriptors = Vec::new();
    let mut ranges = Vec::new();
    for deleted in [0, 2] {
        let mut bitmap = KernelDeletionVector::new();
        bitmap.add_deleted_row_indexes([deleted]);
        let frame = writer.write_deletion_vector(bitmap)?;
        let descriptor = DeletionVectorDescriptor::try_new(
            DeletionVectorStorageType::PersistedRelative,
            &encoded,
            Some(frame.offset),
            frame.size_in_bytes,
            frame.cardinality,
        )?;
        let (url, range) = descriptor.stored_range(&table_url)?.unwrap();
        assert_eq!(
            url,
            table_url.join(&format!("nested/dv%20pack/deletion_vector_{uuid}.bin"))?
        );
        assert_eq!(
            range,
            frame.offset as u64..(frame.offset as u64 + frame.size_in_bytes as u64 + 8)
        );
        ranges.push(range);
        descriptors.push(descriptor);
    }
    writer.finalize()?;
    assert_eq!(ranges[0].start, 1);
    assert_eq!(ranges[0].end, ranges[1].start);
    assert_eq!(ranges[1].end, bytes.len() as u64);
    let dv_directory = temp_dir.path().join("nested/dv pack");
    std::fs::create_dir_all(&dv_directory)?;
    std::fs::write(
        dv_directory.join(format!("deletion_vector_{uuid}.bin")),
        bytes,
    )?;
    let inline = DeletionVectorDescriptor::inline_from_positions([1])?;
    let files = [
        ("packed-a.parquet", Some(&descriptors[0])),
        ("plain-a.parquet", None),
        ("plain-b.parquet", None),
        ("inline.parquet", Some(&inline)),
        ("packed-b.parquet", Some(&descriptors[1])),
    ];
    let mut metadata = Vec::new();
    for (index, (path, _)) in files.iter().enumerate() {
        let from = index as i64 * 10;
        let batch = RecordBatch::try_new(
            arrow_schema.clone(),
            vec![Arc::new(Int64Array::from_iter_values(from..from + 3))],
        )?;
        let file = temp_dir.path().join(path);
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(&file)?, arrow_schema.clone(), None)?;
        writer.write(&batch)?;
        writer.close()?;
        metadata.push((*path, i64::try_from(file.metadata()?.len())?, 0, Some(3)));
    }

    // WHEN: The staged action order interleaves plain and DV batches, and optionally repeats a
    // path.
    let mut txn = create_table(&table_path, schema, "Test/1.0", true)
        .with_deterministic_create_metadata(Uuid::from_u128(1), 0, Uuid::from_u128(2), 1)
        .with_table_properties([("delta.enableDeletionVectors", "true")])
        .build_with_staged_deletion_vectors(
            engine.as_ref(),
            Box::new(FileSystemCommitter::new()),
        )?;
    for (start, end) in [(0, 1), (1, 3), (3, 4), (4, 5)] {
        let rows =
            create_add_files_metadata(txn.add_files_schema(), metadata[start..end].to_vec())?;
        if let Some(descriptor) = files[start].1 {
            txn.add_file_with_deletion_vector(
                engine.as_ref(),
                rows.try_into_record_batch()?,
                descriptor.clone(),
            )?;
        } else {
            txn.add_files(rows);
        }
    }
    if let Some((path, dv)) = duplicate {
        let row = *metadata.iter().find(|row| row.0 == path).unwrap();
        let rows = create_add_files_metadata(txn.add_files_schema(), vec![row])?;
        if dv {
            txn.add_file_with_deletion_vector(
                engine.as_ref(),
                rows.try_into_record_batch()?,
                inline,
            )?;
        } else {
            txn.add_files(rows);
        }

        // THEN: Commit rejects the repeated path even when its DV identity differs.
        assert_result_error_with_message(
            txn.commit(engine.as_ref()),
            &format!("multiple AddFile actions for path '{path}'"),
        );
        assert!(
            !temp_dir
                .path()
                .join("_delta_log/00000000000000000000.json")
                .exists()
        );
        return Ok(());
    }

    // THEN: Every v0 file has the exact descriptor for its batch and yields its own live IDs.
    txn.commit(engine.as_ref())?.unwrap_committed();
    let snapshot = Snapshot::builder_for(table_url)
        .at_version(0)
        .build(engine.as_ref())?;
    let scan = snapshot.scan_builder().build()?;
    let mut scanned_files = Vec::new();
    for chunk in scan.scan_metadata(engine.as_ref())? {
        scanned_files = chunk?.visit_scan_files(scanned_files, Vec::push)?;
    }
    assert_eq!(scanned_files.len(), files.len());
    for (path, descriptor) in files {
        let file = scanned_files.iter().find(|file| file.path == path).unwrap();
        assert_eq!(file.deletion_vector_descriptor(), descriptor);
    }
    let output = read_scan(&scan, engine)?;
    let output = delta_kernel::arrow::compute::concat_batches(&arrow_schema, &output)?;
    let mut ids = output
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .values()
        .to_vec();
    ids.sort_unstable();
    assert_eq!(ids, [1, 2, 10, 11, 12, 20, 21, 22, 30, 32, 40, 41]);
    Ok(())
}

#[rstest]
#[case::no_feature(&[])]
#[case::supported_only(&[("delta.feature.deletionVectors", "supported")])]
#[case::enabled_without_opt_in(&[("delta.enableDeletionVectors", "true")])]
fn ordinary_create_refuses_dv_staging_and_reads_all_rows(
    #[case] properties: &[(&str, &str)],
) -> Result<(), Box<dyn std::error::Error>> {
    // GIVEN: A normal CREATE transaction and a physical file with two rows.
    let (temp_dir, table_path, engine) = test_table_setup()?;
    let schema = schema_ref! { not_null "id": LONG };
    let batch = RecordBatch::try_new(
        Arc::new(schema.as_ref().try_into_arrow()?),
        vec![Arc::new(Int64Array::from(vec![1, 2]))],
    )?;
    let path = temp_dir.path().join("data.parquet");
    let mut writer = ArrowWriter::try_new(std::fs::File::create(&path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    let mut txn = create_table(&table_path, schema, "Test/1.0", true)
        .with_table_properties(properties.iter().copied())
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?;
    let record = create_add_files_metadata(
        txn.add_files_schema(),
        vec![(
            "data.parquet",
            i64::try_from(path.metadata()?.len())?,
            0,
            Some(2),
        )],
    )?
    .try_into_record_batch()?;

    // WHEN: DV staging is attempted before the legitimate plain Add.
    let dv = DeletionVectorDescriptor::inline_from_positions([0])?;
    let result = txn.add_file_with_deletion_vector(&PanicEngine, record.clone(), dv);
    assert_result_error_with_message(result, "has not opted into staged deletion vectors");
    txn.add_files(Box::new(
        delta_kernel::engine::arrow_data::ArrowEngineData::new(record),
    ));
    let snapshot = txn.commit(engine.as_ref())?.unwrap_post_commit_snapshot();

    // THEN: Rejection neither stages a duplicate nor masks the deleted position.
    assert_eq!(snapshot.version(), 0);
    let scan = snapshot.scan_builder().build()?;
    assert_eq!(read_scan(&scan, engine)?, vec![batch]);
    Ok(())
}

#[rstest]
#[case::oversized("pack", Some(1), i32::MAX, "DV Bytes limit exceeded")]
#[case::negative_size("pack", Some(1), -1, "size_in_bytes must be non-negative")]
#[case::negative_offset("pack", Some(-1), 40, "offset must be non-negative")]
#[case::header_overlap("pack", Some(0), 40, "offset overlaps the version header")]
#[case::literal_traversal("../escape", Some(1), 40, "segment")]
#[case::encoded_dot("nested/%2e%2e/dv", Some(1), 40, "segment")]
#[case::encoded_separator("..%2fescape", Some(1), 40, "separate path segments")]
#[case::encoded_backslash("..%5cescape", Some(1), 40, "separate path segments")]
#[case::absolute_path("/escape", Some(1), 40, "must not start with '/'")]
#[case::absolute_url("file:///escape", Some(1), 40, "table-relative DV path")]
#[case::query("pack?other=1", Some(1), 40, "no query or fragment")]
fn staged_create_dv_rejects_invalid_packed_descriptor_without_io(
    #[case] prefix: &str,
    #[case] offset: Option<i32>,
    #[case] size_in_bytes: i32,
    #[case] expected_error: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let schema = schema_ref! { not_null "id": LONG };
    let mut txn = create_table(&table_path, schema, "Test/1.0", true)
        .with_deterministic_create_metadata(Uuid::from_u128(1), 0, Uuid::from_u128(2), 1)
        .with_table_properties([("delta.enableDeletionVectors", "true")])
        .build_with_staged_deletion_vectors(
            engine.as_ref(),
            Box::new(FileSystemCommitter::new()),
        )?;
    let metadata = create_add_files_metadata(
        txn.add_files_schema(),
        vec![("unwritten.parquet", 1, 0, Some(3))],
    )?
    .try_into_record_batch()?;
    let descriptor = DeletionVectorDescriptor {
        storage_type: DeletionVectorStorageType::PersistedRelative,
        path_or_inline_dv: format!("{prefix}{}", z85::encode(Uuid::nil().as_bytes())),
        offset,
        size_in_bytes,
        cardinality: 1,
    };
    let result = txn.add_file_with_deletion_vector(&PanicEngine, metadata, descriptor);
    assert_result_error_with_message(result, expected_error);
    Ok(())
}

#[rstest]
#[case::in_commit_timestamps("delta.enableInCommitTimestamps")]
#[case::deletion_vectors_without_staged_opt_in("delta.enableDeletionVectors")]
fn deterministic_create_metadata_rejects_additional_features(
    #[case] feature_property: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let result = create_table(&table_path, top_level_non_null_schema(), "Test/1.0", true)
        .with_deterministic_create_metadata(Uuid::new_v4(), 0, Uuid::new_v4(), 1)
        .with_table_properties([(feature_property, "true")])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));
    assert_result_error_with_message(result, "allows only the Invariants writer feature");
    Ok(())
}

#[rstest]
#[case::no_dv(true, &[])]
#[case::supported_only(true, &[("delta.feature.deletionVectors", "supported")])]
#[case::dv_and_ict(true, &[("delta.enableDeletionVectors", "true"), ("delta.enableInCommitTimestamps", "true")])]
#[case::without_deterministic_opt_in(false, &[("delta.enableDeletionVectors", "true")])]
fn staged_create_dv_requires_opt_in_and_vetted_protocol(
    #[case] deterministic: bool,
    #[case] properties: &[(&str, &str)],
) -> delta_kernel::Result<()> {
    let (temp_dir, table_path, engine) = test_table_setup()?;
    let builder = create_table(&table_path, top_level_non_null_schema(), "Test/1.0", true)
        .with_table_properties(properties.iter().copied());
    let builder = if deterministic {
        builder.with_deterministic_create_metadata(Uuid::new_v4(), 0, Uuid::new_v4(), 1)
    } else {
        builder
    };
    let result = builder
        .build_with_staged_deletion_vectors(engine.as_ref(), Box::new(FileSystemCommitter::new()));
    assert_result_error_with_message(result, "requires deterministic metadata");
    assert!(
        !temp_dir
            .path()
            .join("_delta_log/00000000000000000000.json")
            .exists()
    );
    Ok(())
}

#[rstest]
#[case::cardinality_exceeds_count(Some(3), 4, 0, "cardinality exceeds")]
#[case::cardinality_disagrees_with_payload(Some(3), 0, 0, "cardinality")]
#[case::position_out_of_bounds(Some(3), 1, 3, "Position")]
#[case::incorrect_physical_count(Some(2), 1, 0, "has 3 physical rows")]
#[case::missing_physical_count(None, 1, 0, "stats.numRecords")]
fn staged_create_dv_rejects_invalid_rows_before_publishing(
    #[case] num_records: Option<i64>,
    #[case] cardinality: i64,
    #[case] deleted_index: u64,
    #[case] expected_error: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // GIVEN: Three physical rows and a caller-supplied descriptor and statistics.
    let (temp_dir, table_path, engine) = test_table_setup()?;
    let schema = schema_ref! { not_null "id": LONG };
    let batch = RecordBatch::try_new(
        Arc::new(schema.as_ref().try_into_arrow()?),
        vec![Arc::new(Int64Array::from(vec![7, 8, 42]))],
    )?;
    let mut file = std::fs::File::create(temp_dir.path().join("data.parquet"))?;
    let mut writer = ArrowWriter::try_new(&mut file, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    let mut descriptor = DeletionVectorDescriptor::inline_from_positions([deleted_index])?;
    descriptor.cardinality = cardinality;
    let mut txn = create_table(&table_path, schema, "Test/1.0", true)
        .with_deterministic_create_metadata(Uuid::new_v4(), 0, Uuid::new_v4(), 1)
        .with_table_properties([("delta.enableDeletionVectors", "true")])
        .build_with_staged_deletion_vectors(
            engine.as_ref(),
            Box::new(FileSystemCommitter::new()),
        )?;
    let metadata = create_add_files_metadata(
        txn.add_files_schema(),
        vec![(
            "data.parquet",
            i64::try_from(file.metadata()?.len())?,
            0,
            num_records,
        )],
    )?
    .try_into_record_batch()?;

    // WHEN: The caller tries to stage the invalid Add and then commit.
    let result = txn.add_file_with_deletion_vector(engine.as_ref(), metadata, descriptor);
    assert_result_error_with_message(result, expected_error);
    let commit = txn.commit(engine.as_ref());

    // THEN: Staging left the transaction empty, and commit publishes no version zero.
    assert_result_error_with_message(commit, "requires at least one staged DV");
    assert!(
        !temp_dir
            .path()
            .join("_delta_log/00000000000000000000.json")
            .exists()
    );
    Ok(())
}

#[rstest]
#[case::cdf_enabled(Some("true"), Some("reserved for Change Data Feed"))]
#[case::cdf_supported_only(None, None)]
#[tokio::test]
async fn create_table_validates_cdf_column_names(
    #[case] cdf_enabled: Option<&str>,
    #[case] expected_error: Option<&str>,
    #[values(
        "_change_type",
        "_commit_version",
        "_commit_timestamp",
        "_CHANGE_TYPE",
        "_COMMIT_VERSION",
        "_COMMIT_TIMESTAMP"
    )]
    column_name: &str,
    #[values("none", "name", "id")] cm_mode: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let schema = schema_ref! { (StructField::nullable(column_name, DataType::STRING)) };
    let mut properties = vec![
        ("delta.feature.changeDataFeed", "supported"),
        ("delta.columnMapping.mode", cm_mode),
    ];
    if let Some(value) = cdf_enabled {
        properties.push(("delta.enableChangeDataFeed", value));
    }
    let result = create_table(&table_path, schema, "test", true)
        .with_table_properties(properties)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));

    if let Some(expected_error) = expected_error {
        assert_result_error_with_message(result, expected_error);
    } else {
        let snapshot = result?
            .commit(engine.as_ref())?
            .unwrap_post_commit_snapshot();
        assert!(snapshot.schema().contains(column_name));
        assert_eq!(
            snapshot.table_properties().enable_change_data_feed,
            cdf_enabled.map(|v| v == "true")
        );
    }
    Ok(())
}

#[rstest]
#[case::name_cdf_enabled("name", true, Some("has physical name"))]
#[case::id_cdf_enabled("id", true, Some("has physical name"))]
#[case::none_cdf_enabled("none", true, None)]
#[case::name_cdf_supported_only("name", false, None)]
#[case::id_cdf_supported_only("id", false, None)]
#[case::none_cdf_supported_only("none", false, None)]
#[tokio::test]
async fn create_table_validates_cdf_reserved_physical_column_names(
    #[case] cm_mode: &str,
    #[case] cdf_enabled: bool,
    #[case] expected_error: Option<&str>,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let schema = schema_ref! {
        (StructField::nullable("value", DataType::STRING).with_metadata([
            (ColumnMetadataKey::ColumnMappingPhysicalName.as_ref(), "_change_type"),
        ])),
    };
    let mut properties = vec![
        ("delta.feature.changeDataFeed", "supported"),
        ("delta.columnMapping.mode", cm_mode),
    ];
    if cdf_enabled {
        properties.push(("delta.enableChangeDataFeed", "true"));
    }
    let result = create_table(&table_path, schema, "test", true)
        .with_table_properties(properties)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));

    if let Some(expected_error) = expected_error {
        assert_result_error_with_message(result, expected_error);
    } else {
        let snapshot = result?
            .commit(engine.as_ref())?
            .unwrap_post_commit_snapshot();
        let expected_physical_name =
            (cm_mode != "none").then(|| MetadataValue::String("_change_type".into()));
        assert_eq!(
            snapshot
                .schema()
                .field("value")
                .unwrap()
                .get_config_value(&ColumnMetadataKey::ColumnMappingPhysicalName),
            expected_physical_name.as_ref()
        );
    }
    Ok(())
}

#[tokio::test]
async fn test_create_table_with_user_domain_metadata() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    let schema = simple_schema()?;

    // Create table with domainMetadata feature enabled
    let txn = create_table(&table_path, schema, "Test/1.0", true)
        .with_table_properties([("delta.feature.domainMetadata", "supported")])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?;

    // Add user domain metadata during table creation
    let domain = "app.settings";
    let config = r#"{"version": 1, "enabled": true}"#;

    let _ = txn
        .with_domain_metadata(domain.to_string(), config.to_string())
        .commit(engine.as_ref())?;

    // Load snapshot and verify domain metadata was persisted
    let table_url = delta_kernel::try_parse_uri(&table_path)?;
    let snapshot = Snapshot::builder_for(table_url).build(engine.as_ref())?;

    // Verify domainMetadata feature is enabled in protocol
    assert!(
        snapshot
            .table_configuration()
            .is_feature_supported(&TableFeature::DomainMetadata),
        "DomainMetadata feature should be enabled"
    );

    // Verify domain metadata string was persisted correctly
    let retrieved_config = snapshot
        .reader()
        .get_domain_metadata(domain, engine.as_ref())?;
    assert_eq!(
        retrieved_config,
        Some(config.to_string()),
        "Domain metadata should be persisted and retrievable"
    );

    // Parse and verify the JSON contents
    let parsed: Value =
        serde_json::from_str(retrieved_config.as_ref().unwrap()).map_err(KernelError::from)?;
    assert_eq!(parsed["version"], 1);
    assert_eq!(parsed["enabled"], true);

    // Verify non-existent domain returns None
    let missing = snapshot
        .reader()
        .get_domain_metadata("nonexistent.domain", engine.as_ref())?;
    assert!(missing.is_none(), "Non-existent domain should return None");

    Ok(())
}

#[tokio::test]
async fn test_create_table_already_exists() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    // Create schema for a user profiles table
    let schema = schema_ref! {
        nullable "user_id": LONG,
        nullable "username": STRING,
        nullable "email": STRING,
        nullable "created_at": TIMESTAMP,
        nullable "is_active": BOOLEAN,
    };

    // Create table first time
    let _ = create_table(
        &table_path,
        schema.clone(),
        "UserManagementService/1.2.0",
        true,
    )
    .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
    .commit(engine.as_ref())?;

    // Try to create again - should fail at build time (table already exists)
    let result = create_table(
        &table_path,
        schema.clone(),
        "UserManagementService/1.2.0",
        true,
    )
    .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));

    assert!(matches!(
        result,
        Err(delta_kernel::Error::Kernel(KernelError::TableAlreadyExistsAtPath(path))) if path == table_path
    ));

    Ok(())
}

#[tokio::test]
async fn test_create_table_empty_schema_succeeds() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    // CREATE TABLE with no columns is a valid Delta operation; users may add columns
    // later via ALTER TABLE ADD COLUMN.
    let schema = schema_ref! {};

    create_table(&table_path, schema, "EmptySchemaApp/0.1.0", true)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?
        .unwrap_committed();

    let table_url = delta_kernel::try_parse_uri(&table_path)?;
    let snapshot = Snapshot::builder_for(table_url).build(engine.as_ref())?;
    assert_eq!(snapshot.version(), 0);
    assert_eq!(snapshot.schema().num_fields(), 0);

    Ok(())
}

/// Checkpoints serialize the table schema into their parquet payload, so a zero-column
/// schema is a corner the writer can plausibly mishandle. This test creates an empty
/// table, checkpoints immediately, then reloads from scratch to confirm the schema
/// survives the round-trip across all column-mapping modes.
#[rstest]
#[case::no_cm(None)]
#[case::cm_name(Some("name"))]
#[case::cm_id(Some("id"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_create_table_empty_schema_checkpoint_round_trip(
    #[case] cm_mode: Option<&str>,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup_mt()?;

    let schema = schema_ref! {};
    let mut builder = create_table(&table_path, schema, "EmptySchemaApp/0.1.0", true);
    if let Some(mode) = cm_mode {
        builder = builder.with_table_properties([("delta.columnMapping.mode", mode)]);
    }
    builder
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?
        .unwrap_committed();

    let table_url = delta_kernel::try_parse_uri(&table_path)?;
    let v0 = Snapshot::builder_for(table_url.clone()).build(engine.as_ref())?;
    let (_, _ckpt_snapshot) = v0.checkpoint(engine.as_ref(), None)?;

    let reloaded = Snapshot::builder_for(table_url).build(engine.as_ref())?;
    assert_eq!(reloaded.version(), 0);
    assert_eq!(reloaded.schema().num_fields(), 0);
    let max_id = reloaded
        .table_configuration()
        .metadata()
        .configuration()
        .get("delta.columnMapping.maxColumnId")
        .and_then(|v| v.parse::<i64>().ok());
    assert_eq!(max_id, cm_mode.map(|_| 0));

    Ok(())
}

#[rstest]
#[case::partitioned_empty(DataLayout::partitioned::<_, &str>([]), "at least one column")]
#[case::clustered_missing_column(DataLayout::clustered(["foo"]), "not found in schema")]
#[tokio::test]
async fn test_create_table_empty_schema_layout_errors(
    #[case] layout: DataLayout,
    #[case] expected_err: &str,
) -> KernelResult<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    let schema = schema_ref! {};
    let result = create_table(&table_path, schema, "EmptySchemaApp/0.1.0", true)
        .with_data_layout(layout)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));

    assert_result_error_with_message(result, expected_err);

    Ok(())
}

fn top_level_non_null_schema() -> Arc<StructType> {
    schema_ref! {
        not_null "id": INTEGER,
        nullable "value": STRING,
    }
}

fn nested_non_null_schema() -> Arc<StructType> {
    schema_ref! {
        nullable "nested": {
            not_null "child": INTEGER,
        },
    }
}

/// CREATE TABLE with non-null columns succeeds and auto-enables the `invariants`
/// writer feature in the protocol. Delta-Spark treats non-null schema columns as
/// implicit invariants and requires the feature to be declared.
#[rstest]
#[case::top_level_non_null(top_level_non_null_schema())]
#[case::nested_non_null(nested_non_null_schema())]
fn test_create_table_with_non_null_columns_auto_enables_invariants(
    #[case] schema: Arc<StructType>,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    let _ = create_table(&table_path, schema, "Test/1.0", true)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?;

    let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let protocol = snapshot.table_configuration().protocol();
    assert!(
        protocol
            .writer_features()
            .is_some_and(|f| f.contains(&TableFeature::Invariants)),
        "Invariants feature should be auto-added to writer features for non-null schema"
    );
    // Invariants is writer-only; reader features should not contain it.
    assert!(
        !protocol
            .reader_features()
            .is_some_and(|f| f.contains(&TableFeature::Invariants)),
        "Invariants should not appear in reader features"
    );

    Ok(())
}

/// CREATE TABLE with `delta.feature.invariants=supported` + a non-null schema succeeds
/// and lands the feature in writerFeatures exactly once. Non-null columns auto-enable
/// the feature and the explicit signal also tries to enable it; both paths firing
/// together must not duplicate the entry. This also verifies users can pre-enable the
/// feature so a later ALTER TABLE ADD COLUMN NOT NULL does not need a protocol upgrade.
#[tokio::test]
async fn test_create_table_with_invariants_feature_signal_allowed() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    // Non-null schema auto-enables Invariants; the feature signal also tries to add it.
    // Both code paths firing together must produce exactly one Invariants entry.
    let schema = top_level_non_null_schema();

    let _ = create_table(&table_path, schema, "Test/1.0", true)
        .with_table_properties([("delta.feature.invariants", "supported")])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?;

    let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let protocol = snapshot.table_configuration().protocol();
    let writer_features = protocol
        .writer_features()
        .expect("writer features should be present");
    let invariants_count = writer_features
        .iter()
        .filter(|f| **f == TableFeature::Invariants)
        .count();
    assert_eq!(
        invariants_count, 1,
        "Invariants should appear exactly once in writerFeatures; got {invariants_count}"
    );
    assert!(
        !protocol
            .reader_features()
            .is_some_and(|f| f.contains(&TableFeature::Invariants)),
        "Invariants should not appear in readerFeatures (writer-only feature)"
    );

    Ok(())
}

/// CREATE TABLE rejects any schema with `delta.invariants` metadata annotations
/// because kernel cannot evaluate SQL expression invariants.
#[tokio::test]
async fn test_create_table_rejects_delta_invariants_metadata() -> KernelResult<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    let mut field = StructField::nullable("x", DataType::INTEGER);
    field.metadata.insert(
        ColumnMetadataKey::Invariants.as_ref().into(),
        MetadataValue::String(r#"{"expression": {"expression": "x > 0"}}"#.to_string()),
    );
    let schema = schema_ref! { (field) };

    let result = create_table(&table_path, schema, "Test/1.0", true)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));

    assert_result_error_with_message(result, "delta.invariants");

    Ok(())
}

#[rstest]
#[case::builder_metrics(false)]
#[case::transaction_metrics_replace_builder_metrics(true)]
#[tokio::test]
async fn test_create_table_log_actions(
    #[case] replace_metrics_after_build: bool,
    #[values("AuditService/2.1.0", "")] engine_info: &str,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    // Create schema
    let schema = schema_ref! {
        nullable "user_id": LONG,
        nullable "action": STRING,
    };

    // Create table
    let mut txn = create_table(&table_path, schema, engine_info, true)
        .with_operation_parameters([("mode", Some("Create")), ("description", None)])
        .with_operation_metrics(if replace_metrics_after_build {
            [("staleMetric", Some("1"))]
        } else {
            [("numFiles", Some("0"))]
        })
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?;
    if replace_metrics_after_build {
        txn = txn.with_operation_metrics([("numFiles", Some("0"))]);
    }
    let _ = txn.commit(engine.as_ref())?;

    // Read the actual Delta log file
    let log_file_path = format!("{table_path}/_delta_log/00000000000000000000.json");
    let log_contents = std::fs::read_to_string(&log_file_path).expect("Failed to read log file");

    // Parse each line (each line is a separate JSON action)
    let actions: Vec<Value> = log_contents
        .lines()
        .map(|line| serde_json::from_str(line).expect("Failed to parse JSON"))
        .collect();

    // Verify we have exactly 3 actions: CommitInfo, Protocol, Metadata
    // CommitInfo is first to comply with ICT (In-Commit Timestamps) protocol requirements
    assert_eq!(
        actions.len(),
        3,
        "Expected 3 actions (commitInfo, protocol, metaData), found {}",
        actions.len()
    );

    // Verify CommitInfo action (first for ICT compliance)
    let commit_info_action = &actions[0];
    assert!(
        commit_info_action.get("commitInfo").is_some(),
        "First action should be commitInfo"
    );
    let commit_info = commit_info_action.get("commitInfo").unwrap();
    assert!(
        commit_info.get("timestamp").is_some(),
        "CommitInfo should have timestamp"
    );
    assert!(
        commit_info.get("engineInfo").is_some(),
        "CommitInfo should have engineInfo"
    );
    assert!(
        commit_info.get("operation").is_some(),
        "CommitInfo should have operation"
    );
    assert_eq!(
        commit_info["operation"], "CREATE TABLE",
        "Operation should be CREATE TABLE"
    );
    assert_eq!(
        commit_info["operationParameters"],
        serde_json::json!({"description": null, "mode": "Create"})
    );
    assert_eq!(
        commit_info["operationMetrics"],
        serde_json::json!({"numFiles": "0"})
    );

    // Verify Protocol action
    let protocol_action = &actions[1];
    assert!(
        protocol_action.get("protocol").is_some(),
        "Second action should be protocol"
    );
    let protocol = protocol_action.get("protocol").unwrap();
    assert_eq!(
        protocol["minReaderVersion"],
        TABLE_FEATURES_MIN_READER_VERSION
    );
    assert_eq!(
        protocol["minWriterVersion"],
        TABLE_FEATURES_MIN_WRITER_VERSION
    );

    // Verify Metadata action
    let metadata_action = &actions[2];
    assert!(
        metadata_action.get("metaData").is_some(),
        "Third action should be metaData"
    );
    let metadata = metadata_action.get("metaData").unwrap();
    assert!(metadata.get("id").is_some(), "Metadata should have id");
    assert!(
        metadata.get("schemaString").is_some(),
        "Metadata should have schemaString"
    );
    assert!(
        metadata.get("createdTime").is_some(),
        "Metadata should have createdTime"
    );

    // Additional CommitInfo verification (commit_info was already extracted from actions[0] above)
    assert_eq!(
        commit_info["engineInfo"], engine_info,
        "CommitInfo should contain the engine info we provided"
    );

    assert!(
        commit_info.get("txnId").is_some(),
        "CommitInfo should have txnId"
    );

    // Verify kernelVersion is present
    let kernel_version = commit_info.get("kernelVersion");
    assert!(
        kernel_version.is_some(),
        "CommitInfo should have kernelVersion"
    );
    assert!(
        kernel_version.unwrap().as_str().unwrap().starts_with("v"),
        "Kernel version should start with 'v'"
    );

    Ok(())
}

/// Helper to create a `CreateTableTransaction` for tests.
fn create_test_create_table_txn() -> delta_kernel::Result<(
    Arc<impl delta_kernel::Engine>,
    CreateTableTransaction,
    tempfile::TempDir,
)> {
    let (tempdir, table_path, engine) = test_table_setup()?;
    let schema = schema_ref! {
        nullable "id": INTEGER,
        nullable "name": STRING,
    };
    let txn = create_table(&table_path, schema, "test_engine", true)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?;
    Ok((engine, txn, tempdir))
}

#[tokio::test]
async fn test_create_table_txn_debug() -> delta_kernel::Result<()> {
    let (_engine, txn, _tempdir) = create_test_create_table_txn()?;
    let debug_str = format!("{txn:?}");
    assert!(
        debug_str.contains("Transaction") && debug_str.contains("create_table"),
        "Debug output should contain Transaction info: {debug_str}"
    );
    Ok(())
}

#[rstest]
// ReaderWriter features (AlwaysIfSupported)
#[case(
    "vacuumProtocolCheck",
    TableFeature::VacuumProtocolCheck,
    true,
    true,
    false
)]
#[case("v2Checkpoint", TableFeature::V2Checkpoint, true, true, false)]
#[case("variantType", TableFeature::VariantType, true, true, false)]
#[case("variantShredding", TableFeature::VariantShredding, true, true, false)]
// ReaderWriter features (EnabledIf -- feature signal alone does not enable)
#[case("deletionVectors", TableFeature::DeletionVectors, true, false, false)]
#[case("typeWidening", TableFeature::TypeWidening, true, false, false)]
// WriterOnly features (EnabledIf -- feature signal alone does not enable)
#[case("appendOnly", TableFeature::AppendOnly, false, false, false)]
#[case("changeDataFeed", TableFeature::ChangeDataFeed, false, false, false)]
#[case("rowTracking", TableFeature::RowTracking, false, false, true)]
#[case("domainMetadata", TableFeature::DomainMetadata, false, true, true)]
#[case("collations", TableFeature::Collations, false, true, true)]
// WriterOnly features (AlwaysIfSupported)
#[case(
    "materializePartitionColumns",
    TableFeature::MaterializePartitionColumns,
    false,
    true,
    false
)]
fn test_create_table_with_feature_signal(
    #[case] feature_name: &str,
    #[case] feature: TableFeature,
    #[case] is_reader_writer: bool,
    #[case] enabled_when_supported: bool,
    #[case] expects_domain_metadata: bool,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    let property_key = format!("delta.feature.{feature_name}");
    let _ = create_table(&table_path, simple_schema()?, "Test/1.0", true)
        .with_table_properties([(property_key.as_str(), "supported")])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?;

    let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let table_config = snapshot.table_configuration();
    assert_eq!(
        table_config.is_feature_supported(&TableFeature::DomainMetadata),
        expects_domain_metadata,
    );

    assert!(
        table_config.is_feature_supported(&feature),
        "{feature_name} should be supported"
    );
    assert_eq!(
        table_config.is_feature_enabled(&feature),
        enabled_when_supported,
        "{feature_name}: is_feature_enabled should be {enabled_when_supported}"
    );
    let protocol = table_config.protocol();
    assert!(
        protocol
            .writer_features()
            .is_some_and(|f| f.contains(&feature)),
        "{feature_name} should be in writer features"
    );
    if is_reader_writer {
        assert!(
            protocol
                .reader_features()
                .is_some_and(|f| f.contains(&feature)),
            "{feature_name} should be in reader features"
        );
    }

    Ok(())
}

#[rstest]
fn create_table_rejects_preview_feature_signals(
    #[values(
        "collations-preview",
        "typeWidening-preview",
        "variantType-preview",
        "variantShredding-preview",
        "catalogOwned-preview",
        "adaptiveMetadata-preview"
    )]
    feature_name: &str,
) -> KernelResult<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let key = format!("delta.feature.{feature_name}");
    let result = create_table(&table_path, simple_schema()?, "Test/1.0", false)
        .with_table_properties([(key.as_str(), "supported")])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));
    assert_result_error_with_message(
        result,
        &format!(
            "Enabling feature '{feature_name}' via '{key}' is not supported during CREATE TABLE"
        ),
    );
    Ok(())
}

#[rstest]
#[case::plain(&[], DataLayout::None, false)]
#[case::row_tracking_property(&[("delta.enableRowTracking", "true")], DataLayout::None, true)]
#[case::row_tracking_dependency(&[("delta.enableIcebergCompatV3", "true")], DataLayout::None, true)]
#[case::clustered(&[], DataLayout::clustered(["id"]), true)]
#[case::deduplicated(
    &[("delta.feature.domainMetadata", "supported"), ("delta.enableRowTracking", "true")],
    DataLayout::clustered(["id"]),
    true
)]
fn create_resolves_domain_metadata_after_all_feature_selection(
    #[case] properties: &[(&str, &str)],
    #[case] layout: DataLayout,
    #[case] expects_domain_metadata: bool,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let snapshot = create_table(&table_path, simple_schema()?, "test", true)
        .with_table_properties(properties.iter().copied())
        .with_data_layout(layout)
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?
        .unwrap_post_commit_snapshot();
    let features = snapshot
        .table_configuration()
        .protocol()
        .writer_features()
        .unwrap();
    assert_eq!(
        features
            .iter()
            .filter(|feature| **feature == TableFeature::DomainMetadata)
            .count(),
        usize::from(expects_domain_metadata),
    );
    Ok(())
}

#[test]
fn test_create_table_with_variant_shredding_has_variant_feature() -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let schema = schema_ref! {
        nullable "id": INTEGER,
    };

    let _ = create_table(&table_path, schema, "Test/1.0", true)
        .with_table_properties([("delta.feature.variantShredding", "supported")])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?;

    let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let protocol = snapshot.table_configuration().protocol();
    let reader_features = protocol
        .reader_features()
        .expect("reader features must be present");
    let writer_features = protocol
        .writer_features()
        .expect("writer features must be present");

    assert!(reader_features.contains(&TableFeature::VariantType));
    assert!(reader_features.contains(&TableFeature::VariantShredding));
    assert!(writer_features.contains(&TableFeature::VariantType));
    assert!(writer_features.contains(&TableFeature::VariantShredding));

    Ok(())
}

#[rstest]
#[case::v2("v2", true)]
#[case::classic("classic", false)]
fn test_create_table_checkpoint_policy_auto_enables_v2_checkpoint(
    #[case] policy: &str,
    #[case] expect_v2_checkpoint: bool,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    let _ = create_table(&table_path, simple_schema()?, "Test/1.0", true)
        .with_table_properties([("delta.checkpointPolicy", policy)])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?;

    let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let table_config = snapshot.table_configuration();
    let protocol = table_config.protocol();

    assert_eq!(
        table_config.is_feature_supported(&TableFeature::V2Checkpoint),
        expect_v2_checkpoint,
        "checkpointPolicy={policy}: v2Checkpoint supported should be {expect_v2_checkpoint}"
    );
    assert_eq!(
        protocol
            .reader_features()
            .is_some_and(|f| f.contains(&TableFeature::V2Checkpoint)),
        expect_v2_checkpoint,
    );
    assert_eq!(
        protocol
            .writer_features()
            .is_some_and(|f| f.contains(&TableFeature::V2Checkpoint)),
        expect_v2_checkpoint,
    );

    Ok(())
}

#[rstest]
fn test_create_table_with_checkpoint_stats_properties(
    #[values(true, false)] write_stats_as_json: bool,
    #[values(true, false)] write_stats_as_struct: bool,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    let json_val = write_stats_as_json.to_string();
    let struct_val = write_stats_as_struct.to_string();

    let _ = create_table(&table_path, simple_schema()?, "Test/1.0", true)
        .with_table_properties([
            ("delta.checkpoint.writeStatsAsJson", json_val.as_str()),
            ("delta.checkpoint.writeStatsAsStruct", struct_val.as_str()),
        ])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?;

    let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let tp = snapshot.table_properties();
    assert_eq!(tp.checkpoint_write_stats_as_json, Some(write_stats_as_json));
    assert_eq!(
        tp.checkpoint_write_stats_as_struct,
        Some(write_stats_as_struct)
    );

    Ok(())
}

#[rstest]
#[case::zstd("zstd", ParquetCompressionCodec::Zstd)]
#[case::uncompressed("uncompressed", ParquetCompressionCodec::Uncompressed)]
#[case::none_alias("none", ParquetCompressionCodec::Uncompressed)]
#[case::snappy("snappy", ParquetCompressionCodec::Snappy)]
#[case::gzip("gzip", ParquetCompressionCodec::Gzip)]
#[case::lz4("lz4", ParquetCompressionCodec::Lz4)]
#[case::lz4_raw("lz4_raw", ParquetCompressionCodec::Lz4Raw)]
#[case::mixed_case("zStD", ParquetCompressionCodec::Zstd)]
#[case::uppercase("ZSTD", ParquetCompressionCodec::Zstd)]
#[case::uppercase_none_alias("NONE", ParquetCompressionCodec::Uncompressed)]
fn create_table_compression_codec_round_trips(
    #[case] codec: &str,
    #[case] expected: ParquetCompressionCodec,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let property = "delta.parquet.compression.codec";
    let value = codec.to_string();

    create_table(&table_path, simple_schema()?, "test", true)
        .with_table_properties([(property, value.as_str())])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?
        .unwrap_committed();

    let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    assert_eq!(
        snapshot
            .table_configuration()
            .metadata()
            .configuration()
            .get(property),
        Some(&value)
    );
    let properties = snapshot.table_properties();
    assert_eq!(properties.parquet_compression_codec, Some(expected));
    assert_eq!(properties.compression_codec_or_default(), expected);
    assert!(!properties.unknown_properties.contains_key(property));

    Ok(())
}

#[rstest]
fn create_table_rejects_invalid_compression_codec(
    #[values(
        "brotli", "BROTLI", "lzo", "LZO", "foobar", "FOOBAR", "", " zstd", "zstd "
    )]
    codec: &str,
) -> KernelResult<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let result = create_table(&table_path, simple_schema()?, "test", true)
        .with_table_properties([("delta.parquet.compression.codec", codec)])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()));

    assert_result_error_with_message(
        result,
        &format!("Invalid value '{codec}' for 'delta.parquet.compression.codec'"),
    );
    Ok(())
}

#[rstest]
// ReaderWriter features
#[case("delta.enableDeletionVectors", TableFeature::DeletionVectors, true)]
#[case("delta.enableTypeWidening", TableFeature::TypeWidening, true)]
// WriterOnly features
#[case("delta.enableChangeDataFeed", TableFeature::ChangeDataFeed, false)]
#[case("delta.appendOnly", TableFeature::AppendOnly, false)]
#[case("delta.enableRowTracking", TableFeature::RowTracking, false)]
fn test_create_table_with_enablement_property(
    #[case] property: &str,
    #[case] feature: TableFeature,
    #[case] is_reader_writer: bool,
    #[values(true, false)] expect_enabled: bool,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;
    let value = expect_enabled.to_string();

    let _ = create_table(&table_path, simple_schema()?, "Test/1.0", true)
        .with_table_properties([(property, value.as_str())])
        .build(engine.as_ref(), Box::new(FileSystemCommitter::new()))?
        .commit(engine.as_ref())?;

    let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
    let table_config = snapshot.table_configuration();

    assert_eq!(
        table_config.is_feature_supported(&feature),
        expect_enabled,
        "{property}={value}: feature supported should be {expect_enabled}"
    );
    assert_eq!(
        table_config.is_feature_enabled(&feature),
        expect_enabled,
        "{property}={value}: feature enabled should be {expect_enabled}"
    );
    let protocol = table_config.protocol();
    assert_eq!(
        protocol
            .writer_features()
            .is_some_and(|f| f.contains(&feature)),
        expect_enabled,
        "{property}={value}: in writer features should be {expect_enabled}"
    );
    if is_reader_writer {
        assert_eq!(
            protocol
                .reader_features()
                .is_some_and(|f| f.contains(&feature)),
            expect_enabled,
            "{property}={value}: in reader features should be {expect_enabled}"
        );
    }

    Ok(())
}

#[rstest]
#[case::without_cm(false)]
#[case::with_cm(true)]
fn test_create_table_special_char_column_name(
    #[case] cm_enabled: bool,
) -> delta_kernel::Result<()> {
    let (_temp_dir, table_path, engine) = test_table_setup()?;

    let schema = schema_ref! {
        nullable "valid_col": INTEGER,
        nullable "bad column": STRING,
    };

    let mut builder = create_table(&table_path, schema, "Test/1.0", true);
    if cm_enabled {
        builder = builder.with_table_properties([("delta.columnMapping.mode", "name")]);
    }
    let result = builder.build(engine.as_ref(), Box::new(FileSystemCommitter::new()));

    if cm_enabled {
        let txn = result?;
        let _ = txn.commit(engine.as_ref())?;

        let snapshot = Snapshot::builder_for(&table_path).build(engine.as_ref())?;
        assert_eq!(snapshot.version(), 0);
        let field_names: Vec<_> = snapshot
            .schema()
            .fields()
            .map(|f| f.name().clone())
            .collect();
        assert!(
            field_names.contains(&"bad column".to_string()),
            "Schema should contain field 'bad column', got: {field_names:?}"
        );
    } else {
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("invalid character"),
            "Expected invalid character error, got: {err}"
        );
    }

    Ok(())
}
