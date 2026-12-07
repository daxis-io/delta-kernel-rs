//! The public deletion-vector descriptor accessor on scan files.
//!
//! Each table is scanned through `ScanMetadata::visit_scan_files`, and the descriptor returned by
//! `ScanFile::deletion_vector_descriptor` is compared field-for-field with an independent read of
//! the same scan rows' `deletionVector.*` columns. Checkpoint-sourced descriptors are also compared
//! with the checkpoint's own `add.deletionVector.*` columns.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use delta_kernel::actions::deletion_vector::{DeletionVectorDescriptor, DeletionVectorStorageType};
use delta_kernel::arrow::array::{Array, AsArray as _};
use delta_kernel::arrow::datatypes::{Int32Type, Int64Type};
use delta_kernel::engine_data::{FilteredRowVisitor, GetData, RowIndexIterator, TypedGetData as _};
use delta_kernel::expressions::ColumnName;
use delta_kernel::parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use delta_kernel::scan::state::ScanFile;
use delta_kernel::schema::DataType;
use delta_kernel::{Engine, KernelResult, Snapshot, Version};
use rstest::rstest;
use serde_json::{Value, json};
use test_utils::{copy_directory, create_default_engine, load_test_data};
use url::Url;

const DV_SMALL_FILE: &str = "part-00000-fae5310a-a37d-4e51-827b-c3d5516560ca-c000.snappy.parquet";
const DV_SMALL_DV_FILE: &str = "deletion_vector_61d16c75-6994-46b7-a15b-8b538852e50e.bin";
/// z85 encoding of the UUID in [`DV_SMALL_DV_FILE`].
const DV_SMALL_ENCODED_UUID: &str = "vBn[lx{q8@P<9BNH/isA";

/// Expected descriptor fields: storage type, path or inline payload, offset, size, cardinality.
type ExpectedDv = (
    DeletionVectorStorageType,
    &'static str,
    Option<i32>,
    i32,
    i64,
);

/// Where a test table lives.
#[derive(Debug, Clone, Copy)]
enum TableSource {
    /// A table directory under `tests/data/`.
    DataDir(&'static str),
    /// `tests/data/<name>.tar.zst`, unpacked to `<tmp>/<name>/`.
    DataArchive(&'static str),
    /// `tests/golden_data/<name>.tar.zst`, unpacked to `<tmp>/<name>/delta/`.
    GoldenArchive(&'static str),
}

impl TableSource {
    /// Returns the table root and the temp dir that owns it, if any.
    fn open(self) -> (Url, Option<tempfile::TempDir>) {
        let (path, guard) = match self {
            TableSource::DataDir(name) => (PathBuf::from("./tests/data").join(name), None),
            TableSource::DataArchive(name) => {
                let dir = load_test_data("./tests/data", name).unwrap();
                (dir.path().join(name), Some(dir))
            }
            TableSource::GoldenArchive(name) => {
                let dir = load_test_data("./tests/golden_data", name).unwrap();
                (dir.path().join(name).join("delta"), Some(dir))
            }
        };
        (directory_url(&path), guard)
    }
}

/// The accessor's view of one scan file.
#[derive(Debug, Clone, PartialEq)]
struct VisitedFile {
    path: String,
    descriptor: Option<DeletionVectorDescriptor>,
    dv_cardinality: Option<u64>,
    has_vector: bool,
}

fn record_scan_file(files: &mut Vec<VisitedFile>, scan_file: ScanFile) {
    let descriptor = scan_file.deletion_vector_descriptor();
    // The ScanFile accessor and the DvInfo accessor borrow the same descriptor.
    assert!(std::ptr::eq(
        descriptor.map_or(std::ptr::null(), |d| d as *const _),
        scan_file
            .dv_info
            .deletion_vector_descriptor()
            .map_or(std::ptr::null(), |d| d as *const _),
    ));
    files.push(VisitedFile {
        path: scan_file.path.clone(),
        descriptor: descriptor.cloned(),
        dv_cardinality: scan_file.dv_info.cardinality().unwrap(),
        has_vector: scan_file.dv_info.has_vector(),
    });
}

/// The raw `deletionVector.*` scan-row columns of one selected file.
#[derive(Debug, PartialEq)]
struct RawDv {
    storage_type: String,
    path_or_inline_dv: String,
    offset: Option<i32>,
    size_in_bytes: i32,
    cardinality: i64,
}

impl From<&DeletionVectorDescriptor> for RawDv {
    fn from(descriptor: &DeletionVectorDescriptor) -> Self {
        Self {
            storage_type: descriptor.storage_type.to_string(),
            path_or_inline_dv: descriptor.path_or_inline_dv.clone(),
            offset: descriptor.offset,
            size_in_bytes: descriptor.size_in_bytes,
            cardinality: descriptor.cardinality,
        }
    }
}

static RAW_DV_COLUMNS: LazyLock<(Vec<ColumnName>, Vec<DataType>)> = LazyLock::new(|| {
    let dv = |leaf: &str| ColumnName::new(["deletionVector", leaf]);
    (
        vec![
            ColumnName::new(["path"]),
            dv("storageType"),
            dv("pathOrInlineDv"),
            dv("offset"),
            dv("sizeInBytes"),
            dv("cardinality"),
        ],
        vec![
            DataType::STRING,
            DataType::STRING,
            DataType::STRING,
            DataType::INTEGER,
            DataType::INTEGER,
            DataType::LONG,
        ],
    )
});

/// Reads the descriptor columns of each scan row independently of `ScanFile`.
#[derive(Default)]
struct RawDvVisitor {
    rows: Vec<(String, Option<RawDv>)>,
}

impl FilteredRowVisitor for RawDvVisitor {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        (&RAW_DV_COLUMNS.0, &RAW_DV_COLUMNS.1)
    }

    fn visit_filtered<'a>(
        &mut self,
        getters: &[&'a dyn GetData<'a>],
        rows: RowIndexIterator<'_>,
    ) -> KernelResult<()> {
        for row in rows {
            let Some(path) = getters[0].get_opt(row, "path")? else {
                continue;
            };
            let storage_type: Option<String> = getters[1].get_opt(row, "storageType")?;
            let raw = match storage_type {
                None => None,
                Some(storage_type) => Some(RawDv {
                    storage_type,
                    path_or_inline_dv: getters[2].get(row, "pathOrInlineDv")?,
                    offset: getters[3].get_opt(row, "offset")?,
                    size_in_bytes: getters[4].get(row, "sizeInBytes")?,
                    cardinality: getters[5].get(row, "cardinality")?,
                }),
            };
            self.rows.push((path, raw));
        }
        Ok(())
    }
}

/// Scans `table_root` and returns every selected file as seen through the accessor, after
/// checking each descriptor against the raw scan-row columns.
fn scan_files_via_accessor(
    engine: &dyn Engine,
    table_root: &Url,
    version: Option<Version>,
) -> Vec<VisitedFile> {
    let mut builder = Snapshot::builder_for(table_root.as_str());
    if let Some(version) = version {
        builder = builder.at_version(version);
    }
    let snapshot = builder.build(engine).unwrap();
    let scan = snapshot.scan_builder().build().unwrap();

    let mut files = Vec::new();
    for scan_metadata in scan.scan_metadata(engine).unwrap() {
        let scan_metadata = scan_metadata.unwrap();
        let visited = scan_metadata
            .visit_scan_files(Vec::new(), record_scan_file)
            .unwrap();
        let mut raw = RawDvVisitor::default();
        raw.visit_rows_of(&scan_metadata.scan_files).unwrap();

        assert_eq!(visited.len(), raw.rows.len());
        for (file, (raw_path, raw_dv)) in visited.iter().zip(&raw.rows) {
            assert_eq!(&file.path, raw_path);
            let from_accessor = file.descriptor.as_ref().map(RawDv::from);
            assert_eq!(&from_accessor, raw_dv, "descriptor of {raw_path}");
            assert_eq!(file.has_vector, file.descriptor.is_some());
            assert_eq!(
                file.dv_cardinality,
                file.descriptor.as_ref().map(|d| d.cardinality as u64)
            );
        }
        files.extend(visited);
    }
    files
}

/// Reads `add.path` and `add.deletionVector.*` of every add row directly from a checkpoint file,
/// without kernel log replay.
fn read_checkpoint_add_dvs(checkpoint: &Path) -> BTreeMap<String, Option<RawDv>> {
    let file = std::fs::File::open(checkpoint).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut adds = BTreeMap::new();
    for batch in reader {
        let batch = batch.unwrap();
        let add = batch.column_by_name("add").unwrap().as_struct();
        let path = add.column_by_name("path").unwrap().as_string::<i32>();
        let dv = add.column_by_name("deletionVector").unwrap().as_struct();
        let dv_field = |name: &str| dv.column_by_name(name).unwrap();
        let storage_type = dv_field("storageType").as_string::<i32>();
        let path_or_inline_dv = dv_field("pathOrInlineDv").as_string::<i32>();
        let offset = dv_field("offset").as_primitive::<Int32Type>();
        let size_in_bytes = dv_field("sizeInBytes").as_primitive::<Int32Type>();
        let cardinality = dv_field("cardinality").as_primitive::<Int64Type>();
        for row in 0..batch.num_rows() {
            if add.is_null(row) || path.is_null(row) {
                continue;
            }
            let raw = dv.is_valid(row).then(|| RawDv {
                storage_type: storage_type.value(row).to_string(),
                path_or_inline_dv: path_or_inline_dv.value(row).to_string(),
                offset: offset.is_valid(row).then(|| offset.value(row)),
                size_in_bytes: size_in_bytes.value(row),
                cardinality: cardinality.value(row),
            });
            let previous = adds.insert(path.value(row).to_string(), raw);
            assert!(
                previous.is_none(),
                "duplicate checkpoint add {}",
                path.value(row)
            );
        }
    }
    adds
}

fn expected_descriptor(expected: ExpectedDv) -> DeletionVectorDescriptor {
    let (storage_type, path_or_inline_dv, offset, size_in_bytes, cardinality) = expected;
    DeletionVectorDescriptor::try_new(
        storage_type,
        path_or_inline_dv,
        offset,
        size_in_bytes,
        cardinality,
    )
    .unwrap()
}

fn directory_url(path: &Path) -> Url {
    Url::from_directory_path(std::fs::canonicalize(path).unwrap()).unwrap()
}

/// Returns the deleted row indexes kernel reads for `descriptor` under `table_root`.
fn deleted_rows(
    engine: &dyn Engine,
    table_root: &Url,
    descriptor: &DeletionVectorDescriptor,
) -> Vec<u64> {
    let mut rows: Vec<u64> = descriptor
        .read(engine.storage_handler(), table_root)
        .unwrap()
        .into_iter()
        .collect();
    rows.sort_unstable();
    rows
}

#[rstest]
#[case::relative_uuid(
    TableSource::DataDir("table-with-dv-small"),
    None,
    &[(DV_SMALL_FILE, Some((
        DeletionVectorStorageType::PersistedRelative, DV_SMALL_ENCODED_UUID, Some(1), 36, 2,
    )))],
    &[DV_SMALL_DV_FILE],
)]
#[case::relative_uuid_and_no_dv(
    TableSource::DataDir("with-short-dv"),
    None,
    &[
        ("part-00000-8029f411-746c-41c1-a0c1-c5eb867c5d05-c000.snappy.parquet", Some((
            DeletionVectorStorageType::PersistedRelative, "U5OWRz5k%CFT.Td}yCPW", Some(1), 38, 3,
        ))),
        ("part-00001-24db34ab-bdfe-4814-aba8-c1f34d6d8923-c000.snappy.parquet", None),
    ],
    &["deletion_vector_ae7177f2-6d17-4ea8-819b-8d62fa2c5469.bin"],
)]
#[case::cdf_relative_uuid(
    TableSource::DataArchive("cdf-table-with-dv"),
    Some(1),
    &[(DV_SMALL_FILE, Some((
        DeletionVectorStorageType::PersistedRelative, DV_SMALL_ENCODED_UUID, Some(1), 36, 2,
    )))],
    &[DV_SMALL_DV_FILE],
)]
#[case::cdf_inline(
    TableSource::DataArchive("cdf-table-with-dv"),
    Some(4),
    &[(DV_SMALL_FILE, Some((
        DeletionVectorStorageType::Inline,
        "^Bg9^0rr910000000000iXQKl0rr91000315c8Xg000f5",
        None,
        36,
        2,
    )))],
    &[],
)]
#[case::cdf_no_dv(
    TableSource::DataArchive("cdf-table-with-dv"),
    Some(6),
    &[(DV_SMALL_FILE, None)],
    &[],
)]
fn kernel_test_tables_expose_exact_descriptor(
    #[case] source: TableSource,
    #[case] version: Option<Version>,
    #[case] expected_files: &[(&str, Option<ExpectedDv>)],
    #[case] expected_dv_files: &[&str],
) {
    // GIVEN: a kernel test table whose active files carry known deletion vector descriptors
    let (table_root, _guard) = source.open();
    let engine = create_default_engine(&table_root).unwrap();

    // WHEN: the scan files are visited through the public accessor
    let files = scan_files_via_accessor(engine.as_ref(), &table_root, version);

    // THEN: each file exposes exactly the descriptor written in the log
    let actual: BTreeMap<_, _> = files
        .iter()
        .map(|f| (f.path.as_str(), f.descriptor.clone()))
        .collect();
    let expected: BTreeMap<_, _> = expected_files
        .iter()
        .map(|(path, dv)| (*path, dv.map(expected_descriptor)))
        .collect();
    assert_eq!(actual, expected);

    // THEN: stored descriptors resolve against the table root to the DV files on disk, and inline
    // descriptors have no path; every descriptor reads exactly `cardinality` deleted rows
    let mut resolved_dv_files = Vec::new();
    for descriptor in files.iter().filter_map(|f| f.descriptor.as_ref()) {
        match descriptor.absolute_path(&table_root).unwrap() {
            Some(dv_url) => {
                assert!(dv_url.to_file_path().unwrap().is_file(), "{dv_url}");
                let relative = dv_url.as_str().strip_prefix(table_root.as_str()).unwrap();
                resolved_dv_files.push(relative.to_string());
            }
            None => assert_eq!(descriptor.storage_type, DeletionVectorStorageType::Inline),
        }
        let deleted = deleted_rows(engine.as_ref(), &table_root, descriptor);
        assert_eq!(deleted.len() as i64, descriptor.cardinality);
    }
    assert_eq!(resolved_dv_files, expected_dv_files);
}

#[rstest]
#[case::partitioned_with_checkpoint("dv-partitioned-with-checkpoint")]
#[case::column_mapping("dv-with-columnmapping")]
#[case::log_replay_key_cases("log-replay-dv-key-cases")]
fn golden_dv_tables_expose_descriptor_matching_scan_rows(#[case] table: &'static str) {
    // GIVEN: a golden table at its latest version, whose active relative-UUID deletion vectors come
    // from JSON commits (the checkpoint fixtures replace their checkpointed DV files after it)
    let (table_root, _guard) = TableSource::GoldenArchive(table).open();
    let engine = create_default_engine(&table_root).unwrap();

    // WHEN: the latest snapshot's scan files are visited through the public accessor
    // THEN: every descriptor matches the scan row's raw columns (checked while scanning)
    let files = scan_files_via_accessor(engine.as_ref(), &table_root, None);
    let descriptors: Vec<_> = files.iter().filter_map(|f| f.descriptor.as_ref()).collect();
    assert!(!descriptors.is_empty(), "{table} should have active DVs");

    // THEN: each descriptor resolves to a DV file under the table root that deletes exactly
    // `cardinality` rows
    for descriptor in descriptors {
        assert_eq!(
            descriptor.storage_type,
            DeletionVectorStorageType::PersistedRelative
        );
        let dv_url = descriptor.absolute_path(&table_root).unwrap().unwrap();
        assert!(dv_url.as_str().starts_with(table_root.as_str()), "{dv_url}");
        assert!(dv_url.to_file_path().unwrap().is_file(), "{dv_url}");
        let deleted = deleted_rows(engine.as_ref(), &table_root, descriptor);
        assert_eq!(deleted.len() as i64, descriptor.cardinality);
    }
}

#[rstest]
#[case::partitioned(
    "dv-partitioned-with-checkpoint",
    &[
        "part=0/part-00000-8387c699-30b1-4734-a791-9278d560ec19.c000.snappy.parquet",
        "part=2/part-00000-ad58cb56-93db-4374-91ba-e65e7fa68e76.c000.snappy.parquet",
        "part=4/part-00000-69ec928d-3737-4eb3-a3d8-9555a6b55ff5.c000.snappy.parquet",
    ],
)]
#[case::column_mapping(
    "dv-with-columnmapping",
    &[
        "col-60c949ca-b8bc-4330-b931-b73fb4c60037=0/part-00000-d1888b8a-150e-4fe3-a397-1514739499b4.c000.snappy.parquet",
        "col-60c949ca-b8bc-4330-b931-b73fb4c60037=2/part-00000-3f054c46-7f8f-45f3-a541-25525787b631.c000.snappy.parquet",
        "col-60c949ca-b8bc-4330-b931-b73fb4c60037=4/part-00000-dbfb557b-b778-454e-bef4-bab9481bcea7.c000.snappy.parquet",
    ],
)]
fn checkpoint_rows_expose_descriptor_matching_checkpoint_columns(
    #[case] table: &'static str,
    #[case] expected_dv_paths: &[&str],
) {
    // GIVEN: a golden table whose version-10 checkpoint holds three DV-bearing adds, with the JSON
    // commits through version 10 deleted so that version can only be read from the checkpoint
    const CHECKPOINT_VERSION: Version = 10;
    let (table_root, _guard) = TableSource::GoldenArchive(table).open();
    let log_dir = table_root.to_file_path().unwrap().join("_delta_log");
    for version in 0..=CHECKPOINT_VERSION {
        std::fs::remove_file(log_dir.join(format!("{version:020}.json"))).unwrap();
    }
    let checkpoint_adds = read_checkpoint_add_dvs(
        &log_dir.join(format!("{CHECKPOINT_VERSION:020}.checkpoint.parquet")),
    );
    let engine = create_default_engine(&table_root).unwrap();

    // WHEN: the checkpoint version's scan files are visited through the public accessor
    let files = scan_files_via_accessor(engine.as_ref(), &table_root, Some(CHECKPOINT_VERSION));

    // THEN: exactly the expected files carry a descriptor
    let mut dv_paths: Vec<&str> = files
        .iter()
        .filter(|f| f.descriptor.is_some())
        .map(|f| f.path.as_str())
        .collect();
    dv_paths.sort_unstable();
    assert_eq!(dv_paths, expected_dv_paths);

    // THEN: every file's descriptor (or its absence) equals the checkpoint's add.deletionVector
    // columns for that path, field for field
    let from_accessor: BTreeMap<String, Option<RawDv>> = files
        .iter()
        .map(|f| (f.path.clone(), f.descriptor.as_ref().map(RawDv::from)))
        .collect();
    assert_eq!(from_accessor, checkpoint_adds);

    // THEN: each descriptor resolves to a DV file that deletes exactly `cardinality` rows
    for descriptor in files.iter().filter_map(|f| f.descriptor.as_ref()) {
        let dv_url = descriptor.absolute_path(&table_root).unwrap().unwrap();
        assert!(dv_url.to_file_path().unwrap().is_file(), "{dv_url}");
        let deleted = deleted_rows(engine.as_ref(), &table_root, descriptor);
        assert_eq!(deleted.len() as i64, descriptor.cardinality);
    }
}

/// How the synthetic table's single deletion vector is recorded in the log.
#[derive(Debug, Clone, Copy)]
enum DvEncoding {
    RelativeUuid,
    RelativeUuidWithPrefix,
    AbsolutePath,
    Inline,
}

/// Re-records `table-with-dv-small`'s deletion vector (rows 0 and 9) in `table_dir` using
/// `encoding`, moving the DV file as needed. Returns the descriptor written to the log and the
/// URL the DV is expected to resolve to.
fn rewrite_dv_encoding(
    table_dir: &Path,
    encoding: DvEncoding,
) -> (DeletionVectorDescriptor, Option<Url>) {
    const OFFSET: i32 = 1;
    const SIZE: i32 = 36;
    let table_root = directory_url(table_dir);
    let dv_file = table_dir.join(DV_SMALL_DV_FILE);
    let (descriptor, location) = match encoding {
        DvEncoding::RelativeUuid => (
            DeletionVectorDescriptor::try_new(
                DeletionVectorStorageType::PersistedRelative,
                DV_SMALL_ENCODED_UUID,
                Some(OFFSET),
                SIZE,
                2,
            ),
            Some(table_root.join(DV_SMALL_DV_FILE).unwrap()),
        ),
        DvEncoding::RelativeUuidWithPrefix => {
            std::fs::create_dir(table_dir.join("ab")).unwrap();
            std::fs::rename(&dv_file, table_dir.join("ab").join(DV_SMALL_DV_FILE)).unwrap();
            (
                DeletionVectorDescriptor::try_new(
                    DeletionVectorStorageType::PersistedRelative,
                    format!("ab{DV_SMALL_ENCODED_UUID}"),
                    Some(OFFSET),
                    SIZE,
                    2,
                ),
                Some(table_root.join(&format!("ab/{DV_SMALL_DV_FILE}")).unwrap()),
            )
        }
        DvEncoding::AbsolutePath => {
            let elsewhere = table_dir.parent().unwrap().join("dvs");
            std::fs::create_dir(&elsewhere).unwrap();
            let moved = elsewhere.join(DV_SMALL_DV_FILE);
            std::fs::rename(&dv_file, &moved).unwrap();
            let url = Url::from_file_path(std::fs::canonicalize(&moved).unwrap()).unwrap();
            (
                DeletionVectorDescriptor::try_new(
                    DeletionVectorStorageType::PersistedAbsolute,
                    url.as_str(),
                    Some(OFFSET),
                    SIZE,
                    2,
                ),
                Some(url),
            )
        }
        DvEncoding::Inline => {
            // A stored DV is `<size: u32 BE><magic + portable bitmap: SIZE bytes><crc>` starting
            // at OFFSET; inline DVs z85-encode the magic + bitmap bytes.
            let bytes = std::fs::read(&dv_file).unwrap();
            std::fs::remove_file(&dv_file).unwrap();
            let start = OFFSET as usize + 4;
            let payload = &bytes[start..start + SIZE as usize];
            (
                DeletionVectorDescriptor::try_new(
                    DeletionVectorStorageType::Inline,
                    z85::encode(payload),
                    None,
                    SIZE,
                    2,
                ),
                None,
            )
        }
    };
    let descriptor = descriptor.unwrap();

    let commit = table_dir.join("_delta_log/00000000000000000001.json");
    let rewritten: Vec<String> = std::fs::read_to_string(&commit)
        .unwrap()
        .lines()
        .map(|line| {
            let mut action: Value = serde_json::from_str(line).unwrap();
            if let Some(add) = action.get_mut("add") {
                let mut dv = json!({
                    "storageType": descriptor.storage_type.to_string(),
                    "pathOrInlineDv": descriptor.path_or_inline_dv,
                    "sizeInBytes": descriptor.size_in_bytes,
                    "cardinality": descriptor.cardinality,
                });
                // The Delta log omits an absent offset.
                if let Some(offset) = descriptor.offset {
                    dv["offset"] = json!(offset);
                }
                add["deletionVector"] = dv;
            }
            action.to_string()
        })
        .collect();
    std::fs::write(&commit, rewritten.join("\n")).unwrap();
    (descriptor, location)
}

#[rstest]
#[case::relative_uuid(DvEncoding::RelativeUuid)]
#[case::relative_uuid_with_prefix(DvEncoding::RelativeUuidWithPrefix)]
#[case::absolute_path(DvEncoding::AbsolutePath)]
#[case::inline(DvEncoding::Inline)]
fn each_storage_type_exposes_descriptor_that_deletes_same_rows(#[case] encoding: DvEncoding) {
    // GIVEN: a copy of table-with-dv-small whose deletion vector is recorded with `encoding`
    let tmp = tempfile::tempdir().unwrap();
    let table_dir = tmp.path().join("table");
    copy_directory(Path::new("./tests/data/table-with-dv-small"), &table_dir).unwrap();
    let (written, expected_location) = rewrite_dv_encoding(&table_dir, encoding);
    let table_root = directory_url(&table_dir);
    let engine = create_default_engine(&table_root).unwrap();

    // WHEN: the scan file is visited through the public accessor
    let files = scan_files_via_accessor(engine.as_ref(), &table_root, None);

    // THEN: the accessor returns the descriptor as written, which resolves to the DV's location
    // and deletes rows 0 and 9 like the original stored vector
    assert_eq!(files.len(), 1);
    let descriptor = files[0].descriptor.as_ref().unwrap();
    assert_eq!(descriptor, &written);
    assert_eq!(
        descriptor.absolute_path(&table_root).unwrap(),
        expected_location
    );
    assert_eq!(
        deleted_rows(engine.as_ref(), &table_root, descriptor),
        [0, 9]
    );

    // THEN: a full scan applies the same deletion vector
    let snapshot = Snapshot::builder_for(table_root.as_str())
        .build(engine.as_ref())
        .unwrap();
    let rows: usize = snapshot
        .scan_builder()
        .build()
        .unwrap()
        .execute(engine)
        .unwrap()
        .map(|data| data.unwrap().len())
        .sum();
    assert_eq!(rows, 8);
}
