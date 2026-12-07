//! Runs the Arrow-only leaf path in [`arrow_leaf`] natively (`cargo test`) and on
//! wasm32-unknown-unknown in Node (`wasm-bindgen-test-runner`).
#![cfg(feature = "arrow-leaf")]

use delta_kernel::arrow::array::{Array, AsArray as _};
use delta_kernel::engine::parquet_read_plan::ParquetFieldMatching;
use delta_kernel::table_features::ColumnMappingMode;
use delta_kernel_wasm_check::arrow_leaf::{self, PARTITION_VALUE};
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use wasm_bindgen_test::wasm_bindgen_test;

fn some_strings(values: &[&str]) -> Vec<Option<String>> {
    values.iter().map(|value| Some(value.to_string())).collect()
}

#[cfg_attr(all(target_arch = "wasm32", target_os = "unknown"), wasm_bindgen_test)]
#[cfg_attr(not(all(target_arch = "wasm32", target_os = "unknown")), test)]
fn struct_patch_transform_adds_partition_literal_and_renames() {
    let physical = arrow_leaf::physical_batch(&[1, 2, 3], &["a", "b", "c"]).unwrap();
    assert_eq!(arrow_leaf::row_count(&physical), 3);
    let logical = arrow_leaf::to_logical(physical).unwrap();

    let names: Vec<_> = logical
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(names, ["id", "part", "name"]);
    assert_eq!(
        arrow_leaf::longs(&logical, "id"),
        [Some(1), Some(2), Some(3)]
    );
    assert_eq!(
        arrow_leaf::strings(&logical, "part"),
        some_strings(&[PARTITION_VALUE; 3])
    );
    assert_eq!(
        arrow_leaf::strings(&logical, "name"),
        some_strings(&["a", "b", "c"])
    );

    let keep = arrow_leaf::residual_filter(logical).unwrap();
    assert_eq!(
        keep.iter().collect::<Vec<_>>(),
        [Some(false), Some(true), Some(true)]
    );

    let partition = arrow_leaf::partition_column(2).unwrap();
    assert_eq!(partition.len(), 2);
    assert_eq!(partition.as_string::<i32>().value(1), PARTITION_VALUE);
}

/// The file's `col-name` has ID 9 while the table's has ID 2: ID matching must not read it by
/// its coincident name, and name matching reads it regardless of the ID.
#[cfg_attr(all(target_arch = "wasm32", target_os = "unknown"), wasm_bindgen_test)]
#[cfg_attr(not(all(target_arch = "wasm32", target_os = "unknown")), test)]
fn strict_matcher_on_synthetic_schema() {
    let id_plan = arrow_leaf::plan_for_file_schema(
        &arrow_leaf::file_schema(9),
        ParquetFieldMatching::from(ColumnMappingMode::Id),
    )
    .unwrap();
    assert!(id_plan.projection_mask().leaf_included(0));
    assert!(!id_plan.projection_mask().leaf_included(1));

    let name_plan = arrow_leaf::plan_for_file_schema(
        &arrow_leaf::file_schema(9),
        ParquetFieldMatching::from(ColumnMappingMode::Name),
    )
    .unwrap();
    assert!(name_plan.projection_mask().leaf_included(0));
    assert!(name_plan.projection_mask().leaf_included(1));
}

#[cfg_attr(all(target_arch = "wasm32", target_os = "unknown"), wasm_bindgen_test)]
#[cfg_attr(not(all(target_arch = "wasm32", target_os = "unknown")), test)]
fn strict_read_of_in_memory_parquet_file() {
    let file = arrow_leaf::write_parquet(arrow_leaf::file_schema(9), &[1, 2], &["a", "b"]).unwrap();

    let by_id = arrow_leaf::read_logical(file.clone(), ParquetFieldMatching::Id).unwrap();
    assert_eq!(by_id.len(), 1);
    assert_eq!(arrow_leaf::longs(&by_id[0], "id"), [Some(1), Some(2)]);
    assert_eq!(arrow_leaf::strings(&by_id[0], "name"), [None, None]);
    assert_eq!(
        arrow_leaf::strings(&by_id[0], "part"),
        some_strings(&[PARTITION_VALUE; 2])
    );

    let by_name = arrow_leaf::read_logical(file, ParquetFieldMatching::Name).unwrap();
    assert_eq!(
        arrow_leaf::strings(&by_name[0], "name"),
        some_strings(&["a", "b"])
    );

    let matching_ids =
        arrow_leaf::write_parquet(arrow_leaf::file_schema(2), &[1, 2], &["a", "b"]).unwrap();
    let by_id = arrow_leaf::read_logical(matching_ids, ParquetFieldMatching::Id).unwrap();
    assert_eq!(
        arrow_leaf::strings(&by_id[0], "name"),
        some_strings(&["a", "b"])
    );
}
