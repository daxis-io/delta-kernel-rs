//! Runtime checks on wasm32-unknown-unknown, run in Node by `wasm-bindgen-test-runner`.
//!
//! The target has no filesystem, so kernel's local-path handling must return an error instead of
//! panicking: a panic aborts the whole wasm instance.
#![cfg(all(target_arch = "wasm32", target_os = "unknown", feature = "coordinator"))]

use delta_kernel::{KernelError, try_parse_uri};
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
fn bare_local_paths_return_invalid_table_location() {
    for location in [
        "/tmp/delta/table",
        "/tmp/delta/table/",
        "delta/table",
        "./delta/table",
    ] {
        let error = try_parse_uri(location).unwrap_err();
        assert!(
            matches!(
                error.without_backtrace(),
                KernelError::InvalidTableLocation(_)
            ),
            "{location}: {error}"
        );
    }
}

#[wasm_bindgen_test]
fn file_uris_return_invalid_table_location() {
    for location in ["file:///tmp/delta/table", "file:///tmp/delta/table/"] {
        let error = try_parse_uri(location).unwrap_err();
        assert!(
            matches!(
                error.without_backtrace(),
                KernelError::InvalidTableLocation(rejected) if rejected == "file:///tmp/delta/table/"
            ),
            "{location}: {error}"
        );
    }
}

#[wasm_bindgen_test]
fn object_store_uri_parses() {
    let url = try_parse_uri("s3://bucket/delta/table").unwrap();
    assert_eq!(url.as_str(), "s3://bucket/delta/table/");
}
