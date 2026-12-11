# Axon fork notes

This branch line (`axon/kernel-0.31` and PRs into it) is upstream
[delta-kernel-rs](https://github.com/delta-io/delta-kernel-rs) `main` at the upstream base below,
merged in, plus the divergences below. Every change to this branch line adds or updates a row, so
each sync with upstream can keep or drop each one deliberately.

## Upstream base

The upstream commit last merged into this branch line. `.github/scripts/axon-feature-parity.sh`
reads this line, so it is the only place the base is recorded:

```text
AXON_UPSTREAM_BASE=d7e2a54c21ab2bc1ce00f2f8bc9da50edce2685f
```

That is upstream `main` on 2026-12-05 (`chore: import the unified kernel to this repository
(#4358)`): v0.31.0 (`33ffcb922ceee20428116c40514c760024cf3dc7`) plus four commits. The
unified-kernel import (`unified-kernel/`, Java and C) is upstream's and unchanged here.

## Divergences from upstream

| Divergence | Files | Why |
|---|---|---|
| wasm32 local-file gate | `kernel/src/utils.rs` (`try_parse_uri`, `resolve_uri_type`), `kernel/src/lib.rs` (`local_file_url`, `TryFrom<DirEntry> for FileMeta`) | `Url::{from_directory_path, to_file_path, from_file_path}` do not exist on `wasm32-unknown-unknown`, so bare kernel does not compile there. On that target only, local paths and `file://` table URIs return `InvalidTableLocation` and `DirEntry` conversion returns a generic error. Native behavior is unchanged. Inherited from fork PR #9 (`ca8e7e3c`) and unchanged by the upstream sync. Same gate as Axon's `delta_kernel-0.30.1-wasm32.patch`. Each site is marked `AXON(wasm32)`. |
| Borrowed DV descriptor accessor | `kernel/src/scan/state.rs` (`DvInfo::deletion_vector_descriptor`, `ScanFile::deletion_vector_descriptor`, `visit_scan_files` docs, unit tests); `kernel/tests/integration/features/dv_descriptor.rs` and its `mod` line in `features/mod.rs` | `DvInfo` keeps its descriptor `pub(crate)`, so Axon's coordinator visited the scan rows a second time to read `deletionVector.*`. The accessor is additive. The descriptor's fields and `absolute_path(table_root)` are already public upstream. |
| Downstream wasm32 compile and runtime check | `wasm-check/` (own workspace and `Cargo.lock`) | A consumer of kernel with `default-features = false`. Its default `coordinator` feature adds `internal-api`, the feature set of Axon's coordinator planning types. `--no-default-features` builds kernel with no features, as Axon's scan leaf does. `tests/wasm_runtime.rs` runs in Node and checks that local paths and `file://` URIs return errors instead of panicking. The `arrow-leaf` feature adds kernel `parquet-read-plan`: `src/arrow_leaf.rs` builds `ArrowEngineData`, evaluates a StructPatch transform with a partition literal and a residual predicate, and runs the strict matcher on a synthetic schema and an in-memory Parquet file; `tests/arrow_leaf.rs` runs it natively and in Node. It is outside the root workspace so root `--workspace` commands and feature unification are unchanged. |
| wasm32 CI job | `.github/workflows/axon-wasm-check.yml` | Runs the wasm-check commands below, including the runtime tests, on Rust 1.95.0, Axon's pinned compiler. Its `arrow-only-lint` job lints kernel alone with no default features and each Arrow-only feature set, on stable as `build.yml` does; its `feature-parity` job runs the parity check. |
| Arrow-only feature split | `kernel/Cargo.toml` (`arrow_60`/`parquet_60` without default features, `arrow-60` turns exactly upstream's back on; new `arrow-only` (implies `arrow-conversion`) and `parquet-read-plan`), `kernel/src/arrow_compat.rs`, `kernel/src/lib.rs` (re-export gate), `kernel/src/engine/mod.rs` (module gates), `kernel/src/error.rs` (`Arrow` on `arrow-conversion`, `Parquet` on `default-engine-base` or `parquet-read-plan`), `kernel/src/engine/arrow_conversion/mod.rs` (local `PARQUET_FIELD_ID_META_KEY`), `kernel/src/engine/arrow_utils/{mod.rs,apply_schema.rs}`, `kernel/src/schema/{mod.rs,file_utils.rs}`, `kernel/src/file_uri.rs`, `to_json` in `evaluate_expression.rs` | Upstream's `arrow` selects Parquet and object_store with cloud/TLS features, and `ArrowEngineData`/`ArrowEvaluationHandler` also need `default-engine-base`, so none of it builds for `wasm32-unknown-unknown`. `arrow-only` selects Arrow 60 compute and the conversions; with `arrow-expression` it also compiles `ArrowEngineData`, `ArrowEvaluationHandler`, `Scalar::to_array` and the Arrow helpers, without the default engine. Parquet-typed helpers compile with `default-engine-base` or `parquet-read-plan`. `arrow-only` with `arrow-59` alone, and `default-engine-base` without `arrow-59`/`arrow-60`, are compile errors. Every pre-existing feature set resolves to exactly the upstream base's kernel and third-party features (`.github/scripts/axon-feature-parity.sh`) and compiles the same modules as upstream, plus the additive `engine::parquet_read_plan` wherever `default-engine-base` is on. `arrow-conversion` without `default-engine-base` fails to compile upstream and compiles here. Native behavior differs from upstream only through the upstream-applicable fixes in shared code; see "Native behavior versus upstream" below. Sites are marked `AXON(arrow-only)`; forward-ported from `axon/native-stack` (0.28). |
| Strict Parquet field matching | `kernel/src/engine/parquet_read_plan.rs` (`ParquetReadPlan`, `ParquetFieldMatching`); `kernel/src/engine/arrow_utils/mod.rs` (`match_parquet_fields_with`, `match_parquet_fields_strict`, `validate_requested_field_ids`, `validate_file_field_ids`, `parquet_read_plan_with_matching`, `fixup_parquet_batch`, `reorder_struct_array` takes `&mut dyn Iterator<Item = i64>`) | Kernel's matcher falls back to the file field's name when its ID is unknown, and has no entry point for a footer and batches the caller decoded. The plan takes an already-read footer (or Arrow schema plus `SchemaDescriptor`) and decoded batches; `Id` matching never uses names, `Name` matching ignores IDs. In `Id` mode both whole schemas are validated regardless of the projection (every requested field carries a unique ID; file IDs parse and are unique), stopping at VARIANT, FILE and user-defined (`udt-in-dev`) values, whose contents are read by name. In the strict modes a matched struct or list whose requested children are all absent keeps its validity and lengths: a placeholder is read, the first leaf outside any map or else one map's whole key/value group, so the Parquet reader can decode it. The placeholder bounds the columns read, not the bytes decoded; a struct with no leaves in the file is synthesized as a missing value. `IdOrName` keeps upstream's all-null result. `fixup` checks the batch against the projected file schema before reordering: names, Arrow types, nested nullability and, in `Id` mode, any field IDs the batch carries, at every level, so a reordered or relabeled batch is rejected instead of read into the wrong columns. The plan fails, instead of panicking, when the Arrow schema's leaf count differs from the Parquet schema's. A file schema or decoded batch with a dictionary of nested values (struct, list, map, ...) at any depth fails with `KernelError::Unsupported` ("dictionary-encoded nested types are not supported"): the Parquet reader never produces them, Arrow type comparison ignores names and IDs inside them, and leaf numbering cannot follow them. Dictionaries of primitive and byte-array values are matched by their value type and decoded to it. The default engine's `parquet_read_plan`/`fixup_parquet_read` keep their signatures and permissive (`IdOrName`) behavior. Not established: IcebergCompatV2 writer conformance (list element and map key/value IDs are not checked). A file without field IDs reads its nullable columns as nulls in `Id` mode; a reader that must refuse such files has to check for IDs itself. |
| `transform_to_logical_with_handler` | `kernel/src/scan/state.rs` | `transform_to_logical` needs a whole `Engine`; the leaf has only an `EvaluationHandler`. `transform_to_logical` delegates to it and, as upstream, returns the data without asking the engine for a handler when there is no transform. |
| Nested reorder through every container layer (upstream-applicable) | `kernel/src/engine/arrow_utils/mod.rs` (`reorder_container_values`, `reorder_list`, `reorder_list_view`); tests `parquet_read_plan::tests::reordering_structs_inside_nested_lists`, `reordering_map_values_inside_lists` | Upstream's list reorder assumed the list values were a struct, so reordering `array<array<struct>>` or `array<map<_, struct>>` failed with "Nested reorder of list should have had struct child". Marked `AXON(arrow-only)`. |
| Map field keeps its own nullability on reorder (upstream-applicable; intentional native divergence) | `kernel/src/engine/arrow_utils/mod.rs` (`reorder_map`); test `parquet_read_plan::tests::reordering_map_values_keeps_null_map_rows` | Upstream rebuilt a reordered map field with the entries field's (non-nullable) nullability, so a nullable map with a null row failed ("Found unmasked nulls for non-nullable StructArray field"). The default engine now returns such maps (null rows kept) where upstream returns that error. Accepted in review as an intentional native divergence. Marked `AXON(arrow-only)`. |
| Short batches fail instead of panicking or truncating (upstream-applicable) | `kernel/src/engine/arrow_utils/mod.rs` (`input_column` in `reorder_struct_array`), `kernel/src/engine/arrow_utils/apply_schema.rs` (`transform_struct`); test `parquet_read_plan::tests::fixup_rejects_batch_that_does_not_match_projection` | Upstream indexed input columns by position (a short batch panicked when reordering) and zipped columns with target fields (a short batch came back with fewer columns than the schema). Both now return an error; upstream's message for extra columns is unchanged. Marked `AXON(arrow-only)`. |
| Leaf indices counted per field (upstream-applicable) | `kernel/src/engine/arrow_utils/mod.rs` (`get_indices`, `_count_cols`, leaf-count check in `parquet_read_plan_with_matching`); tests `parquet_read_plan::tests::leafless_struct_does_not_shift_leaf_indices`, `list_view_of_struct_projects_and_reorders_both_leaves` | Upstream derived a field's first Parquet leaf from its position, counting every field as at least one leaf, and counted a list view as one leaf. A leafless field (an empty struct) or a list view before a requested column shifted its leaf index: the mask then pointed past the file (a panic in `ProjectionMask::leaves`) or at another column. Leaf indices now come from per-field leaf counts, a list view counts its element's leaves, and a leaf count that disagrees with the Parquet schema is an error. Marked `AXON(arrow-only)`. |
| Native feature-parity check | `.github/scripts/axon-feature-parity.sh`, `feature-parity` job in `.github/workflows/axon-wasm-check.yml` | Runs `cargo tree` on each feature set upstream CI builds (and the Arrow version and interop combinations), with and without dev-dependencies, in this tree and in a worktree of the upstream base (`AXON_UPSTREAM_BASE`), and fails on any difference in resolved package features. The comparison skips the fork-only `dv-decode` example’s own row and checks all of its dependencies. Only sets that build kernel itself with `--all-features` may add `arrow-only` and `parquet-read-plan` to `delta_kernel`; a dependent crate's `--all-features` (the FFI's) may not. `--self-test` runs the production FFI row with an injected leak and must report it, so a regression in that row's flag is caught. |
| Required struct-patch check by name (upstream-applicable) | `kernel/src/engine/arrow_expression/evaluate_expression.rs` (`evaluate_struct_patch_expression`, two tests) | Upstream counted every matched patch against the number of required ones, so a present optional patch masked an absent required patch. Marked `AXON(patch-count)`; an upstream candidate. |
| Arrow-only differential tests | `kernel/tests/integration/read/arrow_only.rs` and its `mod` line in `read/mod.rs` | Compares the Arrow-only read path with `Scan::execute` on column-mapped (id and name), partitioned, nested and DV tables. |
| Bounded deletion vector decoding from caller-fetched bytes | `kernel/src/actions/deletion_vector.rs`, `kernel/src/actions/deletion_vector/decode/{mod.rs,tests.rs}`, `kernel/tests/integration/features/dv.rs` | `DeletionVectorDescriptor::read` decodes the whole inline string or fetches the whole stored object synchronously, with no byte, cardinality or position limit and no cancellation. The fork adds `stored_range`, `stored_header_range(DvFileFormat)`, `decode_stored_deletion_vector[_with_check]`, `decode_inline_deletion_vector[_with_check]`, `DvDecodeLimits::new(bytes, cardinality, positions)`, the typed `DvDecodeError` (`LimitExceeded(DvDecodeLimit::{Bytes,Cardinality,Position})`, `Corrupt`, `Unsupported`, `Interrupted`) and the inline writer `inline_from_positions`. The engine read path uses the same decoder; see "Deletion vector decoding" below. From `axon/kf-dv-decode`. |
| wasm32 entropy for kernel's own randomness | `kernel/Cargo.toml` (`[target.'cfg(all(target_arch = "wasm32", target_os = "unknown"))'.dependencies]`: `getrandom` 0.3 `wasm_js`, `uuid` `js`) | The bare Worker target has no OS entropy source for kernel's rand/UUID calls. Native resolution is unchanged. From `axon/kf-dv-decode`. |
| Bare-kernel DV decode consumer | `kernel/examples/dv-decode/`, its `Cargo.lock` entry | A workspace member that decodes the `table-with-dv-small` fixture with `delta_kernel` and no features; checked for `wasm32-unknown-unknown` (command below). From `axon/kf-dv-decode`. |
| This file | `AXON.md` | Records the divergences. |

## Native behavior versus upstream

Every feature set upstream CI builds resolves to the same package features as at the upstream base
(`.github/scripts/axon-feature-parity.sh`). The new modules are additive. Native results differ
from upstream in exactly six categories, all intentional and upstream-applicable fixes to shared
code (rows above). Each lists the input, what upstream does, and what the fork does:

1. **Map reorder.** Reordering the value struct of a nullable map that has a null row: upstream
   returns an error; the fork returns the map with its null rows.
2. **Nested-container reorder.** Reordering structs inside nested lists (`array<array<struct>>`) or
   inside maps held in lists (`array<map<_, struct>>`): upstream returns an error; the fork returns
   the data.
3. **Leaf indices.** A file schema with a leafless field (an empty struct) or a list view before a
   requested column: upstream panics or reads another column; the fork reads the requested column.
4. **Required struct patches.** A transform whose required patch has no input field while an
   optional patch matched: upstream accepts it; the fork returns an error.
5. **Short batches.** A batch with fewer columns than the planned read: upstream panics or
   returns the short batch; the fork returns an error.
6. **Deletion vector reads.** Off-spec deletion vectors in the log (a cardinality that disagrees
   with the bitmap, nonzero inline padding, trailing bitmap bytes, an inline descriptor with an
   offset, a Z85 length that disagrees with the size, or unordered containers): upstream accepts
   them; the fork returns an error. A legacy Rust Z85 final group found in kernel's historical CDF
   fixture is still accepted by the engine read path (not by the standalone decoder).

Categories 1 to 3 return data where upstream rejects the input; 4 to 6 reject input upstream
accepts or crashes on. Dictionary-encoded leaves are matched by their value type in the shared
matcher, but the default engine never decodes dictionaries (its reader options skip the embedded
Arrow schema), so that change has no native effect.

## Deletion vector decoding

The Worker and native scan leaves fetch deletion vectors through Axon's range scheduler.
The fork adds bounded portable decoding, cancellation checks and an inline descriptor writer
to `delta_kernel::actions::deletion_vector`. The module rustdoc describes the limits and wire
format. The existing engine read path also uses this decoder. It retains support for a legacy Rust
Z85 final group found in Kernel's historical CDF fixture. The standalone API requires Delta's
zero-padded Z85 encoding. Engine reads now reject off-spec logs with cardinality mismatches,
nonzero inline padding, trailing bitmap bytes, inline descriptors with an offset, mismatched Z85
lengths, or unordered containers.

For stored DVs, apply Axon's location policy to the resolved URL and reserve the file header
and frame from `stored_header_range` and `stored_range` before scheduling either read.
The default Delta offset makes the ranges adjacent, so one fetch covers both. Pin both reads to the
same object version. Set the position limit to the physical file row count. Keep the sparse result in file
coordinates when masking individual row groups. For inline DVs, charge the padded binary length against
the decode budget. Account for the retained bitmap separately. Pass the task deadline check
to either cooperative decoder. Match `DvDecodeError` to distinguish a resource limit, corrupt
input, an unsupported format, or interruption by the task. Valid fixture generation can use
`inline_from_positions`.

The bare `wasm32-unknown-unknown` build enables JS entropy for Kernel's existing random-number
dependencies and uses the local-file gate above. The consumer in `kernel/examples/dv-decode` uses
Kernel with default features disabled. From the workspace root on macOS, check it with

```sh
CC_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/clang \
AR_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/llvm-ar \
cargo check --locked -p dv-decode --target wasm32-unknown-unknown
```

## Commands

The wasm32 check, from the repository root. Kernel's `stacker` dependency builds `psm`, which
needs a wasm32-capable clang and llvm-ar. Apple clang cannot target wasm32, so on macOS use
Homebrew LLVM:

```bash
rustup target add wasm32-unknown-unknown
export CC_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/clang
export AR_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/llvm-ar
# Coordinator feature set (kernel `internal-api`)
cargo check --locked --manifest-path wasm-check/Cargo.toml --target wasm32-unknown-unknown
# Leaf feature set (kernel without features)
cargo check --locked --manifest-path wasm-check/Cargo.toml --target wasm32-unknown-unknown --no-default-features
# Arrow-only leaf feature set (kernel parquet-read-plan)
cargo check --locked --manifest-path wasm-check/Cargo.toml --target wasm32-unknown-unknown --no-default-features --features arrow-leaf
# Runtime tests in Node; need wasm-bindgen-cli 0.2.114, matching the locked wasm-bindgen
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
  cargo test --locked --manifest-path wasm-check/Cargo.toml --target wasm32-unknown-unknown --test wasm_runtime
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner \
  cargo test --locked --manifest-path wasm-check/Cargo.toml --target wasm32-unknown-unknown --no-default-features --features arrow-leaf --test arrow_leaf
# The same Arrow-only leaf tests, natively
cargo test --locked --manifest-path wasm-check/Cargo.toml --no-default-features --features arrow-leaf
```

Feature parity with the upstream base (the `feature-parity` job; needs that commit in the local
history). An optional last argument compares against another upstream commit instead. The self-test is a negative control: it runs the production `ffi all-features` row
with `arrow-only` injected into kernel's resolved features and must exit 1 (exit 0 means the
production row would hide a leak):

```bash
.github/scripts/axon-feature-parity.sh
.github/scripts/axon-feature-parity.sh --self-test; test $? -eq 1
```

Kernel's Arrow-only feature sets, each built alone (the `arrow-only-lint` job):

```bash
for features in arrow-only arrow-only,arrow-conversion arrow-only,arrow-expression \
    parquet-read-plan parquet-read-plan,internal-api; do
  cargo clippy --locked -p delta_kernel --lib --no-default-features --features "$features" -- -D warnings
done
```

For `wasm32-unknown-unknown`, both kernel and the standalone `wasm-check` consumer enable
`getrandom/wasm_js` and `uuid/js`. Kernel requires `getrandom` 0.3.4 or later in the 0.3 series.

Upstream checks for the kernel crate, as `.github/workflows/build.yml` runs them:

```bash
cargo nextest run --locked -p delta_kernel --all-features -E 'not test(read_table_version_hdfs)'
cargo test --locked -p delta_kernel --all-features --doc
cargo clippy --locked -p delta_kernel --benches --tests --all-features -- -D warnings
cargo +nightly fmt -- --check
cargo +nightly fmt --manifest-path wasm-check/Cargo.toml -- --check
```

## Syncing with upstream

Merge upstream instead of rebasing, so the fork's history and its merged PRs stay intact:

1. On a branch from `axon/kernel-0.31`, `git fetch upstream` and `git merge upstream/main` (a merge
   commit). Textual conflicts are usually few; `git merge-tree upstream/main axon/kernel-0.31`
   shows them in advance.
2. Fix semantic breaks in fork code and tests: fork tests that use a test helper upstream removed
   or renamed, fork code that calls a changed API, and new upstream code that does not build for
   `wasm32-unknown-unknown` or in the Arrow-only feature sets. Keep each divergence's behavior and
   tests, and update its row.
3. Set `AXON_UPSTREAM_BASE` above to the merged upstream commit. Add any feature set upstream's
   `build.yml` newly builds to `axon-feature-parity.sh`, then run it and its self-test.
4. Run the gates under "Commands": kernel and FFI tests and doctests with every feature,
   `build.yml`'s clippy, no-default-features and doc commands, the Arrow-only clippy sets, nightly
   fmt, every wasm-check command (check, clippy and the Node runtime tests), the `dv-decode` wasm32
   check, and parity with its self-test. The `unified-kernel` job (Linux, JDK 17, Maven) builds the
   commit in `unified-kernel/rust-kernel-revision`, not this tree, so it does not test fork code.
5. Open the PR into `axon/kernel-0.31`, then check whether Axon builds against the new head.

When merging:

- Look for the gated calls with `rg 'AXON\('`. Drop the wasm32 gate once upstream compiles for
  `wasm32-unknown-unknown` without it. Drop the accessor if upstream exposes an equivalent, and
  update Axon to match.
- If upstream changed `Cargo.lock`, regenerate `wasm-check/Cargo.lock` from the root lock so
  versions match upstream's: `cp Cargo.lock wasm-check/Cargo.lock`, then run
  `cargo test --manifest-path wasm-check/Cargo.toml --target wasm32-unknown-unknown --no-run`
  without `--locked`. Cargo prunes unused packages and adds only `wasm-bindgen-test` and its
  dependencies. Keep `wasm-bindgen-test` and the CI `wasm-bindgen-cli` version paired with the
  locked `wasm-bindgen`.
- For the Arrow-only split, move `arrow-only` and `parquet-read-plan` to the newest Arrow version
  upstream keeps, and re-check that `arrow-expression` modules still need nothing from Parquet or
  object_store (`cargo clippy -p delta_kernel --no-default-features --features arrow-only,arrow-expression`).
- Rows marked upstream-applicable fix bugs in upstream code; drop each once upstream fixes it.
  Upstream tests (`struct_with_all_nullable_children_unmatched_is_missing` and
  `unmatched_struct_before_selected_leaf_ordering` in `arrow_utils`) pin the all-null result for a
  struct with no requested children present, so that strict-mode behavior stays out of `IdOrName`.
- Keep the workflow toolchain at or above the kernel `rust-version`.
