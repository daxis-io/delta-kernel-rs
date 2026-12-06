# Axon fork of Delta Kernel 0.31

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
dependencies and gates local filesystem URL conversions. The consumer in
`kernel/examples/dv-decode` uses Kernel with default features disabled. From the workspace root
on macOS, check it with

```sh
CC_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/clang \
AR_wasm32_unknown_unknown=/opt/homebrew/opt/llvm/bin/llvm-ar \
cargo check --locked -p dv-decode --target wasm32-unknown-unknown
```
