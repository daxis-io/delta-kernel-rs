# JSON admission audit

This audit is incomplete. The host execution path must remain unconnected until the array,
materialization, lowering and evaluation entries below have source-derived bounds and boundary
tests. Compiling these helpers is not an admission proof or query qualification.

The selected sources and Rust 1.97 allocation implementation are hashed in
`P/evidence/decoder-allocation-source-hashes.json`. Rust source provisioning is recorded separately
in `P/provisioning/rust197-allocation-source-01`. Arrow and object_store source are unchanged.

## Established framing and tape bounds

Whole-source validation runs after each exact, identity-checked capability read. The scanner
compacts scanned bodies in place against the sealed JSON scan schema and preserves record order.
A body retained solely for manifest identity is validated without compaction. The scanner validates UTF-8, escapes and surrogate pairs in omitted fields too. Arrow checks the selected
field types and Kernel interprets the actions. Record size and depth are checked on the source.
Tape and array estimates use the maximum record size reaching Arrow, while the host continues
to reserve the original buffer capacities.

JSON lexical work previously charged one unit per raw byte before reads, and Arrow/DataFusion
execution used the raw byte total in its payload estimate. Before reads, the scanner now prepays
`sum(ceil(source_file_size / 16))` for disjoint successful 16-byte ASCII word probes. Each slow
string iteration charges one unit for the failed or unavailable probe and its bounded scalar
step (at most 12 source bytes for a surrogate pair). It also charges a unit per token, whitespace
byte, digit consumed by the digit loop, and normalized separator written. Moved selected bytes
are charged by copy length. For an unescaped projected object key the lookup allowance is
`1 + 3 * key_bytes`. An escaped key comparison prepays each visited field candidate by one plus
the lesser of the encoded key length and six times the candidate UTF-8 length plus six. A matched
prefix uses at most six source bytes per candidate byte, with up to twelve for the first mismatch
in place of a candidate character of at least one byte. Containers pay for their opening and
closing tokens, including those omitted from the emitted JSON.

The execution estimate retains its structural, file and payload terms, using compacted JSON
bytes for the Arrow and DataFusion payload terms. This changes how much raw input can fit under
a given work ceiling. The numeric work limit and the input, requested-read, response, partial
record and live allocation limits remain the same. Capability identity verification covers the
complete source on both snapshot load and scan reread. Cached scan pulls count compacted bytes.

The sealed producers emit at most one commit-cover JSON leaf and one checkpoint JSON leaf.
The checkpoint producer validates a homogeneous group of parts and selects the scan operator by
format. The commit cover and checkpoint group are disjoint. The host rejects duplicate JSON
classes before reading, and lowering checks every file in each leaf against its full manifest
slice, including descriptor and version. A sidecar scan uses a Parquet checkpoint leaf.

## Replay profiles used by the fixtures

| Profile | WorkUnits | Task state and metadata caps (each) | Input per turn | Raw input and requested reads (each) | Caller pool |
|---|---:|---:|---:|---:|---|
| Kernel `TaskLimits::qualification()` | 1,000,000 | 32 MiB | 1 MiB | 256 MiB | Chosen by the caller. Generic native host cases use 64 MiB. |
| Axon Kernel replay | 4,000,000 | 96 MiB | 8 MiB | 256 MiB | Unbounded DataFusion pool in the replay session |
| Standalone browser-sized native projection fixture | 4,000,000 | 96 MiB | 8 MiB | 256 MiB | 128 MiB `GreedyMemoryPool` |

Axon inherits the raw input and requested-read ceilings from Kernel and creates its replay
session with DataFusion's default runtime. The standalone fixture exercises the same per-task
limits with its own finite pool. The nine-column host fixture exhausts the generic work ceiling
during snapshot load. Its successful replay cases use browser-sized allowances, and the generic
host cases exercise that refusal, cancellation and identity checks with the 64 MiB pool.

## Decoder tape capacity

For a batch size of one, F flattened system-schema fields, B maximum record bytes reaching Arrow, and
D observed nesting depth, `TapeDecoder::new` reserves:

| Owner | Initial elements | Maximum live elements | Element bytes |
|---|---:|---:|---:|
| tape elements | 2 + 2F | B + 1 | 8 |
| string/number offsets | 1 + 2F | B + 1 | sizeof(usize) |
| decoded string/number bytes | 16F | B | 1 |
| decoder stack | 10 | D + 4 | 8 |

The first tape element and offset are sentinels. Each subsequent tape element or offset consumes
at least one record byte. Unicode unescaping cannot increase the byte count. Each enclosing
container retains one state; object keys push Value, Colon, String, and an escape adds one state.
The selected TapeElement and DecoderState enum payloads fit eight bytes on the qualification
targets. TapeDecoder itself holds four Vecs and two usize fields.

Rust 1.97 `RawVec::grow_amortized` requests max(2*old, required, minimum). Thus capacity is bounded
by max(initial, 2*maximum_length, minimum), including bulk-extend jumps. Minimum capacity is 8
for byte elements and 4 for these other element widths. `json_allocation::TapeEnvelope` charges
both old and new backing during possible allocator relocation, includes fixed container storage,
uses checked arithmetic, and refuses before tape construction. This bound is only for the tape.

## Outstanding producer accounting

* `ReaderBuilder::build_decoder`: flattened-fields scratch, boxed decoder tree, struct field
  lookup maps and cloned names for structs reaching the lookup-map threshold.
* `StructArrayDecoder`: field-count times row-count positions, child decoder/result vectors,
  nullable masks, StructArray owners and RecordBatch conversion vectors.
* `MapArrayDecoder` and `ListLikeArrayDecoder`: growing child positions, offsets, child arrays,
  nullable masks and map entry StructArray owners. Child counts must derive from lexical input.
* `StringArrayDecoder`, primitive and boolean decoders: exact requested builder capacities,
  Arrow's 64-byte buffer alignment, buffer owner headers, null builders and returned array owners.
* Error paths: tape serialization and nested field-context strings coexist with decoder state.
* Kernel PM materialization: replace or establish the existing `64 * batch_bytes + 1 MiB`
  envelope using the reached visitor, serde schema/configuration and snapshot allocations.
* Kernel closed producers: establish fixed plan/node/schema and schema-dependent ScanBuilder
  envelopes from their allocation sites; existing guessed constants are not a completed proof.
* DataFusion: lowering, optimizer and physical planning scratch; in-flight aggregate/join/input
  ownership; pre-pull output/page/cumulative admission and reservations in the caller's pool.

`LogInput::load` currently establishes full-history read/input/work limits, exact version/size/EOF
validation and simultaneous whole-log ownership only. It does not create JsonSource or a decoder.
The public storage capability registration is approved, but no public table-opening implementation
is claimed by these helpers.

## Array and formatting implementation update

`json_arrays` now derives the decoder tree, positions, output buffers, flush scratch and formatting
owners for the supported system types. This supersedes the absence of array formulas in the
outstanding list above; integration with evaluation/transfer and final review remain outstanding.

Struct positions are field_count * row_count u32 entries. Map key and value positions coexist;
child positions cannot exceed the number of input bytes in a complete lexically admitted record.
Lists own their growing child positions and Vec<i32> offsets. String builders use Vec-backed
values and offsets; primitive builders use Vec-backed values. Null and Boolean builders use
64-byte aligned MutableBuffer storage. Each buffer ceiling includes possible old/new allocations
and immutable Bytes owner headers. Fixed private decoder layouts are bounded by the sum of their
source-declared fields and alignment padding, using public types' target-specific sizes.
ReaderBuilder flattened_fields constructs recursive Field::fields vectors: at most F inner vectors
and one outer vector, each bounded by F references. Decoder, ReaderBuilder and ArrowError fixed
storage is included. These bounds are intentionally separate from schema ownership transferred
with a page, which the host must retain and charge in full.

Tape::error serializes a subtree before formatting the error. Original decoded string/number
spellings plus at most one separator byte per token fit 2B bytes. The serializer's initial capacity
is 64 bytes. String growth overlap, a formatted message, and its replacement with a field context
coexist with tape and arrays. Field Display calls DataType Display, which allocates nested strings,
a Vec<String> and a joined String for Struct, a formatted field for Map, and a nonstandard child
name for List. Structural checked formulas now include every one of those owners. No Arrow
Display is invoked during preflight. Debug-name length is bounded by quotes plus the maximum
Unicode escape spelling per input byte. Empty metadata is required before this traversal.

The nested preflight test uses a thread-local allocator observer solely as a regression detector:
it verifies zero allocations for both admission at the derived peak and refusal at peak minus one.
The formulas are derived from source before construction, not fitted to observed decoder usage.
The actual Arrow formatter is invoked later only as a length oracle in a separate test.

## Task-local immutable store

`LogInput::load` performs conditional capability reads and complete lexical preflight before
`AdmittedLogStore` converts exact Vec owners to Bytes::from_owner. The selected bytes implementation
allocates Owned<Vec<u8>> (AtomicUsize plus Vec), charged before conversion. The store has no provider
handle and cannot retry a changed object. Immutable manifest identity, path and size stay bound.
Ranges, HEAD, unlisted paths and writes fail. Trace slots contain only manifest indexes/byte counts
and are reserved before use; get requests charge cumulative input/requested bytes before cloning
an immutable Bytes handle. One Once<Ready<Result<Bytes>>> stream is charged per admitted pull.

The get_opts implementation explicitly boxes Ready<Result<GetResult>>, whose target-specific
size is charged in try_new. It does not rely on an unmeasured async_trait capture frame. Metadata
path clones and typed resource-error boxes are included. Millisecond timestamps use chrono's
fallible from_timestamp_millis; SystemTime-to-DateTime's infallible conversion is not used.
Caller source/JsonSource execution futures outside this wrapper remain an evaluation-envelope
obligation, and the host must include simultaneous store/decoder/input state in its reservation.

Native evidence includes a real batch-one JsonSource execution with an empty ordinary registered
store; all bytes therefore came from the injected admitted owners. This is not the final Delta
adapter/native/browser gate. Original full task correctness and query/negative gates remain open.
