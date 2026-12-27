//! Validate original JSON and compact the selected fields in the owned input buffer.

use delta_kernel::schema::{DataType, StructType};
use delta_kernel::tasks::{OperationFailure, Resource, ResourceExhausted, TaskLimits};

/// Lexical observations. The tape bounds describe the bytes emitted to Arrow.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JsonFraming {
    pub records: usize,
    /// Validated records reduced to an empty JSON object by projection.
    /// In the combined LogInput this counts commit records only.
    pub empty_objects: usize,
    pub tokens: usize,
    pub max_record_bytes: usize,
    pub max_depth: usize,
}

type Charge<'a> = &'a dyn Fn(usize) -> Result<(), OperationFailure>;

// One work unit covers inspecting an ASCII word. Slow-path bytes, tokens, and
// retained-byte copies are charged separately.
pub(crate) const fn word_work(bytes: usize) -> usize {
    bytes.div_ceil(size_of::<u128>())
}

/// The caller prepays word_work for the original input and retains its full
/// capacity. Projection keeps the order and count of top-level records.
pub(crate) fn project(
    bytes: &mut Vec<u8>,
    schema: Option<&StructType>,
    limits: TaskLimits,
    charge: Charge<'_>,
) -> Result<JsonFraming, OperationFailure> {
    check(Resource::InputBytes, bytes.len(), limits)?;
    let (framing, written) = parse(
        bytes,
        schema.map_or(Keep::Skip, |s| Keep::Object(s, true)),
        limits,
        charge,
    )?;
    if schema.is_some() {
        bytes.truncate(written);
    }
    Ok(framing)
}

#[cfg(test)]
pub(crate) fn preflight(bytes: &[u8], limits: TaskLimits) -> Result<JsonFraming, OperationFailure> {
    let mut bytes = bytes.to_vec();
    let accounting = delta_kernel::tasks::TaskAccounting::new(limits);
    let charge = |work| Ok(accounting.charge(Resource::WorkUnits, work)?);
    charge(word_work(bytes.len()))?;
    project(&mut bytes, None, limits, &charge)
}

fn parse(
    bytes: &mut [u8],
    keep: Keep<'_>,
    limits: TaskLimits,
    charge: Charge<'_>,
) -> Result<(JsonFraming, usize), OperationFailure> {
    let mut parser = Parser {
        bytes,
        pos: 0,
        written: 0,
        limits,
        charge,
        framing: JsonFraming::default(),
    };
    parser.space()?;
    while parser.pos < parser.bytes.len() {
        let start = parser.pos;
        let output_start = parser.written;
        if parser.peek() != Some(b'{') {
            return Err(OperationFailure::malformed_response());
        }
        parser.value(0, keep)?;
        parser.framing.records += 1;
        check(Resource::Records, parser.framing.records, limits)?;
        check(Resource::PartialJsonBytes, parser.pos - start, limits)?;
        let decoder_bytes = match keep {
            Keep::Skip => parser.pos - start,
            _ => parser.written - output_start,
        };
        if matches!(keep, Keep::Object(..)) && decoder_bytes == 2 {
            // A projected object has both braces, so two bytes means
            // exactly {}. This counter cannot exceed records just charged.
            parser.framing.empty_objects += 1;
        }
        parser.framing.max_record_bytes = parser.framing.max_record_bytes.max(decoder_bytes);
        let end = parser.pos;
        parser.space()?;
        if matches!(keep, Keep::Object(..)) && parser.pos > end {
            // There is room for a separator without extending the source buffer.
            (parser.charge)(1)?;
            parser.bytes[parser.written] = b'\n';
            parser.written += 1;
        }
    }
    Ok((parser.framing, parser.written))
}

#[derive(Clone, Copy)]
enum Keep<'a> {
    Skip,
    All,
    Object(&'a StructType, bool),
}

struct Parser<'a> {
    bytes: &'a mut [u8],
    pos: usize,
    written: usize,
    limits: TaskLimits,
    charge: Charge<'a>,
    framing: JsonFraming,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn space(&mut self) -> Result<(), OperationFailure> {
        while self
            .peek()
            .is_some_and(|b| matches!(b, b' ' | b'\r' | b'\n' | b'\t'))
        {
            (self.charge)(1)?;
            self.pos += 1;
        }
        Ok(())
    }

    fn take(&mut self, byte: u8) -> Result<(), OperationFailure> {
        if self.peek() != Some(byte) {
            return Err(OperationFailure::malformed_response());
        }
        self.pos += 1;
        Ok(())
    }

    fn token(&mut self) -> Result<(), OperationFailure> {
        (self.charge)(1)?;
        self.framing.tokens += 1;
        Ok(())
    }

    fn emit(&mut self, start: usize, end: usize) -> Result<(), OperationFailure> {
        if self.written != start {
            (self.charge)(end - start)?;
            self.bytes.copy_within(start..end, self.written);
        }
        self.written += end - start;
        Ok(())
    }

    fn value(&mut self, depth: usize, keep: Keep<'_>) -> Result<(), OperationFailure> {
        self.token()?;
        let start = self.pos;
        match self.peek() {
            Some(b'{') | Some(b'[') => {
                let object = self.peek() == Some(b'{');
                let depth = depth + 1;
                let limit = self
                    .limits
                    .limit(Resource::SchemaDepth)
                    .min(TaskLimits::qualification().limit(Resource::SchemaDepth));
                if depth > limit {
                    return Err(ResourceExhausted {
                        resource: Resource::SchemaDepth,
                        limit,
                        observed: depth,
                    }
                    .into());
                }
                self.framing.max_depth = self.framing.max_depth.max(depth);
                let projection = match (object, keep) {
                    (true, Keep::Object(schema, root)) => Some((schema, root)),
                    _ => None,
                };
                self.container(depth, object, projection)?;
                if projection.is_some() {
                    return Ok(());
                }
            }
            Some(b'"') => {
                self.string()?;
            }
            Some(b't') => self.literal(b"true")?,
            Some(b'f') => self.literal(b"false")?,
            Some(b'n') => self.literal(b"null")?,
            Some(b'-' | b'0'..=b'9') => self.number()?,
            _ => return Err(OperationFailure::malformed_response()),
        }
        if !matches!(keep, Keep::Skip) {
            self.emit(start, self.pos)?;
        }
        Ok(())
    }

    fn container(
        &mut self,
        depth: usize,
        object: bool,
        projection: Option<(&StructType, bool)>,
    ) -> Result<(), OperationFailure> {
        let open = self.pos;
        self.pos += 1;
        if projection.is_some() {
            self.emit(open, self.pos)?;
        }
        let close = if object { b'}' } else { b']' };
        self.space()?;
        let mut separator = None;
        let mut emitted = false;
        if self.peek() != Some(close) {
            loop {
                let mut keep = Keep::Skip;
                if object {
                    self.token()?;
                    let key = self.pos;
                    let escaped = self.string()?;
                    let end = self.pos;
                    self.space()?;
                    self.take(b':')?;
                    if let Some((schema, root)) = projection {
                        let name = &self.bytes[key + 1..end - 1];
                        let field = if escaped {
                            let mut found = None;
                            for field in schema.fields() {
                                // Each matched character costs at most six encoded bytes per
                                // UTF-8 byte. A mismatch can consume a 12-byte surrogate pair
                                // in place of the candidate's next (at least one-byte) character.
                                (self.charge)(1 + name.len().min((field.name().len() + 1) * 6))?;
                                if escaped_key_eq(name, field.name())? {
                                    found = Some(field);
                                    break;
                                }
                            }
                            found
                        } else {
                            (self.charge)(1 + name.len() * 3)?;
                            let name = std::str::from_utf8(name)
                                .map_err(|_| OperationFailure::malformed_response())?;
                            schema.field(name)
                        };
                        if let Some(field) = field.filter(|f| !root || f.name() != "version") {
                            if emitted {
                                let comma =
                                    separator.ok_or_else(OperationFailure::malformed_response)?;
                                self.emit(comma, comma + 1)?;
                            }
                            self.emit(key, self.pos)?;
                            emitted = true;
                            keep = match field.data_type() {
                                DataType::Struct(child) => Keep::Object(child, false),
                                _ => Keep::All,
                            };
                        }
                    }
                    self.space()?;
                }
                self.value(depth, keep)?;
                self.space()?;
                if self.peek() == Some(close) {
                    break;
                }
                separator = Some(self.pos);
                self.take(b',')?;
                self.space()?;
            }
        }
        self.token()?;
        let end = self.pos;
        self.take(close)?;
        if projection.is_some() {
            self.emit(end, self.pos)?;
        }
        Ok(())
    }

    fn string(&mut self) -> Result<bool, OperationFailure> {
        self.take(b'"')?;
        let mut escaped = false;
        loop {
            if let Some(word) = self.bytes[self.pos..].first_chunk() {
                if plain_ascii(u128::from_ne_bytes(*word)) {
                    self.pos += size_of::<u128>();
                    continue;
                }
            }
            (self.charge)(1)?;
            match self.peek() {
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(escaped);
                }
                Some(b'\\') => {
                    escaped = true;
                    (_, self.pos) = escape(self.bytes, self.pos)?;
                }
                Some(0..=31) | None => return Err(OperationFailure::malformed_response()),
                Some(32..=127) => self.pos += 1,
                Some(_) => {
                    (_, self.pos) = utf8_char(self.bytes, self.pos)?;
                }
            }
        }
    }

    fn literal(&mut self, value: &[u8]) -> Result<(), OperationFailure> {
        for &byte in value {
            self.take(byte)?;
        }
        Ok(())
    }

    fn digits(&mut self) -> Result<(), OperationFailure> {
        let start = self.pos;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            (self.charge)(1)?;
            self.pos += 1;
        }
        if start == self.pos {
            return Err(OperationFailure::malformed_response());
        }
        Ok(())
    }

    fn number(&mut self) -> Result<(), OperationFailure> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        if self.peek() == Some(b'0') {
            self.pos += 1;
        } else {
            self.digits()?;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            self.digits()?;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            self.digits()?;
        }
        Ok(())
    }
}

// Set the high bit of each ASCII lane before subtracting, so carries cannot
// cross bytes. The zero-byte check only needs to detect whether any lane hit.
fn plain_ascii(word: u128) -> bool {
    const HIGH: u128 = u128::from_ne_bytes([0x80; 16]);
    const ONE: u128 = u128::from_ne_bytes([1; 16]);
    let has_byte = |byte| {
        let lanes = word ^ u128::from_ne_bytes([byte; 16]);
        lanes.wrapping_sub(ONE) & !lanes & HIGH != 0
    };
    word & HIGH == 0
        && ((word | HIGH) - u128::from_ne_bytes([0x20; 16])) & HIGH == HIGH
        && !has_byte(b'"')
        && !has_byte(b'\\')
}

fn utf8_char(bytes: &[u8], pos: usize) -> Result<(char, usize), OperationFailure> {
    let malformed = OperationFailure::malformed_response;
    let width = match bytes.get(pos) {
        Some(0..=127) => 1,
        Some(0xc2..=0xdf) => 2,
        Some(0xe0..=0xef) => 3,
        Some(0xf0..=0xf4) => 4,
        _ => return Err(malformed()),
    };
    let end = pos + width;
    let text =
        std::str::from_utf8(bytes.get(pos..end).ok_or_else(malformed)?).map_err(|_| malformed())?;
    Ok((text.chars().next().ok_or_else(malformed)?, end))
}

fn escape(bytes: &[u8], slash: usize) -> Result<(char, usize), OperationFailure> {
    let malformed = OperationFailure::malformed_response;
    let end = slash + 2;
    let value = match bytes.get(slash + 1) {
        Some(b'"') => '"',
        Some(b'\\') => '\\',
        Some(b'/') => '/',
        Some(b'b') => '\u{0008}',
        Some(b'f') => '\u{000c}',
        Some(b'n') => '\n',
        Some(b'r') => '\r',
        Some(b't') => '\t',
        Some(b'u') => {
            let first = hex_quad(bytes, end)?;
            let (scalar, end) = if (0xd800..=0xdbff).contains(&first) {
                if bytes.get(end + 4..end + 6) != Some(b"\\u") {
                    return Err(malformed());
                }
                let second = hex_quad(bytes, end + 6)?;
                if !(0xdc00..=0xdfff).contains(&second) {
                    return Err(malformed());
                }
                (
                    0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00),
                    end + 10,
                )
            } else {
                (first, end + 4)
            };
            return Ok((char::from_u32(scalar).ok_or_else(malformed)?, end));
        }
        _ => return Err(malformed()),
    };
    Ok((value, end))
}

fn hex_quad(bytes: &[u8], pos: usize) -> Result<u32, OperationFailure> {
    bytes
        .get(pos..pos + 4)
        .and_then(|digits| {
            digits
                .iter()
                .try_fold(0, |n, &b| Some(n * 16 + char::from(b).to_digit(16)?))
        })
        .ok_or_else(OperationFailure::malformed_response)
}

fn escaped_key_eq(bytes: &[u8], name: &str) -> Result<bool, OperationFailure> {
    let mut pos = 0;
    for c in name.chars() {
        let value;
        (value, pos) = match bytes.get(pos) {
            Some(b'\\') => escape(bytes, pos)?,
            Some(_) => utf8_char(bytes, pos)?,
            None => return Ok(false),
        };
        if value != c {
            return Ok(false);
        }
    }
    Ok(pos == bytes.len())
}

fn check(resource: Resource, observed: usize, limits: TaskLimits) -> Result<(), OperationFailure> {
    let limit = limits.limit(resource);
    if observed > limit {
        return Err(ResourceExhausted {
            resource,
            limit,
            observed,
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use delta_kernel::schema::StructField;
    use delta_kernel::tasks::{FailureKind, TaskAccounting};

    use super::*;

    #[test]
    fn unknown_fields_and_multiple_documents_consume_budget() {
        let input = br#"{"unknown":[1,true,null,{"nested":"\\\""}]} {}"#;
        let result = preflight(input, TaskLimits::qualification()).unwrap();
        assert_eq!(result.records, 2);
        assert_eq!(result.max_depth, 3);
        assert!(result.tokens > 10);
        let failure = preflight(
            input,
            TaskLimits::qualification().with_limit(Resource::SchemaDepth, 2),
        )
        .unwrap_err();
        assert!(matches!(failure.kind(), FailureKind::ResourceExhausted(e)
            if e.resource == Resource::SchemaDepth));
    }

    #[test]
    fn rejects_incomplete_or_malformed_framing() {
        for input in [
            "[]",
            "{",
            "{]",
            "{\"x\":01}",
            "{\"x\":1.}",
            "{\"x\":tru}",
            "{\"x\":\"\\q\"}",
            "{\"x\":[1,]}",
            "{} trailing",
        ] {
            assert!(
                preflight(input.as_bytes(), TaskLimits::qualification()).is_err(),
                "{input}"
            );
        }
    }
    fn projection_schema() -> StructType {
        let add = StructType::try_new([StructField::nullable("path", DataType::STRING)]).unwrap();
        StructType::try_new([StructField::nullable("add", add)]).unwrap()
    }

    #[test]
    fn projects_nested_fields_and_escaped_keys_without_changing_record_order() {
        let input = br#"{"commitInfo":{"userMetadata":"hello \uD834\uDD1E"}}
            { "unknown": 1, "\u0061dd": {"unprojected": false, "pa\u0074h": "f", "path":"g"}, "version":0}
            {"add":false}"#;
        let mut bytes = input.to_vec();
        let framing = project(
            &mut bytes,
            Some(&projection_schema()),
            TaskLimits::qualification(),
            &|_| Ok(()),
        )
        .unwrap();
        let action = br#"{"\u0061dd":{"pa\u0074h":"f","path":"g"}}"#;
        let expected = [b"{}\n".as_slice(), action, b"\n", br#"{"add":false}"#].concat();
        assert_eq!(bytes, expected);
        assert_eq!(bytes.capacity(), input.len());
        assert_eq!(framing.records, 3);
        assert_eq!(framing.empty_objects, 1);
        assert_eq!(framing.max_record_bytes, action.len());
    }

    #[test]
    fn rejects_corruption_inside_discarded_fields_after_ascii_word_runs() {
        for malformed in [
            b"\\uD800".as_slice(),
            b"\\uDC00",
            b"\\uD800\\u0020",
            b"\\q",
            b"\x01",
            b"\xf0\x80\x80\x80",
        ] {
            for padding in 16..32 {
                let mut bytes = br#"{"ignored":""#.to_vec();
                bytes.extend(std::iter::repeat_n(b'x', padding));
                bytes.extend_from_slice(malformed);
                bytes.extend_from_slice(br#""}"#);
                let result = project(
                    &mut bytes,
                    Some(&projection_schema()),
                    TaskLimits::qualification(),
                    &|_| Ok(()),
                );
                assert_eq!(result.unwrap_err().kind(), FailureKind::MalformedResponse);
            }
        }
    }

    #[test]
    fn projected_record_still_consumes_raw_size_and_lexical_work() {
        let input = format!("{{\"ignored\":\"{}\"}}", "x".repeat(4096)).into_bytes();
        let schema = projection_schema();
        let run = |limits| {
            let accounting = delta_kernel::tasks::TaskAccounting::new(limits);
            accounting.charge(Resource::WorkUnits, word_work(input.len()))?;
            let mut bytes = input.clone();
            project(&mut bytes, Some(&schema), limits, &|units| {
                Ok(accounting.charge(Resource::WorkUnits, units)?)
            })?;
            assert_eq!(bytes, b"{}");
            Ok::<_, OperationFailure>(accounting.usage(Resource::WorkUnits).consumed())
        };
        let limits =
            TaskLimits::qualification().with_limit(Resource::PartialJsonBytes, input.len());
        let work = run(limits).unwrap();
        assert!(work > word_work(input.len()));
        for (resource, cap) in [
            (Resource::PartialJsonBytes, input.len()),
            (Resource::InputBytes, input.len()),
            (Resource::WorkUnits, work),
        ] {
            run(limits.with_limit(resource, cap)).unwrap();
            let error = run(limits.with_limit(resource, cap - 1)).unwrap_err();
            assert!(matches!(error.kind(), FailureKind::ResourceExhausted(e) if
                e.resource == resource && e.limit == cap - 1 && e.observed == cap));
        }
    }
    fn check_projection_work(
        source: &[u8],
        schema: &StructType,
        output: &[u8],
        tokens: usize,
        scanner_work: usize,
    ) {
        let work = word_work(source.len()) + scanner_work;
        for limit in [work - 1, work] {
            let limits = TaskLimits::qualification().with_limit(Resource::WorkUnits, limit);
            let accounting = TaskAccounting::new(limits);
            let charge = |units| Ok(accounting.charge(Resource::WorkUnits, units)?);
            charge(word_work(source.len())).unwrap();
            let mut bytes = source.to_vec();
            let result = project(&mut bytes, Some(schema), limits, &charge);
            if limit == work {
                assert_eq!(result.unwrap().tokens, tokens);
                assert_eq!(bytes, output);
                assert_eq!(accounting.usage(Resource::WorkUnits).consumed(), work);
            } else {
                assert!(
                    matches!(result.unwrap_err().kind(), FailureKind::ResourceExhausted(e)
                    if e.resource == Resource::WorkUnits && e.observed == work)
                );
            }
        }
    }

    #[test]
    fn projection_work_prepays_ascii_words_and_charges_the_normalized_separator() {
        let source = format!("{{\"ignored\":\"{}\"}}\r\n{{}}", "x".repeat(4096));
        // Four tokens in the first object and two in the second, nine scalar string
        // steps, a 22-unit key lookup, three moved bytes, two whitespace reads, one write.
        check_projection_work(
            source.as_bytes(),
            &projection_schema(),
            b"{}\n{}",
            6,
            6 + 9 + 22 + 3 + 2 + 1,
        );
    }

    #[test]
    fn projection_work_prepays_escaped_key_hits_and_full_prefix_mismatches() {
        let schema = StructType::try_new([
            StructField::nullable("ada", DataType::STRING),
            StructField::nullable("add", DataType::STRING),
        ])
        .unwrap();
        let hit = br#"{"\u0061dd":null}"#;
        // Four tokens, four scalar string steps, and two lookups of eight bytes plus dispatch.
        check_projection_work(hit, &schema, hit, 4, 4 + 4 + 2 * 9);
        let miss = br#"{"\u0061\u0064\uD834\uDD1E":null}"#;
        // Both candidates compare a two-character prefix then decode the 12-byte mismatch.
        check_projection_work(miss, &schema, b"{}", 4, 4 + 4 + 2 * 25 + 1);
    }

    #[test]
    fn projection_work_counts_all_tokens_at_depth_even_when_nothing_is_selected() {
        let depth = TaskLimits::qualification().limit(Resource::SchemaDepth) - 1;
        let entries = 256;
        let source = format!(
            "{{\"ignored\":{}{}0{}}}",
            "[".repeat(depth),
            "0,".repeat(entries - 1),
            "]".repeat(depth)
        );
        let tokens = 3 + 2 * depth + entries;
        // Eight scalar key steps, a 22-unit lookup and one moved closing brace.
        check_projection_work(
            source.as_bytes(),
            &projection_schema(),
            b"{}",
            tokens,
            tokens + 8 + 22 + 1,
        );
    }
}
