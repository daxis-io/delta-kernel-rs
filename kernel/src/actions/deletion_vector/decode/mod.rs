use roaring::{RoaringBitmap, RoaringTreemap};

use super::{
    DeletionVectorDescriptor, DeletionVectorStorageType, PUFFIN_MAGIC, ROARING_BITMAP_NATIVE_MAGIC,
    ROARING_BITMAP_PORTABLE_MAGIC, create_dv_crc32,
};
use crate::utils::require;
use crate::{DeltaError, Error, KernelError};

/// Resource bound that stopped a deletion-vector decode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DvDecodeLimit {
    /// Stored header and frame bytes, or padded inline binary bytes.
    Bytes,
    /// Number of deleted rows.
    Cardinality,
    /// Exclusive file-relative row bound.
    Position,
}

/// Classifies failures from the engine-free deletion-vector APIs.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DvDecodeError {
    /// A caller-supplied resource bound was exceeded.
    #[error("DV {0:?} limit exceeded")]
    LimitExceeded(DvDecodeLimit),
    /// The descriptor or serialized bytes violate the format.
    #[error(transparent)]
    Corrupt(Error),
    /// The storage type, file version, or serialization format is unsupported.
    #[error("{0}")]
    Unsupported(String),
    /// The cooperative check stopped decoding. Carries the caller's original error.
    #[error(transparent)]
    Interrupted(Error),
}

/// Result of decoding caller-supplied deletion-vector bytes.
pub type DvDecodeResult<T> = std::result::Result<T, DvDecodeError>;

impl From<DvDecodeError> for Error {
    fn from(error: DvDecodeError) -> Self {
        match error {
            DvDecodeError::Corrupt(source) | DvDecodeError::Interrupted(source) => source,
            other => KernelError::deletion_vector(other).into(),
        }
    }
}

/// Input and output bounds for decoding one deletion vector. Defaults admit all protocol sizes.
/// Inline decoding allocates the padded payload and a temporary Z85 chunk. Stored decoding
/// borrows both input slices. Budget separately for the resulting sparse bitmap.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct DvDecodeLimits {
    /// Maximum serialized bytes: file header plus frame for stored, padded binary size for inline.
    pub max_bytes: usize,
    /// Maximum number of distinct deleted rows.
    pub max_cardinality: u64,
    /// Exclusive upper bound on a file-relative deleted row index.
    pub max_position: u64,
}

impl DvDecodeLimits {
    /// Sets the serialized byte budget, deleted-row budget, and exclusive row-position bound.
    pub const fn new(max_bytes: usize, max_cardinality: u64, max_position: u64) -> Self {
        Self {
            max_bytes,
            max_cardinality,
            max_position,
        }
    }
}

impl Default for DvDecodeLimits {
    fn default() -> Self {
        Self::new(usize::MAX, u64::MAX, u64::MAX)
    }
}

#[cfg(test)]
mod tests;

fn invalid(message: impl ToString) -> DvDecodeError {
    DvDecodeError::Corrupt(KernelError::deletion_vector(message).into())
}

fn descriptor_bounds(
    d: &DeletionVectorDescriptor,
    limits: &DvDecodeLimits,
) -> DvDecodeResult<(usize, u64)> {
    let size = usize::try_from(d.size_in_bytes).map_err(|_| invalid("negative DV size"))?;
    let count = u64::try_from(d.cardinality).map_err(|_| invalid("negative DV cardinality"))?;
    require!(
        count <= limits.max_cardinality,
        DvDecodeError::LimitExceeded(DvDecodeLimit::Cardinality)
    );
    require!(
        count <= limits.max_position,
        DvDecodeError::LimitExceeded(DvDecodeLimit::Position)
    );
    Ok((size, count))
}

/// Decodes an inline descriptor using the given limits.
pub fn decode_inline_deletion_vector(
    descriptor: &DeletionVectorDescriptor,
    limits: &DvDecodeLimits,
) -> DvDecodeResult<RoaringTreemap> {
    decode_inline_deletion_vector_with_check(descriptor, limits, &mut || Ok(()))
}

/// Checks for cancellation before decoding chunks of Z85 text and portable bitmap containers.
pub fn decode_inline_deletion_vector_with_check(
    descriptor: &DeletionVectorDescriptor,
    limits: &DvDecodeLimits,
    check: &mut dyn FnMut() -> crate::Result<()>,
) -> DvDecodeResult<RoaringTreemap> {
    decode_inline(
        descriptor,
        limits,
        &mut || check().map_err(DvDecodeError::Interrupted),
        false,
    )
}

pub(super) fn decode_inline(
    descriptor: &DeletionVectorDescriptor,
    limits: &DvDecodeLimits,
    check: &mut dyn FnMut() -> DvDecodeResult<()>,
    allow_legacy_tail: bool,
) -> DvDecodeResult<RoaringTreemap> {
    check()?;
    require!(
        descriptor.storage_type == DeletionVectorStorageType::Inline && descriptor.offset.is_none(),
        invalid("expected inline DV without offset")
    );
    let (size, count) = descriptor_bounds(descriptor, limits)?;
    require!(
        size >= 4,
        invalid("Inline deletion vector payload must contain at least 4 bytes")
    );
    let padded = size.next_multiple_of(4);
    require!(
        padded <= limits.max_bytes,
        DvDecodeError::LimitExceeded(DvDecodeLimit::Bytes)
    );
    let text = descriptor.path_or_inline_dv.as_bytes();
    require!(
        text.len() == padded / 4 * 5,
        invalid("inline Z85 length differs from descriptor size")
    );
    let mut payload = Vec::with_capacity(padded);
    for chunk in text.chunks(5 * 8192) {
        check()?;
        let bytes = z85::decode(chunk).map_err(|e| invalid(format!("Invalid inline Z85: {e}")))?;
        // Kernel historically accepted the Rust z85 crate's short final group (e.g. the
        // cdf-table-with-dv fixture). Only read() admits it, and only at the exact log size.
        let chunk_size = chunk.len() / 5 * 4;
        let legacy_tail = allow_legacy_tail
            && payload.len() + chunk_size == padded
            && payload.len() + bytes.len() == size;
        require!(
            bytes.len() == chunk_size || legacy_tail,
            invalid("invalid Z85 group")
        );
        payload.extend_from_slice(&bytes);
    }
    require!(
        payload[size..].iter().all(|&b| b == 0),
        invalid("nonzero inline DV padding")
    );
    let bitmap = portable_payload(&payload[..size])?;
    decode_bitmap(bitmap, count, limits.max_position, check)
}

/// Decodes the file header and the exact frame returned by
/// [`DeletionVectorDescriptor::stored_range`]. Pass the byte at offset zero for Delta, or the
/// four-byte `PFA1` header for Puffin.
pub fn decode_stored_deletion_vector(
    header: &[u8],
    frame: &[u8],
    descriptor: &DeletionVectorDescriptor,
    limits: &DvDecodeLimits,
) -> DvDecodeResult<RoaringTreemap> {
    decode_stored_deletion_vector_with_check(header, frame, descriptor, limits, &mut || Ok(()))
}

/// Checks for cancellation before CRC chunks, buckets, containers, and within long run lists.
pub fn decode_stored_deletion_vector_with_check(
    header: &[u8],
    frame: &[u8],
    descriptor: &DeletionVectorDescriptor,
    limits: &DvDecodeLimits,
    check: &mut dyn FnMut() -> crate::Result<()>,
) -> DvDecodeResult<RoaringTreemap> {
    decode_stored(
        header,
        frame,
        descriptor,
        limits,
        &mut || check().map_err(DvDecodeError::Interrupted),
        &descriptor.path_or_inline_dv,
    )
}

pub(super) fn decode_stored(
    header: &[u8],
    frame: &[u8],
    descriptor: &DeletionVectorDescriptor,
    limits: &DvDecodeLimits,
    check: &mut dyn FnMut() -> DvDecodeResult<()>,
    path: &str,
) -> DvDecodeResult<RoaringTreemap> {
    check()?;
    require!(
        descriptor.storage_type != DeletionVectorStorageType::Inline,
        invalid("expected stored DV")
    );
    if header == PUFFIN_MAGIC {
        require!(
            descriptor
                .offset
                .is_some_and(|n| n >= PUFFIN_MAGIC.len() as i32),
            invalid(format!(
                "Puffin deletion vector requires an explicit offset >= {} for {path}",
                PUFFIN_MAGIC.len()
            ))
        );
    } else {
        let [version] = header else {
            return Err(invalid(format!("Invalid DV header for {path}")));
        };
        require!(
            *version == 1,
            DvDecodeError::Unsupported(format!("Invalid version {version} for {path}"))
        );
        require!(
            descriptor.offset.unwrap_or(1) >= 1,
            invalid("DV offset overlaps the version header")
        );
    }
    let (size, count) = descriptor_bounds(descriptor, limits)?;
    let frame_budget = limits.max_bytes.saturating_sub(header.len());
    require!(
        size + 8 <= frame_budget && frame.len() <= frame_budget,
        DvDecodeError::LimitExceeded(DvDecodeLimit::Bytes)
    );
    let (length, rest) = frame
        .split_first_chunk::<4>()
        .ok_or_else(|| invalid("missing DV size"))?;
    let length = u32::from_be_bytes(*length);
    require!(
        length as usize == size,
        DvDecodeError::Corrupt(Error::Delta(DeltaError::deletion_vector_size_mismatch(
            Some(Box::new(KernelError::deletion_vector(format!(
                "DV size mismatch for {path}. Log indicates {size}, file says: {length}"
            ))))
        )))
    );
    require!(
        frame.len() == size + 8,
        invalid("DV frame length differs from descriptor")
    );
    let (payload, crc) = rest
        .split_last_chunk::<4>()
        .ok_or_else(|| invalid("missing DV checksum"))?;
    let bitmap = portable_payload(payload)?;
    let crc32 = create_dv_crc32();
    let mut digest = crc32.digest();
    for chunk in payload.chunks(64 * 1024) {
        check()?;
        digest.update(chunk);
    }
    let expected = digest.finalize();
    let actual = u32::from_be_bytes(*crc);
    require!(
        expected == actual,
        DvDecodeError::Corrupt(Error::Delta(DeltaError::deletion_vector_checksum_mismatch(
            Some(Box::new(KernelError::deletion_vector(format!(
                "CRC32 checksum mismatch for {path}. Got: {actual}, expected: {expected}"
            ))))
        )))
    );
    decode_bitmap(bitmap, count, limits.max_position, check)
}

fn portable_payload(payload: &[u8]) -> DvDecodeResult<&[u8]> {
    let (magic, bitmap) = payload
        .split_first_chunk::<4>()
        .ok_or_else(|| invalid("missing DV magic"))?;
    match u32::from_le_bytes(*magic) {
        ROARING_BITMAP_PORTABLE_MAGIC => Ok(bitmap),
        ROARING_BITMAP_NATIVE_MAGIC => Err(DvDecodeError::Unsupported(
            "Native serialization is not supported for deletion vectors".into(),
        )),
        magic => Err(invalid(format!("Invalid magic {magic}"))),
    }
}

// All lengths here are bounded by the available slice before allocating or iterating.
fn take<'a>(input: &mut &'a [u8], n: usize) -> DvDecodeResult<&'a [u8]> {
    let (head, tail) = input
        .split_at_checked(n)
        .ok_or_else(|| invalid("truncated portable DV bitmap"))?;
    *input = tail;
    Ok(head)
}

fn word<const N: usize>(input: &mut &[u8]) -> DvDecodeResult<[u8; N]> {
    let (head, tail) = input
        .split_first_chunk()
        .ok_or_else(|| invalid("truncated portable DV bitmap"))?;
    *input = tail;
    Ok(*head)
}

fn decode_bitmap(
    mut data: &[u8],
    mut remaining: u64,
    max_position: u64,
    check: &mut dyn FnMut() -> DvDecodeResult<()>,
) -> DvDecodeResult<RoaringTreemap> {
    let count = u64::from_le_bytes(word(&mut data)?);
    require!(
        count <= data.len() as u64 / 12,
        invalid("DV bucket count exceeds payload")
    );
    let mut buckets = Vec::new();
    let mut previous = None;
    for _ in 0..count {
        check()?;
        let high = u32::from_le_bytes(word(&mut data)?);
        require!(
            high <= i32::MAX as u32 && previous.is_none_or(|p| p < high),
            invalid("invalid or unordered DV bucket key")
        );
        previous = Some(high);
        let bitmap = decode_bucket(&mut data, high, &mut remaining, max_position, check)?;
        if !bitmap.is_empty() {
            buckets.push((high, bitmap));
        }
    }
    require!(data.is_empty(), invalid("trailing bytes in DV bitmap"));
    require!(
        remaining == 0,
        invalid("DV cardinality differs from descriptor")
    );
    Ok(RoaringTreemap::from_bitmaps(buckets))
}

fn decode_bucket(
    input: &mut &[u8],
    high: u32,
    remaining: &mut u64,
    max_position: u64,
    check: &mut dyn FnMut() -> DvDecodeResult<()>,
) -> DvDecodeResult<RoaringBitmap> {
    let start = input.len();
    let cookie = u32::from_le_bytes(word(input)?);
    let (count, runs) = if cookie == 12346 {
        let count = u32::from_le_bytes(word(input)?) as usize;
        require!(count <= 65536, invalid("too many DV containers"));
        (count, None)
    } else if cookie as u16 == 12347 {
        let count = (cookie >> 16) as usize + 1;
        let flags = take(input, count.div_ceil(8))?;
        require!(
            count.is_multiple_of(8) || flags[flags.len() - 1] >> (count % 8) == 0,
            invalid("invalid run flag padding")
        );
        (count, Some(flags))
    } else {
        return Err(invalid("unknown portable bitmap cookie"));
    };
    let headers = take(input, count * 4)?;
    let mut offsets = if runs.is_none() || count >= 4 {
        take(input, count * 4)?
    } else {
        &[]
    };
    let mut bitmap = RoaringBitmap::new();
    let mut previous = None;
    for (i, &[k0, k1, c0, c1]) in headers.as_chunks::<4>().0.iter().enumerate() {
        check()?;
        let key = u16::from_le_bytes([k0, k1]);
        require!(
            previous.is_none_or(|p| p < key),
            invalid("unordered DV container key")
        );
        previous = Some(key);
        let cardinality = u32::from(u16::from_le_bytes([c0, c1])) + 1;
        *remaining = remaining
            .checked_sub(u64::from(cardinality))
            .ok_or_else(|| invalid("DV exceeds descriptor cardinality"))?;
        if !offsets.is_empty() {
            let offset = u32::from_le_bytes(word(&mut offsets)?) as usize;
            require!(
                offset == start - input.len(),
                invalid("incorrect DV container offset")
            );
        }
        let base = u32::from(key) << 16;
        let limit = max_position.saturating_sub((u64::from(high) << 32) | u64::from(base));
        let in_bounds = |low: u16| -> DvDecodeResult<()> {
            require!(
                u64::from(low) < limit,
                DvDecodeError::LimitExceeded(DvDecodeLimit::Position)
            );
            Ok(())
        };
        if runs.is_some_and(|flags| flags[i / 8] & (1 << (i % 8)) != 0) {
            let n = usize::from(u16::from_le_bytes(word(input)?));
            let records = take(input, n * 4)?;
            let mut last = None;
            let mut left = cardinality;
            for (j, &[s0, s1, l0, l1]) in records.as_chunks::<4>().0.iter().enumerate() {
                if j.is_multiple_of(1024) {
                    check()?;
                }
                let first = u16::from_le_bytes([s0, s1]);
                let len_minus_one = u16::from_le_bytes([l0, l1]);
                let last_row = first
                    .checked_add(len_minus_one)
                    .ok_or_else(|| invalid("DV run overflows container"))?;
                require!(
                    last.is_none_or(|p| p < first),
                    invalid("overlapping or unordered DV runs")
                );
                left = left
                    .checked_sub(u32::from(len_minus_one) + 1)
                    .ok_or_else(|| invalid("DV run exceeds container cardinality"))?;
                in_bounds(last_row)?;
                bitmap.insert_range((base | u32::from(first))..=(base | u32::from(last_row)));
                last = Some(last_row);
            }
            require!(left == 0, invalid("incorrect DV run cardinality"));
        } else if cardinality <= 4096 {
            let raw = take(input, cardinality as usize * 2)?;
            for &bytes in raw.as_chunks::<2>().0 {
                let low = u16::from_le_bytes(bytes);
                in_bounds(low)?;
                bitmap
                    .try_push(base | u32::from(low))
                    .map_err(|_| invalid("unordered or duplicate DV array value"))?;
            }
        } else {
            let raw = take(input, 8192)?;
            let actual: u32 = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| u64::from_le_bytes(b).count_ones())
                .sum();
            require!(
                actual == cardinality,
                invalid("incorrect DV bitmap cardinality")
            );
            let container = RoaringBitmap::from_lsb0_bytes(base, raw);
            // A bitmap container declares at least 4097 bits; popcount was verified above.
            in_bounds(
                container
                    .max()
                    .ok_or_else(|| invalid("empty DV bitmap container"))? as u16,
            )?;
            bitmap |= &container;
        }
    }
    Ok(bitmap)
}
