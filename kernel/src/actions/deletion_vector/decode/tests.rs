use std::collections::BTreeSet;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rstest::rstest;

use super::*;

fn inline(payload: &[u8], cardinality: u64) -> DeletionVectorDescriptor {
    let mut padded = payload.to_vec();
    padded.resize(payload.len().next_multiple_of(4), 0);
    DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::Inline,
        z85::encode(padded),
        None,
        payload.len() as i32,
        cardinality as i64,
    )
    .unwrap()
}

fn payload(bitmap: &RoaringTreemap) -> Vec<u8> {
    let mut bytes = ROARING_BITMAP_PORTABLE_MAGIC.to_le_bytes().to_vec();
    bitmap.serialize_into(&mut bytes).unwrap();
    bytes
}

#[test]
fn mixed_portable_containers_and_high_buckets() {
    // GIVEN: Every ordering of array, bitmap and run containers on either side of the
    // four-container offset threshold, with the last container in the last legal bucket.
    for count in 1..=4 {
        for mut layout in 0..3usize.pow(count) {
            let mut bucket = RoaringBitmap::new();
            for i in 0..count {
                let base = (65536 - count + i) << 16;
                match layout % 3 {
                    0 => bucket.extend([base, base + 65535]),
                    1 => bucket.extend((0..65536).step_by(2).map(|n| base + n)),
                    _ => {
                        bucket.insert_range(base..=base + 65535);
                    }
                }
                layout /= 3;
            }
            let expected = RoaringTreemap::from_bitmaps([
                (0, [7].into_iter().collect()),
                (i32::MAX as u32, bucket),
            ]);
            // WHEN: The independent roaring writer serializes the mixed bitmap.
            let desc = inline(&payload(&expected), expected.len());
            // THEN: The decoder recovers every bit across both buckets.
            assert_eq!(
                decode_inline_deletion_vector(&desc, &DvDecodeLimits::default()).unwrap(),
                expected
            );
        }
    }
}

#[test]
fn randomized_writer_round_trips_match_protocol_and_set_oracle() {
    let mut rng = StdRng::seed_from_u64(1907);
    for size in 0..128 {
        // GIVEN: Unsorted, repeated positions in sparse high buckets and a dense low bucket.
        let positions: Vec<u64> = (0..size)
            .map(|_| match rng.random_range(0..3) {
                0 => rng.random_range(0..8),
                1 => rng.random_range(0..=i64::MAX as u64),
                _ => rng.random_range(0..65536),
            })
            .collect();
        let mut expected: BTreeSet<_> = positions.iter().copied().collect();
        // WHEN: The inline writer encodes the set.
        let desc = DeletionVectorDescriptor::inline_from_positions(positions).unwrap();
        // THEN: Both strict and independent portable readers recover the same positions.
        assert_eq!(desc.cardinality as usize, expected.len());
        let bytes = z85::decode(&desc.path_or_inline_dv).unwrap();
        let size = desc.size_in_bytes as usize;
        assert_eq!(bytes.len(), size.next_multiple_of(4));
        assert!(bytes[size..].iter().all(|&b| b == 0));
        assert_eq!(bytes[..4], ROARING_BITMAP_PORTABLE_MAGIC.to_le_bytes());
        let independent = RoaringTreemap::deserialize_from(&bytes[4..size]).unwrap();
        assert!(independent.iter().eq(expected.iter().copied()));
        assert_eq!(
            decode_inline_deletion_vector(&desc, &DvDecodeLimits::default()).unwrap(),
            independent
        );
        // WHEN: An independent producer adds a random contiguous interval in a fresh bucket.
        let high = 1u64 << 62;
        let first = high + rng.random_range(0..60000);
        let last = first + rng.random_range(16..1000);
        let mut with_run = independent;
        with_run.insert_range(first..=last);
        assert!(
            with_run
                .bitmaps()
                .any(|(_, b)| b.statistics().n_run_containers > 0)
        );
        let desc = inline(&payload(&with_run), with_run.len());
        // THEN: Every position in the run and the original random set survives decoding.
        let decoded = decode_inline_deletion_vector(&desc, &DvDecodeLimits::default()).unwrap();
        expected.extend(first..=last);
        assert!(decoded.iter().eq(expected));
    }
    assert!(DeletionVectorDescriptor::inline_from_positions([1 << 63]).is_err());
}

// Byte offsets are relative to magic || bucket count || bucket key || 32-bit bitmap.
#[rstest]
#[case(4, 255, "bucket count")]
#[case(15, 128, "bucket key")]
#[case(16, 0, "cookie")]
#[case(22, 2, "too many")]
#[case(28, 0, "offset")]
#[case(34, 1, "array value")]
fn malformed_array(#[case] index: usize, #[case] value: u8, #[case] reason: &str) {
    let mut bytes = payload(&[1, 2].into_iter().collect());
    bytes[index] = value;
    let err =
        decode_inline_deletion_vector(&inline(&bytes, 2), &DvDecodeLimits::default()).unwrap_err();
    assert!(err.to_string().contains(reason), "{err}");
}

#[test]
fn duplicate_bucket_and_container_keys() {
    let mut bytes = payload(&[0, 1 << 32].into_iter().collect());
    bytes[34..38].fill(0); // second high key
    assert!(
        decode_inline_deletion_vector(&inline(&bytes, 2), &DvDecodeLimits::default())
            .unwrap_err()
            .to_string()
            .contains("bucket key")
    );
    let mut bytes = payload(&[0, 1 << 16].into_iter().collect());
    bytes[28..30].fill(0); // second container key
    assert!(
        decode_inline_deletion_vector(&inline(&bytes, 2), &DvDecodeLimits::default())
            .unwrap_err()
            .to_string()
            .contains("container key")
    );
}

#[rstest]
#[case(20, 129, "padding")]
#[case(23, 5, "run exceeds")]
#[case(25, 0, "run cardinality")]
#[case(30, 255, "overflows")]
fn malformed_run(#[case] index: usize, #[case] value: u8, #[case] reason: &str) {
    let mut b = RoaringBitmap::new();
    b.insert_range(65526..=65535);
    let mut bytes = payload(&RoaringTreemap::from_bitmaps([(0, b)]));
    bytes[index] = value;
    let err =
        decode_inline_deletion_vector(&inline(&bytes, 10), &DvDecodeLimits::default()).unwrap_err();
    assert!(err.to_string().contains(reason), "{err}");
}

#[test]
fn malformed_bitmap_and_position_limits() {
    let bitmap: RoaringTreemap = (0..10000).step_by(2).collect();
    let mut bytes = payload(&bitmap);
    let last = bytes.len() - 1;
    bytes[last] ^= 1;
    assert!(
        decode_inline_deletion_vector(&inline(&bytes, bitmap.len()), &DvDecodeLimits::default())
            .unwrap_err()
            .to_string()
            .contains("bitmap cardinality")
    );
    for b in [bitmap, [9998].into_iter().collect(), {
        let mut b = RoaringTreemap::new();
        b.insert_range(9900..=9998);
        b
    }] {
        let d = inline(&payload(&b), b.len());
        assert!(
            decode_inline_deletion_vector(
                &d,
                &DvDecodeLimits {
                    max_position: 9998,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert_eq!(
            decode_inline_deletion_vector(
                &d,
                &DvDecodeLimits {
                    max_position: 9999,
                    ..Default::default()
                }
            )
            .unwrap(),
            b
        );
    }
}

#[test]
fn truncation_and_trailing_bytes() {
    let mut bytes = payload(&[1, 2].into_iter().collect());
    for n in 0..bytes.len() {
        assert!(
            decode_inline_deletion_vector(&inline(&bytes[..n], 2), &DvDecodeLimits::default())
                .is_err(),
            "accepted prefix of {n} bytes"
        );
    }
    bytes.push(0);
    assert!(decode_inline_deletion_vector(&inline(&bytes, 2), &DvDecodeLimits::default()).is_err());
}

#[test]
fn inline_limits_cardinality_and_z85_errors() {
    // GIVEN: A valid one-row DV with a partially filled final Z85 group.
    let mut desc = DeletionVectorDescriptor::inline_from_positions([1]).unwrap();
    let padded = (desc.size_in_bytes as usize).next_multiple_of(4);
    let limits = DvDecodeLimits {
        max_cardinality: 1,
        max_position: 2,
        max_bytes: padded,
    };
    // WHEN: Each limit exactly fits the input.
    assert!(decode_inline_deletion_vector(&desc, &limits).is_ok());
    // THEN: Tightening either limit, changing the row count, or corrupting the tail fails.
    for (limits, expected) in [
        (DvDecodeLimits::new(padded - 1, 1, 2), DvDecodeLimit::Bytes),
        (
            DvDecodeLimits::new(padded, 0, 2),
            DvDecodeLimit::Cardinality,
        ),
        (DvDecodeLimits::new(padded, 1, 1), DvDecodeLimit::Position),
    ] {
        assert!(
            matches!(decode_inline_deletion_vector(&desc, &limits), Err(DvDecodeError::LimitExceeded(actual)) if actual == expected)
        );
    }
    for count in [-1, 0, 2] {
        desc.cardinality = count;
        assert!(matches!(
            decode_inline_deletion_vector(&desc, &DvDecodeLimits::default()),
            Err(DvDecodeError::Corrupt(_))
        ));
    }
    desc.cardinality = 1;
    let valid_text = desc.path_or_inline_dv.clone();
    let mut bytes = z85::decode(&valid_text).unwrap();
    bytes[padded - 1] = 1;
    desc.path_or_inline_dv = z85::encode(bytes);
    assert!(matches!(
        decode_inline_deletion_vector(&desc, &limits),
        Err(DvDecodeError::Corrupt(_))
    ));
    for tail in ["0000", "????~", "#####"] {
        desc.path_or_inline_dv.clone_from(&valid_text);
        let end = valid_text.len();
        desc.path_or_inline_dv.replace_range(end - 5.., tail);
        assert!(matches!(
            decode_inline_deletion_vector(&desc, &limits),
            Err(DvDecodeError::Corrupt(_))
        ));
    }
}

#[test]
fn cdf_fixture_legacy_z85_tail_is_confined_to_engine_reads() {
    // GIVEN: The final short Z85 group from Kernel's historical cdf-table-with-dv fixture.
    let desc = DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::Inline,
        "^Bg9^0rr910000000000iXQKl0rr91000005c8Xg##093",
        None,
        34,
        1,
    )
    .unwrap();
    let limits = DvDecodeLimits::default();
    // WHEN: A caller requires protocol Z85, or uses the legacy engine reader.
    let strict = decode_inline_deletion_vector(&desc, &limits);
    let legacy = decode_inline(&desc, &limits, &mut || Ok(()), true).unwrap();
    // THEN: Only the engine reader admits the historical tail; the shared parser recovers row 3.
    assert!(strict.is_err());
    assert!(legacy.iter().eq([3]));
}

#[test]
fn packed_stored_ranges_and_limits() {
    // GIVEN: One stored frame that can also be embedded at a large offset in a packed file.
    let root = url::Url::parse("memory:///table/").unwrap();
    let mut desc = DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::PersistedAbsolute,
        "memory:///dv",
        None,
        36,
        2,
    )
    .unwrap();
    let fixture = include_bytes!(
        "../../../../tests/data/table-with-dv-small/deletion_vector_61d16c75-6994-46b7-a15b-8b538852e50e.bin"
    );
    let limits = DvDecodeLimits {
        max_bytes: fixture.len(),
        max_cardinality: 2,
        max_position: 10,
    };
    // WHEN: The descriptor omits its offset, then names a distant frame.
    assert_eq!(desc.stored_range(&root).unwrap().unwrap().1, 1..45);
    desc.offset = Some(i32::MAX);
    let (url, range) = desc.stored_range(&root).unwrap().unwrap();
    // THEN: The same header and frame suffice regardless of the gap.
    assert_eq!(url.as_str(), "memory:///dv");
    assert_eq!(range, 2147483647..2147483691);
    let frame = &fixture[1..];
    assert!(
        decode_stored_deletion_vector(&[1], frame, &desc, &limits)
            .unwrap()
            .iter()
            .eq([0, 9])
    );
    // WHEN: Either fetched slice is truncated or corrupt, or the budget is too small.
    // THEN: The standalone API rejects it, retaining the stable Delta checksum error.
    let mut corrupt = frame.to_vec();
    corrupt[4..8].fill(0);
    assert!(matches!(
        decode_stored_deletion_vector(&[1], &corrupt, &desc, &limits),
        Err(DvDecodeError::Corrupt(_))
    ));
    corrupt.copy_from_slice(frame);
    *corrupt.last_mut().unwrap() ^= 1;
    let Err(DvDecodeError::Corrupt(Error::Delta(error))) =
        decode_stored_deletion_vector(&[1], &corrupt, &desc, &limits)
    else {
        panic!("expected a Delta checksum mismatch");
    };
    assert_eq!(error.name(), "DELTA_DELETION_VECTOR_CHECKSUM_MISMATCH");
    for n in 0..frame.len() {
        assert!(matches!(
            decode_stored_deletion_vector(&[1], &frame[..n], &desc, &limits),
            Err(DvDecodeError::Corrupt(_))
        ));
    }
    assert!(matches!(
        decode_stored_deletion_vector(&[0], frame, &desc, &limits),
        Err(DvDecodeError::Unsupported(_))
    ));
    let too_small = DvDecodeLimits {
        max_bytes: fixture.len() - 1,
        ..limits
    };
    assert!(matches!(
        decode_stored_deletion_vector(&[1], frame, &desc, &too_small),
        Err(DvDecodeError::LimitExceeded(DvDecodeLimit::Bytes))
    ));
    let frame_size = desc.size_in_bytes;
    desc.size_in_bytes = i32::MAX;
    assert_eq!(
        desc.stored_range(&root).unwrap().unwrap().1.end,
        4_294_967_302
    );
    desc.size_in_bytes = frame_size;
    desc.offset = Some(0);
    assert!(desc.stored_range(&root).is_err());
    assert!(matches!(
        decode_stored_deletion_vector(&[1], frame, &desc, &limits),
        Err(DvDecodeError::Corrupt(_))
    ));
}

#[test]
fn cancellation_propagates_mid_decode() {
    // GIVEN: An inline bitmap spanning multiple Z85 chunks and containers.
    let desc = DeletionVectorDescriptor::inline_from_positions((0..200000).step_by(2)).unwrap();
    let mut calls = 0;
    // WHEN: The task cancels on its fifth check.
    let err =
        decode_inline_deletion_vector_with_check(&desc, &DvDecodeLimits::default(), &mut || {
            calls += 1;
            if calls == 5 {
                Err(KernelError::Cancelled.into())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    // THEN: The exact callback error reaches the caller immediately.
    assert!(matches!(
        err,
        DvDecodeError::Interrupted(Error::Kernel(KernelError::Cancelled))
    ));
    assert_eq!(calls, 5);
}

// One portable bucket containing a single run container. Constructing the records directly
// preserves malformed run ordering that a roaring writer would normalize.
fn run_payload(runs: &[(u16, u16)], cardinality: u16) -> Vec<u8> {
    let mut bytes = ROARING_BITMAP_PORTABLE_MAGIC.to_le_bytes().to_vec();
    bytes.extend(1_u64.to_le_bytes()); // bucket count
    bytes.extend(0_u32.to_le_bytes()); // high key
    bytes.extend(12347_u32.to_le_bytes()); // run cookie, one container, no offset table
    bytes.push(1); // run flags
    bytes.extend(0_u16.to_le_bytes()); // container key
    bytes.extend((cardinality - 1).to_le_bytes());
    bytes.extend((runs.len() as u16).to_le_bytes());
    for (start, length_minus_one) in runs {
        bytes.extend(start.to_le_bytes());
        bytes.extend(length_minus_one.to_le_bytes());
    }
    bytes
}

fn stored(payload: &[u8], cardinality: u64) -> (DeletionVectorDescriptor, Vec<u8>) {
    let descriptor = DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::PersistedAbsolute,
        "memory:///dv",
        None,
        payload.len() as i32,
        cardinality as i64,
    )
    .unwrap();
    let mut frame = (payload.len() as u32).to_be_bytes().to_vec();
    frame.extend(payload);
    frame.extend(create_dv_crc32().checksum(payload).to_be_bytes());
    (descriptor, frame)
}

#[rstest]
#[case::overlap(5)]
#[case::unordered(0)]
fn overlapping_and_unordered_runs_are_corrupt(#[case] second: u16) {
    // GIVEN: Both runs fit the declared cardinality and file bounds.
    let bytes = run_payload(&[(3, 2), (second, 1)], 5);
    // WHEN: The next run overlaps the first or precedes it.
    let result = decode_inline_deletion_vector(&inline(&bytes, 5), &DvDecodeLimits::default());
    // THEN: The decoder enforces ordering before materializing the second run.
    assert!(matches!(result, Err(DvDecodeError::Corrupt(_))));
}

#[rstest]
#[case::second_crc_chunk(17000, 3)]
#[case::run_1024(1025, 6)]
fn stored_cancellation_interrupts_crc_and_run_loops(#[case] n: u16, #[case] stop: usize) {
    // GIVEN: A bad checksum after two CRC chunks, or an unordered 1,025th run with a valid CRC.
    let mut runs: Vec<_> = (0..n).map(|i| (i * 2, 0)).collect();
    *runs.last_mut().unwrap() = (0, 0);
    let (descriptor, mut frame) = stored(&run_payload(&runs, n), u64::from(n));
    if n == 17000 {
        *frame.last_mut().unwrap() ^= 1;
    }
    assert!(matches!(
        decode_stored_deletion_vector(&[1], &frame, &descriptor, &DvDecodeLimits::default()),
        Err(DvDecodeError::Corrupt(_))
    ));
    // WHEN: Cancellation occurs at the second CRC chunk or just before run 1,024.
    // The small frame checks at entry, CRC, bucket, container, run 0, then run 1,024.
    let mut calls = 0;
    let result = decode_stored_deletion_vector_with_check(
        &[1],
        &frame,
        &descriptor,
        &DvDecodeLimits::default(),
        &mut || {
            calls += 1;
            if calls == stop {
                Err(KernelError::Cancelled.into())
            } else {
                Ok(())
            }
        },
    );
    // THEN: Without the targeted checkpoint the corrupt input would win.
    assert!(matches!(
        result,
        Err(DvDecodeError::Interrupted(Error::Kernel(
            KernelError::Cancelled
        )))
    ));
    assert_eq!(calls, stop);
}

#[test]
fn stored_puffin_header_and_unsupported_formats() {
    use crate::actions::deletion_vector::DvFileFormat;

    let file = include_bytes!(
        "../../../../tests/data/deletion-vector-puffin/deletion-vector-61d16c75.puffin"
    );
    let mut d = DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::PersistedAbsolute,
        "memory:///test",
        Some(4),
        36,
        2,
    )
    .unwrap();
    let root = url::Url::parse("memory:///").unwrap();
    // GIVEN: An Iceberg-produced file whose descriptor names its first blob.
    let header = d.stored_header_range(DvFileFormat::Puffin).unwrap();
    let (_, frame) = d.stored_range(&root).unwrap().unwrap();
    assert_eq!(header.end, frame.start);
    let header = &file[header.start as usize..header.end as usize];
    let frame = &file[frame.start as usize..frame.end as usize];
    let limits = DvDecodeLimits::new(48, 2, 10);
    // WHEN: The standalone reader decodes the Puffin-framed Delta bitmap.
    let rows = decode_stored_deletion_vector(header, frame, &d, &limits).unwrap();
    // THEN: Framing errors are corrupt, while unknown versions, storage types and native bitmaps
    // are unsupported.
    assert!(rows.iter().eq([0, 9]));
    for malformed in [&[][..], b"PFA", b"PFA0"] {
        assert!(matches!(
            decode_stored_deletion_vector(malformed, frame, &d, &limits),
            Err(DvDecodeError::Corrupt(_))
        ));
    }
    assert!(matches!(
        decode_stored_deletion_vector(&[2], frame, &d, &limits),
        Err(DvDecodeError::Unsupported(_))
    ));
    assert!(matches!(
        DeletionVectorStorageType::try_from("x"),
        Err(DvDecodeError::Unsupported(_))
    ));
    let (native, native_frame) = stored(&ROARING_BITMAP_NATIVE_MAGIC.to_le_bytes(), 0);
    assert!(matches!(
        decode_stored_deletion_vector(&[1], &native_frame, &native, &limits),
        Err(DvDecodeError::Unsupported(_))
    ));
    d.offset = None;
    let err = decode_stored_deletion_vector(header, frame, &d, &limits).unwrap_err();
    assert!(matches!(err, DvDecodeError::Corrupt(_)));
    assert!(err.to_string().ends_with("for memory:///test"));
    assert_eq!(d.stored_header_range(DvFileFormat::Delta), Some(0..1));
    assert_eq!(d.stored_range(&root).unwrap().unwrap().1.start, 1);
    let inline = DeletionVectorDescriptor::inline_from_positions([]).unwrap();
    assert_eq!(inline.stored_header_range(DvFileFormat::Delta), None);
    assert_eq!(inline.stored_header_range(DvFileFormat::Puffin), None);
}

#[test]
fn seeded_inline_and_stored_mutations_match_roaring() {
    // GIVEN: Bounded, valid seeds spanning sparse high buckets and all three container kinds.
    let array = [1, 30, 1 << 32, (1 << 32) + 50].into_iter().collect();
    let bitmap = (0..8400).step_by(2).collect();
    let seeds = [
        (payload(&array), array.len()),
        (payload(&bitmap), bitmap.len()),
        (run_payload(&[(5, 4), (15, 8)], 14), 14),
    ];
    let limits = DvDecodeLimits::new(16384, 8192, 1 << 34);
    let mut rng = StdRng::seed_from_u64(0xcdf);
    let mut accepted = [0; 2];
    // WHEN: Mutate bitmap bytes, lengths, descriptor counts, Z85 text, or frame checksums.
    // Stored payload mutations get a fresh CRC so they exercise the portable parser.
    for i in 0..8192 {
        let (seed, count) = &seeds[rng.random_range(0..seeds.len())];
        let mut bytes = seed.clone();
        let mut count = *count;
        let index = rng.random_range(0..bytes.len());
        let mutation = rng.random_range(0..8);
        match mutation {
            0 | 1 => bytes[index] ^= 1 << rng.random_range(0..8),
            2 => bytes.truncate(index),
            3 => bytes.push(rng.random()),
            4 => bytes[index] = rng.random(),
            5 => count += 1,
            6 => bytes.swap(index, index.saturating_sub(1)),
            _ => {} // mutate the outer encoding below
        }
        let result = if i % 2 == 0 {
            let mut d = inline(&bytes, count);
            if mutation == 7 {
                d.path_or_inline_dv.replace_range(0..1, "~");
            }
            decode_inline_deletion_vector(&d, &limits)
        } else {
            let (d, mut frame) = stored(&bytes, count);
            if mutation == 7 {
                *frame.last_mut().unwrap() ^= 1;
            }
            decode_stored_deletion_vector(&[1], &frame, &d, &limits)
        };
        // THEN: Every case returns normally. Compare only admitted, bounded payloads with the
        // independent deserializer, which may allocate based on unvalidated counts.
        if mutation == 7 {
            assert!(matches!(result, Err(DvDecodeError::Corrupt(_))), "case {i}");
        } else if let Ok(rows) = result {
            let mut body = &bytes[4..];
            let oracle = RoaringTreemap::deserialize_from(&mut body).unwrap();
            assert!(body.is_empty(), "case {i}");
            assert_eq!(rows, oracle, "case {i}");
            accepted[i % 2] += 1;
        }
    }
    assert!(accepted.into_iter().all(|n| (100..4096).contains(&n)));
}
