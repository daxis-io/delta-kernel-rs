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
        let expected: BTreeSet<_> = positions.iter().copied().collect();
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
    for limits in [
        DvDecodeLimits {
            max_bytes: padded - 1,
            ..limits
        },
        DvDecodeLimits {
            max_cardinality: 0,
            ..limits
        },
    ] {
        assert!(decode_inline_deletion_vector(&desc, &limits).is_err());
    }
    for count in [-1, 0, 2] {
        desc.cardinality = count;
        assert!(decode_inline_deletion_vector(&desc, &DvDecodeLimits::default()).is_err());
    }
    desc.cardinality = 1;
    let valid_text = desc.path_or_inline_dv.clone();
    let mut bytes = z85::decode(&valid_text).unwrap();
    bytes[padded - 1] = 1;
    desc.path_or_inline_dv = z85::encode(bytes);
    assert!(decode_inline_deletion_vector(&desc, &limits).is_err());
    for tail in ["0000", "????~", "#####"] {
        desc.path_or_inline_dv.clone_from(&valid_text);
        let end = valid_text.len();
        desc.path_or_inline_dv.replace_range(end - 5.., tail);
        assert!(decode_inline_deletion_vector(&desc, &limits).is_err());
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
    assert!(
        decode_stored_deletion_vector(&[1], &corrupt, &desc, &limits)
            .unwrap_err()
            .to_string()
            .contains("Invalid magic")
    );
    corrupt.copy_from_slice(frame);
    *corrupt.last_mut().unwrap() ^= 1;
    let Err(Error::Delta(error)) = decode_stored_deletion_vector(&[1], &corrupt, &desc, &limits)
    else {
        panic!("expected a Delta checksum mismatch");
    };
    assert_eq!(error.name(), "DELTA_DELETION_VECTOR_CHECKSUM_MISMATCH");
    for n in 0..frame.len() {
        assert!(decode_stored_deletion_vector(&[1], &frame[..n], &desc, &limits).is_err());
    }
    assert!(decode_stored_deletion_vector(&[0], frame, &desc, &limits).is_err());
    assert!(
        decode_stored_deletion_vector(
            &[1],
            frame,
            &desc,
            &DvDecodeLimits {
                max_bytes: fixture.len() - 1,
                ..limits
            }
        )
        .is_err()
    );
    desc.size_in_bytes = i32::MAX;
    assert_eq!(
        desc.stored_range(&root).unwrap().unwrap().1.end,
        4_294_967_302
    );
    desc.offset = Some(0);
    assert!(desc.stored_range(&root).is_err());
    assert!(decode_stored_deletion_vector(&[1], frame, &desc, &limits).is_err());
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
    assert!(matches!(err, Error::Kernel(KernelError::Cancelled)));
    assert_eq!(calls, 5);
}
