use delta_kernel::Result;
use delta_kernel::actions::deletion_vector::{
    DeletionVectorDescriptor, DeletionVectorStorageType, DvDecodeLimits,
    decode_inline_deletion_vector, decode_stored_deletion_vector_with_check,
};
use url::Url;

fn main() -> Result<()> {
    let limits = DvDecodeLimits {
        max_position: 10,
        max_cardinality: 2,
        max_bytes: 45,
    };
    let root = Url::parse("memory:///table/").unwrap();
    let stored = DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::PersistedRelative,
        "vBn[lx{q8@P<9BNH/isA",
        None,
        36,
        2,
    )?;
    let (_location, frame) = stored.stored_range(&root)?.unwrap();
    // A real scheduler can coalesce these two reads for this file's first DV.
    let file = include_bytes!(
        "../../../tests/data/table-with-dv-small/deletion_vector_61d16c75-6994-46b7-a15b-8b538852e50e.bin"
    );
    let rows = decode_stored_deletion_vector_with_check(
        &file[..1],
        &file[frame.start as usize..frame.end as usize],
        &stored,
        &limits,
        &mut || Ok(()),
    )?;
    let inline = DeletionVectorDescriptor::inline_from_positions([0, 9])?;
    assert_eq!(rows, decode_inline_deletion_vector(&inline, &limits)?);
    Ok(())
}
