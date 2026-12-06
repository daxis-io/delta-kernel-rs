use delta_kernel::Result;
use delta_kernel::actions::deletion_vector::{
    DeletionVectorDescriptor, DeletionVectorStorageType, DvDecodeLimits, DvFileFormat,
    decode_inline_deletion_vector, decode_stored_deletion_vector_with_check,
};
use url::Url;

fn main() -> Result<()> {
    let limits = DvDecodeLimits::new(45, 2, 10);
    let root = Url::parse("memory:///table/").unwrap();
    let stored = DeletionVectorDescriptor::try_new(
        DeletionVectorStorageType::PersistedRelative,
        "vBn[lx{q8@P<9BNH/isA",
        None,
        36,
        2,
    )?;
    let header = stored.stored_header_range(DvFileFormat::Delta).unwrap();
    let (_location, frame) = stored.stored_range(&root)?.unwrap();
    // A real scheduler can coalesce these two reads for this file's first DV.
    let file = include_bytes!(
        "../../../tests/data/table-with-dv-small/deletion_vector_61d16c75-6994-46b7-a15b-8b538852e50e.bin"
    );
    let rows = decode_stored_deletion_vector_with_check(
        &file[header.start as usize..header.end as usize],
        &file[frame.start as usize..frame.end as usize],
        &stored,
        &limits,
        &mut || Ok(()),
    )?;
    let inline = DeletionVectorDescriptor::inline_from_positions([0, 9])?;
    assert_eq!(rows, decode_inline_deletion_vector(&inline, &limits)?);
    Ok(())
}
