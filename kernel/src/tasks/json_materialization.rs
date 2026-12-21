use std::sync::LazyLock;

use super::{
    AccountedEngineData, FailureKind, OperationFailure, Resource, ResourceExhausted, TaskLimits,
};
#[cfg(feature = "operation-tasks")]
use crate::actions::visitors::BASE_METADATA_LEAVES;
use crate::actions::visitors::METADATA_LEAVES;
use crate::engine_data::{GetData, RowVisitor};
use crate::schema::{ColumnName, ColumnNamesAndTypes, DataType};

pub(super) fn preflight_pm(
    batch: &dyn AccountedEngineData,
    limits: &TaskLimits,
    has_checkpoint: bool,
    mut admit: impl FnMut(usize) -> Result<(), OperationFailure>,
) -> Result<usize, OperationFailure> {
    if batch.len() > 1 {
        return Err(OperationFailure::malformed_response());
    }
    // Checkpoint histories keep the original P&M owners; JSON-only histories also carry the
    // evolution evidence visitor and its base-metadata owners.
    let evolution = !has_checkpoint;
    let fixed = if evolution {
        super::json_visitor_allocation::pm_evolution_fixed_peak()
    } else {
        super::json_visitor_allocation::pm_fixed_peak()
    }
    .ok_or_else(|| exhausted(Resource::MetadataAllocatedBytes, limits))?;
    check(Resource::MetadataAllocatedBytes, fixed, limits)?;
    check(Resource::TaskStateBytes, fixed, limits)?;
    admit(fixed)?;
    // These borrowed views bound feature and partition owners before the ordinary
    // action visitors call ListItem::materialize. Preserve their action semantics.
    let mut protocol = ProtocolPreflight {
        limits,
        has_checkpoint,
        failure: None,
        owned_bytes: 0,
    };
    protocol.visit_rows_of(batch).map_err(engine)?;
    if let Some(failure) = protocol.failure {
        return Err(failure);
    }
    let mut visitor = SchemaPreflight {
        limits,
        leaves: &METADATA_LEAVES,
        failure: None,
        owned_bytes: 0,
    };
    visitor.visit_rows_of(batch).map_err(engine)?;
    if let Some(failure) = visitor.failure {
        return Err(failure);
    }
    let partial = fixed
        .checked_add(protocol.owned_bytes)
        .and_then(|bytes| bytes.checked_add(visitor.owned_bytes))
        .ok_or_else(|| exhausted(Resource::MetadataAllocatedBytes, limits))?;
    check(Resource::MetadataAllocatedBytes, partial, limits)?;
    check(Resource::TaskStateBytes, partial, limits)?;
    admit(partial)?;
    // The oldest Metadata is materialized beside the winner, so it is preflighted with the same
    // visitor over its own leaves once the winner's owners are admitted.
    let mut base_owned_bytes = 0;
    if evolution {
        let mut base = SchemaPreflight {
            limits,
            leaves: &BASE_METADATA_LEAVES,
            failure: None,
            owned_bytes: 0,
        };
        base.visit_rows_of(batch).map_err(engine)?;
        if let Some(failure) = base.failure {
            return Err(failure);
        }
        base_owned_bytes = base.owned_bytes;
    }
    let bytes = fixed
        .checked_add(protocol.owned_bytes)
        .and_then(|bytes| bytes.checked_add(visitor.owned_bytes))
        .and_then(|bytes| bytes.checked_add(base_owned_bytes))
        .ok_or_else(|| exhausted(Resource::MetadataAllocatedBytes, limits))?;
    check(Resource::MetadataAllocatedBytes, bytes, limits)?;
    check(Resource::TaskStateBytes, bytes, limits)?;
    admit(bytes)?;
    Ok(bytes)
}

/// Protocol inputs to [`protocol_admitted`], shared by the preflight and the snapshot finish gate.
pub(super) struct ProtocolFacts {
    pub(super) reader: Option<i32>,
    pub(super) writer: Option<i32>,
    pub(super) has_checkpoint: bool,
    /// The reader feature array is absent or empty.
    pub(super) reader_features_empty: bool,
    /// The writer feature array is absent or empty.
    pub(super) writer_features_empty: bool,
    /// The reader feature array is present and every entry is a checkpoint-shape feature.
    pub(super) reader_features_allowed: bool,
    /// The writer feature array is present and every entry is a checkpoint-shape feature.
    pub(super) writer_features_allowed: bool,
}

/// Admits the reader-1 legacy shapes for writers 1, 2, 4, 5, and 6 without feature arrays,
/// and the reader-3/writer-7 checkpoint-feature shape. Writer 3 (checkConstraints) is refused.
/// Features implied by admitted legacy writers are refused by the metadata gate, not here.
pub(super) fn protocol_admitted(facts: &ProtocolFacts) -> bool {
    let legacy = facts.reader == Some(1)
        && matches!(facts.writer, Some(1 | 2 | 4 | 5 | 6))
        && facts.reader_features_empty
        && facts.writer_features_empty;
    let checkpoint = facts.has_checkpoint
        && facts.reader == Some(3)
        && facts.writer == Some(7)
        && facts.reader_features_allowed
        && facts.writer_features_allowed;
    legacy || checkpoint
}

/// Reader features admitted in the checkpoint-feature shape.
pub(super) fn checkpoint_reader_feature(name: &str) -> bool {
    matches!(name, "deletionVectors" | "v2Checkpoint")
}

/// Writer features admitted in the checkpoint-feature shape.
pub(super) fn checkpoint_writer_feature(name: &str) -> bool {
    matches!(
        name,
        "deletionVectors" | "v2Checkpoint" | "appendOnly" | "invariants"
    )
}

struct ProtocolPreflight<'a> {
    limits: &'a TaskLimits,
    has_checkpoint: bool,
    failure: Option<OperationFailure>,
    owned_bytes: usize,
}
impl RowVisitor for ProtocolPreflight<'_> {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        crate::actions::visitors::PROTOCOL_LEAVES.as_ref()
    }
    fn visit<'a>(
        &mut self,
        rows: usize,
        getters: &[&'a dyn GetData<'a>],
    ) -> crate::DeltaResult<()> {
        if rows > 1 || getters.len() != 4 {
            return Err(crate::Error::generic("malformed protocol page"));
        }
        if rows == 0 {
            return Ok(());
        }
        let reader = getters[0].get_int(0, "protocol.minReaderVersion")?;
        if reader.is_none() {
            return Ok(());
        }
        let writer = getters[1].get_int(0, "protocol.minWriterVersion")?;
        let reader_features = getters[2].get_list(0, "protocol.readerFeatures")?;
        let writer_features = getters[3].get_list(0, "protocol.writerFeatures")?;
        // Feature entries are only read when the checkpoint shape could apply, so rejected
        // legacy protocols never touch their elements.
        let checkpoint_shape = self.has_checkpoint && reader == Some(3) && writer == Some(7);
        let facts = ProtocolFacts {
            reader,
            writer,
            has_checkpoint: self.has_checkpoint,
            reader_features_empty: reader_features.as_ref().is_none_or(|list| list.is_empty()),
            writer_features_empty: writer_features.as_ref().is_none_or(|list| list.is_empty()),
            reader_features_allowed: checkpoint_shape
                && reader_features.as_ref().is_some_and(|list| {
                    (0..list.len()).all(|index| checkpoint_reader_feature(list.value(index)))
                }),
            writer_features_allowed: checkpoint_shape
                && writer_features.as_ref().is_some_and(|list| {
                    (0..list.len()).all(|index| checkpoint_writer_feature(list.value(index)))
                }),
        };
        if !protocol_admitted(&facts) {
            self.failure = Some(engine(crate::Error::unsupported(
                "table protocol/features are outside JSON operation tasks",
            )));
            return Ok(());
        }
        for list in [reader_features, writer_features].into_iter().flatten() {
            let strings = super::json_schema_shape::vector_peak::<String>(list.len());
            let features = super::json_schema_shape::vector_peak::<
                crate::table_features::TableFeature,
            >(list.len());
            let bytes =
                (0..list.len()).try_fold(0usize, |n, index| n.checked_add(list.value(index).len()));
            let owned_bytes = self
                .owned_bytes
                .checked_add(strings.unwrap_or(usize::MAX))
                .and_then(|n| n.checked_add(features.unwrap_or(usize::MAX)))
                .and_then(|n| n.checked_add(bytes.unwrap_or(usize::MAX)));
            match owned_bytes {
                Some(bytes) => self.owned_bytes = bytes,
                None => {
                    self.failure = Some(exhausted(Resource::MetadataAllocatedBytes, self.limits));
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

struct SchemaPreflight<'a> {
    limits: &'a TaskLimits,
    /// The Metadata leaves this visitor reads: the winner's or the base's.
    leaves: &'static LazyLock<ColumnNamesAndTypes>,
    failure: Option<OperationFailure>,
    owned_bytes: usize,
}
impl RowVisitor for SchemaPreflight<'_> {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        self.leaves.as_ref()
    }
    fn visit<'a>(
        &mut self,
        rows: usize,
        getters: &[&'a dyn GetData<'a>],
    ) -> crate::DeltaResult<()> {
        if rows > 1 || getters.len() != 9 {
            return Err(crate::Error::generic("malformed metadata page"));
        }
        if rows == 0 || getters[0].get_str(0, "metaData.id")?.is_none() {
            return Ok(());
        }
        if getters[3]
            .get_str(0, "metaData.format.provider")?
            .is_some_and(|provider| provider != "parquet")
        {
            self.failure = Some(engine(crate::Error::unsupported(
                "JSON operation tasks require Parquet data files",
            )));
        } else if let Some(schema) = getters[5].get_str(0, "metaData.schemaString")? {
            self.failure = preflight_schema_json(schema, self.limits).err();
        }
        if self.failure.is_none() {
            let mut owned = Some(0usize);
            for index in [0, 1, 2, 3, 5] {
                if let Some(value) = getters[index].get_str(0, "metaData string")? {
                    owned = owned.and_then(|n| n.checked_add(value.len()));
                }
            }
            if let Some(list) = getters[6].get_list(0, "metaData.partitionColumns")? {
                owned = owned.and_then(|n| {
                    n.checked_add(super::json_schema_shape::vector_peak::<String>(list.len())?)
                });
                let admission = owned
                    .ok_or_else(|| exhausted(Resource::MetadataAllocatedBytes, self.limits))
                    .and_then(|bytes| {
                        check(Resource::MetadataAllocatedBytes, bytes, self.limits)?;
                        check(Resource::TaskStateBytes, bytes, self.limits)
                    });
                if let Err(failure) = admission {
                    self.failure = Some(failure);
                    return Ok(());
                }
                for index in 0..list.len() {
                    owned = owned.and_then(|n| n.checked_add(list.value(index).len()));
                }
            }
            if let Some(map) = getters[8].get_map(0, "metaData.configuration")? {
                // materialize reserves all source slots, even null-valued or
                // duplicate entries; count every cloned key/value before dedup.
                owned = owned.and_then(|n| {
                    n.checked_add(super::json_schema_shape::hash_peak::<(String, String)>(
                        map.entry_count(),
                    )?)
                });
                for (key, value) in map.entries() {
                    if let Some(value) = value {
                        owned =
                            owned.and_then(|n| n.checked_add(key.len())?.checked_add(value.len()));
                    }
                }
            }
            match owned {
                Some(bytes) => self.owned_bytes = bytes,
                None => {
                    self.failure = Some(exhausted(Resource::MetadataAllocatedBytes, self.limits))
                }
            }
        }
        Ok(())
    }
}

// Allocation-free lexical preflight, before the existing serde schema decoder. The decoder
// remains responsible for full syntax and schema semantics. Counting punctuation/string starts
// conservatively bounds decoded nodes even for unknown metadata; escaped quotes are not tokens.
pub(super) fn preflight_schema_json(
    json: &str,
    limits: &TaskLimits,
) -> Result<(), OperationFailure> {
    check(Resource::PartialJsonBytes, json.len(), limits)?;
    check(Resource::WorkUnits, json.len(), limits)?;
    let mut depth = 0usize;
    let mut nodes = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for byte in json.bytes() {
        if quoted {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                quoted = false;
            }
            continue;
        }
        match byte {
            b'"' => {
                quoted = true;
                nodes += 1;
            }
            b'{' | b'[' => {
                depth += 1;
                nodes += 1;
            }
            b'}' | b']' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(OperationFailure::malformed_response)?;
            }
            b':' | b',' => {
                nodes += 1;
            }
            _ => {}
        }
        check(Resource::SchemaDepth, depth, limits)?;
        check(Resource::SchemaNodes, nodes, limits)?;
    }
    if quoted || depth != 0 {
        return Err(OperationFailure::malformed_response());
    }
    Ok(())
}

pub(super) fn check(
    resource: Resource,
    observed: usize,
    limits: &TaskLimits,
) -> Result<(), OperationFailure> {
    if observed > limits.limit(resource) {
        return Err(ResourceExhausted {
            resource,
            limit: limits.limit(resource),
            observed,
        }
        .into());
    }
    Ok(())
}
pub(super) fn exhausted(resource: Resource, limits: &TaskLimits) -> OperationFailure {
    ResourceExhausted {
        resource,
        limit: limits.limit(resource),
        observed: usize::MAX,
    }
    .into()
}
pub(super) fn engine(error: crate::Error) -> OperationFailure {
    OperationFailure::new(FailureKind::Engine, error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_data::{ListItem, StringArrayAccessor};
    struct UnreadableList(usize);
    impl StringArrayAccessor for UnreadableList {
        fn len(&self) -> usize {
            self.0
        }
        fn value(&self, _: usize) -> &str {
            panic!("rejected list element must not be materialized")
        }
        fn is_valid(&self, _: usize) -> bool {
            true
        }
    }
    impl<'a> GetData<'a> for UnreadableList {
        fn get_list(&'a self, _: usize, _: &str) -> crate::DeltaResult<Option<ListItem<'a>>> {
            Ok(Some(ListItem::new(self, 0..self.0)))
        }
    }
    struct Int(i32);
    impl<'a> GetData<'a> for Int {
        fn get_int(&'a self, _: usize, _: &str) -> crate::DeltaResult<Option<i32>> {
            Ok(Some(self.0))
        }
    }
    struct Text(&'static str);
    impl<'a> GetData<'a> for Text {
        fn get_str(&'a self, _: usize, _: &str) -> crate::DeltaResult<Option<&'a str>> {
            Ok(Some(self.0))
        }
    }
    #[test]
    fn protocol_features_reject_before_accessing_or_cloning_elements() {
        let getters: [&dyn GetData<'_>; 4] = [&Int(1), &Int(2), &UnreadableList(usize::MAX), &()];
        let limits = TaskLimits::qualification();
        let mut preflight = ProtocolPreflight {
            limits: &limits,
            has_checkpoint: false,
            failure: None,
            owned_bytes: 0,
        };
        preflight.visit(1, &getters).unwrap();
        assert!(matches!(
            preflight.failure.unwrap().into_error(),
            crate::Error::Unsupported(_)
        ));
    }

    struct FeatureList(&'static [&'static str]);
    impl StringArrayAccessor for FeatureList {
        fn len(&self) -> usize {
            self.0.len()
        }
        fn value(&self, index: usize) -> &str {
            self.0[index]
        }
        fn is_valid(&self, _: usize) -> bool {
            true
        }
    }
    impl<'a> GetData<'a> for FeatureList {
        fn get_list(&'a self, _: usize, _: &str) -> crate::DeltaResult<Option<ListItem<'a>>> {
            Ok(Some(ListItem::new(self, 0..self.0.len())))
        }
    }
    #[test]
    fn checkpoint_protocol_preflight_bounds_supported_features_and_rejects_unknown() {
        let limits = TaskLimits::qualification();
        let reader = FeatureList(&["deletionVectors"]);
        let writer = FeatureList(&["deletionVectors", "appendOnly", "invariants"]);
        let getters: [&dyn GetData<'_>; 4] = [&Int(3), &Int(7), &reader, &writer];
        let mut preflight = ProtocolPreflight {
            limits: &limits,
            has_checkpoint: true,
            failure: None,
            owned_bytes: 0,
        };
        preflight.visit(1, &getters).unwrap();
        assert!(preflight.failure.is_none());
        assert!(preflight.owned_bytes > 0);

        let reader = FeatureList(&["v2Checkpoint"]);
        let writer = FeatureList(&["v2Checkpoint", "appendOnly", "invariants"]);
        let getters: [&dyn GetData<'_>; 4] = [&Int(3), &Int(7), &reader, &writer];
        let mut preflight = ProtocolPreflight {
            limits: &limits,
            has_checkpoint: true,
            failure: None,
            owned_bytes: 0,
        };
        preflight.visit(1, &getters).unwrap();
        assert!(preflight.failure.is_none());
        assert!(preflight.owned_bytes > 0);

        let unknown = FeatureList(&["unknownFeature"]);
        let getters: [&dyn GetData<'_>; 4] = [&Int(3), &Int(7), &unknown, &writer];
        let mut preflight = ProtocolPreflight {
            limits: &limits,
            has_checkpoint: true,
            failure: None,
            owned_bytes: 0,
        };
        preflight.visit(1, &getters).unwrap();
        assert!(preflight.failure.is_some());
    }

    #[rstest::rstest]
    #[case::legacy_writer_1(1, 1, None, None, false, true)]
    #[case::legacy_writer_2(1, 2, None, None, false, true)]
    #[case::legacy_writer_4_without_arrays(1, 4, None, None, false, true)]
    #[case::legacy_writer_4_empty_arrays(1, 4, Some(&[][..]), Some(&[][..]), false, true)]
    #[case::legacy_writer_5_without_arrays(1, 5, None, None, false, true)]
    #[case::legacy_writer_6_without_arrays(1, 6, None, None, false, true)]
    #[case::writer_3_checkconstraints_refused(1, 3, None, None, false, false)]
    #[case::writer_7_without_arrays_refused(1, 7, None, None, false, false)]
    #[case::reader_2_refused(2, 5, None, None, false, false)]
    #[case::legacy_writer_4_with_writer_feature_refused(1, 4, None, Some(&["changeDataFeed"][..]), false, false)]
    #[case::legacy_writer_5_with_unknown_feature_refused(1, 5, None, Some(&["unknownFeature"][..]), false, false)]
    #[case::legacy_reader_with_reader_feature_refused(1, 5, Some(&["columnMapping"][..]), None, false, false)]
    #[case::checkpoint_shape_admitted(3, 7, Some(&["deletionVectors"][..]), Some(&["deletionVectors"][..]), true, true)]
    #[case::checkpoint_shape_without_checkpoint_refused(3, 7, Some(&["deletionVectors"][..]), Some(&["deletionVectors"][..]), false, false)]
    #[case::checkpoint_shape_with_unknown_feature_refused(3, 7, Some(&["unknownFeature"][..]), Some(&["appendOnly"][..]), true, false)]
    fn protocol_preflight_admission_matches_shared_rule(
        #[case] reader: i32,
        #[case] writer: i32,
        #[case] reader_features: Option<&'static [&'static str]>,
        #[case] writer_features: Option<&'static [&'static str]>,
        #[case] has_checkpoint: bool,
        #[case] admitted: bool,
    ) {
        let limits = TaskLimits::qualification();
        let reader_list = reader_features.map(FeatureList);
        let writer_list = writer_features.map(FeatureList);
        let reader_getter: &dyn GetData<'_> = match &reader_list {
            Some(list) => list,
            None => &(),
        };
        let writer_getter: &dyn GetData<'_> = match &writer_list {
            Some(list) => list,
            None => &(),
        };
        let getters: [&dyn GetData<'_>; 4] =
            [&Int(reader), &Int(writer), reader_getter, writer_getter];
        let mut preflight = ProtocolPreflight {
            limits: &limits,
            has_checkpoint,
            failure: None,
            owned_bytes: 0,
        };
        preflight.visit(1, &getters).unwrap();
        assert_eq!(
            preflight.failure.is_none(),
            admitted,
            "reader {reader} writer {writer} has_checkpoint {has_checkpoint}"
        );
    }

    #[rstest::rstest]
    #[case(usize::MAX, Resource::MetadataAllocatedBytes)]
    #[case(2, Resource::MetadataAllocatedBytes)]
    #[case(2, Resource::TaskStateBytes)]
    fn metadata_partitions_reject_before_accessing_or_cloning_elements(
        #[case] length: usize,
        #[case] resource: Resource,
    ) {
        let getters: [&dyn GetData<'_>; 9] = [
            &Text("id"),
            &(),
            &(),
            &(),
            &(),
            &(),
            &UnreadableList(length),
            &(),
            &(),
        ];
        let limits = TaskLimits::qualification().with_limit(resource, 1);
        let mut preflight = SchemaPreflight {
            limits: &limits,
            leaves: &METADATA_LEAVES,
            failure: None,
            owned_bytes: 0,
        };
        preflight.visit(1, &getters).unwrap();
        assert!(matches!(
            preflight.failure.unwrap().kind(),
            FailureKind::ResourceExhausted(error) if error.resource == resource
        ));
    }
}
