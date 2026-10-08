use super::{
    AccountedEngineData, FailureKind, OperationFailure, Resource, ResourceExhausted, TaskLimits,
};
use crate::engine_data::{GetData, RowVisitor};
use crate::schema::{ColumnName, DataType};

pub(super) fn preflight_pm(
    batch: &dyn AccountedEngineData,
    limits: &TaskLimits,
    has_checkpoint: bool,
    mut admit: impl FnMut(usize) -> Result<(), OperationFailure>,
) -> Result<usize, OperationFailure> {
    if batch.len() > 1 {
        return Err(OperationFailure::malformed_response());
    }
    let fixed = super::json_visitor_allocation::pm_fixed_peak()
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
        failure: None,
        owned_bytes: 0,
    };
    visitor.visit_rows_of(batch).map_err(engine)?;
    if let Some(failure) = visitor.failure {
        return Err(failure);
    }
    let bytes = fixed
        .checked_add(protocol.owned_bytes)
        .and_then(|bytes| bytes.checked_add(visitor.owned_bytes))
        .ok_or_else(|| exhausted(Resource::MetadataAllocatedBytes, limits))?;
    check(Resource::MetadataAllocatedBytes, bytes, limits)?;
    check(Resource::TaskStateBytes, bytes, limits)?;
    admit(bytes)?;
    Ok(bytes)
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
        let legacy = reader == Some(1)
            && writer.is_some_and(|version| version <= 2)
            && reader_features.as_ref().is_none_or(|list| list.is_empty())
            && writer_features.as_ref().is_none_or(|list| list.is_empty());
        let checkpoint_features = self.has_checkpoint
            && reader == Some(3)
            && writer == Some(7)
            && reader_features.as_ref().is_some_and(|list| {
                (0..list.len())
                    .all(|index| matches!(list.value(index), "deletionVectors" | "v2Checkpoint"))
            })
            && writer_features.as_ref().is_some_and(|list| {
                (0..list.len()).all(|index| {
                    matches!(
                        list.value(index),
                        "deletionVectors" | "v2Checkpoint" | "appendOnly" | "invariants"
                    )
                })
            });
        if !legacy && !checkpoint_features {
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
    failure: Option<OperationFailure>,
    owned_bytes: usize,
}
impl RowVisitor for SchemaPreflight<'_> {
    fn selected_column_names_and_types(&self) -> (&'static [ColumnName], &'static [DataType]) {
        crate::actions::visitors::METADATA_LEAVES.as_ref()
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
