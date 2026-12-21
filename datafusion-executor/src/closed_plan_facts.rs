//! Borrowed resource inputs for the two closed JSON plan producers.
//!
//! This is not an admission constructor: it accepts only an existing AdmittedPlan
//! with immutable JSON provenance. It allocates no IR, schema, names or work queue.
//! Counting repeated Arc references deliberately covers repeated lowering work.

use delta_kernel::expressions::{ColumnName, Expression, Predicate, Scalar, VariadicExpressionOp};
use delta_kernel::plans::ir::nodes::{Agg, Operator};
use delta_kernel::schema::{DataType, StructType};
use delta_kernel::tasks::{
    AdmittedPlan, OperationFailure, Resource, ResourceExhausted, TaskLimits,
};

/// Aggregates in the JSON-only P&M plan: four max-by aggregates for protocol and metadata, then
/// min-by for the base metadata and its version, then the metadata action count. Must match
/// `LogSegment::pm_plan` in kernel's `protocol_metadata_replay`.
const PM_EVOLUTION_AGGREGATES: usize = 7;

/// Whether `aggs` is exactly the JSON-only P&M evolution aggregate list, operand for operand.
fn is_pm_evolution_aggregates(aggs: &[Agg]) -> bool {
    let protocol = ["protocol"];
    let metadata = ["metaData"];
    let version = ["version"];
    let [max_protocol, max_metadata, max_protocol_version, max_metadata_version, min_metadata, min_metadata_version, count] =
        aggs
    else {
        return false;
    };
    matches!(max_protocol, Agg::MaxNonNullBy(o) if *o.value == protocol && *o.null_sentinel == protocol && *o.key == version)
        && matches!(max_metadata, Agg::MaxNonNullBy(o) if *o.value == metadata && *o.null_sentinel == metadata && *o.key == version)
        && matches!(max_protocol_version, Agg::MaxNonNullBy(o) if *o.value == version && *o.null_sentinel == protocol && *o.key == version)
        && matches!(max_metadata_version, Agg::MaxNonNullBy(o) if *o.value == version && *o.null_sentinel == metadata && *o.key == version)
        && matches!(min_metadata, Agg::MinNonNullBy(o) if *o.value == metadata && *o.null_sentinel == metadata && *o.key == version)
        && matches!(min_metadata_version, Agg::MinNonNullBy(o) if *o.value == version && *o.null_sentinel == metadata && *o.key == version)
        && matches!(count, Agg::Count(value) if **value == ["metaData", "id"])
}

#[derive(Default, Debug)]
pub(crate) struct ClosedPlanFacts {
    pub checkpoint: bool,
    pub nodes: usize,
    pub edges: usize,
    pub fields: usize,
    pub root_fields: usize,
    pub max_root_fields: usize,
    pub max_struct_fields: usize,
    pub constructed_fields: usize,
    pub types: usize,
    pub expressions: usize,
    pub path_components: usize,
    pub name_bytes: usize,
    pub literal_bytes: usize,
    pub files: usize,
    pub json_pulls: usize,
    pub file_url_bytes: usize,
    pub aggregates: usize,
    pub metadata_count: bool,
    pub grouping_keys: usize,
    pub struct_patches: usize,
    pub cases: usize,
    pub case_branches: usize,
    pub case_depth: usize,
    pub max_name_bytes: usize,
    pub coalesce_utf8: usize,
    pub coalesce_int32: usize,
    pub boolean_junctions: usize,
    pub work: usize,
}

impl ClosedPlanFacts {
    pub(crate) fn inspect(
        #[cfg(not(test))] plan: &AdmittedPlan,
        #[cfg(test)] plan: &impl evolution_tests::PlanView,
        limits: TaskLimits,
    ) -> Result<Self, OperationFailure> {
        let manifest = plan
            .log_identity_manifest()
            .ok_or_else(OperationFailure::malformed_response)?;
        if manifest.files().is_empty() || !matches!(plan.plan().nodes.len(), 2 | 4 | 5 | 7 | 13) {
            return Err(OperationFailure::malformed_response());
        }
        let checkpoint = manifest.files()[0]
            .path
            .rsplit('/')
            .next()
            .is_some_and(|name| name.contains(".checkpoint."));
        if checkpoint {
            let op = |index: usize| &plan.plan().nodes[index].op;
            let json_checkpoint = manifest.files()[0].path.ends_with(".json");
            let checkpoint_scan = |operator: &Operator| {
                if !plan.sidecar_files().is_empty() {
                    matches!(operator, Operator::ScanParquet(_))
                } else {
                    matches!(
                        (json_checkpoint, operator),
                        (true, Operator::ScanJson(_)) | (false, Operator::ScanParquet(_))
                    )
                }
            };
            let valid = match plan.plan().nodes.len() {
                2 => checkpoint_scan(op(0)) && matches!(op(1), Operator::Aggregate(_)),
                4 => {
                    matches!(op(0), Operator::ScanJson(_))
                        && checkpoint_scan(op(1))
                        && matches!(op(2), Operator::UnionAll(_))
                        && matches!(op(3), Operator::Aggregate(_))
                }
                5 => {
                    checkpoint_scan(op(0))
                        && matches!(op(1), Operator::Filter(_))
                        && matches!(op(2), Operator::Project(_))
                        && matches!(op(3), Operator::Project(_))
                        && matches!(op(4), Operator::Project(_))
                }
                13 => {
                    matches!(op(0), Operator::ScanJson(_))
                        && matches!(op(1), Operator::Filter(_))
                        && matches!(op(2), Operator::Project(_))
                        && matches!(op(3), Operator::Aggregate(_))
                        && matches!(op(4), Operator::Filter(_))
                        && matches!(op(5), Operator::Project(_))
                        && checkpoint_scan(op(6))
                        && matches!(op(7), Operator::Filter(_))
                        && matches!(op(8), Operator::Project(_))
                        && matches!(op(9), Operator::SemiJoin(_))
                        && matches!(op(10), Operator::Project(_))
                        && matches!(op(11), Operator::UnionAll(_))
                        && matches!(op(12), Operator::Project(_))
                }
                _ => false,
            };
            if !valid {
                return Err(OperationFailure::malformed_response());
            }
        }
        let mut facts = Self {
            checkpoint,
            ..Self::default()
        };
        for (index, node) in plan.plan().nodes.iter().enumerate() {
            facts.step(1, limits)?;
            add(&mut facts.nodes, 1, limits)?;
            add(&mut facts.edges, node.inputs.len(), limits)?;
            if node.inputs.iter().any(|input| *input >= index) {
                return Err(OperationFailure::malformed_response());
            }
            let input_schema = node
                .inputs
                .first()
                .and_then(|parent| crate::plan::closed_input_schema(plan.plan(), *parent));
            match &node.op {
                Operator::ScanJson(scan) => {
                    if !node.inputs.is_empty()
                        || scan.files.is_empty()
                        || (!checkpoint && scan.files.len() != manifest.files().len())
                    {
                        return Err(OperationFailure::malformed_response());
                    }
                    facts.schema(&scan.schema, 0, limits)?;
                    for name in &scan.file_constant_columns {
                        facts.name(name, limits)?;
                    }
                    for file in &scan.files {
                        facts.step(1, limits)?;
                        add(&mut facts.files, 1, limits)?;
                        add(&mut facts.json_pulls, 1, limits)?;
                        add(
                            &mut facts.file_url_bytes,
                            file.meta.location.as_str().len(),
                            limits,
                        )?;
                        for value in &file.file_constants {
                            facts.scalar(value, 0, limits)?;
                        }
                    }
                }
                Operator::ScanParquet(scan) if checkpoint => {
                    if !node.inputs.is_empty() || scan.files.is_empty() {
                        return Err(OperationFailure::malformed_response());
                    }
                    facts.schema(&scan.schema, 0, limits)?;
                    for name in &scan.file_constant_columns {
                        facts.name(name, limits)?;
                    }
                    for file in &scan.files {
                        facts.step(1, limits)?;
                        add(&mut facts.files, 1, limits)?;
                        add(
                            &mut facts.file_url_bytes,
                            file.meta.location.as_str().len(),
                            limits,
                        )?;
                        for value in &file.file_constants {
                            facts.scalar(value, 0, limits)?;
                        }
                    }
                }
                Operator::Project(project) => {
                    facts.schema(&project.schema, 0, limits)?;
                    facts.expression(
                        &project.expr,
                        0,
                        0,
                        input_schema.ok_or_else(OperationFailure::malformed_response)?,
                        limits,
                    )?;
                    // Top-level StructColumns::into_guarded_columns clones a
                    // guard into every output field; packed nested structs use
                    // one CASE, counted by expression() below.
                    let guarded = match project.expr.as_ref() {
                        Expression::Struct(_, guard) => guard.is_some(),
                        Expression::StructPatch(patch) => patch.input_path().is_some(),
                        _ => false,
                    };
                    if guarded {
                        let extra = project.schema.num_fields().saturating_sub(1);
                        add(&mut facts.cases, extra, limits)?;
                        add(&mut facts.case_branches, extra, limits)?;
                    }
                }
                Operator::Filter(filter) => facts.predicate(
                    &filter.predicate,
                    0,
                    0,
                    input_schema.ok_or_else(OperationFailure::malformed_response)?,
                    limits,
                )?,
                Operator::Aggregate(aggregate) => {
                    facts.schema(&aggregate.schema, 0, limits)?;
                    for key in &aggregate.group_by {
                        add(&mut facts.grouping_keys, 1, limits)?;
                        facts.path(key, limits)?;
                    }
                    // Only the JSON-only P&M plan carries the evolution aggregates, and only in
                    // this exact seven-aggregate shape; any other aggregate list is rejected.
                    let evolution = aggregate.aggs.len() == PM_EVOLUTION_AGGREGATES;
                    if evolution
                        && (checkpoint
                            || plan.plan().nodes.len() != 2
                            || node.inputs.as_slice() != [0]
                            || !aggregate.group_by.is_empty()
                            || !is_pm_evolution_aggregates(&aggregate.aggs))
                    {
                        return Err(OperationFailure::malformed_response());
                    }
                    for aggregate in &aggregate.aggs {
                        facts.step(1, limits)?;
                        add(&mut facts.aggregates, 1, limits)?;
                        let operands = match aggregate {
                            Agg::MaxNonNullBy(operands) => operands,
                            Agg::MinNonNullBy(operands) if evolution => operands,
                            Agg::Count(value) if evolution => {
                                facts.metadata_count = true;
                                facts.path(value, limits)?;
                                continue;
                            }
                            _ => return Err(OperationFailure::malformed_response()),
                        };
                        for path in [&operands.value, &operands.null_sentinel, &operands.key] {
                            facts.path(path, limits)?;
                        }
                    }
                }
                Operator::SemiJoin(join) if checkpoint => {
                    if node.inputs.len() != 2 || join.probe_keys.len() != join.build_keys.len() {
                        return Err(OperationFailure::malformed_response());
                    }
                    for path in join.probe_keys.iter().chain(&join.build_keys) {
                        facts.path(path, limits)?;
                    }
                    // The closed lowerer expands the struct key into four
                    // scalar paths on each side of the anti-join.
                    for _ in 0..2 {
                        for parts in [
                            &["file_action_key", "path"][..],
                            &["file_action_key", "deletionVector", "storageType"],
                            &["file_action_key", "deletionVector", "pathOrInlineDv"],
                            &["file_action_key", "deletionVector", "offset"],
                        ] {
                            for part in parts {
                                add(&mut facts.path_components, 1, limits)?;
                                facts.name(part, limits)?;
                            }
                        }
                    }
                }
                Operator::UnionAll(_) if checkpoint && node.inputs.len() == 2 => {}
                _ => return Err(OperationFailure::malformed_response()),
            }
        }
        // A checkpoint at the requested version may retain that version's JSON
        // commit solely as the latest-commit identity; the plan reads the checkpoint.
        let retained_latest = checkpoint
            && matches!(facts.nodes, 2 | 5)
            && manifest.files().len() == facts.files + 1
            && manifest.files().last().is_some_and(|file| {
                file.path
                    .rsplit('/')
                    .next()
                    .and_then(|name| name.strip_suffix(".json"))
                    .and_then(|digits| (digits.len() == 20).then_some(digits))
                    .and_then(|digits| digits.parse::<u64>().ok())
                    == Some(manifest.version())
            });
        let expected_files = manifest
            .files()
            .len()
            .checked_add(plan.sidecar_files().len().saturating_sub(1))
            .ok_or_else(OperationFailure::malformed_response)?;
        if facts.files != expected_files && !retained_latest {
            return Err(OperationFailure::malformed_response());
        }
        // The checkpoint scan's commit aggregate feeds both the surviving
        // commit arm and the checkpoint anti-join. DataFusion opens it twice.
        if facts.nodes == 13 {
            facts.json_pulls = facts
                .json_pulls
                .checked_mul(2)
                .ok_or_else(OperationFailure::malformed_response)?;
        }
        Ok(facts)
    }

    fn step(&mut self, amount: usize, limits: TaskLimits) -> Result<(), OperationFailure> {
        add(&mut self.work, amount, limits)?;
        check(Resource::WorkUnits, self.work, limits)
    }
    fn name(&mut self, name: &str, limits: TaskLimits) -> Result<(), OperationFailure> {
        self.max_name_bytes = self.max_name_bytes.max(name.len());
        self.step(name.len(), limits)?;
        add(&mut self.name_bytes, name.len(), limits)
    }
    fn path(&mut self, path: &ColumnName, limits: TaskLimits) -> Result<(), OperationFailure> {
        for part in path.as_ref() {
            add(&mut self.path_components, 1, limits)?;
            self.name(part, limits)?;
        }
        Ok(())
    }
    fn schema(
        &mut self,
        schema: &StructType,
        depth: usize,
        limits: TaskLimits,
    ) -> Result<(), OperationFailure> {
        depth_check(depth, limits)?;
        self.step(1, limits)?;
        self.max_struct_fields = self.max_struct_fields.max(schema.num_fields());
        if depth == 0 {
            add(&mut self.root_fields, schema.num_fields(), limits)?;
            self.max_root_fields = self.max_root_fields.max(schema.num_fields());
        }
        for field in schema.fields() {
            if !field.metadata.is_empty() {
                return Err(OperationFailure::malformed_response());
            }
            add(&mut self.fields, 1, limits)?;
            self.name(&field.name, limits)?;
            self.data_type(&field.data_type, depth + 1, limits)?;
        }
        Ok(())
    }
    fn data_type(
        &mut self,
        data_type: &DataType,
        depth: usize,
        limits: TaskLimits,
    ) -> Result<(), OperationFailure> {
        depth_check(depth, limits)?;
        self.step(1, limits)?;
        add(&mut self.types, 1, limits)?;
        match data_type {
            DataType::Primitive(_) => Ok(()),
            DataType::Struct(schema) => self.schema(schema, depth, limits),
            DataType::Array(array) => self.data_type(array.element_type(), depth + 1, limits),
            DataType::Map(map) => {
                self.data_type(map.key_type(), depth + 1, limits)?;
                self.data_type(map.value_type(), depth + 1, limits)
            }
            _ => Err(OperationFailure::malformed_response()),
        }
    }
    fn scalar(
        &mut self,
        value: &Scalar,
        depth: usize,
        limits: TaskLimits,
    ) -> Result<(), OperationFailure> {
        self.step(1, limits)?;
        match value {
            Scalar::Integer(_) | Scalar::Long(_) | Scalar::Boolean(_) => Ok(()),
            Scalar::String(value) => {
                self.step(value.len(), limits)?;
                add(&mut self.literal_bytes, value.len(), limits)
            }
            Scalar::Null(data_type) => self.data_type(data_type, depth + 1, limits),
            _ => Err(OperationFailure::malformed_response()),
        }
    }
    fn expression(
        &mut self,
        expression: &Expression,
        depth: usize,
        case_depth: usize,
        input_schema: &StructType,
        limits: TaskLimits,
    ) -> Result<(), OperationFailure> {
        depth_check(depth, limits)?;
        self.step(1, limits)?;
        add(&mut self.expressions, 1, limits)?;
        let introduces_case = match expression {
            Expression::Struct(_, guard) => guard.is_some(),
            Expression::StructPatch(patch) => patch.input_path().is_some(),
            Expression::Variadic(v) => v.op == VariadicExpressionOp::Coalesce && v.exprs.len() > 1,
            _ => false,
        };
        let case_depth = case_depth
            .checked_add(usize::from(introduces_case))
            .ok_or_else(OperationFailure::malformed_response)?;
        self.case_depth = self.case_depth.max(case_depth);
        // The only nested CASE is the key's DV guard around primitive
        // coalesces. Bound projected-body reconstruction before building it.
        if case_depth > 2 {
            return Err(OperationFailure::malformed_response());
        }
        match expression {
            Expression::Literal(value) => self.scalar(value, depth, limits)?,
            Expression::Column(path) => self.path(path, limits)?,
            Expression::Predicate(predicate) => {
                self.predicate(predicate, depth + 1, case_depth, input_schema, limits)?
            }
            Expression::Struct(fields, guard) => {
                add(&mut self.constructed_fields, fields.len(), limits)?;
                for field in fields {
                    self.expression(field, depth + 1, case_depth, input_schema, limits)?;
                }
                if let Some(guard) = guard {
                    add(&mut self.cases, 1, limits)?;
                    add(&mut self.case_branches, 1, limits)?;
                    self.expression(guard, depth + 1, case_depth, input_schema, limits)?;
                }
            }
            Expression::StructPatch(patch) => {
                add(&mut self.struct_patches, 1, limits)?;
                // Pass-through patch fields generate physical accessors even
                // though no child Expression exists in Kernel IR. Counting
                // dropped fields too is conservative. Inserted fields below
                // add their own slots as well as their recursive expressions.
                let source = match patch.input_path() {
                    Some(path) => match borrowed_column_type(input_schema, path) {
                        Some(DataType::Struct(schema)) => schema.as_ref(),
                        _ => return Err(OperationFailure::malformed_response()),
                    },
                    None => input_schema,
                };
                add(&mut self.constructed_fields, source.num_fields(), limits)?;
                add(
                    &mut self.constructed_fields,
                    patch.prepended_fields.len(),
                    limits,
                )?;
                add(
                    &mut self.constructed_fields,
                    patch.appended_fields.len(),
                    limits,
                )?;
                if let Some(path) = patch.input_path() {
                    self.path(path, limits)?;
                    add(&mut self.cases, 1, limits)?;
                    add(&mut self.case_branches, 1, limits)?;
                }
                for field in patch.prepended_fields.iter().chain(&patch.appended_fields) {
                    self.expression(field, depth + 1, case_depth, input_schema, limits)?;
                }
                for (name, patch) in &patch.field_patches {
                    self.name(name, limits)?;
                    add(&mut self.constructed_fields, patch.insertions.len(), limits)?;
                    for insertion in &patch.insertions {
                        self.expression(insertion, depth + 1, case_depth, input_schema, limits)?;
                    }
                }
            }
            Expression::Unary(unary) => {
                self.expression(&unary.expr, depth + 1, case_depth, input_schema, limits)?
            }
            Expression::Binary(binary) => {
                self.expression(&binary.left, depth + 1, case_depth, input_schema, limits)?;
                self.expression(&binary.right, depth + 1, case_depth, input_schema, limits)?;
            }
            Expression::Variadic(variadic) => {
                if variadic.op == VariadicExpressionOp::Coalesce && variadic.exprs.len() > 1 {
                    // These exact producers coalesce only two typed columns:
                    // path/storageType/pathOrInlineDv strings, or DV offset i32.
                    // Type drift is rejected before any DF expression is built.
                    let [left, right] = variadic.exprs.as_slice() else {
                        return Err(OperationFailure::malformed_response());
                    };
                    let (Expression::Column(left), Expression::Column(right)) = (left, right)
                    else {
                        return Err(OperationFailure::malformed_response());
                    };
                    let left = borrowed_column_type(input_schema, left)
                        .ok_or_else(OperationFailure::malformed_response)?;
                    let right = borrowed_column_type(input_schema, right)
                        .ok_or_else(OperationFailure::malformed_response)?;
                    if left != right {
                        return Err(OperationFailure::malformed_response());
                    }
                    match left {
                        DataType::Primitive(delta_kernel::schema::PrimitiveType::String) => {
                            add(&mut self.coalesce_utf8, 1, limits)?
                        }
                        DataType::Primitive(delta_kernel::schema::PrimitiveType::Integer) => {
                            add(&mut self.coalesce_int32, 1, limits)?
                        }
                        _ => return Err(OperationFailure::malformed_response()),
                    }
                    add(&mut self.cases, 1, limits)?;
                    add(&mut self.case_branches, variadic.exprs.len() - 1, limits)?;
                }
                for expression in &variadic.exprs {
                    self.expression(expression, depth + 1, case_depth, input_schema, limits)?;
                }
            }
            _ => return Err(OperationFailure::malformed_response()),
        }
        Ok(())
    }
    fn predicate(
        &mut self,
        predicate: &Predicate,
        depth: usize,
        case_depth: usize,
        input_schema: &StructType,
        limits: TaskLimits,
    ) -> Result<(), OperationFailure> {
        depth_check(depth, limits)?;
        self.step(1, limits)?;
        add(&mut self.expressions, 1, limits)?;
        match predicate {
            Predicate::BooleanExpression(expression) => {
                self.expression(expression, depth + 1, case_depth, input_schema, limits)?
            }
            Predicate::Not(predicate) => {
                self.predicate(predicate, depth + 1, case_depth, input_schema, limits)?
            }
            Predicate::Unary(unary) => {
                self.expression(&unary.expr, depth + 1, case_depth, input_schema, limits)?
            }
            Predicate::Binary(binary) => {
                self.expression(&binary.left, depth + 1, case_depth, input_schema, limits)?;
                self.expression(&binary.right, depth + 1, case_depth, input_schema, limits)?;
            }
            Predicate::Junction(junction) => {
                add(
                    &mut self.boolean_junctions,
                    junction.preds.len().saturating_sub(1),
                    limits,
                )?;
                for predicate in &junction.preds {
                    self.predicate(predicate, depth + 1, case_depth, input_schema, limits)?;
                }
            }
            _ => return Err(OperationFailure::malformed_response()),
        }
        Ok(())
    }
}
fn add(value: &mut usize, amount: usize, limits: TaskLimits) -> Result<(), OperationFailure> {
    *value = value.checked_add(amount).ok_or_else(|| {
        OperationFailure::from(ResourceExhausted {
            resource: Resource::WorkUnits,
            limit: limits.limit(Resource::WorkUnits),
            observed: usize::MAX,
        })
    })?;
    Ok(())
}
fn check(resource: Resource, observed: usize, limits: TaskLimits) -> Result<(), OperationFailure> {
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
fn depth_check(depth: usize, limits: TaskLimits) -> Result<(), OperationFailure> {
    check(Resource::SchemaDepth, depth, limits)?;
    // Match the decoder's hard recursion ceiling even with maximal caller limits.
    if depth >= 64 {
        return Err(OperationFailure::malformed_response());
    }
    Ok(())
}

/// Error-free borrowed lookup: never formats a rejected ColumnName.
fn borrowed_column_type<'a>(mut schema: &'a StructType, path: &ColumnName) -> Option<&'a DataType> {
    let parts: &[String] = path.as_ref();
    let (last, parents) = parts.split_last()?;
    for part in parents {
        let DataType::Struct(child) = schema.field(part)?.data_type() else {
            return None;
        };
        schema = child;
    }
    Some(schema.field(last)?.data_type())
}

#[cfg(test)]
mod evolution_tests {
    use std::sync::Arc;

    use delta_kernel::plans::ir::nodes::{Aggregate, Filter, NonNullByOperands};
    use delta_kernel::plans::ir::plan::{Plan, PlanNode};
    use delta_kernel::tasks::{FailureKind, FileDescriptor, LogIdentityManifest, ObjectIdentity};
    use rstest::rstest;

    use super::*;
    use crate::json_arrays::tests::observe_allocations;
    use crate::log_store::tests::admitted_plan;

    // AdmittedPlan is immutable. These borrowed views exercise the host's inspection
    // entry with near misses without extending the production admission API.
    pub(crate) trait PlanView {
        fn plan(&self) -> &Plan;
        fn log_identity_manifest(&self) -> Option<&Arc<LogIdentityManifest>>;
        fn sidecar_files(&self) -> &[FileDescriptor];
    }

    impl PlanView for AdmittedPlan {
        fn plan(&self) -> &Plan {
            self.plan()
        }

        fn log_identity_manifest(&self) -> Option<&Arc<LogIdentityManifest>> {
            self.log_identity_manifest()
        }

        fn sidecar_files(&self) -> &[FileDescriptor] {
            self.sidecar_files()
        }
    }

    struct NearMiss<'a> {
        plan: Plan,
        source: &'a AdmittedPlan,
    }

    impl PlanView for NearMiss<'_> {
        fn plan(&self) -> &Plan {
            &self.plan
        }

        fn log_identity_manifest(&self) -> Option<&Arc<LogIdentityManifest>> {
            self.source.log_identity_manifest()
        }

        fn sidecar_files(&self) -> &[FileDescriptor] {
            self.source.sidecar_files()
        }
    }

    fn snapshot_plan(name: &str) -> AdmittedPlan {
        admitted_plan(vec![FileDescriptor {
            path: format!("memory:///table/_delta_log/{name}"),
            size: 512,
            modification_time: 0,
            identity: ObjectIdentity::new([0; 32]),
        }])
    }

    fn aggregate(node: &mut PlanNode) -> &mut Aggregate {
        let Operator::Aggregate(aggregate) = &mut node.op else {
            panic!("expected P&M aggregate");
        };
        aggregate
    }

    #[test]
    fn closed_evolution_admits_the_exact_ungrouped_plan() {
        let plan = snapshot_plan("00000000000000000000.json");
        let (facts, allocations) =
            observe_allocations(|| ClosedPlanFacts::inspect(&plan, TaskLimits::qualification()));
        assert_eq!(allocations, 0);
        let facts = facts.unwrap();
        assert!(!facts.checkpoint);
        assert_eq!(facts.nodes, 2);
        assert_eq!(facts.aggregates, 7);
        assert_eq!(facts.grouping_keys, 0);
        assert!(facts.metadata_count);
    }

    #[rstest]
    #[case::checkpoint("checkpoint")]
    #[case::node_count("node_count")]
    #[case::input_index("input_index")]
    #[case::extra_input("extra_input")]
    #[case::group_by("group_by")]
    fn closed_evolution_refuses_structural_near_misses(#[case] mutation: &str) {
        let admitted = snapshot_plan("00000000000000000000.json");
        let checkpoint;
        let mut view = NearMiss {
            plan: admitted.plan().clone(),
            source: &admitted,
        };
        match mutation {
            "checkpoint" => {
                // Use a real JSON checkpoint leaf so the earlier operator check passes.
                checkpoint = snapshot_plan(
                    "00000000000000000000.checkpoint.98a25ba8-d7db-496c-b7ba-fdb90b15f52b.json",
                );
                let facts =
                    ClosedPlanFacts::inspect(&checkpoint, TaskLimits::qualification()).unwrap();
                assert!(facts.checkpoint);
                assert_eq!(facts.nodes, 2);
                view.plan.nodes[0] = checkpoint.plan().nodes[0].clone();
                view.source = &checkpoint;
            }
            "node_count" => {
                // Four nodes pass the outer count check. The extra filters
                // consume the aggregate without changing its inputs.
                for input in [1, 2] {
                    view.plan.nodes.push(PlanNode::new(
                        Filter {
                            predicate: Arc::new(Predicate::TRUE),
                        },
                        vec![input],
                    ));
                }
            }
            "input_index" => view.plan.nodes[1].inputs[0] = 1,
            "extra_input" => view.plan.nodes[1].inputs.push(0),
            "group_by" => aggregate(&mut view.plan.nodes[1])
                .group_by
                .push(ColumnName::new(["version"])),
            _ => unreachable!(),
        }
        assert_refused_before_lowering(&view);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OrderedCheck {
        Value,
        Sentinel,
        Key,
        Variant,
    }

    #[rstest]
    #[case::max_protocol(0, &["metaData"], "metaData")]
    #[case::max_metadata(1, &["protocol"], "protocol")]
    #[case::max_protocol_version(2, &["metaData", "createdTime"], "metaData")]
    #[case::max_metadata_version(3, &["metaData", "createdTime"], "protocol")]
    #[case::min_metadata(4, &["protocol"], "protocol")]
    #[case::min_metadata_version(5, &["metaData", "createdTime"], "protocol")]
    fn closed_evolution_refuses_each_ordered_aggregate_near_miss(
        #[case] index: usize,
        #[case] other_value: &[&str],
        #[case] other_sentinel: &str,
        #[values(
            OrderedCheck::Value,
            OrderedCheck::Sentinel,
            OrderedCheck::Key,
            OrderedCheck::Variant
        )]
        check: OrderedCheck,
    ) {
        let admitted = snapshot_plan("00000000000000000000.json");
        let Operator::Aggregate(original) = &admitted.plan().nodes[1].op else {
            panic!("expected P&M aggregate");
        };
        let (was_min, before) = ordered_parts(&original.aggs[index]);
        let mut operands = before.clone();
        match check {
            OrderedCheck::Value => operands.value = ColumnName::new(other_value.iter().copied()),
            OrderedCheck::Sentinel => operands.null_sentinel = ColumnName::new([other_sentinel]),
            OrderedCheck::Key => operands.key = ColumnName::new(["metaData", "createdTime"]),
            OrderedCheck::Variant => {}
        }
        let swap = check == OrderedCheck::Variant;
        let replacement = if was_min ^ swap {
            Agg::MinNonNullBy(operands)
        } else {
            Agg::MaxNonNullBy(operands)
        };
        let (is_min, after) = ordered_parts(&replacement);
        assert_eq!(is_min != was_min, swap);
        assert_eq!(after.value != before.value, check == OrderedCheck::Value);
        assert_eq!(
            after.null_sentinel != before.null_sentinel,
            check == OrderedCheck::Sentinel
        );
        assert_eq!(after.key != before.key, check == OrderedCheck::Key);
        assert_aggregate_refused(&admitted, index, replacement, check != OrderedCheck::Value);
    }

    #[rstest]
    #[case::count_path(true)]
    #[case::count_star(false)]
    fn closed_evolution_refuses_count_near_misses(#[case] change_path: bool) {
        let admitted = snapshot_plan("00000000000000000000.json");
        let Operator::Aggregate(original) = &admitted.plan().nodes[1].op else {
            panic!("expected P&M aggregate");
        };
        let Agg::Count(path) = &original.aggs[6] else {
            panic!("expected metadata count");
        };
        let replacement = if change_path {
            let other = ColumnName::new(["metaData", "schemaString"]);
            assert_ne!(*path, other);
            Agg::Count(other)
        } else {
            Agg::CountStar
        };
        assert_aggregate_refused(&admitted, 6, replacement, true);
    }

    fn ordered_parts(agg: &Agg) -> (bool, &NonNullByOperands) {
        match agg {
            Agg::MinNonNullBy(operands) => (true, operands),
            Agg::MaxNonNullBy(operands) => (false, operands),
            _ => panic!("expected an ordered P&M aggregate"),
        }
    }

    fn assert_aggregate_refused(
        admitted: &AdmittedPlan,
        index: usize,
        replacement: Agg,
        preserves_output: bool,
    ) {
        let mut view = NearMiss {
            plan: admitted.plan().clone(),
            source: admitted,
        };
        let Operator::ScanJson(scan) = &admitted.plan().nodes[0].op else {
            panic!("expected P&M JSON source");
        };
        let aggregate = aggregate(&mut view.plan.nodes[1]);
        let original_field = aggregate.schema.field_at_index(index).unwrap();
        let rebuilt = Aggregate::ungrouped(scan.schema.clone())
            .aggregate_as(replacement.clone(), original_field.name().as_str())
            .build()
            .expect("replacement must resolve against the real scan schema");
        if preserves_output {
            assert_eq!(rebuilt.schema.field_at_index(0).unwrap(), original_field);
        }
        aggregate.aggs[index] = replacement;
        assert_refused_before_lowering(&view);
    }

    fn assert_refused_before_lowering(view: &NearMiss<'_>) {
        let (facts, allocations) =
            observe_allocations(|| ClosedPlanFacts::inspect(view, TaskLimits::qualification()));
        assert_eq!(allocations, 0);
        assert_eq!(facts.unwrap_err().kind(), FailureKind::MalformedResponse);
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use std::sync::Arc;

    use datafusion::arrow::array::Int64Array;
    use datafusion::arrow::datatypes::Schema;
    use datafusion::execution::context::SessionContext;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion_datasource_parquet::{
        DefaultParquetFileReaderFactory, ParquetFileReaderFactory,
    };
    use delta_kernel::engine::arrow_conversion::TryIntoArrow;
    use delta_kernel::plans::ir::nodes::Operator;
    use delta_kernel::tasks::{
        CpuSlice, EvaluationKey, FileDescriptor, ObjectIdentity, OperationTask, SnapshotLoadTask,
        TaskId, TaskResponseV1, TaskStep,
    };
    use object_store::ObjectStoreExt;

    use super::*;

    #[tokio::test]
    async fn canonical_checkpoint_and_tail_metadata_plan_is_counted() {
        let limits = TaskLimits::qualification();
        let root = url::Url::parse("memory:///table/").unwrap();
        let log_root = root.join("_delta_log/").unwrap();
        let objects: [(&str, &[u8]); 3] = [
            (
                "00000000000000000005.checkpoint.parquet",
                include_bytes!(
                    "../tests/data/checkpoint_tail/00000000000000000005.checkpoint.parquet"
                ),
            ),
            (
                "00000000000000000006.json",
                include_bytes!("../tests/data/checkpoint_tail/00000000000000000006.json"),
            ),
            (
                "00000000000000000007.json",
                include_bytes!("../tests/data/checkpoint_tail/00000000000000000007.json"),
            ),
        ];
        let files = objects
            .iter()
            .enumerate()
            .map(|(index, (name, bytes))| FileDescriptor {
                path: log_root.join(name).unwrap().to_string(),
                size: bytes.len() as u64,
                modification_time: 0,
                identity: ObjectIdentity::new([index as u8; 32]),
            })
            .collect();
        let id = TaskId::allocate().unwrap();
        let evaluation = EvaluationKey::allocate(id.get()).unwrap();
        let mut task = SnapshotLoadTask::try_new(id, evaluation, &root, Some(7), limits).unwrap();
        let cpu = CpuSlice::new(1024, 1 << 20, 256).unwrap();
        let TaskStep::Execute(list) = task.start(cpu).unwrap() else {
            panic!("listing expected");
        };
        let TaskStep::Execute(request) = task
            .resume(
                list.key,
                Ok(TaskResponseV1::Listing {
                    files,
                    continuation: None,
                }),
                cpu,
            )
            .unwrap()
        else {
            panic!("checkpoint metadata evaluation expected");
        };
        let delta_kernel::tasks::TaskRequestV1::EvaluationStart { plan, .. } = request.operation
        else {
            panic!("evaluation expected");
        };
        let facts = ClosedPlanFacts::inspect(&plan, limits).unwrap();
        assert_eq!(facts.nodes, 4);
        assert_eq!(facts.files, 3);
        assert_eq!(facts.aggregates, 4);
        assert!(!facts.metadata_count);
        let memory = Arc::new(object_store::memory::InMemory::new());
        for (name, bytes) in objects {
            memory
                .put(
                    &object_store::path::Path::from(format!("table/_delta_log/{name}")),
                    bytes::Bytes::copy_from_slice(bytes).into(),
                )
                .await
                .unwrap();
        }
        let store: Arc<dyn object_store::ObjectStore> = memory;
        let reader: Arc<dyn ParquetFileReaderFactory> =
            Arc::new(DefaultParquetFileReaderFactory::new(Arc::clone(&store)));
        let logical = crate::plan::lower_plan(
            plan.plan(),
            Some((
                plan.log_identity_manifest().unwrap(),
                &[],
                &store,
                Some(&reader),
                None,
            )),
        )
        .unwrap();
        let session = SessionContext::new();
        session.register_object_store(ObjectStoreUrl::parse("memory:///").unwrap().as_ref(), store);
        let batches = session
            .execute_logical_plan(logical)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            1
        );
        let Operator::Aggregate(aggregate) = &plan.plan().nodes.last().unwrap().op else {
            panic!("aggregate expected")
        };
        let expected: Schema = aggregate.schema.as_ref().try_into_arrow().unwrap();
        crate::result_schema::rebind(batches[0].clone(), Arc::new(expected)).unwrap();
        for name in ["protocol_version", "metadata_version"] {
            let version = batches[0]
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            assert_eq!(version.value(0), 5);
        }
    }
}
