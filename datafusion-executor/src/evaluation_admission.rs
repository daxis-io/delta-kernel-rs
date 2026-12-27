//! Staged admission for the concrete task host. All arrays remain unconstructed
//! until the complete execution envelope has been checked and reserved.
use std::mem::size_of;
use std::sync::Arc;

use datafusion::arrow::datatypes::{FieldRef, Schema, SchemaRef};
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use delta_kernel::plans::ir::nodes::Operator;
use delta_kernel::tasks::{
    AccountedEngineData, AdmittedPlan, OperationFailure, Resource, ResourceExhausted, TaskLimits,
};

use crate::closed_plan_facts::ClosedPlanFacts;
use crate::evaluation_page::PageEnvelope;
use crate::log_input::LogInput;

pub(crate) struct PreparedEvaluation {
    pub expected: SchemaRef,
    pub page: PageEnvelope,
    pub peak: usize,
    pub input_rows: usize,
    pub execution_work: usize,
}

/// The initial stage needs only borrowed Kernel types. It covers conversion
/// containers before any Arrow Schema/Field/Fields allocation is attempted.
pub(crate) fn schema_peak(
    plan: &AdmittedPlan,
    limits: TaskLimits,
) -> Result<usize, OperationFailure> {
    let mut bytes = size_of::<Schema>() + size_of::<FieldRef>();
    for node in &plan.plan().nodes {
        let schema = match &node.op {
            Operator::ScanJson(op) => Some(&op.schema),
            Operator::ScanParquet(op) => Some(&op.schema),
            Operator::Project(op) => Some(&op.schema),
            Operator::Aggregate(op) => Some(&op.schema),
            _ => None,
        };
        if let Some(schema) = schema {
            bytes = add(
                bytes,
                crate::schema_conversion_allocation::peak(schema, limits)?,
                limits,
            )?;
        }
    }
    check(bytes, limits)?;
    Ok(bytes)
}

// This specialization relies on the sealed Kernel scan producer, never
// an arbitrary physical plan. Confirm the commit arm and its filter before
// excluding projected {} records. An unfamiliar shape pays the old bound.
fn commit_winners(plan: &AdmittedPlan, facts: &ClosedPlanFacts) -> bool {
    use delta_kernel::expressions::{Expression, JunctionPredicateOp, Predicate, UnaryPredicateOp};
    use delta_kernel::plans::ir::nodes::Agg;
    let nodes = &plan.plan().nodes;
    if !matches!(nodes.len(), 7 | 13)
        || facts.grouping_keys != 1
        || nodes[1].inputs.as_slice() != [0]
        || nodes[2].inputs.as_slice() != [1]
        || nodes[3].inputs.as_slice() != [2]
        || !matches!(nodes[0].op, Operator::ScanJson(_))
        || !matches!(nodes[2].op, Operator::Project(_))
    {
        return false;
    }
    let (Operator::Filter(filter), Operator::Aggregate(aggregate)) = (&nodes[1].op, &nodes[3].op)
    else {
        return false;
    };
    let Predicate::Junction(or) = filter.predicate.as_ref() else {
        return false;
    };
    let [add, remove] = or.preds.as_slice() else {
        return false;
    };
    let nonnull = |pred: &Predicate, name: &str| {
        let Predicate::Not(inner) = pred else {
            return false;
        };
        let Predicate::Unary(test) = inner.as_ref() else {
            return false;
        };
        matches!(test.op, UnaryPredicateOp::IsNull)
            && matches!(test.expr.as_ref(), Expression::Column(path) if path.path() == [name,"path"])
    };
    matches!(or.op, JunctionPredicateOp::Or)
        && nonnull(add, "add")
        && nonnull(remove, "remove")
        && matches!(aggregate.group_by.as_slice(), [key] if key.path() == ["file_action_key"])
        && matches!(aggregate.aggs.as_slice(), [Agg::MaxNonNullBy(o)]
            if *o.value == ["add"] && *o.null_sentinel == ["file_action_key"] && *o.key == ["version"])
}

// Kernel calls the checkpoint the probe. Our pinned planner lowers this
// to CollectLeft LeftAnti, so DataFusion physically builds the checkpoint.
// Account for retained batches, concat and final take, even when the
// projection or the one-batch concat ends up sharing buffers.
fn checkpoint_build_peak(
    schema: &Schema,
    rows: usize,
    bytes: usize,
    limits: TaskLimits,
) -> Result<usize, OperationFailure> {
    use crate::json_arrays::{copy_type_owner_peak, output_type_owner_peak, vec_peak};
    use datafusion::arrow::array::RecordBatch;
    use datafusion::arrow::datatypes::DataType;

    let batches = rows.max(1);
    let tree = |data_type: &DataType| {
        let output = output_type_owner_peak(data_type, rows, bytes, limits)?;
        let headers = output_type_owner_peak(data_type, 1, 0, limits)?
            .checked_mul(batches)
            .ok_or_else(|| overflow(limits))?;
        let concat = copy_type_owner_peak(data_type, rows, bytes, batches, limits)?;
        sum(&[headers, output, concat, output], limits)
    };
    // lower_checkpoint_anti_join flattens the key into four extra
    // columns. Count the full key subtree again for those arrays.
    let key = schema
        .field_with_name("file_action_key")
        .map_err(|_| OperationFailure::malformed_response())?;
    let arrays = tree(&DataType::Struct(schema.fields().clone()))?;
    let keys = tree(key.data_type())?;
    // Count array nodes recursively, including each container and the
    // key copy. ClosedPlanFacts already bounds nesting and schema size.
    fn nodes(ty: &DataType) -> Option<usize> {
        match ty {
            DataType::Struct(fields) => fields
                .iter()
                .try_fold(1usize, |n, f| n.checked_add(nodes(f.data_type())?)),
            DataType::Map(field, _) | DataType::List(field) => {
                nodes(field.data_type())?.checked_add(1)
            }
            _ => Some(1),
        }
    }
    // Account for simultaneous old/new hashbrown tables, aligned controls
    // and a trailing group. Cover both the join index and the set of
    // buffer addresses tracked by RecordBatchMemoryCounter.
    fn table(count: usize, width: usize) -> Option<usize> {
        let buckets = count
            .checked_mul(8)?
            .checked_add(6)?
            .checked_div(7)?
            .checked_next_power_of_two()?
            .max(4);
        buckets
            .checked_mul(width + 1)?
            .checked_add(31)?
            .checked_mul(2)
    }
    let scratch = (|| -> Option<usize> {
        let fields = nodes(&DataType::Struct(schema.fields().clone()))?
            .checked_add(nodes(key.data_type())?)?;
        let buffers = fields.checked_mul(3)?.checked_mul(batches)?;
        let bitmap = rows.checked_add(7)?.checked_div(8)?.checked_add(63)?;
        // Chain, hashes, and the two final selection vectors. A u64
        // covers the narrower indices as well. Include Arrow alignment.
        let indices = vec_peak(rows, size_of::<u64>())?.checked_add(63 * 4)?;
        table(rows, size_of::<(u64, u64)>())?
            .checked_add(table(buffers, size_of::<usize>())?)?
            .checked_add(vec_peak(batches, size_of::<RecordBatch>())?)?
            .checked_add(bitmap.checked_mul(4)?)?
            .checked_add(indices.checked_mul(4)?)
    })()
    .ok_or_else(|| overflow(limits))?;
    sum(&[arrays, keys, scratch], limits)
}

/// Called only under the initial schema/input reservation. Schema conversion
/// is source-preflighted above; this stage constructs no JSON decoder, physical
/// plan, stream, row converter, accumulator or result array.
pub(crate) fn prepare(
    plan: &AdmittedPlan,
    input: &LogInput,
    facts: &ClosedPlanFacts,
    conversions: usize,
    parquet: Option<(usize, usize)>,
    limits: TaskLimits,
) -> Result<PreparedEvaluation, OperationFailure> {
    let retained_json_bytes = input
        .reads
        .iter()
        .try_fold(0usize, |n, r| n.checked_add(r.bytes.len()))
        .ok_or_else(|| overflow(limits))?;
    // A sidecar plan scans the JSON tail, not the checkpoint's protocol,
    // metadata, and sidecar records. Their retained byte owners remain charged.
    let (checkpoint_bytes, checkpoint_records) = if plan.sidecar_files().is_empty() {
        (0, 0)
    } else {
        (input.checkpoint_json_bytes, input.checkpoint_json_records)
    };
    let json_bytes = retained_json_bytes
        .checked_sub(checkpoint_bytes)
        .ok_or_else(|| overflow(limits))?;
    let bytes = json_bytes
        .checked_add(parquet.map_or(0, |(_, decoded_bytes)| decoded_bytes))
        .ok_or_else(|| overflow(limits))?;
    let rows = input
        .framing
        .records
        .checked_sub(checkpoint_records)
        .ok_or_else(|| overflow(limits))?
        .checked_add(parquet.map_or(0, |(rows, _)| rows))
        .ok_or_else(|| overflow(limits))?;
    // A checkpoint is an anti-join probe, never a commit winner. All
    // original records/bytes remain charged for decoding and work. A
    // projected {} cannot pass either IS NOT NULL path test. Count every
    // other record, including removes, duplicate keys and null fields.
    let specialized = commit_winners(plan, facts);
    let excluded = if specialized {
        input.framing.empty_objects
    } else {
        0
    };
    let grouped_rows = input
        .framing
        .records
        .checked_sub(input.checkpoint_json_records)
        .and_then(|r| r.checked_sub(excluded))
        .ok_or_else(OperationFailure::malformed_response)?;
    let grouped_bytes = retained_json_bytes
        .checked_sub(input.checkpoint_json_bytes)
        .ok_or_else(OperationFailure::malformed_response)?;
    let mut decoder = 0;
    let mut states = 0;
    let mut keys = 0;
    let mut checkpoint_build = 0;
    let mut max_headers = 0;
    let mut max_schema = 0;
    let mut terminal_owners = 0;
    let mut expected = None;
    // Keep the entire checkpoint and full backing charge for every
    // possible output page. Even an empty result can have an empty batch.
    let state_rows = if facts.grouping_keys == 0 && facts.aggregates != 0 {
        1
    } else {
        rows.checked_sub(excluded)
            .ok_or_else(OperationFailure::malformed_response)?
            .max(1)
    };
    for (index, node) in plan.plan().nodes.iter().enumerate() {
        let schema = match &node.op {
            Operator::ScanJson(op) => Some(&op.schema),
            Operator::ScanParquet(op) => Some(&op.schema),
            Operator::Project(op) => Some(&op.schema),
            Operator::Aggregate(op) => Some(&op.schema),
            _ => None,
        };
        let Some(schema) = schema else {
            continue;
        };
        let owners = crate::schema_conversion_allocation::peak(schema, limits)?;
        max_schema = max_schema.max(owners);
        let arrow: Schema = schema
            .as_ref()
            .try_into_arrow()
            .map_err(super::json_host::engine_error)?;
        max_headers = max_headers.max(crate::json_arrays::output_owner_peak(&arrow, 1, 0, limits)?);
        if facts.nodes == 13 && index == 8 {
            if plan.plan().nodes[9].inputs.as_slice() != [8, 3] {
                return Err(OperationFailure::malformed_response());
            }
            let (count, payload) =
                parquet.unwrap_or((input.checkpoint_json_records, input.checkpoint_json_bytes));
            checkpoint_build = checkpoint_build_peak(&arrow, count, payload, limits)?;
        }
        match &node.op {
            Operator::ScanJson(_) => {
                // Both a JSON checkpoint and the tail can own a decoder.
                let current =
                    crate::json_arrays::DecoderEnvelope::preflight(&arrow, input.framing, limits)?;
                decoder = add(decoder, current.peak, limits)?;
            }
            Operator::Aggregate(aggregate) => {
                for field in arrow.fields().iter().skip(aggregate.group_by.len()) {
                    let value = if specialized && index == 3 {
                        crate::first_value_allocation::state_input_peak(
                            field.data_type(),
                            grouped_rows,
                            input.framing.max_record_bytes.min(grouped_bytes),
                            grouped_bytes,
                            limits,
                        )?
                    } else {
                        crate::first_value_allocation::state_type_peak(
                            field.data_type(),
                            state_rows,
                            bytes,
                            limits,
                        )?
                    };
                    states = add(
                        states,
                        value.checked_mul(2).ok_or_else(|| overflow(limits))?,
                        limits,
                    )?;
                }
                if !aggregate.group_by.is_empty() {
                    let key = Schema::new(vec![Arc::clone(&arrow.fields()[0])]);
                    keys =
                        crate::row_key_allocation::grouping_owner_peak(&key, rows, bytes, limits)?
                            .checked_mul(2)
                            .ok_or_else(|| overflow(limits))?;
                }
            }
            _ => {}
        }
        if index + 1 == plan.plan().nodes.len() {
            terminal_owners = owners;
            expected = Some(Arc::new(arrow));
        }
    }
    let expected = expected.ok_or_else(OperationFailure::malformed_response)?;
    // Each serial UnionAll partition emits either the commit projection
    // or the unmatched checkpoint rows. No page can mix payloads. Keep
    // the full larger backing on every page and charge all output rows.
    let backing_bytes = if facts.nodes == 13 {
        let nodes = &plan.plan().nodes;
        if nodes[4].inputs.as_slice() != [3]
            || nodes[5].inputs.as_slice() != [4]
            || nodes[7].inputs.as_slice() != [6]
            || nodes[8].inputs.as_slice() != [7]
            || nodes[10].inputs.as_slice() != [9]
            || !matches!(nodes[11].inputs.as_slice(), [5, 10] | [10, 5])
            || nodes[12].inputs.as_slice() != [11]
        {
            return Err(OperationFailure::malformed_response());
        }
        let checkpoint = parquet.map_or(input.checkpoint_json_bytes, |(_, b)| b);
        checkpoint.max(grouped_bytes)
    } else {
        bytes
    };
    let page = PageEnvelope::preflight(
        &expected,
        state_rows,
        backing_bytes,
        terminal_owners,
        limits,
    )?;
    let planning = crate::planning_allocation::preflight(facts, conversions, limits)?;
    let cases = crate::case_allocation::peak(facts, max_headers, max_schema, bytes, limits)?;
    let functions = crate::function_allocation::peak(facts, max_headers, limits)?;
    let store = crate::log_store::AdmittedLogStore::owner_peak(input, facts.json_pulls, limits)?;
    let common = sum(
        &[
            store,
            crate::metadata_session::bootstrap_peak(limits, facts.checkpoint)?,
            crate::evaluation_frames::peak(limits)?,
            crate::execution_aux::peak(limits)?,
            crate::file_pipeline_allocation::peak(facts, limits)?,
        ],
        limits,
    )?;
    // Kernel can retain every emitted one-row scan batch. Charge each page's
    // full aggregate backing, including shared buffers and the lease, until
    // the task transfers/drops its output. There are no more groups than rows.
    let page_owners = page
        .retained
        .checked_add(size_of::<Box<dyn AccountedEngineData>>())
        .and_then(|n| n.checked_mul(state_rows))
        .ok_or_else(|| overflow(limits))?;
    let execution = sum(
        &[
            common,
            planning.retained,
            decoder,
            states,
            checkpoint_build,
            keys,
            cases,
            functions,
            page.rebind_peak,
            page_owners,
        ],
        limits,
    )?;
    // Lowered logical plans/conversion scratch are dropped before execution.
    // They coexist with the physical plan during construction, not with its
    // decoder/aggregate buffers. The driver still owns the admitted request.
    let construction = sum(&[common, conversions, planning.construction], limits)?;
    let peak = execution.max(construction);
    check(peak, limits)?;
    // The two branches share neither execution work nor decoded values.
    // Charge a second pass over the complete commit input, including
    // projected empty objects. Use the full plan's file-walk bound again.
    let mut execution_work = crate::evaluation_work::execution(facts, rows, bytes, limits)?;
    if facts.nodes == 13 {
        let tail_rows = input
            .framing
            .records
            .checked_sub(input.checkpoint_json_records)
            .ok_or_else(OperationFailure::malformed_response)?;
        let replay = crate::evaluation_work::execution(facts, tail_rows, grouped_bytes, limits)?;
        execution_work = execution_work
            .checked_add(replay)
            .ok_or_else(|| ResourceExhausted {
                resource: Resource::WorkUnits,
                limit: limits.limit(Resource::WorkUnits),
                observed: usize::MAX,
            })?;
    }
    Ok(PreparedEvaluation {
        expected,
        page,
        peak,
        input_rows: rows,
        execution_work,
    })
}

pub(crate) fn check(bytes: usize, limits: TaskLimits) -> Result<(), OperationFailure> {
    for resource in [Resource::TaskStateBytes, Resource::MetadataAllocatedBytes] {
        if bytes > limits.limit(resource) {
            return Err(ResourceExhausted {
                resource,
                limit: limits.limit(resource),
                observed: bytes,
            }
            .into());
        }
    }
    Ok(())
}
pub(crate) fn add(a: usize, b: usize, limits: TaskLimits) -> Result<usize, OperationFailure> {
    a.checked_add(b).ok_or_else(|| overflow(limits))
}
fn sum(values: &[usize], limits: TaskLimits) -> Result<usize, OperationFailure> {
    values.iter().try_fold(0, |n, v| add(n, *v, limits))
}
fn overflow(limits: TaskLimits) -> OperationFailure {
    ResourceExhausted {
        resource: Resource::MetadataAllocatedBytes,
        limit: limits.limit(Resource::MetadataAllocatedBytes),
        observed: usize::MAX,
    }
    .into()
}
