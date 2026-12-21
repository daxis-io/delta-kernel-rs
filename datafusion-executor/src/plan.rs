//! Conversion from a kernel [`Plan`](KernelPlan) to a DataFusion
//! [`LogicalPlan`](DFLogicalPlan).
//!
//! A DataFusion `LogicalPlan` is the *what* of a query: a tree of relational operators (scans,
//! filters, projections) that names the result without saying how to compute it. DataFusion
//! optimizes that tree and only then lowers it to an `ExecutionPlan`, the runnable form. It is the
//! natural target for a kernel plan, which is likewise declarative.
//!
//! This module owns the walk over a plan's nodes; lowering an individual node is
//! [`crate::operator`].

use std::sync::Arc;

use datafusion::common::DataFusionError;
use datafusion::logical_expr::LogicalPlan as DFLogicalPlan;
use delta_kernel::plans::ir::plan::Plan as KernelPlan;
use itertools::Itertools;

use crate::operator::lower_operator;

/// Lowers a kernel [`Plan`](KernelPlan) into the equivalent DataFusion
/// [`LogicalPlan`](DFLogicalPlan), returning the plan rooted at the kernel plan's terminal node.
///
/// # Errors
/// Returns an error if `plan` has no nodes, or if lowering any individual node fails.
pub(crate) fn to_df_plan(plan: &KernelPlan) -> Result<DFLogicalPlan, DataFusionError> {
    lower_plan(plan, None)
}

#[expect(
    clippy::type_complexity,
    reason = "keep borrowed scan authority together"
)]
pub(crate) fn lower_plan(
    plan: &KernelPlan,
    json: Option<(
        &delta_kernel::tasks::LogIdentityManifest,
        &[delta_kernel::tasks::FileDescriptor],
        &Arc<dyn object_store::ObjectStore>,
        Option<&Arc<dyn datafusion_datasource_parquet::ParquetFileReaderFactory>>,
        Option<&crate::log_store::AdmittedLogStore>,
    )>,
) -> Result<DFLogicalPlan, DataFusionError> {
    // A node is identified by its index, and `nodes` is topologically ordered: every input index is
    // strictly less than the node's own, so a single forward pass leaves each node's inputs already
    // lowered by the time it is reached.
    let mut lowered: Vec<Arc<DFLogicalPlan>> = Vec::with_capacity(plan.nodes.len());
    for (node_index, node) in plan.nodes.iter().enumerate() {
        let op = &node.op;
        let available = lowered.len();
        let invalid_input = |input_index| {
            DataFusionError::Plan(format!(
                "node {node_index} ({op}) references input {input_index}, but only {available} \
                 prior node(s) are available"
            ))
        };
        let inputs: Vec<_> = node
            .inputs
            .iter()
            .map(|&input_index| {
                let Some(input) = lowered.get(input_index) else {
                    return Err(invalid_input(input_index));
                };
                Ok(Arc::clone(input))
            })
            .try_collect()?;
        let logical = match (op, json) {
            (
                delta_kernel::plans::ir::nodes::Operator::ScanJson(scan),
                Some((manifest, _, store, _, projected)),
            ) if inputs.is_empty() => crate::json_scan::lower_scan_json(
                scan,
                manifest,
                Arc::clone(store),
                projected,
                scan.files.first().is_some_and(|file| {
                    file.meta
                        .location
                        .path()
                        .rsplit('/')
                        .next()
                        .is_some_and(|name| name.contains(".checkpoint."))
                }),
            )?,
            (
                delta_kernel::plans::ir::nodes::Operator::ScanParquet(scan),
                Some((manifest, sidecars, _, reader, _)),
            ) if inputs.is_empty() => {
                crate::parquet_scan::lower_checkpoint_leaf(
                    scan,
                    manifest,
                    sidecars,
                    Arc::clone(reader.ok_or_else(|| {
                        DataFusionError::Plan("checkpoint reader is missing".into())
                    })?),
                )?
            }
            (delta_kernel::plans::ir::nodes::Operator::SemiJoin(join), Some(_)) => {
                crate::operator::lower_checkpoint_anti_join(join, &inputs)?
            }
            (delta_kernel::plans::ir::nodes::Operator::UnionAll(_), Some(_)) => {
                lower_operator(op, &inputs)?
            }
            (_, Some(_)) => {
                let schema = node
                    .inputs
                    .first()
                    .and_then(|index| closed_input_schema(plan, *index))
                    .ok_or_else(|| DataFusionError::Plan("closed metadata input schema".into()))?;
                crate::operator::lower_metadata_operator(op, &inputs, schema)?
            }
            _ => lower_operator(op, &inputs)?,
        };
        lowered.push(Arc::new(logical));
    }

    // The terminal node is the last one: no other node consumes it, and its rows are the plan's
    // output.
    match lowered.pop() {
        Some(terminal) => Ok(Arc::unwrap_or_clone(terminal)),
        None => Err(DataFusionError::Plan(
            "cannot lower a plan with no nodes".to_string(),
        )),
    }
}

/// Borrow the exact producer's declared schema through schema-preserving
/// filters. This avoids rebuilding Kernel schemas from Arrow during metadata
/// lowering. Generic operator conversion retains its original round trip.
pub(crate) fn closed_input_schema(
    plan: &KernelPlan,
    mut index: usize,
) -> Option<&delta_kernel::schema::StructType> {
    use delta_kernel::plans::ir::nodes::Operator;
    loop {
        let node = plan.nodes.get(index)?;
        match &node.op {
            Operator::ScanJson(op) => return Some(&op.schema),
            Operator::ScanParquet(op) => return Some(&op.schema),
            Operator::Project(op) => return Some(&op.schema),
            Operator::Aggregate(op) => return Some(&op.schema),
            Operator::Filter(_) => {
                let [parent] = node.inputs.as_slice() else {
                    return None;
                };
                if *parent >= index {
                    return None;
                }
                index = *parent;
            }
            Operator::SemiJoin(_) | Operator::UnionAll(_) => {
                let parent = *node.inputs.first()?;
                if parent >= index {
                    return None;
                }
                index = parent;
            }
            _ => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::assert_batches_eq;
    use datafusion::prelude::SessionContext;
    use delta_kernel::expressions::{
        col, Expression as KernelExpr, Predicate as KernelPredicate, Scalar as KernelScalar,
    };
    use delta_kernel::plans::ir::nodes::{
        Filter as KernelFilter, Project as KernelProject, Values as KernelValues,
    };
    use delta_kernel::plans::ir::plan::PlanNode as KernelPlanNode;
    use delta_kernel::schema::{schema, DataType, StructField, StructType};
    use delta_kernel::PlanBuilder;
    use rstest::rstest;

    use super::*;

    // === Shared helpers ===

    /// A single-field `long` schema named `a`.
    fn test_schema() -> StructType {
        schema! { nullable "a": LONG }
    }

    /// A `Values` node over [`test_schema`] holding `rows` one-column rows.
    fn values_node(rows: Vec<Vec<KernelScalar>>) -> KernelPlanNode {
        KernelPlanNode::new(KernelValues::new(test_schema(), rows), vec![])
    }

    async fn execute(plan: &KernelPlan) -> Result<Vec<RecordBatch>, DataFusionError> {
        SessionContext::new()
            .execute_logical_plan(to_df_plan(plan)?)
            .await?
            .collect()
            .await
    }

    // === Tests ===

    #[test]
    fn empty_plan_is_rejected() {
        let err = to_df_plan(&KernelPlan { nodes: vec![] }).unwrap_err();
        assert!(err.to_string().contains("no nodes"), "{err}");
    }

    #[tokio::test]
    async fn terminal_node_is_the_plans_output() {
        // Two independent sources; the last node is the terminal one, so its rows are the output.
        let plan = KernelPlan {
            nodes: vec![
                values_node(vec![vec![1i64.into()]]),
                values_node(vec![vec![2i64.into()], vec![3i64.into()]]),
            ],
        };
        let batches = execute(&plan).await.unwrap();
        assert_batches_eq!(
            &["+---+", "| a |", "+---+", "| 2 |", "| 3 |", "+---+"],
            &batches
        );
    }

    #[rstest]
    #[case::self_reference(0)]
    #[case::forward_reference(1)]
    #[case::far_out_of_range(42)]
    fn invalid_input_reference_is_rejected(#[case] input_index: usize) {
        let node = KernelPlanNode::new(KernelValues::new(test_schema(), vec![]), vec![input_index]);
        let err = to_df_plan(&KernelPlan { nodes: vec![node] }).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("node 0 (values)"), "{message}");
        assert!(
            message.contains(&format!("references input {input_index}")),
            "{message}"
        );
        assert!(message.contains("0 prior node(s)"), "{message}");
    }

    #[tokio::test]
    async fn filter_plan_executes() {
        let plan = PlanBuilder::values(
            Arc::new(test_schema()),
            vec![vec![KernelScalar::null(DataType::LONG)], vec![2i64.into()]],
        )
        .unwrap()
        .filter(KernelPredicate::is_null(col!("a")))
        .unwrap()
        .build()
        .unwrap();
        let batches = execute(&plan).await.unwrap();
        assert_batches_eq!(&["+---+", "| a |", "+---+", "|   |", "+---+"], &batches);
    }

    #[tokio::test]
    async fn values_project_filter_composes_through_declared_project_schema() {
        let project_schema = Arc::new(
            StructType::try_new([StructField::nullable("projected", DataType::LONG)]).unwrap(),
        );
        let project = KernelProject {
            expr: KernelExpr::struct_from([col!("a")]).into(),
            schema: project_schema,
        };
        let filter = KernelFilter {
            predicate: KernelPredicate::is_not_null(col!("projected")).into(),
        };
        let plan = KernelPlan {
            nodes: vec![
                values_node(vec![vec![1i64.into()]]),
                KernelPlanNode::new(project, vec![0]),
                KernelPlanNode::new(filter, vec![1]),
            ],
        };

        let batches = execute(&plan).await.unwrap();
        assert_batches_eq!(
            &[
                "+-----------+",
                "| projected |",
                "+-----------+",
                "| 1         |",
                "+-----------+",
            ],
            &batches
        );
    }
}
