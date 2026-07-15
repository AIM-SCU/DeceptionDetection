from __future__ import annotations

from ..run_context import RunContext
from .io_utils import write_csv_file, write_json_file, write_yaml_file
from .summary_builder import AggregateSummaryResult, build_aggregate_summary


def run_aggregate_stage(context: RunContext) -> AggregateSummaryResult:
    context.prepare()
    artifacts = context.artifacts

    result = build_aggregate_summary(context)

    write_yaml_file(artifacts.run_summary, result.summary)
    write_json_file(artifacts.run_summary_json, result.summary)
    write_csv_file(
        artifacts.run_summary_row,
        fieldnames=result.run_summary_fieldnames,
        rows=(result.run_summary_row,),
    )
    write_csv_file(
        artifacts.primary_metrics_row,
        fieldnames=result.primary_metrics_fieldnames,
        rows=(result.primary_metrics_row,),
    )

    context.logger.info("Stage aggregate: wrote hierarchical summary to %s", artifacts.run_summary)
    context.logger.info("Stage aggregate: wrote JSON summary to %s", artifacts.run_summary_json)
    context.logger.info("Stage aggregate: wrote flat summary row to %s", artifacts.run_summary_row)
    context.logger.info("Stage aggregate: wrote primary metrics row to %s", artifacts.primary_metrics_row)
    return result
