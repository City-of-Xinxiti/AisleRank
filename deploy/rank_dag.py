"""Airflow 2 scheduler. Worker mounts the warehouse and feature repository."""

from datetime import UTC, datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    "rank_hourly",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule="@hourly",
    catchup=False,
    max_active_runs=1,
):
    backfill = BashOperator(
        task_id="backfill",
        bash_command="spark-submit /jobs/spark_features.py /warehouse/events /warehouse/hourly",
    )
    publish = BashOperator(
        task_id="materialize",
        bash_command="cd /jobs/features && feast apply && feast materialize '{{ data_interval_start.isoformat() }}' '{{ data_interval_end.isoformat() }}'",
    )
    backfill >> publish

with DAG(
    "rank_feedback_daily",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
):
    BashOperator(
        task_id="train_live",
        bash_command='python -m aislerank.evaluation.feedback_job --root /warehouse/training --catalog "${RANK_CATALOG_ID:?}"',
    )
