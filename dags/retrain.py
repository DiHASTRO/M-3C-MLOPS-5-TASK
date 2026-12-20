import subprocess
from datetime import datetime, timezone
from pathlib import Path

from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.operators.bash import BashOperator
from airflow.sensors.python import PythonSensor

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"


def detect_drift():
    # Новая порция данных приходит раз в день. Одной проверки достаточно.
    check = subprocess.run([str(PYTHON), "drift.py"], cwd=ROOT)
    if check.returncode == 99:
        raise AirflowSkipException("Дрейф не превышает порог")
    check.check_returncode()
    return True


with DAG(
    dag_id="digits_retrain",
    start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
) as dag:
    drift = PythonSensor(task_id="check_drift", python_callable=detect_drift)
    train = BashOperator(
        task_id="train_pycaret", cwd=str(ROOT),
        bash_command=".venv/bin/python train.py", skip_on_exit_code=99,
    )
    register = BashOperator(
        task_id="register_staging", cwd=str(ROOT),
        bash_command=".venv/bin/python registry.py register",
    )
    drift >> train >> register
