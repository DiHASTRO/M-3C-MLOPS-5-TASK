"""Инициализация A, регистрация B и смена версии в MLflow."""
import argparse
import shutil

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from config import DATA, FEATURES, MIN_F1, MODEL_NAME, MODELS, ROOT, SEED, TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)


def versions():
    stages = {"Production": "A", "Staging": "B"}
    active = {"A": None, "B": None}
    for model in MlflowClient().search_model_versions(f"name='{MODEL_NAME}'"):
        if model.current_stage in stages:
            active[stages[model.current_stage]] = str(model.version)
    return active


def move_to(version, stage):
    MlflowClient().transition_model_version_stage(
        name=MODEL_NAME, version=version, stage=stage, archive_existing_versions=True
    )
    print(f"{MODEL_NAME} v{version} -> {stage}")


def init_baseline():
    if versions()["A"]:
        print("Production уже есть.")
        return
    old = pd.read_csv(DATA / "reference.csv")
    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(old[FEATURES], old.target)
    if mlflow.get_experiment_by_name(MODEL_NAME) is None:
        artifacts = (ROOT / "mlruns" / MODEL_NAME).as_uri()
        mlflow.create_experiment(MODEL_NAME, artifact_location=artifacts)
    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run(run_name="baseline") as run:
        mlflow.log_params(model.get_params())
        mlflow.sklearn.log_model(model, "model")
        mlflow.log_artifact(str(DATA / "reference.csv"))
    version = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
    # При первом запуске сравнивать ещё не с чем.
    move_to(version.version, "Production")


def register_candidate():
    run_id = (MODELS / "run_id.txt").read_text().strip()
    run = mlflow.get_run(run_id)
    if run.data.metrics["validation_f1"] < MIN_F1:
        print(f"F1 ниже {MIN_F1}. Кандидат не прошёл проверку.")
        return
    if versions()["B"]:
        raise RuntimeError("В Staging уже есть участник A/B-теста.")
    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    move_to(version.version, "Staging")


def candidate_run(version):
    model = MlflowClient().get_model_version(MODEL_NAME, version)
    return mlflow.get_run(model.run_id)


def finish_test(a, b, winner):
    if versions() != {"A": a, "B": b} or not a or not b:
        raise ValueError("Версии изменились с момента теста.")
    if not winner:
        MlflowClient().transition_model_version_stage(MODEL_NAME, b, "Archived")
        print("Кандидат отклонён. В Production остаётся A.")
        return
    # Берём именно ту выборку, на которой обучили победителя.
    run_id = candidate_run(b).info.run_id
    source = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="current.csv")
    move_to(b, "Production")
    shutil.copyfile(source, DATA / "reference.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "register"])
    args = parser.parse_args()
    if args.action == "init":
        init_baseline()
    else:
        register_candidate()
