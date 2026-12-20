import mlflow
import mlflow.sklearn
import pandas as pd
from pycaret.classification import ClassificationExperiment
from sklearn.metrics import accuracy_score, f1_score, recall_score

from config import DATA, MODEL_NAME, MODELS, SEED, TRACKING_URI
from drift import drift_score
from registry import versions


def train():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(MODEL_NAME)
    MODELS.mkdir(exist_ok=True)
    (MODELS / "run_id.txt").unlink(missing_ok=True)
    data = pd.read_csv(DATA / "current.csv")
    experiment = ClassificationExperiment()
    experiment.setup(
        data=data, target="target", session_id=SEED, train_size=0.8,
        fold=3, n_jobs=1, html=False, verbose=False, log_experiment=True,
        experiment_name=MODEL_NAME, log_plots=False,
    )
    best = experiment.compare_models(
        include=["lr", "dt", "rf", "et"], sort="F1", errors="raise", verbose=False
    )
    scores = experiment.pull()
    print(scores)
    scores.to_csv(MODELS / "comparison.csv")

    # Сначала проверка на отложенных 20%, затем обучение на всех новых данных.
    validation = experiment.predict_model(best, verbose=False)
    y, pred = validation["target"], validation["prediction_label"]
    metrics = {
        "validation_f1": f1_score(y, pred),
        "validation_accuracy": accuracy_score(y, pred),
        "validation_recall": recall_score(y, pred),
        "max_ks": drift_score(pd.read_csv(DATA / "reference.csv"), data),
    }
    print(metrics)
    final = experiment.finalize_model(best)
    experiment.save_model(final, str(MODELS / "best_model"), verbose=False)

    # Отдельный запуск для модели, на которую будет ссылаться Registry.
    while mlflow.active_run():
        mlflow.end_run()
    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run(run_name="best_model") as run:
        mlflow.log_param("algorithm", type(best).__name__)
        mlflow.log_params(best.get_params())
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(MODELS / "comparison.csv"))
        mlflow.log_artifact(str(DATA / "current.csv"))
        mlflow.sklearn.log_model(final, "model")
    (MODELS / "run_id.txt").write_text(run.info.run_id)


if __name__ == "__main__":
    active = versions()
    if not active["A"]:
        raise RuntimeError("Сначала нужна базовая модель: python registry.py init")
    if active["B"]:
        print("Кандидат в Staging уже ожидает A/B-теста.")
        raise SystemExit(99)
    train()
