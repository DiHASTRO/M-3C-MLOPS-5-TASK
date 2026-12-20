import pandas as pd
from scipy.stats import ks_2samp

from config import DATA, DRIFT_THRESHOLD, FEATURES


def drift_score(reference, current):
    # Берём статистику D, а не p-value. Проверяем только признаки.
    return max(ks_2samp(reference[col], current[col]).statistic for col in FEATURES)


def check_drift():
    reference = pd.read_csv(DATA / "reference.csv")
    current = pd.read_csv(DATA / "current.csv")
    score = drift_score(reference, current)
    print(f"max KS = {score:.4f}, порог = {DRIFT_THRESHOLD}")
    return score > DRIFT_THRESHOLD


if __name__ == "__main__":
    if not check_drift():
        print("Дрейфа нет. Переобучение пропущено.")
        raise SystemExit(99)
    print("Обнаружен дрейф.")
