"""Общий код предсказания для API и контрольного опыта."""
import pandas as pd

from config import FEATURES


def choose_group(user_id, b_percent):
    # Перестановка остатков от 0 до 99. Для одного ID группа стабильна.
    return "B" if (user_id * 37) % 100 < b_percent else "A"


def predict(model, pixels):
    row = pd.DataFrame([pixels], columns=FEATURES)
    probability = float(model.predict_proba(row)[0, 1])
    return {"prediction": int(probability > 0.5), "probability": probability}
