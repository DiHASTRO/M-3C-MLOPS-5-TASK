"""Контрольный опыт без сервисов. Фиксируем алгоритм и меняем только данные."""
import pandas as pd
from sklearn.linear_model import LogisticRegression

from config import FEATURES, ROOT, SEED
from drift import drift_score
from prepare import split_data
from report import save_report
from routing import choose_group, predict


if __name__ == "__main__":
    old, current, test = split_data()
    score = drift_score(old, current)
    print(f"max KS = {score:.4f}")
    models = {}
    for group, data in [("A", old), ("B", current)]:
        models[group] = LogisticRegression(max_iter=1000, random_state=SEED)
        models[group].fit(data[FEATURES], data.target)

    rows = []
    for user_id, (_, row) in enumerate(test.iterrows()):
        group = choose_group(user_id, 50)
        result = predict(models[group], row[FEATURES].tolist())
        rows.append({
            "user_id": user_id, "target": int(row.target), "group": group,
            "version": "LR-" + group, **result,
        })
    save_report(pd.DataFrame(rows), score, ROOT / "example")
