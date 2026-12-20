"""Одна заявка на изображение. Правильный ответ остаётся у клиента."""
import argparse

import pandas as pd
import requests

from config import API_URL, DATA, FEATURES, MIN_GROUP_SIZE, REPORTS
from report import analyze, save_report


def send_requests():
    test = pd.read_csv(DATA / "test.csv")
    rows = []
    with requests.Session() as client:
        response = client.get(API_URL + "/status", timeout=10)
        response.raise_for_status()
        state = response.json()
        if not state["A"] or not state["B"]:
            raise RuntimeError("Для теста нужны обе модели в Production и Staging.")
        if state["b_percent"] in (0, 100):
            raise ValueError("Для теста нужны заявки в обе группы.")
        for user_id, row in test.iterrows():
            payload = {"user_id": user_id, "pixels": row[FEATURES].tolist()}
            response = client.post(API_URL + "/predict", json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            if state[result["group"]] != result["version"]:
                raise RuntimeError("Во время теста сменилась версия модели.")
            rows.append({"user_id": user_id, "target": int(row.target), **result})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--promote", action="store_true", help="Применить решение по отчёту")
    args = parser.parse_args()
    if args.promote:
        from registry import finish_test

        # Повторно запросы не отправляем. Решение принимаем по одной выборке.
        results = pd.read_csv(REPORTS / "ab.csv", dtype={"version": str})
        summary = analyze(results)
        a, b = summary["A"], summary["B"]
        if min(a["n"], b["n"]) < MIN_GROUP_SIZE:
            print("Мало данных. Стадии моделей оставлены без изменений.")
        else:
            finish_test(a["version"], b["version"], summary["winner"])
    else:
        from registry import candidate_run

        results = send_requests()
        version = results.loc[results.group == "B", "version"]
        if version.empty:
            raise ValueError("Нет ответов B. Проверьте долю трафика.")
        run = candidate_run(version.iloc[0])
        save_report(results, run.data.metrics["max_ks"], candidate=run.data)
