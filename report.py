"""Сравнение двух независимых групп. Основная метрика — accuracy."""
import numpy as np
from jinja2 import Environment, FileSystemLoader
from scipy.stats import chi2_contingency, fisher_exact, ttest_ind
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

from config import ALPHA, DRIFT_THRESHOLD, MIN_F1, MIN_GROUP_SIZE, REPORTS, ROOT


def group_metrics(group):
    if group.version.nunique() != 1 or group.target.nunique() != 2:
        raise ValueError("В каждой группе нужны одна версия и оба класса.")
    y, pred = group.target, group.prediction
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "version": str(group.version.iloc[0]),
        "n": len(group),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "auc": roc_auc_score(y, group.probability),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "errors": fp + fn,
        "loss": np.mean((y - group.probability) ** 2),
    }


def analyze(rows):
    if rows.user_id.duplicated().any() or set(rows.group) != {"A", "B"}:
        raise ValueError("Нужны две группы и одна заявка на каждый ID.")
    a_rows = rows[rows.group == "A"]
    b_rows = rows[rows.group == "B"]
    a, b = group_metrics(a_rows), group_metrics(b_rows)

    # В таблице 2×2 столбцы соответствуют верным и ошибочным ответам.
    table = np.array([[g["n"] - g["errors"], g["errors"]] for g in (a, b)])
    if 0 in table.sum(axis=0):
        test, p = "Нет различий", 1.0
    else:
        _, p, _, expected = chi2_contingency(table, correction=False)
        test = "Критерий χ² Пирсона"
        if expected.min() < 5:
            test = "Точный критерий Фишера"
            _, p = fisher_exact(table)

    # Дополнительная проверка качества вероятностей по ошибке Брайера.
    loss_a = (a_rows.target - a_rows.probability) ** 2
    loss_b = (b_rows.target - b_rows.probability) ** 2
    p_loss = None
    if loss_a.var() > 0 or loss_b.var() > 0:
        p_loss = ttest_ind(loss_a, loss_b, equal_var=False).pvalue
    winner = (
        min(a["n"], b["n"]) >= MIN_GROUP_SIZE
        and b["accuracy"] > a["accuracy"]
        and b["recall"] >= a["recall"]
        and p < ALPHA
    )
    return {
        "A": a, "B": b, "test": test, "p": p, "p_loss": p_loss,
        "winner": winner, "delta": 100 * (b["accuracy"] - a["accuracy"]),
    }


def save_report(rows, ks, output=REPORTS, candidate=None):
    result = analyze(rows)
    output.mkdir(exist_ok=True)
    rows.to_csv(output / "ab.csv", index=False)
    env = Environment(loader=FileSystemLoader(ROOT), autoescape=True,
                      trim_blocks=True, lstrip_blocks=True)
    slides = env.get_template("slides.html").render(
        **result, candidate=candidate, ks=ks, threshold=DRIFT_THRESHOLD, min_f1=MIN_F1,
        min_group=MIN_GROUP_SIZE, alpha=ALPHA,
    )
    (output / "slides.html").write_text(slides, encoding="utf-8")
    for group in ("A", "B"):
        g = result[group]
        print(f"{group} (n={g['n']}) accuracy={g['accuracy']:.3f}, recall={g['recall']:.3f}")
    print(f"{result['test']}, p={result['p']:.4g}")
    print("B прошла проверку" if result["winner"] else "Оставить A")
    print(output / "slides.html")
