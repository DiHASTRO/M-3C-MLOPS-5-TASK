"""Два периода для обучения и отдельный набор заявок для A/B-теста."""
import argparse

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from config import DATA, FEATURES, SEED


def shift_right(frame):
    images = frame[FEATURES].to_numpy().reshape(-1, 8, 8)
    shifted = np.zeros_like(images)
    shifted[:, :, 1:] = images[:, :, :-1]
    result = frame.copy()
    result[FEATURES] = shifted.reshape(-1, 64)
    return result


def split_data(stable=False):
    x, y = load_digits(return_X_y=True)
    mask = np.isin(y, [3, 8])
    digits = pd.DataFrame(x[mask].astype(int), columns=FEATURES)
    digits["target"] = (y[mask] == 8).astype(int)

    train, test = train_test_split(
        digits, test_size=140, stratify=digits.target, random_state=SEED
    )
    old, current = train_test_split(
        train, test_size=117, stratify=train.target, random_state=SEED
    )
    if not stable:
        current = shift_right(current)
        test = shift_right(test)
    return old, current, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable", action="store_true", help="Сканер без сдвига")
    args = parser.parse_args()
    old, current, test = split_data(args.stable)
    DATA.mkdir(exist_ok=True)
    # После смены Production эталон содержит данные новой модели.
    reference = DATA / "reference.csv"
    if not reference.exists():
        old.to_csv(reference, index=False)
    elif args.stable and not np.array_equal(pd.read_csv(reference), old):
        # После успешного A/B-теста эталон уже относится к новому сканеру.
        current, test = shift_right(current), shift_right(test)
    current.to_csv(DATA / "current.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)
    print(f"Исходное обучение: {len(old)}, новые данные: {len(current)}, A/B: {len(test)}")
