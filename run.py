"""Локальный запуск тех же скриптов, которые вызывает DAG."""
import argparse
import subprocess
import sys

from config import ROOT
from registry import versions


def run(*args):
    task = subprocess.run([sys.executable, *args], cwd=ROOT)
    if task.returncode == 99:
        raise SystemExit(0)
    task.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stable", action="store_true", help="Без сдвига изображений")
    args = parser.parse_args()
    if versions()["B"]:
        print("Кандидат уже в Staging. Данные не изменены.")
        raise SystemExit(0)
    if args.stable:
        run("prepare.py", "--stable")
    else:
        run("prepare.py")
    run("registry.py", "init")
    run("drift.py")
    run("train.py")
    run("registry.py", "register")
