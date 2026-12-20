import json
from datetime import datetime, timezone
from functools import lru_cache

import mlflow.sklearn
from flask import Flask, request

from config import B_PERCENT, FEATURES, LOGS, MODEL_NAME
from registry import versions
from routing import choose_group, predict

app = Flask(__name__)
app.config["B_PERCENT"] = B_PERCENT
LOGS.mkdir(exist_ok=True)


@lru_cache(maxsize=2)
def load_model(version):
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")


@app.after_request
def log_request(response):
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "path": request.path,
        "status": response.status_code,
        "input": request.get_json(silent=True),
        "result": response.get_json(silent=True),
    }
    with (LOGS / "requests.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return response


@app.get("/status")
def status():
    active = versions()
    return {**active, "b_percent": app.config["B_PERCENT"] if active["B"] else 0}


@app.post("/traffic")
def traffic():
    data = request.get_json(silent=True)
    percent = data.get("b_percent") if isinstance(data, dict) else None
    if type(percent) is not int or not 0 <= percent <= 100:
        return {"error": "b_percent must be an integer from 0 to 100"}, 400
    app.config["B_PERCENT"] = percent
    return status()


@app.post("/predict")
def predict_digit():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return {"error": "JSON object required"}, 400
    user_id, pixels = data.get("user_id"), data.get("pixels")
    if type(user_id) is not int or user_id < 0:
        return {"error": "Invalid user_id"}, 400
    if not isinstance(pixels, list) or len(pixels) != len(FEATURES) or not all(
        type(value) is int and 0 <= value <= 16 for value in pixels
    ):
        return {"error": "Expected 64 pixel values from 0 to 16"}, 400

    state = status()
    if not state["A"]:
        return {"error": "No Production model"}, 503
    group = choose_group(user_id, state["b_percent"])
    version = state[group]
    result = predict(load_model(version), pixels)
    return {"group": group, "version": version, **result}


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=False)
