import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import app


class ApiTest(unittest.TestCase):
    def test_change_traffic(self):
        client = app.test_client()
        request = {"user_id": 1, "pixels": [0] * 64}
        active = {"A": "1", "B": "2"}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("app.LOGS", Path(folder)),
            patch("app.versions", return_value=active),
            patch("app.load_model") as load,
            patch.dict(app.config, B_PERCENT=50),
        ):
            load.return_value.predict_proba.return_value = np.array([[0.2, 0.8]])
            self.assertEqual(client.post("/predict", json=request).json["version"], "2")
            client.post("/traffic", json={"b_percent": 30})
            self.assertEqual(client.post("/predict", json=request).json["version"], "1")
            self.assertEqual(client.post("/traffic", json={"b_percent": 150}).status_code, 400)
            self.assertEqual(client.post("/predict", json={}).status_code, 400)
            lines = (Path(folder) / "requests.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 5)
