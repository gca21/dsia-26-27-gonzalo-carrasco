from __future__ import annotations

import json
import threading

import numpy as np
import pandas as pd
import pytest

from satellites.web import DashboardServer
from satellites.train import SatellitesTrainer


@pytest.fixture
def dashboard_server(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "metrics.json").write_text(json.dumps({
        "status": "ok",
        "rows_in": 100,
        "rows_valid": 98,
        "rows_invalid": 2,
        "error_rate": 0.02,
        "model": {"accuracy": 0.9, "f1_macro": 0.8, "baseline_f1_macro": 0.2},
        "predictions": {
            "objects": 1,
            "explained": 1,
            "by_type": {"PAYLOAD": 1},
        },
    }), encoding="utf-8")
    (output_dir / "predictions.csv").write_text(
        "NORAD_CAT_ID,SATNAME,OBJECT_TYPE,PREDICTED_TYPE,PROBABILITY,EXPLANATION\n"
        "123,Demo,UNKNOWN,PAYLOAD,0.95,Explicación de prueba\n",
        encoding="utf-8",
    )
    (output_dir / "model.joblib").write_bytes(b"test-model")
    (output_dir / "run.log").write_text(
        "Pipeline finished correctly\n",
        encoding="utf-8",
    )

    server = DashboardServer(("127.0.0.1", 0), output_dir)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.fixture
def trainer():
    trainer = SatellitesTrainer()
    trainer.N_TREES = 20  # Few trees for testing
    trainer.MIN_ROWS = 100  # The synthetic dataset has only 300 rows
    return trainer


@pytest.fixture
def satellites_synthetic():
    # Create 300 objects from 60 launch events, plus 10 UNKNOWN
    rng = np.random.default_rng(0)
    n = 310
    launch_dates = pd.date_range("2000-01-01", periods=60, freq="30D").strftime("%Y-%m-%d")
    launch = rng.choice(launch_dates, n)
    object_type = np.append(
        rng.choice(["PAYLOAD", "ROCKET BODY", "DEBRIS"], 300, p=[0.3, 0.2, 0.5]),
        ["UNKNOWN"] * 10,
    )
    return pd.DataFrame(
        {
            "NORAD_CAT_ID": np.arange(1, n + 1),
            "SATNAME": [f"OBJECT {i}" for i in range(n)],
            "OBJECT_TYPE": object_type,
            "COUNTRY": rng.choice(["US", "RU", "CN"], n),
            "SITE": rng.choice(["AFETR", "TTMTR", "JSC", "PLMSC"], n),
            "LAUNCH": launch,
            "DECAY": rng.choice([None, "2024-01-01"], n),
            "PERIOD": rng.uniform(90, 120, n),
            "INCLINATION": rng.uniform(0, 100, n),
            "APOGEE": rng.uniform(500, 900, n),
            "PERIGEE": rng.uniform(300, 500, n),
            "LAUNCH_YEAR": [int(d[:4]) for d in launch],
            "ORBIT_CLASS": "LEO",
            "RCS_SIZE": rng.choice([None, "SMALL", "MEDIUM", "LARGE"], n),
        }
    )


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    """Tests never depend on the developer's .env or environment variables"""

    monkeypatch.setattr("satellites.config.load_dotenv", lambda *args, **kwargs: None)
    for name in (
        "SPACETRACK_USER", "SPACETRACK_PASS",
        "AI_PROVIDER", "HF_TOKEN", "HF_MODEL", "HF_INFERENCE_PROVIDER",
        "GROQ_API_KEY", "GROQ_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def raw_csv(satellites_synthetic, tmp_path):
    """Synthetic raw catalog written as csv, like the one the downloader produces"""

    path = tmp_path / "satellites.csv"
    satellites_synthetic.to_csv(path, index=False)
    return path