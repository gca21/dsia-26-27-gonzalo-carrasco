from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from satellites.web import DashboardServer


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
    (output_dir / "run.log").write_text("Pipeline finished correctly\n", encoding="utf-8")

    server = DashboardServer(("127.0.0.1", 0), output_dir)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_dashboard_api_serves_real_pipeline_artifacts(dashboard_server):
    with urlopen(f"{dashboard_server}/") as response:
        page = response.read().decode("utf-8")
    with urlopen(f"{dashboard_server}/api/health") as response:
        health = json.load(response)
    with urlopen(f"{dashboard_server}/api/metrics") as response:
        metrics = json.load(response)
    with urlopen(f"{dashboard_server}/api/predictions") as response:
        predictions = json.load(response)
    with urlopen(f"{dashboard_server}/api/logs") as response:
        logs = json.load(response)

    assert "ORBIT WATCH" in page
    assert "/api/predictions" in page
    assert health["status"] == "ok"
    assert metrics["model"]["f1_macro"] == 0.8
    assert predictions["items"][0]["PROBABILITY"] == 0.95
    assert predictions["items"][0]["EXPLANATION"] == "Explicación de prueba"
    assert logs["lines"] == ["Pipeline finished correctly"]


def test_dashboard_reports_missing_artifacts(dashboard_server, tmp_path):
    empty_server = DashboardServer(("127.0.0.1", 0), tmp_path)
    thread = threading.Thread(target=empty_server.serve_forever)
    thread.start()
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(f"http://127.0.0.1:{empty_server.server_port}/api/metrics")
        assert error.value.code == 503
        assert json.load(error.value)["error"].startswith("Cannot read")
    finally:
        empty_server.shutdown()
        thread.join()
        empty_server.server_close()
