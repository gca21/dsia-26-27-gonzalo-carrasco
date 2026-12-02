from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from satellites.ai.client import AIClientError
from satellites.config import Settings
from satellites.presentation.api_server import parse_args
from satellites.presentation.combined_server import parse_args as parse_combined_args
from satellites.web import DashboardServer


def test_dashboard_api_serves_real_pipeline_artifacts(dashboard_server, monkeypatch):
    monkeypatch.setattr(
        DashboardServer,
        "get_prediction_options",
        lambda _server: {"COUNTRY": ["US"], "SITE": ["AFETR"]},
    )
    with urlopen(f"{dashboard_server}/") as response:
        service_info = json.load(response)
    with urlopen(f"{dashboard_server}/api/health") as response:
        health = json.load(response)
    with urlopen(f"{dashboard_server}/api/metrics") as response:
        metrics = json.load(response)
    with urlopen(f"{dashboard_server}/api/predictions") as response:
        predictions = json.load(response)
    with urlopen(f"{dashboard_server}/api/logs") as response:
        logs = json.load(response)
    with urlopen(f"{dashboard_server}/api/options") as response:
        options = json.load(response)

    assert service_info["service"] == "Orbit Watch API"
    assert "/api/predictions" in service_info["endpoints"]
    assert health["status"] == "ok"
    assert metrics["model"]["f1_macro"] == 0.8
    assert predictions["items"][0]["PROBABILITY"] == 0.95
    assert predictions["items"][0]["EXPLANATION"] == "Explicación de prueba"
    assert logs["lines"] == ["Pipeline finished correctly"]
    assert options["categories"] == {"COUNTRY": ["US"], "SITE": ["AFETR"]}


def test_dashboard_reports_missing_artifacts(tmp_path):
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


def test_api_schedule_arguments_use_a_daily_utc_time(tmp_path):
    args = parse_args([
        "--schedule-pipeline",
        "--data-dir",
        str(tmp_path),
        "--schedule-time-utc",
        "04:15",
    ])

    assert args.schedule_pipeline is True
    assert args.data_dir == tmp_path
    assert args.schedule_time_utc.hour == 4
    assert args.schedule_time_utc.minute == 15


def test_api_port_uses_render_port_environment_variable(monkeypatch):
    monkeypatch.setenv("PORT", "10000")

    args = parse_args([])

    assert args.port == 10000


def test_combined_server_uses_render_port_environment_variable(monkeypatch):
    monkeypatch.setenv("PORT", "10000")

    args = parse_combined_args([])

    assert args.port == 10000


def test_api_schedule_rejects_invalid_time():
    with pytest.raises(SystemExit) as error:
        parse_args(["--schedule-time-utc", "25:00"])

    assert error.value.code == 2


def test_on_demand_prediction_uses_validated_features_and_optional_ai(
    dashboard_server, monkeypatch
):
    class FakePredictor:
        def predict_one(self, record):
            assert record["LAUNCH_YEAR"] == 2020
            assert record["ORBIT_CLASS"] == "LEO"
            return {
                "object_type": "PAYLOAD",
                "probability": 0.9,
                "probabilities": {"PAYLOAD": 0.9, "DEBRIS": 0.05, "ROCKET BODY": 0.05},
            }

    class FakeClient:
        name = "test"

        def complete(self, prompt):
            assert "Predicted type: PAYLOAD" in prompt
            return "Explicación generada para la prueba."

    monkeypatch.setattr(DashboardServer, "get_predictor", lambda _server: FakePredictor())
    monkeypatch.setattr(
        DashboardServer,
        "get_prediction_options",
        lambda _server: {"COUNTRY": ["US"], "SITE": ["AFETR"]},
    )
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(lambda _cls: Settings(ai_provider="mock")),
    )
    client_calls = []

    def fake_get_client(*args, **kwargs):
        client_calls.append((args, kwargs))
        return FakeClient()

    monkeypatch.setattr(
        "satellites.presentation.api_server.get_client",
        fake_get_client,
    )
    payload = {
        "LAUNCH": "2020-05-01",
        "APOGEE": 550,
        "PERIGEE": 540,
        "PERIOD": 95,
        "INCLINATION": 53,
        "COUNTRY": "US",
        "SITE": "AFETR",
        "RCS_SIZE": "SMALL",
    }

    def post_prediction():
        request = Request(
            f"{dashboard_server}/api/predict",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            return json.load(response)

    result = post_prediction()
    assert result["prediction"]["object_type"] == "PAYLOAD"
    assert result["explanation"] is None
    assert result["explanation_provider"] is None
    assert client_calls == []

    payload["explain"] = True
    result = post_prediction()

    assert result["prediction"]["probabilities"]["DEBRIS"] == 0.05
    assert result["explanation"] == "Explicación generada para la prueba."
    assert result["explanation_provider"] == "test"
    assert result["explanation_error"] is None
    assert len(client_calls) == 1


def test_on_demand_prediction_rejects_invalid_or_unexpected_input(dashboard_server):
    payload = {
        "LAUNCH": "2020-05-01",
        "APOGEE": 500,
        "PERIGEE": 600,
        "OBJECT_TYPE": "PAYLOAD",
    }
    request = Request(
        f"{dashboard_server}/api/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with pytest.raises(HTTPError) as error:
        urlopen(request)

    assert error.value.code == 400
    message = json.load(error.value)["error"]
    assert "Campos no admitidos: OBJECT_TYPE" in message


def test_on_demand_prediction_rejects_invalid_orbital_relationship(dashboard_server):
    payload = {"LAUNCH": "2020-05-01", "APOGEE": 500, "PERIGEE": 600}
    request = Request(
        f"{dashboard_server}/api/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with pytest.raises(HTTPError) as error:
        urlopen(request)

    assert error.value.code == 400
    message = json.load(error.value)["error"]
    assert "El objeto no supera la validación del catálogo" in message


def test_on_demand_prediction_rejects_unknown_categories(dashboard_server, monkeypatch):
    monkeypatch.setattr(
        DashboardServer,
        "get_prediction_options",
        lambda _server: {"COUNTRY": ["US"], "SITE": ["AFETR"]},
    )
    payload = {
        "LAUNCH": "2020-05-01",
        "APOGEE": 550,
        "PERIGEE": 540,
        "COUNTRY": "FAKE",
    }
    request = Request(
        f"{dashboard_server}/api/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with pytest.raises(HTTPError) as error:
        urlopen(request)

    assert error.value.code == 400
    assert "COUNTRY debe ser una categoría conocida" in json.load(error.value)["error"]


def test_ai_configuration_error_does_not_hide_the_prediction(dashboard_server, monkeypatch):
    class FakePredictor:
        def predict_one(self, record):
            return {
                "object_type": "DEBRIS",
                "probability": 0.8,
                "probabilities": {"DEBRIS": 0.8, "PAYLOAD": 0.1, "ROCKET BODY": 0.1},
            }

    monkeypatch.setattr(DashboardServer, "get_predictor", lambda _server: FakePredictor())
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(lambda _cls: Settings(ai_provider="hf")),
    )
    payload = {
        "LAUNCH": "2020-05-01",
        "APOGEE": 550,
        "PERIGEE": 540,
        "explain": True,
    }
    request = Request(
        f"{dashboard_server}/api/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request) as response:
        result = json.load(response)

    assert result["prediction"]["object_type"] == "DEBRIS"
    assert result["explanation"] is None
    assert result["explanation_error"] == (
        "La clasificación está lista, pero no se pudo generar la explicación."
    )


def test_ai_provider_failure_is_logged_but_hidden_from_user(
    dashboard_server, monkeypatch, caplog
):
    class FakePredictor:
        def predict_one(self, record):
            return {
                "object_type": "PAYLOAD",
                "probability": 0.9,
                "probabilities": {"PAYLOAD": 0.9, "DEBRIS": 0.05, "ROCKET BODY": 0.05},
            }

    class FailingClient:
        name = "hf"

        def complete(self, prompt):
            raise AIClientError("503: provider rate limit")

    monkeypatch.setattr(DashboardServer, "get_predictor", lambda _server: FakePredictor())
    monkeypatch.setattr(
        Settings,
        "from_env",
        classmethod(lambda _cls: Settings(ai_provider="hf")),
    )
    monkeypatch.setattr(
        "satellites.presentation.api_server.get_client",
        lambda *args, **kwargs: FailingClient(),
    )
    payload = {
        "LAUNCH": "2020-05-01",
        "APOGEE": 550,
        "PERIGEE": 540,
        "explain": True,
    }
    request = Request(
        f"{dashboard_server}/api/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with caplog.at_level("WARNING", logger="satellites.ai.explain"):
        with urlopen(request) as response:
            result = json.load(response)

    assert result["prediction"]["object_type"] == "PAYLOAD"
    assert result["explanation"] is None
    assert result["explanation_error"] == (
        "La clasificación está lista, pero no se pudo generar la explicación."
    )
    assert "503: provider rate limit" in caplog.text
