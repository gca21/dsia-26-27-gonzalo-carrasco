from __future__ import annotations

from satellites.dashboard.api_client import DashboardAPIClient, DashboardAPIError
from satellites.dashboard.server import MAX_REQUEST_BYTES, create_app
from satellites.web import DashboardServer


def test_flask_dashboard_renders_assets_and_consumes_the_real_backend(
    dashboard_server, monkeypatch
):
    monkeypatch.setattr(
        DashboardServer,
        "get_prediction_options",
        lambda _server: {"COUNTRY": ["US"], "SITE": ["AFETR"]},
    )
    app = create_app(
        DashboardAPIClient(dashboard_server),
        api_proxy_url=dashboard_server,
    )
    app.testing = True

    with app.test_client() as client:
        page = client.get("/")
        css = client.get("/assets/dashboard.css")
        javascript = client.get("/assets/dashboard.js")
        explorer_javascript = client.get("/assets/prediction-explorer.js")
        health = client.get("/dashboard-api/health")
        metrics = client.get("/dashboard-api/metrics")
        predictions = client.get("/dashboard-api/predictions")
        options = client.get("/dashboard-api/options")
        logs = client.get("/dashboard-api/logs")
        public_health = client.get("/api/health")

    assert page.status_code == 200
    assert b"Centro de operaciones" in page.data
    assert b"Explorar objetos" in page.data
    assert b"Clasificar un objeto" in page.data
    assert b"refresh-button" not in page.data
    assert css.status_code == 200
    assert b"@media (max-width: 580px)" in css.data
    assert javascript.status_code == 200
    assert b"createPredictionExplorer" in javascript.data
    assert explorer_javascript.status_code == 200
    assert b"exportCsv" in explorer_javascript.data
    assert b"sortBy" in explorer_javascript.data
    assert b"object-type-filter" in page.data
    assert b"explanation-filter" in page.data
    assert page.data.count(b'data-sort-column=') == 6
    assert health.json["status"] == "ok"
    assert public_health.json["status"] == "ok"
    assert metrics.json["model"]["f1_macro"] == 0.8
    assert predictions.json[0]["SATNAME"] == "Demo"
    assert options.json == {"COUNTRY": ["US"], "SITE": ["AFETR"]}
    assert logs.json == ["Pipeline finished correctly"]


def test_public_api_proxy_forwards_responses_and_validation_errors(dashboard_server):
    app = create_app(
        DashboardAPIClient(dashboard_server),
        api_proxy_url=dashboard_server,
    )

    with app.test_client() as client:
        response = client.get("/api/metrics")
        invalid_prediction = client.post(
            "/api/predict",
            json={
                "LAUNCH": "2020-05-01",
                "APOGEE": 500,
                "PERIGEE": 600,
                "OBJECT_TYPE": "PAYLOAD",
            },
        )

    assert response.status_code == 200
    assert response.json["model"]["f1_macro"] == 0.8
    assert response.headers["Cache-Control"] == "no-store"
    assert invalid_prediction.status_code == 400
    assert "Campos no admitidos: OBJECT_TYPE" in invalid_prediction.json["error"]


def test_public_api_proxy_reports_an_unavailable_internal_api():
    app = create_app(api_proxy_url="http://127.0.0.1:1")

    with app.test_client() as client:
        response = client.get("/api/health")

    assert response.status_code == 502
    assert response.json["error"] == "La API no está disponible temporalmente."


def test_dashboard_resolves_private_api_host_and_render_port(monkeypatch):
    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"status": "ok"}

    def fake_request(method, url, json, timeout):
        calls.append(url)
        return FakeResponse()

    monkeypatch.delenv("SATELLITES_API_URL", raising=False)
    monkeypatch.setenv("SATELLITES_API_HOST", "orbit-watch-api.internal")
    monkeypatch.setenv("SATELLITES_API_PORT", "8000")
    monkeypatch.setattr("satellites.dashboard.api_client.requests.request", fake_request)
    app = create_app()

    with app.test_client() as client:
        response = client.get("/dashboard-api/health")

    assert response.status_code == 200
    assert calls == ["http://orbit-watch-api.internal:8000/api/health"]


def test_dashboard_forwards_prediction_and_preserves_safe_validation_errors():
    class FakeBackend:
        received_payload = None

        def health(self):
            return {}

        def metrics(self):
            return {}

        def options(self):
            return {}

        def predictions(self):
            return []

        def logs(self):
            return []

        def predict(self, payload):
            self.received_payload = payload
            return {"prediction": {"object_type": "DEBRIS", "probability": 0.8}}

    backend = FakeBackend()
    app = create_app(backend)
    app.testing = True
    payload = {"LAUNCH": "2020-05-01", "APOGEE": 550, "PERIGEE": 540}

    with app.test_client() as client:
        result = client.post("/dashboard-api/predict", json=payload)

    assert result.status_code == 200
    assert result.json["prediction"]["object_type"] == "DEBRIS"
    assert backend.received_payload == payload

    class InvalidBackend(FakeBackend):
        def predict(self, _payload):
            raise DashboardAPIError("COUNTRY debe ser una categoría conocida", 400)

    invalid_app = create_app(InvalidBackend())
    with invalid_app.test_client() as client:
        invalid = client.post("/dashboard-api/predict", json=payload)

    assert invalid.status_code == 400
    assert invalid.json["error"] == "COUNTRY debe ser una categoría conocida"


def test_dashboard_rejects_non_object_prediction_payloads():
    app = create_app()

    with app.test_client() as client:
        response = client.post("/dashboard-api/predict", json=["not", "an", "object"])

    assert response.status_code == 400
    assert response.json["error"] == "La solicitud debe contener un objeto JSON."


def test_dashboard_limits_prediction_request_size():
    app = create_app()

    with app.test_client() as client:
        response = client.post(
            "/dashboard-api/predict",
            data=b" " * (MAX_REQUEST_BYTES + 1),
            content_type="application/json",
        )

    assert response.status_code == 413
    assert response.json["error"] == "La solicitud supera el tamaño permitido."
