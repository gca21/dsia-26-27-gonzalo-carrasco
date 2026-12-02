from __future__ import annotations

import requests
import pytest

from satellites.dashboard.api_client import DashboardAPIClient, DashboardAPIError


class FakeResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self.payload = payload

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, response: FakeResponse | None = None, error=None) -> None:
        self.response = response
        self.error = error
        self.calls = []

    def request(self, method, url, json, timeout):
        self.calls.append((method, url, json, timeout))
        if self.error:
            raise self.error
        return self.response


def test_api_client_reads_successful_response_and_uses_configured_timeout():
    session = FakeSession(FakeResponse(200, {"categories": {"COUNTRY": ["US"]}}))
    client = DashboardAPIClient("http://api.test/", timeout=2.5, session=session)

    result = client.options()

    assert result == {"COUNTRY": ["US"]}
    assert session.calls == [
        ("GET", "http://api.test/api/options", None, 2.5)
    ]


def test_default_api_transport_uses_a_fresh_requests_call(monkeypatch):
    calls = []

    def fake_request(method, url, json, timeout):
        calls.append((method, url, json, timeout))
        return FakeResponse(200, {"status": "ok"})

    monkeypatch.setattr("satellites.dashboard.api_client.requests.request", fake_request)
    client = DashboardAPIClient("http://api.test", timeout=1.5)

    assert client.health() == {"status": "ok"}
    assert calls == [("GET", "http://api.test/api/health", None, 1.5)]


def test_api_client_keeps_degraded_health_available_to_the_dashboard():
    session = FakeSession(FakeResponse(503, {"status": "degraded", "artifacts": {}}))
    client = DashboardAPIClient("http://api.test", session=session)

    assert client.health()["status"] == "degraded"


def test_api_client_hides_server_errors_but_preserves_user_validation_errors():
    server_client = DashboardAPIClient(
        "http://api.test",
        session=FakeSession(FakeResponse(503, {"error": "Internal path /secret"})),
    )
    with pytest.raises(DashboardAPIError, match="Revisa los logs"):
        server_client.metrics()

    input_client = DashboardAPIClient(
        "http://api.test",
        session=FakeSession(FakeResponse(400, {"error": "APOGEE es obligatorio"})),
    )
    with pytest.raises(DashboardAPIError, match="APOGEE es obligatorio") as error:
        input_client.predict({})
    assert error.value.status_code == 400


def test_api_client_reports_backend_unavailable_without_leaking_transport_details():
    session = FakeSession(error=requests.ConnectionError("private endpoint details"))
    client = DashboardAPIClient("http://api.test", session=session)

    with pytest.raises(DashboardAPIError, match="Comprueba que la API está iniciada"):
        client.health()
