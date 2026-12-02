from __future__ import annotations

import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)


class DashboardAPIError(Exception):
    """A user-safe error communicating with the Orbit Watch API."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class DashboardAPIClient:
    """HTTP adapter used by the web dashboard to consume the backend API."""

    def __init__(
        self,
        base_url: str,
        timeout: float = 5.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = session

    def health(self) -> dict:
        return self._get("/api/health", allow_degraded=True)

    def metrics(self) -> dict:
        return self._get("/api/metrics")

    def options(self) -> dict[str, list[str]]:
        result = self._get("/api/options")
        categories = result.get("categories")
        if not isinstance(categories, dict):
            raise DashboardAPIError("El backend devolvió opciones con un formato no válido.")
        return categories

    def predictions(self) -> list[dict]:
        result = self._get("/api/predictions")
        items = result.get("items")
        if not isinstance(items, list):
            raise DashboardAPIError("El backend devolvió predicciones con un formato no válido.")
        return items

    def logs(self) -> list[str]:
        result = self._get("/api/logs")
        lines = result.get("lines")
        if not isinstance(lines, list):
            raise DashboardAPIError("El backend devolvió logs con un formato no válido.")
        return [str(line) for line in lines]

    def predict(self, payload: dict[str, Any]) -> dict:
        return self._request("POST", "/api/predict", payload=payload)

    def _get(self, path: str, allow_degraded: bool = False) -> dict:
        return self._request("GET", path, allow_degraded=allow_degraded)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        allow_degraded: bool = False,
    ) -> dict:
        try:
            request = self._session.request if self._session else requests.request
            response = request(
                method,
                f"{self.base_url}{path}",
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as error:
            logger.warning("Dashboard API request failed (%s %s): %s", method, path, error)
            raise DashboardAPIError(
                "No se puede conectar con el backend. Comprueba que la API está iniciada."
            ) from error

        try:
            result = response.json()
        except ValueError as error:
            logger.warning(
                "Dashboard API returned non-JSON data (%s %s, HTTP %d)",
                method,
                path,
                response.status_code,
            )
            raise DashboardAPIError(
                "El backend devolvió una respuesta inesperada."
            ) from error
        if not isinstance(result, dict):
            raise DashboardAPIError("El backend devolvió una respuesta con formato no válido.")

        if response.status_code < 400 or (
            allow_degraded and response.status_code == 503
        ):
            return result
        if 400 <= response.status_code < 500:
            message = result.get("error")
            if isinstance(message, str):
                raise DashboardAPIError(message, response.status_code)
            raise DashboardAPIError(
                "La API rechazó la solicitud. Revisa los datos enviados.",
                response.status_code,
            )

        logger.error(
            "Dashboard API failed (%s %s, HTTP %d)",
            method,
            path,
            response.status_code,
        )
        raise DashboardAPIError(
            "El backend no pudo completar la solicitud. Revisa los logs del servidor."
        )
