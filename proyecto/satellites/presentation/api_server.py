from __future__ import annotations

import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from satellites.application.dashboard import (
    MAX_REQUEST_BYTES,
    DashboardDataError,
    DashboardService,
    InvalidPredictionError,
)
from satellites.ai.client import get_client
from satellites.config import Settings
from satellites.infrastructure.artifacts import FileArtifactRepository
from satellites.predict import SatellitesPredictor

logger = logging.getLogger(__name__)


class DashboardServer(ThreadingHTTPServer):
    """HTTP transport for the monitoring and prediction application services."""

    def __init__(self, address: tuple[str, int], output_dir: Path) -> None:
        self.output_dir = output_dir
        self._predictor: SatellitesPredictor | None = None
        self._predictor_lock = threading.Lock()
        self._dashboard_service: DashboardService | None = None
        super().__init__(address, DashboardRequestHandler)

    def get_predictor(self) -> SatellitesPredictor:
        if self._predictor is None:
            with self._predictor_lock:
                if self._predictor is None:
                    self._predictor = SatellitesPredictor.load(self.output_dir)
        return self._predictor

    def get_prediction_options(self) -> dict[str, list[str]]:
        categories = self.get_predictor().categorical_options()
        return {field: categories[field] for field in ("COUNTRY", "SITE")}

    def get_dashboard_service(self) -> DashboardService:
        if self._dashboard_service is None:
            self._dashboard_service = DashboardService(
                FileArtifactRepository(self.output_dir),
                predictor_factory=lambda: self.get_predictor(),
                options_factory=lambda: self.get_prediction_options(),
                ai_client_factory=get_client,
                settings_provider=Settings.from_env,
            )
        return self._dashboard_service


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send_json(
                {
                    "service": "Orbit Watch API",
                    "dashboard": "Run `python -m satellites.dashboard.server`",
                    "endpoints": [
                        "/api/health",
                        "/api/metrics",
                        "/api/options",
                        "/api/predictions",
                        "/api/logs",
                        "/api/predict",
                    ],
                }
            )
            return

        routes = {
            "/api/health": self.server.get_dashboard_service().health,
            "/api/metrics": self.server.get_dashboard_service().metrics,
            "/api/options": self.server.get_dashboard_service().options,
            "/api/predictions": self.server.get_dashboard_service().predictions,
            "/api/logs": self.server.get_dashboard_service().logs,
        }
        handler = routes.get(path)
        if handler is None:
            self._send_json({"error": "Endpoint not found"}, status=404)
            return

        try:
            data, status = handler()
        except DashboardDataError as error:
            self._send_json({"error": str(error)}, status=503)
            return
        self._send_json(data, status=status)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/predict":
            self._send_json({"error": "Endpoint not found"}, status=404)
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json(
                {"error": "La solicitud debe usar Content-Type application/json"},
                status=415,
            )
            return
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(
                {"error": "Falta una cabecera Content-Length válida"},
                status=400,
            )
            return
        if content_length < 0:
            self._send_json(
                {"error": "Content-Length no puede ser negativo"},
                status=400,
            )
            return
        if content_length > MAX_REQUEST_BYTES:
            self._send_json(
                {"error": "El cuerpo de la solicitud es demasiado grande"},
                status=413,
            )
            return
        try:
            payload = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            self._send_json({"error": f"JSON inválido: {error}"}, status=400)
            return
        if not isinstance(payload, dict):
            self._send_json({"error": "El cuerpo debe ser un objeto JSON"}, status=400)
            return
        try:
            result = self.server.get_dashboard_service().predict(payload)
        except InvalidPredictionError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        except DashboardDataError as error:
            self._send_json({"error": str(error)}, status=503)
            return
        self._send_json(result)

    def _send_json(self, data: dict, status: int = 200) -> None:
        content = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: object) -> None:
        logger.info("%s - %s", self.address_string(), format % args)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the satellite monitoring API")
    parser.add_argument("--output-dir", type=Path, default=Path("output/run"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    server = DashboardServer((args.host, args.port), output_dir)
    logger.info(
        "Orbit Watch API: http://%s:%d (artifacts: %s)",
        args.host,
        args.port,
        output_dir,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("API server stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    main()
