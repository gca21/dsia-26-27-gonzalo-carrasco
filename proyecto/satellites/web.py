from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class DashboardDataError(Exception):
    """A dashboard artifact is missing or cannot be read."""


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], output_dir: Path) -> None:
        self.output_dir = output_dir
        super().__init__(address, DashboardRequestHandler)


class DashboardRequestHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send_dashboard()
            return

        routes = {
            "/api/health": self._health,
            "/api/metrics": self._metrics,
            "/api/predictions": self._predictions,
            "/api/logs": self._logs,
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

    def _health(self) -> tuple[dict, int]:
        required = ("metrics.json", "predictions.csv", "model.joblib")
        artifacts = {name: (self.server.output_dir / name).is_file() for name in required}
        metrics = None
        if artifacts["metrics.json"]:
            metrics = self._read_metrics()
        healthy = all(artifacts.values()) and metrics.get("status") == "ok"
        return (
            {
                "status": "ok" if healthy else "degraded",
                "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "output_dir": str(self.server.output_dir),
                "artifacts": artifacts,
            },
            200 if healthy else 503,
        )

    def _metrics(self) -> tuple[dict, int]:
        metrics = self._read_metrics()
        metrics["updated_at"] = datetime.fromtimestamp(
            (self.server.output_dir / "metrics.json").stat().st_mtime,
            timezone.utc,
        ).isoformat(timespec="seconds")
        return metrics, 200

    def _predictions(self) -> tuple[dict, int]:
        path = self.server.output_dir / "predictions.csv"
        try:
            with path.open(newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)
                required = {
                    "NORAD_CAT_ID", "SATNAME", "OBJECT_TYPE",
                    "PREDICTED_TYPE", "PROBABILITY", "EXPLANATION",
                }
                if not reader.fieldnames or not required.issubset(reader.fieldnames):
                    raise DashboardDataError("predictions.csv is missing required columns")
                items = []
                for row in reader:
                    try:
                        probability = float(row["PROBABILITY"])
                    except (TypeError, ValueError) as error:
                        raise DashboardDataError(
                            "predictions.csv contains an invalid probability"
                        ) from error
                    items.append({**row, "PROBABILITY": probability})
        except OSError as error:
            raise DashboardDataError(f"Cannot read {path}: {error}") from error
        return {"items": items, "count": len(items)}, 200

    def _logs(self) -> tuple[dict, int]:
        path = self.server.output_dir / "run.log"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise DashboardDataError(f"Cannot read {path}: {error}") from error
        return {"lines": lines[-20:]}, 200

    def _read_metrics(self) -> dict:
        path = self.server.output_dir / "metrics.json"
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise DashboardDataError(f"Cannot read {path}: {error}") from error
        if not isinstance(metrics, dict):
            raise DashboardDataError(f"{path} must contain a JSON object")
        return metrics

    def _send_dashboard(self) -> None:
        path = Path(__file__).with_name("dashboard.html")
        try:
            content = path.read_bytes()
        except OSError as error:
            self._send_json({"error": f"Cannot read dashboard UI: {error}"}, status=500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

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
    parser = argparse.ArgumentParser(description="Serve the satellite monitoring dashboard")
    parser.add_argument("--output-dir", type=Path, default=Path("output/run"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    server = DashboardServer((args.host, args.port), output_dir)
    logger.info("Dashboard: http://%s:%d (artifacts: %s)", args.host, args.port, output_dir)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Dashboard stopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
