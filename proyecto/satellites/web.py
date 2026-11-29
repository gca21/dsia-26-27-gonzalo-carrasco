from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from satellites.ai.client import AIClientError, get_client
from satellites.ai.explain import explain_prediction_with_error
from satellites.config import Settings
from satellites.features import DataTransformationError
from satellites.predict import PredictionError, SatellitesPredictor
from satellites.validator import DataValidationError, SatellitesValidator

logger = logging.getLogger(__name__)

MAX_REQUEST_BYTES = 16_384
NUMERIC_INPUTS = ("APOGEE", "PERIGEE", "PERIOD", "INCLINATION")
REQUIRED_INPUTS = ("LAUNCH", "APOGEE", "PERIGEE")
EXPLANATION_UNAVAILABLE = (
    "La clasificación está lista, pero no se pudo generar la explicación."
)


class DashboardDataError(Exception):
    """A dashboard artifact is missing or cannot be read."""


class InvalidPredictionError(Exception):
    """The submitted object cannot be used for prediction."""


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], output_dir: Path) -> None:
        self.output_dir = output_dir
        self._predictor: SatellitesPredictor | None = None
        self._predictor_lock = threading.Lock()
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
            "/api/options": self._options,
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

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/predict":
            self._send_json({"error": "Endpoint not found"}, status=404)
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json({"error": "La solicitud debe usar Content-Type application/json"}, status=415)
            return
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json({"error": "Falta una cabecera Content-Length válida"}, status=400)
            return
        if content_length < 0:
            self._send_json({"error": "Content-Length no puede ser negativo"}, status=400)
            return
        if content_length > MAX_REQUEST_BYTES:
            self._send_json({"error": "El cuerpo de la solicitud es demasiado grande"}, status=413)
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
            result = self._predict(payload)
        except InvalidPredictionError as error:
            self._send_json({"error": str(error)}, status=400)
            return
        except DashboardDataError as error:
            self._send_json({"error": str(error)}, status=503)
            return
        self._send_json(result, status=200)

    def _health(self) -> tuple[dict, int]:
        required = ("metrics.json", "predictions.csv", "model.joblib")
        artifacts = {name: (self.server.output_dir / name).is_file() for name in required}
        metrics = None
        if artifacts["metrics.json"]:
            metrics = self._read_metrics()
        metrics_status = metrics.get("status") if metrics is not None else None
        healthy = all(artifacts.values()) and metrics_status == "ok"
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

    def _options(self) -> tuple[dict, int]:
        try:
            categories = self.server.get_prediction_options()
        except PredictionError as error:
            raise DashboardDataError(f"No se pudieron cargar las categorías del modelo: {error}") from error
        return {"categories": categories}, 200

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

    def _predict(self, payload: dict[str, object]) -> dict:
        allowed = {
            "LAUNCH", "DECAY", "APOGEE", "PERIGEE", "PERIOD", "INCLINATION",
            "COUNTRY", "SITE", "RCS_SIZE", "explain",
        }
        unexpected = sorted(set(payload) - allowed)
        if unexpected:
            raise InvalidPredictionError(f"Campos no admitidos: {', '.join(unexpected)}")
        missing = [
            field for field in REQUIRED_INPUTS
            if field not in payload or payload[field] is None or payload[field] == ""
        ]
        if missing:
            raise InvalidPredictionError(f"Faltan campos obligatorios: {', '.join(missing)}")
        explain = payload.get("explain", False)
        if not isinstance(explain, bool):
            raise InvalidPredictionError("'explain' debe ser un valor booleano")

        text_fields = ("LAUNCH", "DECAY", "COUNTRY", "SITE", "RCS_SIZE")
        text_values: dict[str, str] = {}
        for field in text_fields:
            value = payload.get(field, "")
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise InvalidPredictionError(f"{field} debe ser texto")
            text_values[field] = value.strip()
        if not text_values["LAUNCH"]:
            raise InvalidPredictionError("LAUNCH es obligatorio")
        provided_categories = {
            field: text_values[field] for field in ("COUNTRY", "SITE") if text_values[field]
        }
        if provided_categories:
            try:
                options = self.server.get_prediction_options()
            except PredictionError as error:
                raise DashboardDataError(
                    f"No se pudieron cargar las categorías del modelo: {error}"
                ) from error
            for field, value in provided_categories.items():
                if value not in options[field]:
                    raise InvalidPredictionError(
                        f"{field} debe ser una categoría conocida por el modelo"
                    )
        rcs_size = text_values["RCS_SIZE"].upper()
        if rcs_size and rcs_size not in SatellitesValidator.VALID_RCS_SIZES:
            allowed_sizes = ", ".join(SatellitesValidator.VALID_RCS_SIZES)
            raise InvalidPredictionError(f"RCS_SIZE debe ser uno de estos valores: {allowed_sizes}")

        numeric_values: dict[str, float | None] = {}
        for field in NUMERIC_INPUTS:
            value = payload.get(field)
            if value is None or value == "":
                if field in REQUIRED_INPUTS:
                    raise InvalidPredictionError(f"{field} es obligatorio")
                numeric_values[field] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise InvalidPredictionError(f"{field} debe ser un número")
            try:
                number = float(value.replace(",", "") if isinstance(value, str) else value)
            except ValueError as error:
                raise InvalidPredictionError(f"{field} debe ser un número") from error
            if not math.isfinite(number):
                raise InvalidPredictionError(f"{field} debe ser un número finito")
            numeric_values[field] = number

        raw_record = {
            "NORAD_CAT_ID": 1,
            "SATNAME": "INTERACTIVE PREDICTION",
            "OBJECT_TYPE": "UNKNOWN",
            "COUNTRY": text_values["COUNTRY"],
            "SITE": text_values["SITE"],
            "LAUNCH": text_values["LAUNCH"],
            "DECAY": text_values["DECAY"],
            **numeric_values,
            "RCS_SIZE": rcs_size,
        }
        try:
            valid, invalid = SatellitesValidator(pd.DataFrame([raw_record])).validate()
        except DataValidationError as error:
            raise InvalidPredictionError(str(error)) from error
        if len(valid) != 1 or not invalid.empty:
            raise InvalidPredictionError(
                "El objeto no supera la validación del catálogo. Revisa las fechas, los "
                "valores orbitales y la relación entre perigeo y apogeo."
            )
        record = valid.iloc[0].to_dict()

        try:
            predictor = self.server.get_predictor()
        except PredictionError as error:
            raise DashboardDataError(f"Modelo de predicción no disponible: {error}") from error
        try:
            prediction = predictor.predict_one(record)
        except DataTransformationError as error:
            raise InvalidPredictionError(f"No se pudo preparar el objeto para predecir: {error}") from error

        result = {
            "prediction": prediction,
            "explanation": None,
            "explanation_provider": None,
            "explanation_error": None,
        }
        if explain:
            settings = Settings.from_env()
            result["explanation_provider"] = settings.ai_provider
            try:
                client = get_client(
                    settings.ai_provider,
                    settings.hf_model,
                    settings.hf_token,
                    settings.hf_inference_provider,
                    groq_api_key=settings.groq_api_key,
                    groq_model=settings.groq_model,
                )
            except AIClientError as error:
                logger.warning("On-demand explanation unavailable: %s", error)
                result["explanation_error"] = EXPLANATION_UNAVAILABLE
            else:
                result["explanation_provider"] = client.name
                explanation, explanation_error = explain_prediction_with_error(
                    client, record, prediction
                )
                result["explanation"] = explanation
                if explanation_error is not None:
                    result["explanation_error"] = EXPLANATION_UNAVAILABLE
        return result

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
