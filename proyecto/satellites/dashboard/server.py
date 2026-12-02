from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable
from typing import Any

import requests
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request
from waitress import serve
from werkzeug.exceptions import RequestEntityTooLarge

from satellites.dashboard.api_client import DashboardAPIClient, DashboardAPIError
from satellites.dashboard.ports import DashboardBackend

logger = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 16_384


def create_app(
    backend: DashboardBackend | None = None,
    api_proxy_url: str | None = None,
) -> Flask:
    app = Flask(__name__, static_folder="assets")
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    dashboard_backend = backend if backend is not None else DashboardAPIClient(
        _api_base_url()
    )

    @app.get("/")
    def index():
        return render_template("index.html")

    routes = {
        "health": dashboard_backend.health,
        "metrics": dashboard_backend.metrics,
        "options": dashboard_backend.options,
        "predictions": dashboard_backend.predictions,
        "logs": dashboard_backend.logs,
    }
    for route, operation in routes.items():
        app.add_url_rule(
            f"/dashboard-api/{route}",
            endpoint=f"dashboard_api_{route}",
            view_func=_proxy(operation),
            methods=["GET"],
        )

    if api_proxy_url is not None:
        @app.route("/api/<path:path>", methods=["GET", "POST"])
        def public_api_proxy(path: str) -> Response | tuple[Response, int]:
            headers = (
                {"Content-Type": request.content_type}
                if request.content_type
                else {}
            )
            try:
                upstream = requests.request(
                    request.method,
                    f"{api_proxy_url.rstrip('/')}/api/{path}",
                    data=request.get_data() if request.method == "POST" else None,
                    headers=headers,
                    timeout=5,
                )
            except requests.RequestException as error:
                logger.warning("Public API proxy failed (%s): %s", request.path, error)
                return (
                    jsonify({"error": "La API no está disponible temporalmente."}),
                    502,
                )

            response_headers = {"Cache-Control": "no-store"}
            content_type = upstream.headers.get("Content-Type")
            if content_type:
                response_headers["Content-Type"] = content_type
            return Response(
                upstream.content,
                status=upstream.status_code,
                headers=response_headers,
            )

    @app.post("/dashboard-api/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "La solicitud debe contener un objeto JSON."}), 400
        try:
            return jsonify(dashboard_backend.predict(payload))
        except DashboardAPIError as error:
            return jsonify({"error": str(error)}), error.status_code

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(error):
        logger.warning("Dashboard request exceeded the size limit: %s", error)
        return jsonify({"error": "La solicitud supera el tamaño permitido."}), 413

    return app


def _proxy(operation: Callable[[], Any]) -> Callable[[], Response | tuple[Response, int]]:
    def handle() -> Response | tuple[Response, int]:
        try:
            return jsonify(operation())
        except DashboardAPIError as error:
            return jsonify({"error": str(error)}), error.status_code

    return handle


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the Orbit Watch web dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8501")))
    return parser.parse_args(argv)


def _api_base_url() -> str:
    configured_url = os.getenv("SATELLITES_API_URL")
    if configured_url:
        return configured_url
    host = os.getenv("SATELLITES_API_HOST")
    if host:
        port = os.getenv("SATELLITES_API_PORT", "8000")
        return f"http://{host}:{port}"
    return "http://127.0.0.1:8000"


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logger.info("Orbit Watch dashboard: http://%s:%d", args.host, args.port)
    serve(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
