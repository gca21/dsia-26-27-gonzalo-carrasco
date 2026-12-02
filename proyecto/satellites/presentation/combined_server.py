from __future__ import annotations

import argparse
import logging
import os
import threading
from datetime import time
from pathlib import Path

from dotenv import load_dotenv
from waitress import serve

from satellites.dashboard.api_client import DashboardAPIClient
from satellites.dashboard.server import create_app
from satellites.infrastructure.pipeline_artifacts import PublishedPipelineRunner
from satellites.infrastructure.scheduler import DailyPipelineScheduler
from satellites.presentation.api_server import DashboardServer, parse_schedule_time

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve the Orbit Watch API and dashboard together"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8501")))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--schedule-time-utc",
        type=parse_schedule_time,
        default=time(3, 0),
        metavar="HH:MM",
        help="Daily pipeline time in UTC (default: 03:00)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    runner = PublishedPipelineRunner(args.data_dir)
    api_server = DashboardServer(("127.0.0.1", 0), runner.current_path)
    api_url = f"http://127.0.0.1:{api_server.server_port}"
    api_thread = threading.Thread(
        target=api_server.serve_forever,
        name="orbit-watch-api",
        daemon=True,
    )
    scheduler = DailyPipelineScheduler(
        run_pipeline=runner.run,
        on_success=api_server.invalidate_predictor,
        run_at_utc=args.schedule_time_utc,
    )

    api_thread.start()
    scheduler.start()
    threading.Thread(
        target=runner.ensure_current,
        name="initial-pipeline",
        daemon=True,
    ).start()

    dashboard_backend = DashboardAPIClient(api_url)
    logger.info(
        "Orbit Watch dashboard and API: http://%s:%d (artifacts: %s)",
        args.host,
        args.port,
        runner.current_path,
    )
    try:
        serve(
            create_app(dashboard_backend, api_proxy_url=api_url),
            host=args.host,
            port=args.port,
        )
    except KeyboardInterrupt:
        logger.info("Orbit Watch web service stopped")
    finally:
        scheduler.shutdown()
        api_server.shutdown()
        api_thread.join(timeout=5)
        api_server.server_close()


if __name__ == "__main__":
    main()
