from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import time

from apscheduler.schedulers.background import BackgroundScheduler

logger = logging.getLogger(__name__)


class DailyPipelineScheduler:
    """Schedules an injected pipeline operation once a day in UTC."""

    def __init__(
        self,
        run_pipeline: Callable[[], None],
        on_success: Callable[[], None],
        run_at_utc: time,
    ) -> None:
        self._run_pipeline = run_pipeline
        self._on_success = on_success
        self._run_at_utc = run_at_utc
        self._scheduler = BackgroundScheduler(timezone="UTC")

    def start(self) -> None:
        self._scheduler.add_job(
            self._run_scheduled,
            trigger="cron",
            hour=self._run_at_utc.hour,
            minute=self._run_at_utc.minute,
            id="daily-satellite-pipeline",
            max_instances=1,
            coalesce=True,
            misfire_grace_time=6 * 60 * 60,
        )
        self._scheduler.start()
        logger.info(
            "Daily pipeline scheduled for %02d:%02d UTC",
            self._run_at_utc.hour,
            self._run_at_utc.minute,
        )

    def shutdown(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)

    def _run_scheduled(self) -> None:
        logger.info("Starting scheduled pipeline execution")
        self._run_pipeline()
        self._on_success()
        logger.info("Scheduled pipeline execution completed")
