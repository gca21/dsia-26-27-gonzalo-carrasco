from __future__ import annotations

from datetime import time

from satellites.infrastructure.scheduler import DailyPipelineScheduler


def test_scheduled_run_invalidates_cached_model_after_pipeline_success():
    calls = []
    scheduler = DailyPipelineScheduler(
        run_pipeline=lambda: calls.append("pipeline"),
        on_success=lambda: calls.append("invalidate"),
        run_at_utc=time(3, 0),
    )

    scheduler._run_scheduled()

    assert calls == ["pipeline", "invalidate"]
