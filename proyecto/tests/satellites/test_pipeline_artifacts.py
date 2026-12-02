from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from satellites.infrastructure.pipeline_artifacts import (
    PipelineExecutionError,
    PublishedPipelineRunner,
)


def _write_candidate(command: list[str]) -> None:
    output_dir = Path(command[command.index("--output-dir") + 1])
    (output_dir / "metrics.json").write_text(
        json.dumps({"status": "ok"}),
        encoding="utf-8",
    )
    for name in (
        "model.joblib",
        "metadata.json",
        "predictions.csv",
        "run.log",
    ):
        (output_dir / name).write_text("", encoding="utf-8")


def test_runner_publishes_only_a_complete_successful_pipeline_run(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "satellites.infrastructure.pipeline_artifacts.subprocess.run",
        lambda command, check: (
            _write_candidate(command) or SimpleNamespace(returncode=0)
        ),
    )
    runner = PublishedPipelineRunner(tmp_path)

    runner.ensure_current()

    assert runner.has_valid_current()
    assert runner.current_path.is_symlink()
    assert (runner.current_path / "model.joblib").is_file()
    assert runner.input_path == tmp_path.resolve() / "source" / "satellites.csv"


def test_failed_pipeline_run_keeps_the_previous_artifacts_published(
    tmp_path, monkeypatch
):
    runner = PublishedPipelineRunner(tmp_path)
    monkeypatch.setattr(
        "satellites.infrastructure.pipeline_artifacts.subprocess.run",
        lambda command, check: (
            _write_candidate(command) or SimpleNamespace(returncode=0)
        ),
    )
    runner.run()
    previous = runner.current_path.resolve()
    monkeypatch.setattr(
        "satellites.infrastructure.pipeline_artifacts.subprocess.run",
        lambda command, check: SimpleNamespace(returncode=1),
    )

    with pytest.raises(PipelineExecutionError, match="status 1"):
        runner.run()

    assert runner.current_path.resolve() == previous
    assert runner.has_valid_current()


def test_runner_rejects_non_success_metrics_without_replacing_current(
    tmp_path, monkeypatch
):
    runner = PublishedPipelineRunner(tmp_path)
    monkeypatch.setattr(
        "satellites.infrastructure.pipeline_artifacts.subprocess.run",
        lambda command, check: (
            _write_candidate(command) or SimpleNamespace(returncode=0)
        ),
    )
    runner.run()
    previous = runner.current_path.resolve()

    def write_failed_metrics(command, check):
        _write_candidate(command)
        output_dir = Path(command[command.index("--output-dir") + 1])
        (output_dir / "metrics.json").write_text(
            json.dumps({"status": "model_gate_failed"}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        "satellites.infrastructure.pipeline_artifacts.subprocess.run",
        write_failed_metrics,
    )

    with pytest.raises(PipelineExecutionError, match="quality gates"):
        runner.run()

    assert runner.current_path.resolve() == previous
