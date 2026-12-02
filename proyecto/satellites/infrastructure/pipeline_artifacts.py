from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


class PipelineExecutionError(RuntimeError):
    """A pipeline run could not be published as the current artifact set."""


class PublishedPipelineRunner:
    """Runs the existing CLI into versioned storage and atomically publishes it."""

    REQUIRED_ARTIFACTS = (
        "metrics.json",
        "model.joblib",
        "metadata.json",
        "predictions.csv",
        "run.log",
    )

    def __init__(self, data_dir: Path, retention: int = 3) -> None:
        if retention < 1:
            raise ValueError("retention must be at least one")
        self.data_dir = data_dir.resolve()
        self.input_path = self.data_dir / "source" / "satellites.csv"
        self.runs_dir = self.data_dir / "runs"
        self.current_path = self.data_dir / "current"
        self.retention = retention
        self._lock = threading.Lock()

    def has_valid_current(self) -> bool:
        if not self.current_path.is_dir():
            return False
        try:
            metrics = json.loads(
                (self.current_path / "metrics.json").read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        return (
            isinstance(metrics, dict)
            and metrics.get("status") == "ok"
            and all(
                (self.current_path / name).is_file()
                for name in self.REQUIRED_ARTIFACTS
            )
        )

    def ensure_current(self) -> None:
        if not self.has_valid_current():
            self.run()

    def run(self) -> None:
        with self._lock:
            self.input_path.parent.mkdir(parents=True, exist_ok=True)
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            self._prune_runs()

            run_id = (
                datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                + "-"
                + uuid.uuid4().hex[:8]
            )
            candidate = self.runs_dir / run_id
            candidate.mkdir()
            command = [
                sys.executable,
                "-m",
                "satellites.cli",
                "--input",
                str(self.input_path),
                "--output-dir",
                str(candidate),
            ]
            logger.info("Starting pipeline run %s", run_id)
            try:
                result = subprocess.run(command, check=False)
                if result.returncode != 0:
                    raise PipelineExecutionError(
                        f"Pipeline CLI exited with status {result.returncode}"
                    )
                self._validate_candidate(candidate)
                self._publish(candidate)
                logger.info("Published pipeline run %s", run_id)
            finally:
                self._prune_runs()

    def _validate_candidate(self, candidate: Path) -> None:
        missing = [
            name for name in self.REQUIRED_ARTIFACTS
            if not (candidate / name).is_file()
        ]
        if missing:
            raise PipelineExecutionError(
                f"Pipeline run is missing required artifacts: {', '.join(missing)}"
            )
        try:
            metrics = json.loads(
                (candidate / "metrics.json").read_text(encoding="utf-8")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise PipelineExecutionError("Pipeline metrics are invalid") from error
        if not isinstance(metrics, dict) or metrics.get("status") != "ok":
            raise PipelineExecutionError("Pipeline quality gates did not pass")

    def _publish(self, candidate: Path) -> None:
        if self.current_path.exists() and not self.current_path.is_symlink():
            raise PipelineExecutionError(
                f"Refusing to replace non-symlink artifact path: {self.current_path}"
            )
        temporary_link = self.data_dir / f".current-{uuid.uuid4().hex}"
        try:
            os.symlink(
                os.path.relpath(candidate, self.data_dir),
                temporary_link,
                target_is_directory=True,
            )
            os.replace(temporary_link, self.current_path)
        finally:
            if temporary_link.is_symlink():
                temporary_link.unlink()

    def _prune_runs(self) -> None:
        try:
            current_target = self.current_path.resolve(strict=True)
        except OSError:
            current_target = None
        runs = sorted(
            (path for path in self.runs_dir.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        )
        retained = set()
        if current_target is not None:
            retained.add(current_target)
        for path in runs:
            if len(retained) >= self.retention:
                break
            retained.add(path)
        for path in runs:
            if path in retained:
                continue
            try:
                shutil.rmtree(path)
            except OSError:
                logger.exception("Could not remove expired pipeline artifacts at %s", path)
