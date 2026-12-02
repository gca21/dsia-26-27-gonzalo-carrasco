from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from satellites.application.ports import ArtifactRepositoryError


class FileArtifactRepository:
    """Reads monitoring artifacts from a single pipeline output directory."""

    PREDICTION_COLUMNS = {
        "NORAD_CAT_ID",
        "SATNAME",
        "OBJECT_TYPE",
        "PREDICTED_TYPE",
        "PROBABILITY",
        "EXPLANATION",
    }

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def exists(self, name: str) -> bool:
        return (self.output_dir / name).is_file()

    def read_metrics(self) -> dict:
        path = self.output_dir / "metrics.json"
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ArtifactRepositoryError(f"Cannot read {path}: {error}") from error
        if not isinstance(metrics, dict):
            raise ArtifactRepositoryError(f"{path} must contain a JSON object")
        return metrics

    def metrics_updated_at(self) -> str:
        path = self.output_dir / "metrics.json"
        try:
            updated = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        except OSError as error:
            raise ArtifactRepositoryError(f"Cannot inspect {path}: {error}") from error
        return updated.isoformat(timespec="seconds")

    def read_predictions(self) -> list[dict]:
        path = self.output_dir / "predictions.csv"
        try:
            with path.open(newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)
                if not reader.fieldnames or not self.PREDICTION_COLUMNS.issubset(
                    reader.fieldnames
                ):
                    raise ArtifactRepositoryError(
                        "predictions.csv is missing required columns"
                    )
                items: list[dict] = []
                for row in reader:
                    try:
                        probability = float(row["PROBABILITY"])
                    except (TypeError, ValueError) as error:
                        raise ArtifactRepositoryError(
                            "predictions.csv contains an invalid probability"
                        ) from error
                    items.append({**row, "PROBABILITY": probability})
        except (OSError, UnicodeDecodeError) as error:
            raise ArtifactRepositoryError(f"Cannot read {path}: {error}") from error
        return items

    def read_logs(self, limit: int = 20) -> list[str]:
        path = self.output_dir / "run.log"
        try:
            return path.read_text(encoding="utf-8").splitlines()[-limit:]
        except (OSError, UnicodeDecodeError) as error:
            raise ArtifactRepositoryError(f"Cannot read {path}: {error}") from error
