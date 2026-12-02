from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import pandas as pd


class ArtifactRepositoryError(Exception):
    """Error reading or parsing a pipeline artifact."""


class AIClientError(Exception):
    """Error configuring or calling an AI explanation provider."""


class ModelClient(Protocol):
    """Port shared by all AI provider adapters."""

    name: str

    def complete(self, prompt: str) -> str: ...


class AIConfiguration(Protocol):
    ai_provider: str
    hf_model: str | None
    hf_token: str | None
    hf_inference_provider: str | None
    groq_api_key: str | None
    groq_model: str


class PredictionModel(Protocol):
    def predict_one(self, record: dict) -> dict: ...

    def categorical_options(self) -> dict[str, list[str]]: ...


class BatchPredictionModel(PredictionModel, Protocol):
    def predict_batch(self, records: pd.DataFrame) -> pd.DataFrame: ...


class DatasetRepository(Protocol):
    def load(self) -> pd.DataFrame: ...


class DatasetValidator(Protocol):
    def validate(self) -> tuple[pd.DataFrame, pd.DataFrame]: ...


class PipelineTrainer(Protocol):
    TARGET_CLASSES: list[str]

    def train(self, records: pd.DataFrame, output_dir: Path) -> dict: ...


class PipelineDownloader(Protocol):
    def download(self, path: Path) -> int: ...


PredictionExplainer = Callable[[ModelClient, dict, dict], str | None]


class DashboardArtifacts(Protocol):
    def exists(self, name: str) -> bool: ...

    def read_metrics(self) -> dict: ...

    def metrics_updated_at(self) -> str: ...

    def read_predictions(self) -> list[dict]: ...

    def read_logs(self, limit: int = 20) -> list[str]: ...
