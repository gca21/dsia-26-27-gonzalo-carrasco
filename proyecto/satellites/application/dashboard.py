from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Callable

import pandas as pd

from satellites.ai.explain import explain_prediction_with_error
from satellites.application.ports import (
    AIClientError,
    AIConfiguration,
    ArtifactRepositoryError,
    DashboardArtifacts,
    ModelClient,
    PredictionModel,
)
from satellites.features import DataTransformationError
from satellites.predict import PredictionError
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


class DashboardService:
    """Application use cases for monitoring pipeline artifacts and predictions."""

    def __init__(
        self,
        artifacts: DashboardArtifacts,
        predictor_factory: Callable[[], PredictionModel],
        options_factory: Callable[[], dict[str, list[str]]],
        ai_client_factory: Callable[..., ModelClient],
        settings_provider: Callable[[], AIConfiguration],
    ) -> None:
        self.artifacts = artifacts
        self._predictor_factory = predictor_factory
        self._options_factory = options_factory
        self._ai_client_factory = ai_client_factory
        self._settings_provider = settings_provider

    def health(self) -> tuple[dict, int]:
        required = ("metrics.json", "predictions.csv", "model.joblib")
        artifacts = {
            name: self.artifacts.exists(name)
            for name in required
        }
        try:
            metrics = self.artifacts.read_metrics() if artifacts["metrics.json"] else None
        except ArtifactRepositoryError as error:
            raise DashboardDataError(str(error)) from error
        healthy = (
            all(artifacts.values())
            and metrics is not None
            and metrics.get("status") == "ok"
        )
        return (
            {
                "status": "ok" if healthy else "degraded",
                "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "artifacts": artifacts,
            },
            200 if healthy else 503,
        )

    def metrics(self) -> tuple[dict, int]:
        try:
            metrics = self.artifacts.read_metrics()
            metrics["updated_at"] = self.artifacts.metrics_updated_at()
        except ArtifactRepositoryError as error:
            raise DashboardDataError(str(error)) from error
        return metrics, 200

    def options(self) -> tuple[dict, int]:
        categories = self._get_options()
        return {"categories": categories}, 200

    def predictions(self) -> tuple[dict, int]:
        try:
            items = self.artifacts.read_predictions()
        except ArtifactRepositoryError as error:
            raise DashboardDataError(str(error)) from error
        return {"items": items, "count": len(items)}, 200

    def logs(self) -> tuple[dict, int]:
        try:
            lines = self.artifacts.read_logs()
        except ArtifactRepositoryError as error:
            raise DashboardDataError(str(error)) from error
        return {"lines": lines[-20:]}, 200

    def predict(self, payload: dict[str, object]) -> dict:
        allowed = {
            "LAUNCH",
            "DECAY",
            "APOGEE",
            "PERIGEE",
            "PERIOD",
            "INCLINATION",
            "COUNTRY",
            "SITE",
            "RCS_SIZE",
            "explain",
        }
        unexpected = sorted(set(payload) - allowed)
        if unexpected:
            raise InvalidPredictionError(
                f"Campos no admitidos: {', '.join(unexpected)}"
            )

        missing = [
            field
            for field in REQUIRED_INPUTS
            if field not in payload or payload[field] is None or payload[field] == ""
        ]
        if missing:
            raise InvalidPredictionError(
                f"Faltan campos obligatorios: {', '.join(missing)}"
            )

        explain = payload.get("explain", False)
        if not isinstance(explain, bool):
            raise InvalidPredictionError("'explain' debe ser un valor booleano")

        text_values = self._parse_text_values(payload)
        self._validate_categories(text_values)
        numeric_values = self._parse_numeric_values(payload)
        record = self._validate_record(text_values, numeric_values)
        try:
            prediction = self._predictor_factory().predict_one(record)
        except PredictionError as error:
            raise DashboardDataError(f"Modelo de predicción no disponible: {error}") from error
        except DataTransformationError as error:
            raise InvalidPredictionError(
                f"No se pudo preparar el objeto para predecir: {error}"
            ) from error

        result = {
            "prediction": prediction,
            "explanation": None,
            "explanation_provider": None,
            "explanation_error": None,
        }
        if explain:
            self._add_explanation(result, record, prediction)
        return result

    def _parse_text_values(self, payload: dict[str, object]) -> dict[str, str]:
        fields = ("LAUNCH", "DECAY", "COUNTRY", "SITE", "RCS_SIZE")
        values: dict[str, str] = {}
        for field in fields:
            value = payload.get(field, "")
            if value is None:
                value = ""
            if not isinstance(value, str):
                raise InvalidPredictionError(f"{field} debe ser texto")
            values[field] = value.strip()
        if not values["LAUNCH"]:
            raise InvalidPredictionError("LAUNCH es obligatorio")
        values["RCS_SIZE"] = values["RCS_SIZE"].upper()
        return values

    def _validate_categories(self, values: dict[str, str]) -> None:
        provided = {
            field: values[field]
            for field in ("COUNTRY", "SITE")
            if values[field]
        }
        if provided:
            options = self._get_options()
            for field, value in provided.items():
                if value not in options[field]:
                    raise InvalidPredictionError(
                        f"{field} debe ser una categoría conocida por el modelo"
                    )

        rcs_size = values["RCS_SIZE"]
        if rcs_size and rcs_size not in SatellitesValidator.VALID_RCS_SIZES:
            allowed = ", ".join(SatellitesValidator.VALID_RCS_SIZES)
            raise InvalidPredictionError(
                f"RCS_SIZE debe ser uno de estos valores: {allowed}"
            )

    @staticmethod
    def _parse_numeric_values(
        payload: dict[str, object],
    ) -> dict[str, float | None]:
        values: dict[str, float | None] = {}
        for field in NUMERIC_INPUTS:
            value = payload.get(field)
            if value is None or value == "":
                if field in REQUIRED_INPUTS:
                    raise InvalidPredictionError(f"{field} es obligatorio")
                values[field] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise InvalidPredictionError(f"{field} debe ser un número")
            try:
                number = float(
                    value.replace(",", "") if isinstance(value, str) else value
                )
            except ValueError as error:
                raise InvalidPredictionError(
                    f"{field} debe ser un número"
                ) from error
            if not math.isfinite(number):
                raise InvalidPredictionError(f"{field} debe ser un número finito")
            values[field] = number
        return values

    @staticmethod
    def _validate_record(
        text_values: dict[str, str],
        numeric_values: dict[str, float | None],
    ) -> dict:
        raw_record = {
            "NORAD_CAT_ID": 1,
            "SATNAME": "INTERACTIVE PREDICTION",
            "OBJECT_TYPE": "UNKNOWN",
            "COUNTRY": text_values["COUNTRY"],
            "SITE": text_values["SITE"],
            "LAUNCH": text_values["LAUNCH"],
            "DECAY": text_values["DECAY"],
            **numeric_values,
            "RCS_SIZE": text_values["RCS_SIZE"],
        }
        try:
            valid, invalid = SatellitesValidator(
                pd.DataFrame([raw_record])
            ).validate()
        except DataValidationError as error:
            raise InvalidPredictionError(str(error)) from error
        if len(valid) != 1 or not invalid.empty:
            raise InvalidPredictionError(
                "El objeto no supera la validación del catálogo. Revisa las fechas, "
                "los valores orbitales y la relación entre perigeo y apogeo."
            )
        return valid.iloc[0].to_dict()

    def _add_explanation(
        self,
        result: dict,
        record: dict,
        prediction: dict,
    ) -> None:
        settings = self._settings_provider()
        result["explanation_provider"] = settings.ai_provider
        try:
            client = self._ai_client_factory(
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
            return

        result["explanation_provider"] = client.name
        explanation, explanation_error = explain_prediction_with_error(
            client, record, prediction
        )
        result["explanation"] = explanation
        if explanation_error is not None:
            result["explanation_error"] = EXPLANATION_UNAVAILABLE

    def _get_options(self) -> dict[str, list[str]]:
        try:
            return self._options_factory()
        except PredictionError as error:
            raise DashboardDataError(
                f"No se pudieron cargar las categorías del modelo: {error}"
            ) from error
