from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from satellites.features import DataTransformationError, SatellitesFeatureBuilder
from satellites.train import SatellitesTrainer

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_CONFIG = 2


class PredictionError(Exception):
    """Error loading the model or predicting."""


class SatellitesPredictor:
    """Predicts the type of space objects with a trained model"""

    def __init__(self, model, builder: SatellitesFeatureBuilder | None = None) -> None:
        self.model = model
        self.builder = builder or SatellitesFeatureBuilder()

    @classmethod
    def load(cls, model_dir: Path) -> SatellitesPredictor:
        """Loads the model saved by SatellitesTrainer"""

        model_path = model_dir / SatellitesTrainer.MODEL_FILE
        metadata_path = model_dir / SatellitesTrainer.METADATA_FILE
        if not model_path.exists():
            raise PredictionError(f"Model not found: {model_path}")

        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            trained_with = metadata.get("sklearn_version")
            if trained_with != sklearn.__version__:
                logger.warning(
                    "Model trained with scikit-learn %s, but %s is installed",
                    trained_with, sklearn.__version__,
                )
        else:
            logger.warning("No metadata found, scikit-learn version not checked")

        logger.info("Model loaded from %s", model_path)
        return cls(joblib.load(model_path))

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Returns a copy of df with the predicted type and its probability"""

        X = self.builder.build_features(df)
        probabilities = self.model.predict_proba(X)

        result = df.copy()
        result["PREDICTED_TYPE"] = self.model.classes_[probabilities.argmax(axis=1)]
        result["PROBABILITY"] = probabilities.max(axis=1)
        logger.info(
            "Predicted %d objects: %s",
            len(result), result["PREDICTED_TYPE"].value_counts().to_dict(),
        )
        return result

    def predict_one(self, record: dict) -> dict:
        """Predicts a single object given as a dict of validated columns"""

        X = self.builder.build_features(pd.DataFrame([record]))
        probabilities = self.model.predict_proba(X)[0]
        best = probabilities.argmax()
        return {
            "object_type": str(self.model.classes_[best]),
            "probability": float(probabilities[best]),
            "probabilities": {
                str(label): float(value)
                for label, value in zip(self.model.classes_, probabilities)
            },
        }

    def categorical_options(self) -> dict[str, list[str]]:
        """Returns the categories learned by the fitted preprocessing pipeline"""

        try:
            encoder = (
                self.model.named_steps["preprocess"]
                .named_transformers_["cat"]
                .named_steps["onehot"]
            )
            categories = encoder.categories_
        except (AttributeError, KeyError, IndexError) as error:
            raise PredictionError(
                "The model does not expose its fitted categorical preprocessing"
            ) from error
        if len(categories) != len(self.builder.CATEGORICAL):
            raise PredictionError("The model has an unexpected categorical feature schema")
        return {
            feature: sorted({str(value) for value in values})
            for feature, values in zip(self.builder.CATEGORICAL, categories, strict=True)
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="satellites predict",
        description="Predict satellite object types using an already-trained model",
    )
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="CSV with SATCAT features")
    parser.add_argument("--output", required=True, type=Path, help="Destination predictions CSV")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level="INFO", format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    try:
        predictor = SatellitesPredictor.load(args.model_dir)
        input_data = pd.read_csv(args.input, encoding="utf-8")
        predictions = predictor.predict_batch(input_data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output, index=False)
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        pd.errors.ParserError,
        DataTransformationError,
        PredictionError,
    ) as error:
        logger.error("Prediction failed: %s", error)
        return EXIT_CONFIG

    logger.info("Predictions for %d rows written to %s", len(predictions), args.output)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())