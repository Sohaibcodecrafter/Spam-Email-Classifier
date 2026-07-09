from pathlib import Path

import pytest

from src.config.config import Config
from src.pipeline.prediction_pipeline import PredictionPipeline


def test_configured_model_artifacts_exist():
    config = Config()

    assert Path(config.model_path).exists()
    assert Path(config.feature_path).exists()


def test_prediction_pipeline_loads_model_artifacts():
    pipeline = PredictionPipeline(load_models=True)

    assert pipeline.model is not None
    assert pipeline.feature_transformer is not None


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Congratulations, you won a free prize. Click now!", "Spam"),
        ("Hi, can we meet tomorrow for lunch?", "Ham"),
        ("", "Ham"),
        ("$$$$ !!! @@", "Ham"),
        ("hello " * 1000, "Ham"),
    ],
)
def test_predict_single_email_handles_common_inputs(message, expected):
    pipeline = PredictionPipeline(load_models=True)

    result = pipeline.predict_single_email(message)

    assert result["prediction"] == expected
    assert result["raw_prediction"] in {0, 1}


def test_missing_artifacts_raise_file_not_found(tmp_path):
    pipeline = PredictionPipeline(load_models=False)
    pipeline.config.model_path = tmp_path / "missing_model.pkl"
    pipeline.config.feature_path = tmp_path / "missing_vectorizer.pkl"

    with pytest.raises(FileNotFoundError):
        pipeline._load_models()
