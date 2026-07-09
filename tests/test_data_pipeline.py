import pandas as pd
import pytest

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.utils.state import TrainingState


def test_data_ingestion_loads_csv(tmp_path):
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(
        {
            "Category": ["ham", "spam"],
            "Message": ["hello friend", "win free prize"],
        }
    ).to_csv(dataset_path, index=False)

    ingestion = DataIngestion()
    ingestion.config.training_data_path = dataset_path

    state = ingestion.load_data(TrainingState())

    assert state.training_data is not None
    assert list(state.training_data.columns) == ["Category", "Message"]
    assert len(state.training_data) == 2


def test_data_ingestion_missing_file_raises(tmp_path):
    ingestion = DataIngestion()
    ingestion.config.training_data_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        ingestion.load_data(TrainingState())


def test_transformation_encodes_labels_and_builds_tfidf_features():
    state = TrainingState(
        training_data=pd.DataFrame(
            {
                "Category": ["ham", "spam", "ham", "spam", "ham", "spam"],
                "Message": [
                    "meeting schedule today",
                    "claim free reward now",
                    "lunch meeting tomorrow",
                    "win cash prize today",
                    "project update attached",
                    "urgent prize claim",
                ],
            }
        )
    )

    transformed = DataTransformation().transform_data(state)

    assert transformed.transformed_data is not None
    assert set(transformed.transformed_data["Category"].unique()) == {0, 1}
    assert transformed.X_train_tfidf.shape[0] == len(transformed.y_train)
    assert transformed.X_test_tfidf.shape[0] == len(transformed.y_test)
    assert transformed.X_train_tfidf.shape[1] > 0


def test_transformation_rejects_missing_required_columns():
    state = TrainingState(training_data=pd.DataFrame({"text": ["hello"]}))

    with pytest.raises(ValueError, match="missing required columns"):
        DataTransformation().transform_data(state)


def test_transformation_rejects_unknown_labels():
    state = TrainingState(
        training_data=pd.DataFrame(
            {
                "Category": ["ham", "phishing"],
                "Message": ["hello", "bad link"],
            }
        )
    )

    with pytest.raises(ValueError, match="only 'spam' or 'ham'"):
        DataTransformation().transform_data(state)
