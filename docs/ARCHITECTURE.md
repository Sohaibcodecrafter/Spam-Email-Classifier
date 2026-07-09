# Architecture

## Overview

Spam Email Detection is a classical machine learning application built around a small set of focused layers:

- UI layer: `app.py`
- CLI layer: `train.py`, `predict.py`
- Pipeline layer: `src/pipeline`
- Component layer: `src/components`
- Utility layer: `src/utils`
- Configuration layer: `src/config`
- Artifact layer: `outputs/`

```mermaid
flowchart LR
    UI["Streamlit UI"] --> PredictPipeline["PredictionPipeline"]
    CLITrain["train.py"] --> TrainPipeline["TrainingPipeline"]
    CLIPredict["predict.py"] --> PredictPipeline
    TrainPipeline --> Ingestion["DataIngestion"]
    TrainPipeline --> Transform["DataTransformation"]
    TrainPipeline --> Trainer["ModelTraining"]
    PredictPipeline --> EmailUtils["email_utils"]
    PredictPipeline --> Artifacts["model.pkl + vectorizer.pkl"]
    Trainer --> Artifacts
    Config["Config + ModelConfig"] --> TrainPipeline
    Config --> PredictPipeline
```

## Data Ingestion

`DataIngestion` reads `data/dataset/dataset.csv` with Pandas and stores the DataFrame in `TrainingState.training_data`.

Expected schema:

| Column | Type | Description |
|---|---|---|
| `Category` | string | `spam` or `ham` |
| `Message` | string | Raw message text |

## Data Validation

`DataTransformation` validates that both required columns exist, drops rows where either column is missing, normalizes label casing, and rejects labels outside `spam` and `ham`.

This keeps downstream model training deterministic and prevents confusing conversion errors.

## Data Transformation

Labels are encoded as:

| Original | Encoded |
|---|---:|
| `spam` | `0` |
| `ham` | `1` |

The encoded target is converted to a NumPy integer array before splitting.

## TF-IDF Feature Engineering

The project uses:

```python
TfidfVectorizer(lowercase=True, stop_words="english")
```

Training data is fitted and transformed:

```python
X_train_tfidf = vectorizer.fit_transform(X_train)
```

Test data is only transformed:

```python
X_test_tfidf = vectorizer.transform(X_test)
```

This avoids data leakage from test data into the fitted vocabulary.

## Training Pipeline

```mermaid
flowchart TD
    A["CSV dataset"] --> B["Load with Pandas"]
    B --> C["Validate required columns"]
    C --> D["Normalize labels and messages"]
    D --> E["Encode spam=0, ham=1"]
    E --> F["Stratified train/test split"]
    F --> G["Fit TF-IDF on train"]
    G --> H["Transform test"]
    H --> I["GridSearchCV for each model"]
    I --> J["Evaluate metrics"]
    J --> K["Select best F1-score"]
    K --> L["Persist model and vectorizer"]
    K --> M["Persist CSV metric reports"]
```

Models compared:

- Logistic Regression
- Decision Tree
- Support Vector Machine
- K-Nearest Neighbors
- Random Forest

## Prediction Pipeline

```mermaid
flowchart TD
    A["Input email text"] --> B["clean_text"]
    B --> C["Load vectorizer.pkl"]
    C --> D["Transform input"]
    D --> E["Load SVM_model.pkl"]
    E --> F["Predict numeric label"]
    F --> G["Map 0 to Spam, 1 to Ham"]
```

For MBOX files:

```mermaid
flowchart TD
    A["Uploaded .mbox file"] --> B["mailbox.mbox"]
    B --> C["Extract headers"]
    C --> D["Extract plain/html body"]
    D --> E["Clean text"]
    E --> F["Run prediction per email"]
    F --> G["Build DataFrame"]
    G --> H["Preview and CSV download"]
```

## State Objects

`TrainingState` carries intermediate training outputs between pipeline stages:

- Raw DataFrame
- Transformed DataFrame
- Train/test split
- TF-IDF matrices
- Trained models
- Metrics
- Best model metadata

`PredictionState` is retained for legacy mailbox prediction support.

## Configuration Layer

`Config` stores file locations:

- Training dataset path
- Output base directory
- Model artifact path
- Vectorizer artifact path

`ModelConfig` stores hyperparameter grids used by `GridSearchCV`.

## Logging Layer

`get_logger()` creates one timestamped log file per run under:

```text
logs/<date>/<timestamp>.log
```

The logger records:

- Dataset loading
- Transformation progress
- Training progress
- Model metrics
- Artifact saving
- Prediction progress

## Streamlit Layer

`app.py` provides two tabs:

1. Single email classification.
2. Batch MBOX processing.

The prediction pipeline is cached with `st.cache_resource`, so the model and vectorizer are not reloaded on every UI interaction.

## Artifact Layer

Training produces:

```text
outputs/<timestamp>/
├── models/
│   ├── SVM_model.pkl
│   └── vectorizer.pkl
└── observations/
    ├── best_model_info.csv
    ├── best_parameters.csv
    ├── cross_validation_summary.csv
    ├── model_comparison_summary.csv
    └── model_metadata.csv
```

## Security Boundaries

- Pickle artifacts must be trusted.
- Uploaded MBOX files should be treated as untrusted input.
- Exported CSV text must be sanitized for spreadsheet formula injection.
- Logs should not contain secrets or private email content in production deployments.
