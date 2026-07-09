# Spam Email Detection

Production-grade Spam Email Detection system built with Python, Scikit-learn, TF-IDF, SVM, Streamlit, and batch email processing support.

## Problem Statement

Email inboxes receive a mix of legitimate messages and unwanted spam. This project trains a supervised machine learning model to classify text as:

- `Spam`
- `Ham`

The system supports retraining from CSV data, single-message inference, and batch classification of MBOX email archives. Trusted default artifacts are stored in `models/v1/`.

## Feature Highlights

- TF-IDF feature extraction for text classification.
- Multiple model comparison with GridSearchCV.
- Linear SVM best-model workflow.
- CLI for training and prediction.
- Streamlit UI for single and batch prediction.
- MBOX parsing for email archive analysis.
- Timestamped model artifacts and metrics.
- Audit, architecture, security, and contribution documentation.
- CI-ready tooling for tests, linting, formatting, and type checks.

## Architecture

```mermaid
flowchart LR
    A["CSV Dataset"] --> B["Data Ingestion"]
    B --> C["Validation and Transformation"]
    C --> D["TF-IDF Vectorizer"]
    D --> E["Model Training"]
    E --> F["Model Evaluation"]
    F --> G["Persisted Artifacts"]
    G --> H["Prediction Pipeline"]
    H --> I["CLI / Streamlit / MBOX"]
```

## Training Pipeline

```mermaid
flowchart TD
    A["data/dataset/dataset.csv"] --> B["Validate Category and Message"]
    B --> C["Encode spam=0, ham=1"]
    C --> D["Stratified Train/Test Split"]
    D --> E["Fit TF-IDF on Training Data"]
    E --> F["GridSearchCV"]
    F --> G["Compare Models"]
    G --> H["Save Best Model and Vectorizer"]
```

## Prediction Pipeline

```mermaid
flowchart TD
    A["Email text"] --> B["Sanitize text"]
    B --> C["Load vectorizer.pkl"]
    C --> D["Transform to TF-IDF"]
    D --> E["Load SVM model"]
    E --> F["Predict label"]
    F --> G["Spam or Ham"]
```

## Dataset Description

The default dataset is stored at:

```text
data/dataset/dataset.csv
```

Required columns:

| Column | Description |
|---|---|
| `Category` | Label: `spam` or `ham` |
| `Message` | Email/message text |

Validated dataset profile:

| Metric | Value |
|---|---:|
| Rows | 5,572 |
| Ham | 4,825 |
| Spam | 747 |
| Missing values | 0 |

## Model Comparison

Current validated run:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| SVM | 0.9791 | 0.9789 | 0.9791 | 0.9786 |
| Logistic Regression | 0.9737 | 0.9733 | 0.9737 | 0.9730 |
| Random Forest | 0.9713 | 0.9722 | 0.9713 | 0.9698 |
| Decision Tree | 0.9581 | 0.9569 | 0.9581 | 0.9568 |
| KNN | 0.9312 | 0.9363 | 0.9312 | 0.9207 |

Best model:

```text
SVM, C=10, gamma=scale, kernel=linear
```

## Installation

```bash
git clone https://github.com/Sohaibcodecrafter/Spam-Email-Classifier.git
cd Spam-Email-Classifier
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
```

For development:

```bash
py -m pip install -e ".[dev]"
```

## Quick Start

Train:

```bash
py train.py
```

Predict:

```bash
py predict.py "Congratulations, you won a free prize. Click now!"
```

Run UI:

```bash
py -m streamlit run app.py
```

## CLI Usage

### Training

```bash
py train.py --cv-folds 5
```

For a faster smoke test:

```bash
py train.py --cv-folds 2
```

### Prediction

```bash
py predict.py "Hi, can we meet tomorrow for lunch?"
```

Output:

```text
Ham
```

## Streamlit Usage

Start the UI:

```bash
py -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

The UI supports:

- Single email classification.
- Batch MBOX processing.
- Metrics summary.
- CSV result download.

## MBOX Processing Guide

1. Export or prepare an `.mbox` file.
2. Open the Streamlit app.
3. Select the MBOX processing tab.
4. Upload the file.
5. Process predictions.
6. Download the generated CSV report.

Do not upload private mailbox data to public deployments.

## Project Structure

```text
.
├── app.py
├── train.py
├── predict.py
├── data/
├── docs/
├── outputs/
├── src/
│   ├── components/
│   ├── config/
│   ├── pipeline/
│   └── utils/
├── tests/
├── .github/
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── CONTRIBUTING.md
├── SECURITY.md
├── CHANGELOG.md
└── ROADMAP.md
```

## Documentation

- [Project Audit](docs/PROJECT_AUDIT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Project Explanation and Viva Guide](docs/PROJECT_EXPLANATION.md)
- [Release Notes](docs/RELEASE_NOTES_v1.0.0.md)
- [Security Policy](SECURITY.md)
- [Contributing](CONTRIBUTING.md)

## Security Notes

- Pickle artifacts must be trusted.
- MBOX uploads are untrusted input.
- Do not commit private email data.
- Do not expose raw logs with private content.

## FAQ

### Does this use deep learning?

No. It uses classical machine learning with TF-IDF and scikit-learn.

### Why SVM?

Linear SVM performs well on high-dimensional sparse text features and was the best model in the validated comparison.

### Why is confidence sometimes unavailable?

The default SVM model is trained without probability calibration. Predictions are still available, but probability-style confidence may be `None`.

### Can I use another dataset?

Yes. Replace `data/dataset/dataset.csv` with a CSV containing `Category` and `Message` columns.

### Is NLTK required?

No. Stopword removal is handled by Scikit-learn's TF-IDF vectorizer.

## Roadmap

- Stable latest-model manifest.
- Better calibrated confidence scores.
- Upload size limits.
- Docker support.
- Experiment tracking.
- Hosted demo.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
