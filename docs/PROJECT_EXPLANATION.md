# Spam Email Detection Project Explanation

## 1. Project Overview

This project is a machine learning based Spam Email Detection system. It classifies an email message as either:

- `Spam`: unwanted, promotional, fraudulent, or suspicious email
- `Ham`: normal or safe email

The project supports three main workflows:
 
1. Training a machine learning model from a labeled CSV dataset.
2. Predicting whether a single email message is spam or ham.
3. Using a Streamlit web interface for interactive email classification and MBOX batch processing.

The project follows a modular structure. Data loading, preprocessing, model training, prediction, configuration, and utility functions are separated into different files.

## 2. Main Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Loading and handling CSV data |
| NumPy | Numeric array handling for labels |
| Scikit-learn | TF-IDF vectorization, train-test split, ML models, metrics, GridSearchCV |
| BeautifulSoup4 | Extracting clean text from HTML emails |
| Streamlit | Web UI for email classification |
| Pickle | Saving and loading trained model/vectorizer files |
| Mailbox | Reading `.mbox` email archive files |

No deep learning is used. The project uses classical machine learning, which is appropriate for this dataset and project scope.

## 3. Project Folder Structure

```text
Spam-Email-Detection/
├── app.py
├── train.py
├── predict.py
├── requirements.txt
├── pyproject.toml
├── data/
│   ├── dataset/
│   │   └── dataset.csv
│   └── models/
├── outputs/
│   └── 2026-05-03_17-48-50/
│       ├── models/
│       │   ├── SVM_model.pkl
│       │   └── vectorizer.pkl
│       └── observations/
│           ├── best_model_info.csv
│           ├── best_parameters.csv
│           ├── cross_validation_summary.csv
│           ├── model_comparison_summary.csv
│           └── model_metadata.csv
└── src/
    ├── components/
    │   ├── data_ingestion.py
    │   ├── data_transformation.py
    │   └── model_training.py
    ├── config/
    │   └── config.py
    ├── pipeline/
    │   ├── training_pipeline.py
    │   └── prediction_pipeline.py
    └── utils/
        ├── email_utils.py
        ├── logger.py
        └── state.py
```

## 4. Entry Points

### 4.1 `app.py`

This is the Streamlit web application.

It provides:

- Single email classification
- Batch MBOX file processing
- Result display in the browser
- CSV download for batch predictions

Run it with:

```bash
py -m streamlit run app.py
```

### 4.2 `train.py`

This is the command-line training entry point.

It runs the full training pipeline:

```bash
py train.py
```

You can also specify cross-validation folds:

```bash
py train.py --cv-folds 2
```

### 4.3 `predict.py`

This is the command-line prediction entry point.

Example:

```bash
py predict.py "Congratulations, you won a free prize. Click now!"
```

Output:

```text
Spam
```

## 5. Dataset

The dataset is located at:

```text
data/dataset/dataset.csv
```

It contains two columns:

| Column | Meaning |
|---|---|
| `Category` | Target label, either `spam` or `ham` |
| `Message` | Email or SMS-style message text |

Example:

```csv
Category,Message
ham,"Ok lar... Joking wif u oni..."
spam,"Free entry in 2 a wkly comp to win FA Cup final tkts..."
```

The validated dataset contains:

- Total rows: `5572`
- Ham messages: `4825`
- Spam messages: `747`
- Missing values: `0`

## 6. Complete ML Pipeline

The machine learning pipeline works like this:

```text
CSV Dataset
    ↓
Data Ingestion
    ↓
Data Validation and Cleaning
    ↓
Label Encoding
    ↓
Train-Test Split
    ↓
TF-IDF Feature Extraction
    ↓
Model Training with GridSearchCV
    ↓
Model Evaluation
    ↓
Best Model Selection
    ↓
Model and Vectorizer Saving
    ↓
Prediction
```

## 7. Data Ingestion

File:

```text
src/components/data_ingestion.py
```

Class:

```python
DataIngestion
```

Main method:

```python
load_data()
```

This file reads the CSV dataset using Pandas:

```python
pd.read_csv(self.config.training_data_path)
```

The dataset path comes from:

```text
src/config/config.py
```

If loading fails, the error is logged and raised.

## 8. Data Transformation and Preprocessing

File:

```text
src/components/data_transformation.py
```

Class:

```python
DataTransformation
```

Main method:

```python
transform_data()
```

This stage performs several important tasks.

### 8.1 Required Column Validation

The code checks that the dataset has:

```text
Category
Message
```

If any required column is missing, the pipeline stops with a clear error.

### 8.2 Null Handling

Rows with missing `Category` or `Message` are removed:

```python
data.dropna(subset=['Category', 'Message'])
```

### 8.3 Text and Label Normalization

Messages are converted to strings.

Labels are cleaned by:

- Converting to string
- Removing extra spaces
- Converting to lowercase

This avoids problems such as:

```text
Spam
 spam
HAM
```

### 8.4 Label Encoding

Machine learning models need numeric labels, not text labels.

The project uses:

```text
spam → 0
ham  → 1
```

So if the model predicts `0`, the system returns `Spam`.

If the model predicts `1`, the system returns `Ham`.

### 8.5 Train-Test Split

The dataset is divided into training and testing parts:

```python
train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)
```

This means:

- 70% data is used for training
- 30% data is used for testing
- `random_state=42` makes results reproducible
- `stratify=y` keeps the spam/ham ratio balanced in both train and test sets

Validated split:

- Training samples: `3900`
- Testing samples: `1672`

## 9. Feature Extraction

The model cannot directly understand raw text. Text must be converted into numeric features.

This project uses:

```python
TfidfVectorizer(lowercase=True, stop_words='english')
```

### What is TF-IDF?

TF-IDF means Term Frequency-Inverse Document Frequency.

It gives importance to words based on:

1. How often a word appears in a message.
2. How rare or common that word is across all messages.

Common words like:

```text
the, is, and, a
```

are usually not very useful.

Important spam-like words may include:

```text
free, prize, win, urgent, claim, reward
```

### Why TF-IDF is useful

TF-IDF helps the model learn which words are more important for spam classification.

### Avoiding Data Leakage

The vectorizer is fitted only on training data:

```python
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
```

The test data is only transformed:

```python
X_test_tfidf = tfidf_vectorizer.transform(X_test)
```

This is important because fitting on test data would leak information from the test set into the training process.

## 10. Model Training

File:

```text
src/components/model_training.py
```

Class:

```python
ModelTraining
```

Main method:

```python
train_models()
```

The project trains multiple machine learning models:

| Model | Purpose |
|---|---|
| Logistic Regression | Linear classification model |
| Decision Tree | Rule-based tree model |
| SVM | Margin-based classifier, strong for text classification |
| KNN | Distance-based classifier |
| Random Forest | Ensemble of decision trees |

## 11. Hyperparameter Tuning

The project uses:

```python
GridSearchCV
```

GridSearchCV tries different combinations of hyperparameters and chooses the best one based on cross-validation performance.

Example SVM parameters:

```python
'C': [0.1, 1, 10]
'kernel': ['linear', 'rbf']
'gamma': ['scale', 'auto']
```

The best trained model in the current run was:

```text
SVM
```

Best parameters:

```text
C = 10
gamma = scale
kernel = linear
```

## 12. Model Evaluation

The project calculates:

| Metric | Meaning |
|---|---|
| Accuracy | Overall correct predictions |
| Precision | How many predicted spam/ham labels were actually correct |
| Recall | How many actual spam/ham messages were found |
| F1-score | Balance between precision and recall |
| CV Score | Cross-validation score |

Current best model performance:

```text
Model: SVM
Accuracy: 0.9791
Precision: 0.9789
Recall: 0.9791
F1-score: 0.9786
CV Score: 0.9862
```

## 13. Model Persistence

After training, the project saves:

```text
SVM_model.pkl
vectorizer.pkl
```

Current artifact paths:

```text
outputs/2026-05-03_17-48-50/models/SVM_model.pkl
outputs/2026-05-03_17-48-50/models/vectorizer.pkl
```

These are loaded during prediction.

Why both files are needed:

- `vectorizer.pkl` converts new email text into the same TF-IDF format used during training.
- `SVM_model.pkl` performs the final spam/ham prediction.

If you load only the model without the vectorizer, prediction will not work correctly.

## 14. Prediction Pipeline

File:

```text
src/pipeline/prediction_pipeline.py
```

Class:

```python
PredictionPipeline
```

Important methods:

| Method | Purpose |
|---|---|
| `_load_models()` | Loads saved vectorizer and model |
| `predict_single_email()` | Predicts one email message |
| `load_mailbox()` | Loads an MBOX file |
| `process_mailbox()` | Extracts email data from MBOX |
| `run_prediction()` | Predicts spam/ham for multiple emails |
| `predict_mbox_file()` | Full MBOX prediction workflow |

## 15. Single Email Prediction Flow

When you run:

```bash
py predict.py "Congratulations, you won a free prize. Click now!"
```

The flow is:

```text
Input text
    ↓
clean_text()
    ↓
TF-IDF vectorizer.transform()
    ↓
model.predict()
    ↓
0 or 1
    ↓
Spam or Ham
```

Prediction mapping:

```text
0 → Spam
1 → Ham
```

## 16. MBOX Batch Prediction

MBOX files are email archive files.

The Streamlit app allows uploading an `.mbox` file.

The project extracts:

- Time
- Recipients
- Subject
- Body
- Category
- Direction

Then each email body is transformed and classified.

The output can be downloaded as CSV.

## 17. Email Utility Functions

File:

```text
src/utils/email_utils.py
```

### `extract_body(msg)`

Extracts readable text from an email message.

It handles:

- Plain text emails
- HTML emails
- Multipart emails

BeautifulSoup is used to remove HTML tags.

### `all_recipients(msg)`

Extracts email addresses from:

- From
- To
- Cc
- Bcc

### `clean_text(text)`

Cleans unsafe or invalid characters from text.

It also prevents spreadsheet formula injection by prefixing text that starts with:

```text
=
+
-
@
```

This is useful when exporting results to CSV.

## 18. Logging

File:

```text
src/utils/logger.py
```

The logger writes pipeline events into the `logs/` folder.

Examples of logged events:

- Data loading started
- Data transformation completed
- Model training started
- Best model selected
- Prediction completed

Logging helps debug errors and understand what happened during execution.

## 19. State Objects

File:

```text
src/utils/state.py
```

The project uses state classes to pass data between pipeline steps.

### `TrainingState`

Stores:

- Raw dataset
- Transformed dataset
- Train/test split
- TF-IDF matrices
- Trained models
- Metrics
- Best model
- Best parameters

### `PredictionState`

Stores:

- Mailbox path
- Processed mail data

## 20. Configuration

File:

```text
src/config/config.py
```

### `Config`

Stores important paths:

```python
training_data_path
OUTPUT_BASE_DIR
model_path
feature_path
```

### `ModelConfig`

Stores model hyperparameter grids for GridSearchCV.

This keeps model configuration separate from training logic.

## 21. Streamlit App Functionality

File:

```text
app.py
```

The Streamlit app has two tabs:

### Single Email Tab

User pastes an email message.

The app:

1. Loads the prediction pipeline.
2. Sends the text to `predict_single_email()`.
3. Displays Spam or Ham.

### Batch MBOX Processing Tab

User uploads an MBOX file.

The app:

1. Saves the uploaded file temporarily.
2. Processes all emails.
3. Predicts spam/ham for each email.
4. Displays summary metrics.
5. Allows downloading full results as CSV.

## 22. Dependency Explanation

Current direct dependencies:

```text
numpy>=1.26.0
pandas==2.2.3
beautifulsoup4==4.12.3
scikit-learn==1.6.1
streamlit>=1.32.0
starlette>=1.0.0
```

### Why each dependency is used

| Dependency | Used For |
|---|---|
| numpy | Converting labels into numeric arrays |
| pandas | Reading CSV files and saving reports |
| beautifulsoup4 | Cleaning HTML email bodies |
| scikit-learn | ML preprocessing, training, tuning, evaluation |
| streamlit | Web application |
| starlette | Runtime dependency needed by modern Streamlit |

## 23. How to Run the Project

### Step 1: Install dependencies

```bash
py -m pip install -r requirements.txt
```

### Step 2: Train the model

```bash
py train.py
```

For faster testing:

```bash
py train.py --cv-folds 2
```

### Step 3: Predict from command line

```bash
py predict.py "Congratulations, you won a free prize. Click now!"
```

### Step 4: Run the web app

```bash
py -m streamlit run app.py
```

## 24. Important Concepts

### What is Spam Classification?

Spam classification is a supervised machine learning task where the model learns from labeled examples of spam and ham messages.

### What is Supervised Learning?

Supervised learning means the dataset contains both input and output.

Here:

```text
Input  = Message
Output = Category
```

### What is Text Vectorization?

Text vectorization converts words into numbers so machine learning models can process them.

This project uses TF-IDF vectorization.

### What is Train-Test Split?

Train-test split divides data into:

- Training data for learning
- Testing data for evaluation

This checks whether the model performs well on unseen data.

### What is Data Leakage?

Data leakage happens when information from the test set is accidentally used during training.

This project avoids leakage by fitting TF-IDF only on training data.

### What is Cross-Validation?

Cross-validation splits training data into multiple parts and trains/tests the model several times.

This gives a more reliable estimate of model performance.

### What is GridSearchCV?

GridSearchCV tests multiple hyperparameter combinations and chooses the best one.

### What is Pickle?

Pickle is used to save Python objects to files.

Here it saves:

- Trained ML model
- TF-IDF vectorizer

## 25. Viva Questions and Answers

### Q1. What is the aim of this project?

The aim is to classify email text as spam or ham using machine learning.

### Q2. Which machine learning approach is used?

The project uses supervised machine learning because it trains on labeled examples containing both message text and category labels.

### Q3. What are the input and output of the model?

Input is the email message text. Output is a class label: spam or ham.

### Q4. Which dataset columns are required?

The dataset must contain `Category` and `Message`.

### Q5. Why do we encode labels?

Machine learning models need numeric labels. The project converts `spam` to `0` and `ham` to `1`.

### Q6. What is TF-IDF?

TF-IDF is a text feature extraction technique that assigns importance to words based on their frequency in a message and rarity across all messages.

### Q7. Why is TF-IDF better than simple word count?

Simple word count only counts frequency. TF-IDF reduces the importance of very common words and gives more weight to meaningful words.

### Q8. Why is `fit_transform()` used on training data but only `transform()` on test data?

`fit_transform()` learns vocabulary from training data. Test data should only be transformed using the already learned vocabulary to avoid data leakage.

### Q9. What is data leakage?

Data leakage occurs when test data influences training. It gives unrealistically high performance and poor real-world reliability.

### Q10. Why is train-test split used?

It allows the model to be evaluated on unseen data, helping estimate real-world performance.

### Q11. Why is `stratify=y` used?

It keeps the spam/ham ratio similar in both training and testing sets.

### Q12. Which models are trained?

The project trains Logistic Regression, Decision Tree, SVM, KNN, and Random Forest.

### Q13. Which model performed best?

The current best model is SVM with a linear kernel.

### Q14. Why is SVM good for text classification?

SVM works well with high-dimensional sparse data, which is common after TF-IDF vectorization.

### Q15. What is GridSearchCV?

GridSearchCV tries all specified hyperparameter combinations and selects the best model using cross-validation.

### Q16. What evaluation metrics are used?

Accuracy, precision, recall, F1-score, and cross-validation score are used.

### Q17. What is accuracy?

Accuracy is the ratio of correctly predicted samples to total samples.

### Q18. What is precision?

Precision tells how many predicted positive results were actually correct.

### Q19. What is recall?

Recall tells how many actual positive cases were correctly found.

### Q20. What is F1-score?

F1-score is the harmonic mean of precision and recall. It balances both metrics.

### Q21. Why is F1-score useful in spam detection?

Spam datasets can be imbalanced. F1-score gives a better balance between missing spam and falsely marking ham as spam.

### Q22. Why save the model?

Saving the model avoids retraining every time prediction is needed.

### Q23. Why save the vectorizer?

The same vectorizer vocabulary must be used during prediction. Otherwise input features will not match the trained model.

### Q24. What happens if we use a different vectorizer during prediction?

The feature dimensions or word mapping may differ, causing wrong predictions or errors.

### Q25. What is the role of `PredictionPipeline`?

It loads the saved model and vectorizer, cleans input text, transforms it into TF-IDF features, and returns the prediction.

### Q26. What is the role of `TrainingPipeline`?

It controls the full training flow from data ingestion to transformation, model training, evaluation, and artifact saving.

### Q27. What does `clean_text()` do?

It removes invalid characters, handles Unicode issues, truncates very long text for spreadsheet safety, and prevents formula injection in CSV exports.

### Q28. What is MBOX processing?

MBOX processing reads an email archive file and predicts spam/ham for multiple emails in batch.

### Q29. Why is BeautifulSoup used?

BeautifulSoup removes HTML tags from email bodies so the model receives readable text.

### Q30. Does the project use NLTK?

No. It does not use NLTK. Stopword removal is handled by Scikit-learn's TF-IDF vectorizer using `stop_words='english'`.

### Q31. What is a pickle file?

A pickle file stores a Python object in serialized form. This project uses pickle files for the model and vectorizer.

### Q32. What are the limitations of this project?

It depends on the quality and size of the dataset. It may not detect very new spam patterns unless retrained with updated data.

### Q33. Can this project detect phishing emails?

It may detect some phishing-like spam if similar examples exist in the training data, but it is not a dedicated phishing detection system.

### Q34. Why not use deep learning?

Deep learning is unnecessary for this project scope. TF-IDF with SVM already gives strong performance and is easier to explain and run.

### Q35. How can the project be improved?

Possible improvements include more training data, better email header features, model calibration for confidence scores, automated tests, and deployment.

## 26. Conceptual Questions

### Q1. Difference between classification and regression?

Classification predicts categories such as spam or ham. Regression predicts continuous numeric values such as price or temperature.

### Q2. Difference between training and testing data?

Training data is used to teach the model. Testing data is used to evaluate the trained model on unseen examples.

### Q3. What is overfitting?

Overfitting happens when a model memorizes training data and performs poorly on new data.

### Q4. What is underfitting?

Underfitting happens when a model is too simple and cannot learn the important patterns in the data.

### Q5. What is hyperparameter tuning?

Hyperparameter tuning means finding the best settings for a model before or during training.

### Q6. What is a sparse matrix?

A sparse matrix contains mostly zeros. TF-IDF output is sparse because each message contains only a small subset of all possible words.

### Q7. Why are text features high-dimensional?

Every unique word or token can become a feature. A dataset can easily contain thousands of unique words.

### Q8. Why remove stopwords?

Stopwords are common words that often do not help classification. Removing them reduces noise.

### Q9. Why is reproducibility important?

Reproducibility ensures that results can be repeated. `random_state=42` helps produce consistent train-test splits.

### Q10. Why should model artifacts and dependency versions match?

Pickled sklearn models can depend on the sklearn version used during training. Version mismatches can cause warnings or incorrect behavior.

## 27. Final Working Summary

The project now works as follows:

1. Reads labeled email data from CSV.
2. Validates required columns and labels.
3. Encodes spam/ham labels numerically.
4. Splits data into training and testing sets.
5. Converts text into TF-IDF vectors.
6. Trains multiple classical ML models.
7. Uses GridSearchCV for hyperparameter tuning.
8. Selects the best model using F1-score.
9. Saves the trained model and vectorizer.
10. Loads saved artifacts for future prediction.
11. Provides CLI and Streamlit interfaces for classification.

The current best model is a linear SVM trained on TF-IDF features.
