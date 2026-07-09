from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    training_data_path: Path = Path("data/dataset/dataset.csv")
    validation_data_path: Path = Path("data/dataset/All_mail_Including_Spam_and_Trash.mbox")
    output_base_dir: Path = Path("outputs")
    model_path: Path = Path("outputs/2026-05-03_17-48-50/models/SVM_model.pkl")
    feature_path: Path = Path("outputs/2026-05-03_17-48-50/models/vectorizer.pkl")

class ModelConfig:
    models = {
        'LogisticRegression': {
            'C': [0.01, 0.1, 1, 10, 100],
            'solver': ['lbfgs', 'liblinear'],
            'max_iter': [100, 200, 300]
        },
        'DecisionTree': {
            'criterion': ['gini', 'entropy'],
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'SVM': {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        },
        'KNN': {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan']
        },
        'RandomForest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2']
        }
    }
