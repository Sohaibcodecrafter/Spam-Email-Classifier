import numpy as np
from src.utils.logger import get_logger
from src.config.config import Config
from src.utils.state import TrainingState
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

logger = get_logger(__name__)

class DataTransformation:
    def __init__(self):
        self.config = Config()
    
    def transform_data(self, state: TrainingState) -> TrainingState:
        logger.info("Data transformation started")
        try:
            data = state.training_data.copy()

            required_columns = {'Category', 'Message'}
            missing_columns = required_columns - set(data.columns)
            if missing_columns:
                raise ValueError(
                    f"Training data is missing required columns: {sorted(missing_columns)}"
                )

            data = data.dropna(subset=['Category', 'Message']).copy()
            data['Message'] = data['Message'].astype(str)
            data['Category'] = data['Category'].astype(str).str.strip().str.lower()

            invalid_labels = sorted(set(data['Category']) - {'spam', 'ham'})
            if invalid_labels:
                raise ValueError(
                    f"Category must contain only 'spam' or 'ham'. Found: {invalid_labels}"
                )
            
            # Encode labels: spam -> 0, ham -> 1
            data.loc[data['Category'] == 'spam', 'Category'] = 0
            data.loc[data['Category'] == 'ham', 'Category'] = 1
            
            # Ensure Category column is integer type
            data['Category'] = data['Category'].astype(int)
            
            logger.info(f"Label encoding completed. Data shape: {data.shape}")
            logger.info(f"Unique labels: {data['Category'].unique()}")
            logger.info(f"Label dtype: {data['Category'].dtype}")
            
            # Split features and target
            X = data['Message']
            y = data['Category']
            
            # Convert y to numpy array of integers to ensure proper type
            y = np.array(y, dtype=int)
            
            # Split into train and test sets (70:30 ratio)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            logger.info(f"Train/test split completed. Train size: {len(X_train)}, Test size: {len(X_test)}")
            
            # Apply TF-IDF vectorization
            tfidf_vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')
            X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
            X_test_tfidf = tfidf_vectorizer.transform(X_test)
            
            logger.info(f"TF-IDF transformation completed. Feature shape: {X_train_tfidf.shape}")
            
            # Save to state
            state.transformed_data = data
            state.X_train = X_train
            state.X_test = X_test
            state.y_train = y_train
            state.y_test = y_test
            state.X_train_tfidf = X_train_tfidf
            state.X_test_tfidf = X_test_tfidf
            state.tfidf_vectorizer = tfidf_vectorizer
            
            logger.info("Data transformation completed")
            return state
        except Exception as e:
            logger.error(f"Failed to transform data: {str(e)}")
            raise e
