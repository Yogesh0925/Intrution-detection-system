import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessor import DataPreprocessor
from feature_selector import FeatureSelector
from model import IntrusionModel
import numpy as np

class MLPipeline:
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.feature_selector = None
        self.model = None
        self.current_classifier = None
        self.last_metrics = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.df = None
        self.processed_X = None
        self.processed_y = None
        self.target_col = None

    def load_data(self, df):
        self.df = df

    def preprocess(self, target_col=None):
        df_processed, summary = self.preprocessor.preprocess(self.df, target_col=target_col)
        self.target_col = summary['target_col']

        if self.target_col:
            self.processed_y = df_processed[self.target_col].values
            self.processed_X = df_processed.drop(columns=[self.target_col])
        else:
            self.processed_X = df_processed

        return summary

    def get_eda(self):
        if self.df is None:
            return {'error': 'No dataset loaded'}
        return self.preprocessor.get_eda_report(self.df, target_col=self.target_col)

    def select_features(self, method, k):
        self.feature_selector = FeatureSelector(method=method, k=int(k))
        if self.processed_y is not None:
            self.processed_X = self.feature_selector.select(self.processed_X, self.processed_y)
        return self.feature_selector.selected_features

    def manual_feature_selection(self, features):
        if self.processed_X is None:
            return []
        self.processed_X = self.processed_X[features]
        return list(self.processed_X.columns)

    def split_data(self, test_size_pct, data_size_pct=100):
        X = self.processed_X
        y = self.processed_y

        if data_size_pct < 100 and data_size_pct > 0:
            frac = data_size_pct / 100.0
            X, _, y, _ = train_test_split(X, y, train_size=frac, stratify=y, random_state=42)

        test_size = test_size_pct / 100.0
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )

        return {
            'train_size': int(len(self.X_train)),
            'test_size': int(len(self.X_test)),
            'features_count': int(self.processed_X.shape[1])
        }

    def train(self, config):
        classifier_type = config.get('classifier', 'Neural Network')
        self.current_classifier = classifier_type
        self.model = IntrusionModel(classifier_type=classifier_type, config=config)

        num_classes = len(np.unique(self.y_train))
        history = self.model.train(self.X_train, self.y_train, self.X_test, self.y_test, num_classes)
        return history

    def train_all(self, config):
        classifiers = [
            'Logistic Regression',
            'Random Forest',
            'Decision Tree',
            'SVM'
        ]
        results = {}
        for classifier_name in classifiers:
            self.current_classifier = classifier_name
            self.model = IntrusionModel(classifier_type=classifier_name, config=config)
            self.model.train(self.X_train, self.y_train, self.X_test, self.y_test, len(np.unique(self.y_train)))
            results[classifier_name] = self.model.evaluate(self.X_train, self.y_train, self.X_test, self.y_test)

        self.last_metrics = results
        return results

    def predict_and_evaluate(self):
        if self.model is None:
            return {'error': 'Model has not been trained yet'}
        self.last_metrics = self.model.evaluate(self.X_train, self.y_train, self.X_test, self.y_test)
        return self.last_metrics
