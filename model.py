import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

class IntrusionModel:
    def __init__(self, classifier_type='Neural Network', config=None):
        self.classifier_type = classifier_type
        self.config = config or {}
        self.model = None

    def build_dnn(self, input_dim, num_classes):
        model = Sequential([
            Dense(128, activation='relu', input_shape=(input_dim,)),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
        ])

        lr = float(self.config.get('learning_rate', 0.001))
        optimizer = Adam(learning_rate=lr)
        loss = 'sparse_categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy'
        model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        return model

    def build_classifier(self):
        if self.classifier_type == 'Random Forest':
            return RandomForestClassifier(n_estimators=100, random_state=42)
        elif self.classifier_type == 'Decision Tree':
            return DecisionTreeClassifier(random_state=42)
        elif self.classifier_type == 'SVM':
            return SVC(probability=True, random_state=42)
        elif self.classifier_type == 'Logistic Regression':
            return LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)
        elif self.classifier_type == 'KNN':
            return KNeighborsClassifier()
        return None

    def train(self, X_train, y_train, X_test, y_test, num_classes):
        epochs = int(self.config.get('epochs', 100))

        if self.classifier_type == 'Neural Network':
            self.model = self.build_dnn(X_train.shape[1], num_classes)
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_test, y_test),
                epochs=epochs,
                batch_size=32,
                verbose=0
            )
            return history.history

        classifier = self.build_classifier()
        if classifier is None:
            raise ValueError(f"Unsupported classifier: {self.classifier_type}")

        self.model = classifier
        self.model.fit(X_train, y_train)
        return {"message": f"{self.classifier_type} trained successfully"}

    def predict(self, X):
        if self.classifier_type == 'Neural Network':
            probs = self.model.predict(X)
            if probs.shape[-1] > 1:
                return probs.argmax(axis=-1)
            return (probs > 0.5).astype(int).flatten()
        return self.model.predict(X)

    def evaluate(self, X_train, y_train, X_test, y_test):
        train_preds = self.predict(X_train)
        test_preds = self.predict(X_test)

        train_acc = accuracy_score(y_train, train_preds)
        test_acc = accuracy_score(y_test, test_preds)
        precision = precision_score(y_test, test_preds, average='macro', zero_division=0)
        recall = recall_score(y_test, test_preds, average='macro', zero_division=0)
        f1 = f1_score(y_test, test_preds, average='macro', zero_division=0)

        cm = confusion_matrix(y_test, test_preds)
        report = classification_report(y_test, test_preds, output_dict=True, zero_division=0)

        return {
            'classifier': self.classifier_type,
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'predictions': test_preds.tolist()[:100],
            'actuals': y_test.tolist()[:100]
        }
