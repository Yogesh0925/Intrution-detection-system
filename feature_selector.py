from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
import pandas as pd

class FeatureSelector:
    def __init__(self, method='rf', k=10):
        self.method = method
        self.k = k
        self.selected_features = []
        
    def select(self, X, y):
        if self.method == 'rf':
            model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(X, y)
            importances = pd.Series(model.feature_importances_, index=X.columns)
            self.selected_features = importances.nlargest(self.k).index.tolist()
            return X[self.selected_features]
        else: # SelectKBest
            selector = SelectKBest(score_func=f_classif, k=self.k)
            selector.fit(X, y)
            cols = selector.get_support(indices=True)
            self.selected_features = X.columns[cols].tolist()
            return X[self.selected_features]
