import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

class DataPreprocessor:
    def __init__(self):
        self.scaler = None
        self.encoders = {}
        self.numeric_cols = []
        self.categorical_cols = []

    def preprocess(self, df, target_col=None):
        initial_rows = len(df)
        df = df.replace(['?', 'NA', 'na', 'n/a', 'N/A', 'null', 'None', ''], np.nan)
        df = df.dropna()
        df = df.drop_duplicates()
        final_rows = len(df)
        df = df.copy()

        self.numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        if target_col and target_col in self.categorical_cols:
            self.categorical_cols.remove(target_col)
        elif 'class' in self.categorical_cols:
            self.categorical_cols.remove('class')
        elif 'label' in self.categorical_cols:
            self.categorical_cols.remove('label')

        for col in list(self.categorical_cols):
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            if not dummies.empty:
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
            else:
                df = df.drop(columns=[col])

        target_col = target_col or ('class' if 'class' in df.columns else 'label' if 'label' in df.columns else None)
        if target_col and target_col in df.columns and df[target_col].dtype == 'object':
            le = LabelEncoder()
            df[target_col] = le.fit_transform(df[target_col])
            self.encoders[target_col] = le

        self.scaler = MinMaxScaler()
        scale_cols = [c for c in self.numeric_cols if c != target_col and c in df.columns]
        if scale_cols:
            df[scale_cols] = self.scaler.fit_transform(df[scale_cols])

        return df, {
            'initial_rows': initial_rows,
            'final_rows': final_rows,
            'categorical_encoded': len(self.categorical_cols),
            'target_col': target_col,
            'num_features': len(df.columns) - (1 if target_col else 0)
        }

    def get_eda_report(self, df, target_col=None):
        report = {
            'num_rows': int(len(df)),
            'num_columns': int(df.shape[1]),
            'missing_values': int(df.isna().sum().sum()),
            'duplicate_rows': int(df.duplicated().sum()),
            'numeric_summary': df.select_dtypes(include=[np.number]).describe().to_dict(),
            'categorical_summary': {},
            'target_distribution': {}
        }

        for col in df.select_dtypes(exclude=[np.number]).columns:
            report['categorical_summary'][col] = df[col].astype(str).value_counts().head(5).to_dict()

        if target_col and target_col in df.columns:
            report['target_distribution'] = df[target_col].astype(str).value_counts().to_dict()

        return report
