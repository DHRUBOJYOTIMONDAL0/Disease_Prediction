"""Feature preparation shared by training and prediction."""
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def find_target_column(df):
    for name in ("disease", "prognosis", "diagnosis", "target"):
        if name in df.columns:
            return name
    raise ValueError("No target column found. Expected disease, prognosis, diagnosis, or target.")


def prepare_training_data(df):
    target = find_target_column(df)
    features = [column for column in df.columns if column != target]
    x = df[features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[target].astype(str).str.strip())
    return x, y, features, encoder


def symptoms_to_vector(symptoms, feature_names):
    selected = {symptom.strip().lower().replace(" ", "_") for symptom in symptoms}
    return pd.DataFrame([[int(name.lower() in selected) for name in feature_names]], columns=feature_names)
