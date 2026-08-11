"""Train Logistic Regression, Random Forest, and SVM classifiers."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from preprocessing.data_cleaning import clean_dataset
from preprocessing.data_preprocessing import prepare_training_data
from utils.evaluation import evaluate
from utils.model_utils import save_artifact

ROOT = Path(__file__).resolve().parents[2]


def main():
    x, y, features, encoder = prepare_training_data(clean_dataset())
    stratify = y if len(set(y)) > 1 and min(__import__('collections').Counter(y).values()) > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=stratify)
    models = {
        "logistic_regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=2000))]),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "svm": Pipeline([("scale", StandardScaler()), ("model", SVC(probability=True, random_state=42))]),
    }
    metadata = {"features": features, "label_encoder": encoder}
    for name, model in models.items():
        model.fit(x_train, y_train)
        save_artifact({"model": model, **metadata}, ROOT / "models" / f"{name}.pkl")
        print(f"{name}: {evaluate(model, x_test, y_test)['accuracy']:.2%}")


if __name__ == "__main__":
    main()
