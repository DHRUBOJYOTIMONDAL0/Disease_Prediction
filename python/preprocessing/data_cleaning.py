"""Dataset cleaning utilities."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "dataset/raw/Final_Augmented_dataset_Diseases_and_Symptoms.csv"
PROCESSED_FILE = ROOT / "dataset/processed/cleaned_dataset.csv"


def clean_dataset(source=RAW_FILE, destination=PROCESSED_FILE):
    df = pd.read_csv(source)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.drop_duplicates().dropna(how="all")
    df = df.apply(lambda column: column.str.strip() if column.dtype == "object" else column)
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False)
    return df


if __name__ == "__main__":
    cleaned = clean_dataset()
    print(f"Saved {len(cleaned)} cleaned rows to {PROCESSED_FILE}")
