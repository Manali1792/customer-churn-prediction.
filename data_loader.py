import pandas as pd
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("Dataset is empty!")

    print("Dataset loaded successfully!")
    print(f"Dataset Shape: {df.shape}")

    return df


if __name__ == "__main__":

    df = load_data()

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nDataset Information:")
    df.info()
