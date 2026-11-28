import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "featured_customer_churn.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

def train_model():

    print("\n========== LOADING DATA ==========")

    df = pd.read_csv(DATA_PATH)

    print("Dataset Shape:", df.shape)

    # Separate features and target
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    print("\nFeature Shape:", X.shape)
    print("Target Distribution:")
    print(y.value_counts())

    # Identify categorical and numerical columns
    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    # SeniorCitizen is a binary categorical feature
    categorical_columns.append("SeniorCitizen")

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    print("\nCategorical Columns:", categorical_columns)
    print("\nNumerical Columns:", numerical_columns)

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\n========== DATA SPLIT ==========")
    print("Training Records:", X_train.shape[0])
    print("Testing Records:", X_test.shape[0])

    # Numerical preprocessing
    numerical_transformer = StandardScaler()

    # Categorical preprocessing
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_columns),
            ("cat", categorical_transformer, categorical_columns)
        ]
    )

    # Complete ML Pipeline
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            )
        ]
    )

    print("\n========== MODEL TRAINING ==========")

    model_pipeline.fit(X_train, y_train)

    print("Logistic Regression training completed!")

    # Save complete pipeline
    model_path = MODEL_DIR / "logistic_regression_baseline.joblib"

    joblib.dump(model_pipeline, model_path)

    print("\nModel saved successfully!")
    print("Model Path:", model_path)


if __name__ == "__main__":
    train_model()
