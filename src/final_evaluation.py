import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "featured_customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.joblib"

def create_pipeline(X):

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    categorical_columns.append("SeniorCitizen")

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_columns),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]
    )

    return pipeline


def evaluate_final_model():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # Fresh train-test split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=123,
        stratify=y
    )

    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val,
        test_size=0.2,
        random_state=123,
        stratify=y_train_val
    )

    # Train model for threshold selection
    model = create_pipeline(X_train)

    model.fit(X_train, y_train)

    yes_index = list(model.classes_).index("Yes")

    val_prob = model.predict_proba(X_val)[:, yes_index]

    val_true = (y_val == "Yes").astype(int)

    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    threshold_results = []

    for threshold in thresholds:

        val_pred = (val_prob >= threshold).astype(int)

        threshold_results.append({
            "Threshold": threshold,
            "Precision": precision_score(
                val_true, val_pred, zero_division=0   #if denominator is zero so return 0 
            ),
            "Recall": recall_score(
                val_true, val_pred, zero_division=0
            ),
            "F1": f1_score(
                val_true, val_pred, zero_division=0
            )
        })

    threshold_df = pd.DataFrame(threshold_results)

    print("\n========== VALIDATION THRESHOLD RESULTS ==========")
    print(threshold_df.round(4).to_string(index=False))

    best_row = threshold_df.loc[threshold_df["F1"].idxmax()]
    best_threshold = float(best_row["Threshold"])

    print(f"\nSelected Threshold: {best_threshold}")

    # Retrain final model on complete 80% training data
    final_model = create_pipeline(X_train_val)

    final_model.fit(X_train_val, y_train_val)

    # Evaluate only once on fresh test data
    test_prob = final_model.predict_proba(X_test)[:, yes_index]

    test_true = (y_test == "Yes").astype(int)

    test_pred = (test_prob >= best_threshold).astype(int)

    print("\n========== FINAL TEST PERFORMANCE ==========")

    print(f"Precision: {precision_score(test_true, test_pred):.4f}")
    print(f"Recall:    {recall_score(test_true, test_pred):.4f}")
    print(f"F1 Score:  {f1_score(test_true, test_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(test_true, test_prob):.4f}")
    print(f"PR-AUC:    {average_precision_score(test_true, test_prob):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(test_true, test_pred))

    print("\nClassification Report:")
    print(classification_report(
        test_true,
        test_pred,
        target_names=["No Churn", "Churn"]
    ))

    # Save model and threshold together
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "model": final_model,
        "threshold": best_threshold,
        "model_name": "Logistic Regression"
    }, MODEL_PATH)

    print(f"\nFinal model saved at: {MODEL_PATH}")


if __name__ == "__main__":
    evaluate_final_model()
