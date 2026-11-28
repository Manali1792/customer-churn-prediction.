import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_data

def perform_data_audit(df):

    print("\n========== DATA AUDIT ==========")

    print("\n1. Shape:")
    print(df.shape)

    print("\n2. Columns:")
    print(df.columns.tolist())

    print("\n3. Data Types:")
    print(df.dtypes)

    print("\n4. Missing Values:")
    print(df.isnull().sum())

    print("\n5. Duplicate Records:")
    print(df.duplicated().sum())

    print("\n6. Unique Values:")
    print(df.nunique())

    print("\n7. Statistical Summary:")
    print(df.describe(include="all").T)

    print("\n8. Target Distribution:")
    print(df["Churn"].value_counts())

    print("\n9. Target Percentage:")
    print(
        df["Churn"].value_counts(normalize=True) * 100
    )


def analyze_target(df):

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="Churn"
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.savefig("data/processed/churn_distribution.png")
    plt.show()


def analyze_numerical_features(df):

    numerical_columns = [
        "tenure",
        "MonthlyCharges"
    ]

    for column in numerical_columns:

        plt.figure(figsize=(7, 5))

        sns.histplot(
            data=df,
            x=column,
            hue="Churn",
            kde=True
        )

        plt.title(f"{column} Distribution by Churn")

        plt.tight_layout()

        plt.savefig(
            f"data/processed/{column}_distribution.png"
        )

        plt.show()


def analyze_categorical_features(df):

    categorical_columns = [
        "Contract",
        "InternetService",
        "PaymentMethod"
    ]

    for column in categorical_columns:

        plt.figure(figsize=(9, 5))

        sns.countplot(
            data=df,
            x=column,
            hue="Churn"
        )

        plt.title(f"{column} vs Churn")
        plt.xticks(rotation=25)

        plt.tight_layout()

        plt.savefig(
            f"data/processed/{column}_churn.png"
        )

        plt.show()


if __name__ == "__main__":

    df = load_data()

    perform_data_audit(df)

    analyze_target(df)

    analyze_numerical_features(df)

    analyze_categorical_features(df)
