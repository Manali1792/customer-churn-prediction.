import pandas as pd
from data_loader import load_data, BASE_DIR

PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def clean_data(df):

    df = df.copy()

    print("\n========== DATA CLEANING ==========")

    # 1. Remove customerID
    df = df.drop(columns=["customerID"])

    print("\n1. customerID removed")

    # 2. Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    print("\n2. TotalCharges converted to numeric")

    # 3. Missing values analysis
    print("\n3. Missing values:")
    print(df.isnull().sum())

    # 4. Investigate missing records
    missing_rows = df[df["TotalCharges"].isnull()]

    print("\n4. Missing TotalCharges records:")
    print(missing_rows[["tenure", "MonthlyCharges"]])

    # 5. Remove 11 records with missing TotalCharges
    before = len(df)

    df = df.dropna(subset=["TotalCharges"])

    removed = before - len(df)

    print(f"\n5. Removed missing records: {removed}")

    # 6. Check exact duplicates after dropping ID
    duplicate_count = df.duplicated().sum()

    print("\n6. Feature-identical records:", duplicate_count)

    print(
        "These are retained because different customers "
        "can have identical feature values."
    )

    # 7. Final validation
    print("\n========== FINAL CLEANED DATA ==========")

    print("Shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    return df

#to create new feature for tenure 
def create_features(df):
    df = df.copy()

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],  #Binning / Discretization    0-12,12-24 like this interval
        labels=[
            "New",
            "Growing",
            "Established",
            "Loyal"
        ]
    )

    return df

if __name__ == "__main__":
    df = load_data()

    cleaned_df = clean_data(df)

    featured_df = create_features(cleaned_df)

    featured_df.to_csv(
        PROCESSED_DIR / "featured_customer_churn.csv",
        index=False
    )

    print("\nFeature engineering completed!")
    print("\nTenure Group Distribution:")
    print(featured_df["TenureGroup"].value_counts())

    print("\nFinal Shape:", featured_df.shape)
    print("\nFinal Columns:")
    print(featured_df.columns.tolist())
