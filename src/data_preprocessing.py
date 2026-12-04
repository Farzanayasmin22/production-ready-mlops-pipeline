
import pandas as pd

# 1. Load raw dataset
df = pd.read_csv(
    "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# 2. Convert TotalCharges into numeric values
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# 3. Handle missing values
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# 4. Remove unnecessary customerID column
df = df.drop(columns=["customerID"])

# 5. Verify cleaning
print("Missing values after cleaning:")
print(df.isnull().sum())

print("\nDataset shape:")
print(df.shape)

# 6. Save cleaned dataset
df.to_csv(
    "data/processed/cleaned_customer_data.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
print("Preprocessing pipeline executed!")
