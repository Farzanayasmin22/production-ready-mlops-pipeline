import pandas as pd

df = pd.read_csv(r"C:\Users\yasmi\OneDrive\Documents\Mlops-customer-churn\data\raw\WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("First 5 rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nChurn Distribution:")
print(df["Churn"].value_counts())


# Check blank strings in TotalCharges
blank_values = df["TotalCharges"].str.strip().eq("").sum()

print("Blank TotalCharges values:", blank_values)

# Convert TotalCharges to numeric temporarily
total_charges_numeric = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Check values that could not be converted
print(
    "Invalid TotalCharges values:",
    total_charges_numeric.isna().sum()
)

# Display affected customer records
print("\nRows with invalid TotalCharges:")
print(
    df[total_charges_numeric.isna()][
        ["customerID", "tenure", "TotalCharges", "Churn"]
    ]
)
