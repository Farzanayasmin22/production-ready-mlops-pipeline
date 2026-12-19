import pandas as pd 
from evidently import Report
from evidently.presets import DataDriftPreset

df = pd.read_csv("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Remove customerID
df = df.drop(columns=["customerID"])

# Separate features and target
reference_data = df.drop(columns=["Churn"])

print("Reference data shape:", reference_data.shape)
print(reference_data.head())

# Creating simulated production data
current_data = reference_data.sample(
    n=2000,
    random_state=42
).copy()

# Introduce data drift
current_data["MonthlyCharges"] = (
    current_data["MonthlyCharges"] + 30
)

print("\nCurrent production data:")
print(current_data.head())

print("\nCurrent data shape:", current_data.shape)

report = Report(
    metrics=[
        DataDriftPreset()
    ]
)

result = report.run(
    reference_data=reference_data,
    current_data=current_data
    
)

result.save_html("data_drift_report.html")

print("Data drift report generated successfully")