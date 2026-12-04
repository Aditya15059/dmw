import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Load the uploaded employee dataset
df = pd.read_csv("Messy_Employee_dataset.csv")
print("Original shape:", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Clean numerical columns using the median
for col in ["Age", "Salary"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

# Convert date values into a standard date format
df["Join_Date"] = pd.to_datetime(df["Join_Date"], errors="coerce")
df["Join_Year"] = df["Join_Date"].dt.year

# Keep phone numbers as text because they are identifiers, not measurements
df["Phone"] = df["Phone"].astype("string")

# Fill missing categorical values and encode selected categorical columns
cat_cols = [
    col for col in ["Department_Region", "Status", "Performance_Score", "Remote_Work"]
    if col in df.columns
]
for col in cat_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])
    df[col + "_Encoded"] = LabelEncoder().fit_transform(df[col].astype(str))

# Normalize numerical columns
scale_cols = [col for col in ["Age", "Salary"] if col in df.columns]
scaled_cols = [col + "_Scaled" for col in scale_cols]
df[scaled_cols] = MinMaxScaler().fit_transform(df[scale_cols])

print("\nMissing values after cleaning:\n", df.isnull().sum())
print("\nProcessed data preview:\n", df.head())

df.to_csv("employee_cleaned.csv", index=False)
print("\nSaved: employee_cleaned.csv")
