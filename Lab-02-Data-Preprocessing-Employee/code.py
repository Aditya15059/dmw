import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Load the actual messy employee dataset
df = pd.read_csv("Messy_Employee_dataset.csv")
print("Original shape:", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing numerical values with the median
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values with the mode
cat_cols = df.select_dtypes(include=["object"]).columns
for col in cat_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# Convert Join_Date into a consistent date format
df["Join_Date"] = pd.to_datetime(df["Join_Date"], errors="coerce")
df["Join_Year"] = df["Join_Date"].dt.year

# Treat phone numbers as text, not quantities
df["Phone"] = df["Phone"].astype(str)

# Encode categorical columns
for col in cat_cols:
    df[col + "_Encoded"] = LabelEncoder().fit_transform(df[col].astype(str))

# Normalize numeric columns (exclude employee ID and phone)
scale_cols = [c for c in ["Age", "Salary"] if c in df.columns]
df[[c + "_Scaled" for c in scale_cols]] = MinMaxScaler().fit_transform(df[scale_cols])

print("\nCleaned shape:", df.shape)
print("\nMissing values after cleaning:\n", df.isnull().sum())
print("\nProcessed data preview:\n", df.head())

df.to_csv("employee_cleaned.csv", index=False)
print("\nSaved: employee_cleaned.csv")
