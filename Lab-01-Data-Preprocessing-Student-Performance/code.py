from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

DATA_DIR = Path(__file__).resolve().parent
input_file = DATA_DIR / "Student_Performance.csv"
output_file = DATA_DIR / "student_performance_cleaned.csv"

df = pd.read_csv(input_file)
print("Original shape:", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum())

df = df.drop_duplicates()

# Fill missing numerical values with the mean (student_id is an identifier).
num_cols = df.select_dtypes(include="number").columns.tolist()
for col in num_cols:
    if col != "student_id":
        df[col] = df[col].fillna(df[col].mean())

# Fill missing text values with the most frequent value.
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
for col in cat_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# Encode categorical columns and scale numerical columns.
for col in cat_cols:
    df[col + "_Encoded"] = LabelEncoder().fit_transform(df[col].astype(str))

scale_cols = [col for col in num_cols if col != "student_id"]
if scale_cols:
    df[[col + "_Scaled" for col in scale_cols]] = MinMaxScaler().fit_transform(df[scale_cols])

print("\nMissing values after cleaning:\n", df.isnull().sum())
print("\nProcessed data preview:\n", df.head())
df.to_csv(output_file, index=False)
print("\nSaved:", output_file.name)
