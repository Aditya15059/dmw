import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Load the uploaded full Student Performance dataset
df = pd.read_csv("Student_Performance.csv")
print("Original shape:", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing numerical values with the mean
num_cols = df.select_dtypes(include=["number"]).columns.tolist()
for col in num_cols:
    if col != "student_id":
        df[col] = df[col].fillna(df[col].mean())

# Fill missing categorical values with the most frequent value
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
for col in cat_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# Encode categorical data into numeric labels
for col in cat_cols:
    df[col + "_Encoded"] = LabelEncoder().fit_transform(df[col].astype(str))

# Normalize numerical columns, excluding the student ID
scale_cols = [c for c in num_cols if c != "student_id"]
scaled_cols = [c + "_Scaled" for c in scale_cols]
df[scaled_cols] = MinMaxScaler().fit_transform(df[scale_cols])

print("\nMissing values after cleaning:\n", df.isnull().sum())
print("\nProcessed data preview:\n", df.head())

df.to_csv("student_performance_cleaned.csv", index=False)
print("\nSaved: student_performance_cleaned.csv")
