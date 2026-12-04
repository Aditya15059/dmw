# LAB 03: Data Preprocessing Techniques
# Run from this folder: python code.py
# Install: pip install pandas numpy scikit-learn

import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

# Step 1: Load the CSV dataset
df = pd.read_csv("dataset.csv")

print("Original Dataset:")
print(df)

# Step 2: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 3: Fill missing numerical values using mean
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Salary"] = df["Salary"].fillna(df["Salary"].mean())

# Step 4: Fill missing categorical value using mode
df["Department"] = df["Department"].fillna(df["Department"].mode()[0])

print("\nAfter Handling Missing Values:")
print(df)

# Step 5: Remove duplicate records
df = df.drop_duplicates().copy()
print("\nAfter Removing Duplicates:")
print(df)

# Step 6: Convert categorical values into numbers
department_encoder = LabelEncoder()
gender_encoder = LabelEncoder()

df["Department_Encoded"] = department_encoder.fit_transform(df["Department"])
df["Gender_Encoded"] = gender_encoder.fit_transform(df["Gender"])

print("\nAfter Label Encoding:")
print(df)

# Step 7: Normalize Age and Salary (range 0 to 1)
minmax = MinMaxScaler()
df[["Age_Normalized", "Salary_Normalized"]] = minmax.fit_transform(
    df[["Age", "Salary"]]
)

# Step 8: Standardize Age and Salary (mean approximately 0)
scaler = StandardScaler()
df[["Age_Standardized", "Salary_Standardized"]] = scaler.fit_transform(
    df[["Age", "Salary"]]
)

print("\nFinal Preprocessed Dataset:")
print(df)

print("\nRemaining Missing Values:")
print(df.isnull().sum())
