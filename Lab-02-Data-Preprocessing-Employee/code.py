from pathlib import Path
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

DATA_DIR = Path(__file__).resolve().parent
input_file = DATA_DIR / "Messy_Employee_dataset.csv"
output_file = DATA_DIR / "employee_cleaned.csv"

df = pd.read_csv(input_file)
print("Original shape:", df.shape)
print("\nMissing values before cleaning:\n", df.isnull().sum())
df = df.drop_duplicates()

# Convert and fill numerical columns.
for col in ["Age", "Salary"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].fillna(df[col].median())

# Convert the joining date and extract its year.
df["Join_Date"] = pd.to_datetime(df["Join_Date"], errors="coerce")
df["Join_Year"] = df["Join_Date"].dt.year

# Phone numbers are identifiers, so keep them as text.
df["Phone"] = df["Phone"].astype("string")

# Fill and encode the categorical columns used in this experiment.
cat_cols = ["Department_Region", "Status", "Performance_Score", "Remote_Work"]
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
    df[col + "_Encoded"] = LabelEncoder().fit_transform(df[col].astype(str))

scale_cols = ["Age", "Salary"]
df[[col + "_Scaled" for col in scale_cols]] = MinMaxScaler().fit_transform(df[scale_cols])

print("\nMissing values after cleaning:\n", df.isnull().sum())
print("\nProcessed data preview:\n", df.head())
df.to_csv(output_file, index=False)
print("\nSaved:", output_file.name)
