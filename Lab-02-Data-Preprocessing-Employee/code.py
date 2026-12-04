import pandas as pd
from sklearn.preprocessing import MinMaxScaler
df = pd.read_csv("employee.csv").drop_duplicates()
for c in ["Age", "Experience", "Salary"]:
    df[c] = df[c].fillna(df[c].median())
for c in ["Department", "Education", "Attrition"]:
    df[c] = df[c].fillna(df[c].mode()[0])
df = pd.get_dummies(df, columns=["Department", "Education"], dtype=int)
df[["Age_Scaled", "Experience_Scaled", "Salary_Scaled"]] = MinMaxScaler().fit_transform(df[["Age", "Experience", "Salary"]])
print(df)
df.to_csv("employee_cleaned.csv", index=False)
