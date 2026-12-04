import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
df = pd.read_csv("student_performance.csv").drop_duplicates()
for c in ["Age", "StudyHours", "Marks"]:
    df[c] = df[c].fillna(df[c].mean())
for c in ["Gender", "Course"]:
    df[c] = df[c].fillna(df[c].mode()[0])
for c in ["Gender", "Course"]:
    df[c + "_Code"] = LabelEncoder().fit_transform(df[c])
scaler = MinMaxScaler()
df[["Age_Scaled", "StudyHours_Scaled", "Marks_Scaled"]] = scaler.fit_transform(df[["Age", "StudyHours", "Marks"]])
print(df)
df.to_csv("student_performance_cleaned.csv", index=False)
