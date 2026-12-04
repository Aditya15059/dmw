import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score
)

# Load the uploaded bank dataset. The target column is "deposit".
df = pd.read_csv("bank.csv")
X = df.drop(columns=["deposit"])
y = df["deposit"].map({"no": 0, "yes": 1})

# Detect numerical and categorical columns automatically
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "bool"]).columns.tolist()

# Handle missing values, scale numbers, and encode categories
numeric_process = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)
categorical_process = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)
preprocessor = ColumnTransformer([
    ("numeric", numeric_process, num_cols),
    ("categorical", categorical_process, cat_cols)
])

# Train a Logistic Regression classification model
model = make_pipeline(preprocessor, LogisticRegression(max_iter=2000))
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
model.fit(X_train, y_train)

# Predict results and calculate evaluation measures
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", cm)
print("\nROC-AUC Score:", roc_auc_score(y_test, y_prob))

# Plot the confusion matrix
ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["No", "Yes"]
).plot()
plt.title("Bank Deposit Confusion Matrix")
plt.show()

# Plot the ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label="Logistic Regression")
plt.plot([0, 1], [0, 1], "--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Bank Deposit ROC Curve")
plt.legend()
plt.show()
