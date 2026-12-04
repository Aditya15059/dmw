import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score
)

data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25,
    random_state=42, stratify=data.target
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)
    ),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

roc_results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Confusion Matrix:\n", cm)
    print("ROC-AUC:", auc)

    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=data.target_names
    ).plot()
    plt.title(name + " - Confusion Matrix")
    plt.tight_layout()
    plt.show()

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_results.append((name, fpr, tpr, auc))

plt.figure(figsize=(7, 5))
for name, fpr, tpr, auc in roc_results:
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Breast Cancer - ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()
