import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score
d = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.25, random_state=42, stratify=d.target)
models = {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), "Decision Tree": DecisionTreeClassifier(random_state=42)}
plt.figure()
for name, model in models.items():
    model.fit(Xtr, ytr); pred = model.predict(Xte); prob = model.predict_proba(Xte)[:,1]
    cm = confusion_matrix(yte, pred)
    print("\n", name, "\nAccuracy:", accuracy_score(yte,pred), "\nConfusion Matrix:\n", cm, "\nROC-AUC:", roc_auc_score(yte,prob))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=d.target_names).plot()
    plt.title(name + " Confusion Matrix"); plt.show()
    fpr,tpr,_ = roc_curve(yte,prob); plt.plot(fpr,tpr,label=name)
plt.plot([0,1],[0,1],"--",label="Random"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("Breast Cancer ROC"); plt.legend(); plt.show()
