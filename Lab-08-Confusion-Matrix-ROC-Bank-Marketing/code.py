import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score
df = pd.read_csv("bank_marketing.csv")
X = df.drop(columns=["Subscribed"]); y = df["Subscribed"].map({"no":0,"yes":1})
num = ["age","balance","duration","campaign"]; cat = ["job","marital","contact"]
prep = ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),num),("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),cat)])
model = make_pipeline(prep,LogisticRegression(max_iter=2000))
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.25,random_state=42,stratify=y)
model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
cm=confusion_matrix(yte,pred)
print("Accuracy:",accuracy_score(yte,pred),"\nConfusion Matrix:\n",cm,"\nROC-AUC:",roc_auc_score(yte,prob))
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["No","Yes"]).plot(); plt.title("Bank Marketing Confusion Matrix"); plt.show()
fpr,tpr,_=roc_curve(yte,prob); plt.plot(fpr,tpr,label="Logistic Regression"); plt.plot([0,1],[0,1],"--",label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("Bank Marketing ROC"); plt.legend(); plt.show()
