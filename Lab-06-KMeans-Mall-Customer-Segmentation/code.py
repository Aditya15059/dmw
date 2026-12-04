import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("Mall_Customers.csv")
X = df[["Annual_Income_k", "Spending_Score"]]
Xs = StandardScaler().fit_transform(X)
df["Cluster"] = KMeans(n_clusters=5, random_state=42, n_init=10).fit_predict(Xs)
plt.scatter(df["Annual_Income_k"], df["Spending_Score"], c=df["Cluster"])
plt.xlabel("Annual Income (thousands)"); plt.ylabel("Spending Score")
plt.title("Mall Customer Segmentation"); plt.show()
print(df)
