from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(Path(__file__).resolve().parent / "Mall_Customers.csv")
print("MALL CUSTOMER DATA")
print(df.head().to_string(index=False))

features = df[["Annual Income (k$)", "Spending Score (1-100)"]]
scaled = StandardScaler().fit_transform(features)
model = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(scaled)

print("\nCUSTOMERS WITH CLUSTER LABELS")
print(df[["CustomerID", "Annual Income (k$)", "Spending Score (1-100)", "Cluster"]].to_string(index=False))
print("\nCUSTOMERS PER CLUSTER")
print(df["Cluster"].value_counts().sort_index())

for cluster in sorted(df["Cluster"].unique()):
    group = df[df["Cluster"] == cluster]
    plt.scatter(group["Annual Income (k$)"], group["Spending Score (1-100)"], label=f"Cluster {cluster}")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Mall Customer Segmentation using K-Means")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
