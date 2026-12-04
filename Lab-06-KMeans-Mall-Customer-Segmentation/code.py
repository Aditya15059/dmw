from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent
input_file = DATA_DIR / "Mall_Customers.csv"
output_file = DATA_DIR / "mall_customers_clustered.csv"

df = pd.read_csv(input_file)
features = ["Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]

X_scaled = StandardScaler().fit_transform(X)
model = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X_scaled)

print("Cluster counts:\n", df["Cluster"].value_counts().sort_index())
print("\nClustered data preview:\n", df.head())

plt.figure(figsize=(8, 5))
plt.scatter(df[features[0]], df[features[1]], c=df["Cluster"], cmap="viridis", s=50)
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.title("Mall Customer Segmentation using K-Means")
plt.tight_layout()
plt.show()

df.to_csv(output_file, index=False)
print("\nSaved:", output_file.name)
