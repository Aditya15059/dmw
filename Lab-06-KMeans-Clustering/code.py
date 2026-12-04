# LAB 06: K-Means Clustering
# Run: python code.py
# Install: pip install numpy pandas matplotlib seaborn scikit-learn

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_blobs

# Step 1: Generate sample dataset (300 records, 4 groups)
X, y_true = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)

df = pd.DataFrame(X, columns=["Feature1", "Feature2"])

print("Dataset:")
print(df.head())

# Step 2: Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# Step 3: Apply K-Means
kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
kmeans.fit(X_scaled)

# Step 4: Add cluster labels
df["Cluster"] = kmeans.labels_

print("\nCluster Assignments:")
print(df.head())

print("\nCluster Centers:")
print(kmeans.cluster_centers_)

# Step 5: Visualize with Matplotlib
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Feature1"],
    df["Feature2"],
    c=df["Cluster"],
    cmap="viridis",
    s=40
)
plt.title("K-Means Clustering - Matplotlib")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# Step 6: Visualize with Seaborn
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Feature1",
    y="Feature2",
    hue="Cluster",
    palette="viridis",
    s=60
)
plt.title("K-Means Clustering - Seaborn")
plt.show()

# Step 7: Display inertia
print("\nInertia:", kmeans.inertia_)

# Step 8: Elbow method for K = 1 to 9
inertia_values = []
for k in range(1, 10):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    model.fit(X_scaled)
    inertia_values.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(1, 10), inertia_values, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(range(1, 10))
plt.show()
