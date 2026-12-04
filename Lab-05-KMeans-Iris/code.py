import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load the Iris dataset directly from scikit-learn.
iris = load_iris(as_frame=True)
X = iris.data[["sepal length (cm)", "petal length (cm)"]]

X_scaled = StandardScaler().fit_transform(X)
model = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = model.fit_predict(X_scaled)

print("Cluster counts:")
for cluster, count in zip(*__import__("numpy").unique(labels, return_counts=True)):
    print(f"Cluster {cluster}: {count} samples")

plt.figure(figsize=(8, 5))
plt.scatter(X["sepal length (cm)"], X["petal length (cm)"], c=labels, cmap="viridis")
plt.xlabel("Sepal length (cm)")
plt.ylabel("Petal length (cm)")
plt.title("K-Means Clustering - Iris Dataset")
plt.tight_layout()
plt.show()
