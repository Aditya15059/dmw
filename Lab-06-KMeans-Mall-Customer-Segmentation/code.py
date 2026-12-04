import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load the uploaded Mall Customers dataset
df = pd.read_csv("Mall_Customers.csv")

# Select the two actual columns used for customer segmentation
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

# Scale the features before applying K-Means
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create 5 customer clusters
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

print("Cluster counts:\n", df["Cluster"].value_counts().sort_index())
print("\nClustered data preview:\n", df.head())

# Display the customer clusters
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis",
    s=50
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Mall Customer Segmentation using K-Means")
plt.show()

df.to_csv("mall_customers_clustered.csv", index=False)
print("\nSaved: mall_customers_clustered.csv")
