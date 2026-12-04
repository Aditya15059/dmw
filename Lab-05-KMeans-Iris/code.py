import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
iris = load_iris(as_frame=True)
X = iris.data[["sepal length (cm)", "petal length (cm)"]]
Xs = StandardScaler().fit_transform(X)
labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(Xs)
plt.scatter(X.iloc[:,0], X.iloc[:,1], c=labels)
plt.xlabel("Sepal length (cm)"); plt.ylabel("Petal length (cm)")
plt.title("K-Means Clustering - Iris"); plt.show()
