# Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import numpy as np

# 1. Load the dataset (we will ignore the labels)
iris = load_iris()
X = iris.data # We only use the features, not the labels (y)

# 2. Initialize the K-Means model to find 3 clusters
# The algorithm has no access to the true iris.target labels.
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)   

# 3. Fit the model to the data to find patterns
kmeans.fit(X)

# 4. Get the cluster assignments for each data point
cluster_labels = kmeans.labels_

print(f"\n--- Unsupervised Learning ---")
print(f"The model grouped flowers into 3 clusters without any labels.")
print(f"First 10 flowers' assigned clusters: {cluster_labels[:10]}")
## cluster '1' might correspond to true label '0'.
print(f"First 10 flowers' actual species:    {iris.target[:10]}")