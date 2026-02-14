from sklearn.cluster import KMeans
import numpy as np

data = np.array([
    [1, 2], [1, 4], [1, 0],
    [10, 2], [10, 4], [10, 0]
])

model = KMeans(n_clusters=2, random_state=0)
model.fit(data)

print("Cluster Labels:", model.labels_)
