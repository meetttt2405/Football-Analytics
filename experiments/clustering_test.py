import numpy as np
from sklearn.cluster import KMeans

colors = np.array([
    [76, 54, 41],
    [13, 82, 110],
    [76, 39, 31],
    [22, 78, 98]
])

model = KMeans(n_clusters=2, random_state=42, n_init=10)

labels = model.fit_predict(colors)

for i, label in enumerate(labels):
    print("Player", i + 1, "-> Team", label + 1)

print("Cluster centers:")
print(model.cluster_centers_)