import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

df = pd.read_csv('../data.csv')
X = df[['x3', 'x7']].values.astype(float)
X_std = (X - X.mean(axis=0)) / X.std(axis=0)

def kmeans_simple(X, k=3, max_iter=200, seed=42):
    np.random.seed(seed)
    centroids = X[np.random.choice(len(X), k, replace=False)]

    for _ in range(max_iter):
        labels = np.argmin(cdist(X, centroids), axis=1)
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        if np.all(np.abs(new_centroids - centroids) < 1e-4):
            break
        centroids = new_centroids

    inertia = np.sum(np.min(cdist(X, centroids) ** 2, axis=1))
    return labels, inertia


# Пробуем разные k
for k in [2, 3, 4, 5]:
    labels, inertia = kmeans_simple(X_std, k=k)
    print(f"\nk = {k} | Inertia = {inertia:.1f}")
    print("Размер кластеров:", np.bincount(labels))

    # Визуализация
    plt.figure(figsize=(8, 6))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='Set2', s=10, alpha=0.7)
    plt.xlabel('x3')
    plt.ylabel('x7')
    plt.title(f'Кластеризация по x3 и x7 (k={k})')
    plt.colorbar(label='Кластер')
    plt.grid(True, alpha=0.3)
    plt.savefig(f'clusters_x3_x7_k{k}.png', dpi=300, bbox_inches='tight')
    plt.close()
