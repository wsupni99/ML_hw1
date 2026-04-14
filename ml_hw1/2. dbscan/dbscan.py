import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

df = pd.read_csv('../data.csv')
X = df.values.astype(float)
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)
X_std = (X - mean) / std


# ====================== DBSCAN ======================
def dbscan(X, eps=1.5, min_samples=10):
    n = X.shape[0]
    labels = np.full(n, -1, dtype=int)  # -1 = шум
    cluster_id = 0
    visited = np.zeros(n, dtype=bool)

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True

        # Находим соседей точки i
        distances = cdist(X[i:i + 1], X)[0]
        neighbors = np.where(distances <= eps)[0]

        if len(neighbors) < min_samples:
            continue  # шум, оставляем -1

        # Новый кластер
        labels[i] = cluster_id
        seed_set = list(neighbors)

        j = 0
        while j < len(seed_set):
            p = seed_set[j]
            if not visited[p]:
                visited[p] = True
                dist_p = cdist(X[p:p + 1], X)[0]
                new_neigh = np.where(dist_p <= eps)[0]
                if len(new_neigh) >= min_samples:
                    for neigh in new_neigh:
                        if labels[neigh] == -1:
                            labels[neigh] = cluster_id
                            seed_set.append(neigh)
            j += 1

        cluster_id += 1

    return labels


# ====================== Тестирование ======================
eps_values = [1.0, 1.2, 1.5, 1.8, 2.0]
min_samples_values = [10, 15, 20]

for eps in eps_values:
    for min_s in min_samples_values:
        print(f"\n--- DBSCAN: eps={eps}, min_samples={min_s} ---")
        labels = dbscan(X_std, eps=eps, min_samples=min_s)

        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels[unique_labels != -1])
        n_noise = np.sum(labels == -1)

        print(f"Кластеров найдено: {n_clusters}")
        print(f"Шума: {n_noise} ({n_noise / len(labels) * 100:.1f}%)")

        if n_clusters > 0:
            sizes = np.bincount(labels[labels != -1])
            print("Размеры кластеров:", sizes)

        # Сохраняем график
        cov = np.cov(X_std.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = np.argsort(eigvals)[::-1]
        X_pca = X_std @ eigvecs[:, idx[:2]]

        plt.figure(figsize=(11, 8))
        plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', s=6, alpha=0.7)
        plt.xlabel('Главная компонента 1')
        plt.ylabel('Главная компонента 2')
        plt.title(f'DBSCAN (eps={eps}, min_samples={min_s}) — {n_clusters} кластеров')
        plt.colorbar(label='Кластер (-1 = шум)')
        plt.grid(True, alpha=0.3)
        plt.savefig(f'dbscan_eps{eps}_min{min_s}.png', dpi=250, bbox_inches='tight')
        plt.close()
        print(f"График сохранён: dbscan_eps{eps}_min{min_s}.png")