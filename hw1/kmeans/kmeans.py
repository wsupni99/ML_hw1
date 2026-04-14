import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

# Загрузка и просмотр
df = pd.read_csv('../data.csv')
# print(df.shape)
# print(df.describe())
X = df.values.astype(float)

# Стандартизация
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)
X_std = (X - mean) / std


# Мой K-means
def kmeans(X, k, max_iter=100, tol=1e-4, seed=42):
    np.random.seed(seed)
    # Случайная инициализация центроидов
    idx = np.random.choice(X.shape[0], k, replace=False)
    centroids = X[idx].copy()

    for _ in range(max_iter):
        # присваиваем метки
        distances = cdist(X, centroids)  # расстояния до всех центроидов
        labels = np.argmin(distances, axis=1)

        # пересчитываем центроиды
        new_centroids = np.array([X[labels == i].mean(axis=0)
                                  if np.sum(labels == i) > 0 else centroids[i]
                                  for i in range(k)])
        if np.all(np.abs(new_centroids - centroids) < tol):
            break
        centroids = new_centroids

    # Финальная inertia
    distances = cdist(X, centroids)
    inertia = np.sum(np.min(distances ** 2, axis=1))
    return labels, centroids, inertia

#
# # Метод локтя
# inertias = []
# K_range = range(1, 11)
# for k in K_range:
#     _, _, inertia = kmeans(X_std, k)
#     inertias.append(inertia)
#     print(f'k={k} → inertia = {inertia:.2f}')
#
# # График локтя
# plt.figure(figsize=(10, 6))
# plt.plot(K_range, inertias, 'bo-', markersize=8)
# plt.xlabel('Количество кластеров k')
# plt.ylabel('Inertia (внутрикластерная сумма квадратов)')
# plt.title('Метод локтя для выбора k')
# plt.grid(True)
# plt.show()



# ========================== Финальная кластеризация ==========================
k = 5
print(f"\nВыполняем K-means с k={k}...")
labels, centroids, inertia = kmeans(X_std, k=k)

df['cluster'] = labels

print(f"Inertia = {inertia:.2f}")
print("\nРазмер каждого кластера:")
print(df['cluster'].value_counts().sort_index())

print("\nСредние значения по кластерам:")
print(df.groupby('cluster').mean().round(2))

# ========================== Визуализация ==========================
cov = np.cov(X_std.T)
eigvals, eigvecs = np.linalg.eigh(cov)
idx = np.argsort(eigvals)[::-1]
X_pca = X_std @ eigvecs[:, idx[:2]]

plt.figure(figsize=(11, 8))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', s=8, alpha=0.7)
plt.xlabel('Главная компонента 1')
plt.ylabel('Главная компонента 2')
plt.title(f'Результат кластеризации K-means (k = {k})')
plt.colorbar(label='Кластер')
plt.grid(True, alpha=0.3)

plt.savefig(f'clusters_k{k}.png', dpi=300, bbox_inches='tight')
print(f"\nГрафик сохранён: clusters_k{k}.png")
plt.close()