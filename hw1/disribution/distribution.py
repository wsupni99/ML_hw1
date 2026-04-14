import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('../data.csv')

plt.figure(figsize=(15, 10))

for i, col in enumerate(df.columns, 1):
    plt.subplot(4, 3, i)
    plt.hist(df[col], bins=80, color='skyblue', edgecolor='black')
    plt.title(col)
    plt.xlabel('Значение')
    plt.ylabel('Количество')

plt.suptitle('Распределение всех признаков', fontsize=16)
plt.tight_layout()
plt.savefig('all_distributions.png', dpi=300)
