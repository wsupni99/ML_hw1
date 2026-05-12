import pandas as pd
from sklearn.preprocessing import OneHotEncoder
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
import warnings
warnings.filterwarnings('ignore')

# Загрузка и осмотр данных
df = pd.read_csv('AmesHousing.csv')
print(f"Размер датасета: {df.shape}")
print("\nПервые 5 строк:\n", df.head())
print("\nПропуски:\n", df.isnull().sum().sort_values(ascending=False).head(20))
# Много пропусков в категориальных колонках (Pool QC, Alley, Fence и т.д.) - отсутствие объекта

# Очистка пропусков
# Категориальные признаки = None
cat_na_cols = ['Alley', 'Pool QC', 'Fence', 'Misc Feature', 'Fireplace Qu',
               'Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond',
               'Bsmt Qual', 'Bsmt Cond', 'Bsmt Exposure', 'BsmtFin Type 1',
               'BsmtFin Type 2']

for col in cat_na_cols:
    if col in df.columns:
        df[col] = df[col].fillna('None')

# Числовые признаки = 0
num_na_to_zero = ['Bsmt Full Bath', 'Bsmt Half Bath', 'Garage Cars', 'Garage Area',
                  'BsmtFin SF 1', 'BsmtFin SF 2', 'Bsmt Unf SF', 'Total Bsmt SF',
                  'Mas Vnr Area']

for col in num_na_to_zero:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# ширина участка, выходящая на дорогу - заполняем медианой по району
if 'Lot Frontage' in df.columns:
    df['Lot Frontage'] = df.groupby('Neighborhood')['Lot Frontage'].transform(
        lambda x: x.fillna(x.median())
    )

# Остальные пропуски = 0
df = df.fillna(0)

print("Пропуски после обработки:", df.isnull().sum().sum())
print("Размер датасета после очистки:", df.shape)

# One-Hot Encoding
print("\n=== One-Hot Encoding ===")

# Выбираем категориальные колонки
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print(f"Найдено категориальных колонок: {len(categorical_cols)}")

# Была ошибка смешаных типов данных
# Исправление смешанных типов (строки)
for col in categorical_cols:
    df[col] = df[col].astype(str)

encoder = OneHotEncoder(
    sparse_output=False,
    drop='first',
    handle_unknown='ignore'
)

encoded_array = encoder.fit_transform(df[categorical_cols])

encoded_df = pd.DataFrame(
    encoded_array,
    columns=encoder.get_feature_names_out(categorical_cols)
)

# Объединяем
df_encoded = pd.concat([
    df.drop(columns=categorical_cols).reset_index(drop=True),
    encoded_df.reset_index(drop=True)
], axis=1)

print(f"Размер датасета после One-Hot Encoding: {df_encoded.shape}")
print(f"Количество признаков теперь: {df_encoded.shape[1]}")
# Было 43 категориальных колонки → после кодирования 279 признаков.

# Ridge Regression + Важность признаков
print("\n=== Ridge Regression ===")

# Подготовка данных для модели
X = df_encoded.drop(columns=['SalePrice', 'Order', 'PID'], errors='ignore')
y = df_encoded['SalePrice']

print(f"Количество признаков для обучения: {X.shape[1]}")

# Разделяем на train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Масштабирование
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Обучаем Ridge
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_scaled, y_train)

# Предсказания и оценка качества
y_pred = ridge.predict(X_test_scaled)

print(f"R² score: {r2_score(y_test, y_pred):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):.0f} $")

# топ 10 самых важных признаков
coef_df = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': ridge.coef_
})

coef_df['Abs_Coefficient'] = abs(coef_df['Coefficient'])
top10 = coef_df.nlargest(10, 'Abs_Coefficient')

print("\n=== топ 10 самых важных признаков ===")
print(top10[['Feature', 'Abs_Coefficient']].round(2))

# R² = 0.8656 - ок
# в среднем ошибаемся на 16 тысяч долларов.

# Странно, что Misc Feature - дополнительные особенности
# и Roof Matl - материал крыши доминируют
# Это происходит из-за того, что мало домов с ними
# Gr Liv Area только на 10 месте...

# Визуализация Gr Liv Area vs SalePrice
print("\n=== Визуализация зависимости ===")

plt.figure(figsize=(10, 6))
sns.scatterplot(x='Gr Liv Area', y='SalePrice', data=df, alpha=0.7)

# Линия тренда
sns.regplot(x='Gr Liv Area', y='SalePrice', data=df,
            scatter=False, color='red', line_kws={'linewidth': 2.5})

plt.title('Зависимость цены продажи от жилой площади')
plt.xlabel('Жилая площадь (Gr Liv Area), кв. футов')
plt.ylabel('Цена продажи (SalePrice), $')
plt.grid(True, alpha=0.3)

# plt.savefig('price_vs_area.png', dpi=200, bbox_inches='tight')
# Есть выбросы в правом нижнем углу — дома с большой площадью (>4000), но низкой ценой (<200 тысяч)

# ====================== 6. Поиск аномалий ======================
print("\n=== Поиск аномалий ===")

# Используем два главных признака
features_for_anomaly = ['Gr Liv Area', 'SalePrice']
iso_forest = IsolationForest(contamination=0.05, random_state=42)

df['Anomaly'] = iso_forest.fit_predict(df[features_for_anomaly])
anomalies = df[df['Anomaly'] == -1]

print(f"Найдено аномалий с помощью Isolation Forest: {len(anomalies)}")
print("\nПримеры аномалий (самые подозрительные):")
print(anomalies[['Gr Liv Area', 'SalePrice', 'Overall Qual', 'Year Built']].sort_values('SalePrice').head(8))

# Сравнение моделей: До и После удаления аномалий
print("\n=== Сравнение качества модели ===")


def train_and_evaluate(X, y, name=""):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = Ridge(alpha=1.0)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    print(f"{name}R² = {r2_score(y_test, y_pred):.4f} | MAE = {mean_absolute_error(y_test, y_pred):.0f}$")


# До удаления
X_full = df_encoded.drop(columns=['SalePrice', 'Order', 'PID'], errors='ignore')
y_full = df_encoded['SalePrice']
train_and_evaluate(X_full, y_full, "До удаления аномалий:    ")

# После удаления
df_clean = df[df['Anomaly'] != -1].copy()
df_encoded_clean = df_encoded.loc[df_clean.index]

X_clean = df_encoded_clean.drop(columns=['SalePrice', 'Order', 'PID'], errors='ignore')
y_clean = df_encoded_clean['SalePrice']
train_and_evaluate(X_clean, y_clean, "После удаления аномалий: ")

print(f"\nУдалено аномалий: {len(df) - len(df_clean)}")

# R²: 0.8656 → 0.9230
# MAE: 16274$ → 12618$
# Вывод: удаление аномалий положительно сказалось на модели!

# ====================== 7. Сегментация домов ======================
print("\n=== Сегментация на логические группы ===")


def get_house_segment(row):
    if row['Overall Qual'] >= 8 and row['Gr Liv Area'] >= 2000:
        return 'Premium / Luxury'
    elif row['Overall Qual'] >= 7 and row['Gr Liv Area'] >= 1500:
        return 'High Quality'
    elif row['Year Built'] >= 1995 or row['Year Remod/Add'] >= 2000:
        return 'Modern / New'
    elif row['Overall Qual'] <= 4 or row['Gr Liv Area'] <= 1000:
        return 'Budget / Old'
    else:
        return 'Standard / Average'


# Применяем сегментацию
df['Segment'] = df.apply(get_house_segment, axis=1)

print("Распределение по сегментам:")
print(df['Segment'].value_counts())

# Средняя цена по сегментам (для понимания, хотя сегментация делалась без цены)
print("\nСредняя цена по сегментам:")
print(df.groupby('Segment')['SalePrice'].mean().round(0).sort_values(ascending=False))

# Получилось 5 логических сегментов:
# - Premium / Luxury (193 дома) - самые дорогие
# - High Quality
# - Modern / New
# - Standard / Average (самый большой сегмент)
# - Budget / Old
# Сегментация логичная и отражает реальные различия в рынке недвижимости.

# ====================== 8. PCA (Метод главных компонент) ======================
print("\n=== PCA ===")

# Берем только числовые признаки (без цены и id)
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
numerical_cols = [col for col in numerical_cols if col not in ['SalePrice', 'Order', 'PID', 'Anomaly']]

X_num = df[numerical_cols].fillna(0)

# Стандартизация + PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_num)

# возьмём 15 компонент
pca = PCA(n_components=15)
X_pca = pca.fit_transform(X_scaled)

# Сколько дисперсии объясняют компоненты
explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print(f"Первые 15 компонент объясняют {cumulative_variance[-1]:.2%} дисперсии данных")
print(f"Первые 5 компонент объясняют {cumulative_variance[4]:.2%} дисперсии")

# Визуализация объясненной дисперсии
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, 'bo-')
plt.xlabel('Количество главных компонент')
plt.ylabel('Накопленная объясненная дисперсия')
plt.title('Какую долю дисперсии объясняет PCA')
plt.grid(True)
plt.axhline(y=0.95, color='r', linestyle='--', label='95% дисперсии')
plt.legend()
# plt.savefig('pca_variance.png', dpi=150)

# Модель на PCA компонентах
X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca, df['SalePrice'],
                                                            test_size=0.2, random_state=42)
ridge_pca = Ridge(alpha=1.0)
ridge_pca.fit(X_train_pca, y_train)
y_pred_pca = ridge_pca.predict(X_test_pca)

print(f"\nR² модели на PCA (15 компонент): {r2_score(y_test, y_pred_pca):.4f}")
print(f"MAE на PCA: {mean_absolute_error(y_test, y_pred_pca):.0f}$")

# Модель на PCA даёт R² = 0.8210 - хуже, чем на полных данных (0.923).
# Вывод: для предсказания цены лучше использовать исходные признаки,


# Временной анализ
print("\n=== Анализ динамики цен по времени ===")

# Создаём новые признаки
df['House Age'] = df['Yr Sold'] - df['Year Built']
df['Remod Age'] = df['Yr Sold'] - df['Year Remod/Add']

# Динамика по годам
print("Средняя цена по годам продажи:")
year_price = df.groupby('Yr Sold')['SalePrice'].agg(['mean', 'count']).round(0)
print(year_price)

# Динамика по месяцам
print("\nСредняя цена по месяцам продажи:")
month_price = df.groupby('Mo Sold')['SalePrice'].mean().round(0)
print(month_price)

# Влияние возраста дома
print("\nКорреляция цены с возрастом дома:", df['SalePrice'].corr(df['House Age']).round(3))
print("Корреляция цены с возрастом после ремонта:", df['SalePrice'].corr(df['Remod Age']).round(3))

# Визуализация
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
year_price['mean'].plot(kind='bar')
plt.title('Средняя цена по годам продажи')
plt.ylabel('Средняя цена, $')
plt.xlabel('Год продажи')

plt.subplot(1, 2, 2)
month_price.plot(kind='bar')
plt.title('Сезонность: Средняя цена по месяцам')
plt.ylabel('Средняя цена, $')
plt.xlabel('Месяц')

plt.tight_layout()
# plt.savefig('time_analysis.png', dpi=150)

# Анализ кризиса 2008
print("\n=== Анализ кризиса 2008 ===")
crisis = df[df['Yr Sold'].isin([2007, 2008, 2009])].groupby('Yr Sold')['SalePrice'].mean().round(0)
print(crisis)
print(f"Падение цены с 2007 по 2008: {((crisis[2008] - crisis[2007]) / crisis[2007] * 100):.1f}%")

# Средняя цена немного упала в 2008 году (-3.4% по сравнению с 2007).
# Кризис 2008 года в этом датасете проявился слабо.
# Сезонность: самые высокие цены в августе-сентябре, самые низкие в апреле.
# Возраст дома сильно отрицательно коррелирует с ценой (-0.56).
