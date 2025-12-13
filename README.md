1. Краткое описание проекта

1.1. Третьяков Вадим Андреевич
1.2. ЛПЦ22-ОБ-БИ1
1.3. Тема проекта
Прогнозирование оттока клиентов фитнес-клуба на основе данных о поведении клиентов.
1.4. Цель проекта
Создать инструмент для прогнозирования вероятности оттока клиентов фитнес-клуба, чтобы отдел маркетинга и клиентского сервиса мог предпринимать упреждающие действия по их удержанию, тем самым снижая финансовые потери.
1.5. Задачи проекта
Собрать данные о поведении клиентов фитнес клуба.
Выполнить предобработку данных: обработка пропусков, кодирование категориальных признаков, масштабирование, борьба с дисбалансом классов.
Построить и обучить классические модели машинного обучения для задачи бинарной классификации.
Выделить ключевые факторы, влияющие на отток клиентов.
1.6. Аннотация
Данный проект направлен на решение актуальной бизнес-проблемы — оттока клиентов фитнес-клуба.  Результатом является интерпретируемая модель, способная с заданной вероятностью выявлять клиентов, склонных к расторжению договора, а также перечень наиболее значимых факторов риска. Это позволяет клубу предлагать персональные условия или программы целевым группам клиентов.

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from google.colab import files
uploaded = files.upload()
     
Upload widget is only available when the cell has been executed in the current browser session. Please rerun this cell to enable.
Saving fitness_class_2212 (1).csv to fitness_class_2212 (1) (1).csv

file_name = list(uploaded.keys())[0]
df = pd.read_csv(file_name)

print("=" * 60)
print("ИНФОРМАЦИЯ О ДАННЫХ:")
print("=" * 60)
print(df.info())
print("\n" + "=" * 60)
print("ПЕРВЫЕ 10 СТРОК:")
print("=" * 60)
print(df.head(10))
print("\n" + "=" * 60)
print("ОСНОВНЫЕ СТАТИСТИКИ:")
print("=" * 60)
print(df.describe())

print("\n" + "=" * 60)
print("НАЧИНАЕМ ПРЕДОБРАБОТКУ ДАННЫХ")
print("=" * 60)

df['days_before'] = df['days_before'].astype(str).str.extract(r'(\d+)').astype(float)

print("Обработан столбец 'days_before'. Пример значений:")
print(df['days_before'].head())

weekday_map = {
    'Monday': 'Mon',
    'Wednesday': 'Wed',
    'Fri.': 'Fri',
    'Thursday': 'Thu',
    'Saturday': 'Sat',
    'Sunday': 'Sun',
    'Mondday': 'Mon'
}
df['day_of_week'] = df['day_of_week'].replace(weekday_map)

df['attended'] = df['attended'].replace({-0: 0, '0': 0, '1': 1, '-0': 0}).astype(int)
if df['weight'].dtype == object and 'NA' in df['weight'].values:
    df['weight'] = df['weight'].replace('NA', np.nan)

weight_median = df['weight'].median()
df['weight'] = df['weight'].fillna(weight_median).astype(float)

df['category'] = df['category'].replace('-', 'Unknown')

print("\n" + "=" * 60)
print("ПРЕДОБРАБОТКА ЗАВЕРШЕНА")
print("=" * 60)
print("\nУникальные значения в категориальных столбцах:")
print("day_of_week:", df['day_of_week'].unique())
print("category:", df['category'].unique())
print("time:", df['time'].unique())
     
============================================================
ИНФОРМАЦИЯ О ДАННЫХ:
============================================================
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 1500 entries, 0 to 1499
Data columns (total 8 columns):
 #   Column            Non-Null Count  Dtype  
---  ------            --------------  -----  
 0   booking_id        1500 non-null   int64  
 1   months_as_member  1500 non-null   int64  
 2   weight            1480 non-null   float64
 3   days_before       1500 non-null   object 
 4   day_of_week       1500 non-null   object 
 5   time              1500 non-null   object 
 6   category          1500 non-null   object 
 7   attended          1500 non-null   int64  
dtypes: float64(1), int64(3), object(4)
memory usage: 93.9+ KB
None

============================================================
ПЕРВЫЕ 10 СТРОК:
============================================================
   booking_id  months_as_member  weight days_before day_of_week time  \
0           1                17   79.56           8         Wed   PM   
1           2                10   79.01           2         Mon   AM   
2           3                16   74.53          14         Sun   AM   
3           4                 5   86.12          10         Fri   AM   
4           5                15   69.29           8         Thu   AM   
5           6                 7   93.33           2         Mon   AM   
6           7                11   88.59           6   Wednesday   PM   
7           8                 9   89.52          10         Fri   AM   
8           9                23   71.12          10        Fri.   AM   
9          10                 7   81.25          10         Fri   AM   

   category  attended  
0  Strength         0  
1      HIIT         0  
2  Strength         0  
3   Cycling         0  
4      HIIT         0  
5   Cycling         0  
6      HIIT         0  
7      HIIT         0  
8      HIIT         1  
9      HIIT         0  

============================================================
ОСНОВНЫЕ СТАТИСТИКИ:
============================================================
        booking_id  months_as_member       weight     attended
count  1500.000000       1500.000000  1480.000000  1500.000000
mean    750.500000         15.628667    82.610378     0.302667
std     433.157015         12.926543    12.765859     0.459565
min       1.000000          1.000000    55.410000     0.000000
25%     375.750000          8.000000    73.490000     0.000000
50%     750.500000         12.000000    80.760000     0.000000
75%    1125.250000         19.000000    89.520000     1.000000
max    1500.000000        148.000000   170.520000     1.000000

============================================================
НАЧИНАЕМ ПРЕДОБРАБОТКУ ДАННЫХ
============================================================
Обработан столбец 'days_before'. Пример значений:
0     8.0
1     2.0
2    14.0
3    10.0
4     8.0
Name: days_before, dtype: float64

============================================================
ПРЕДОБРАБОТКА ЗАВЕРШЕНА
============================================================
Обновленная информация о данных:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 1500 entries, 0 to 1499
Data columns (total 8 columns):
 #   Column            Non-Null Count  Dtype  
---  ------            --------------  -----  
 0   booking_id        1500 non-null   int64  
 1   months_as_member  1500 non-null   int64  
 2   weight            1500 non-null   float64
 3   days_before       1500 non-null   float64
 4   day_of_week       1500 non-null   object 
 5   time              1500 non-null   object 
 6   category          1500 non-null   object 
 7   attended          1500 non-null   int64  
dtypes: float64(2), int64(3), object(3)
memory usage: 93.9+ KB
None

Уникальные значения в категориальных столбцах:
day_of_week: ['Wed' 'Mon' 'Sun' 'Fri' 'Thu' 'Tue' 'Sat']
category: ['Strength' 'HIIT' 'Cycling' 'Yoga' 'Unknown' 'Aqua']
time: ['PM' 'AM']


plt.figure(figsize=(6,4))
sns.countplot(x='attended', data=df)
plt.title('Распределение целевой переменной Attended')
plt.show()
print(f"Доля посетивших: {df['attended'].mean():.2%}")
     

Доля посетивших: 30.27%
Вывод: Сильный дисбаланс классов. Посещают занятие лишь около ~26% клиентов. Необходимо исправить это. Например применить "Веса классов"



fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.boxplot(x='attended', y='months_as_member', data=df, ax=axes[0])
sns.boxplot(x='attended', y='weight', data=df, ax=axes[1])
sns.boxplot(x='attended', y='days_before', data=df, ax=axes[2])
plt.tight_layout()
plt.show()
     

У посетивших клиентов заметно больше медианный стаж (months_as_member). days_before и weight визуально имеют меньше различий.



fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, col in enumerate(['day_of_week', 'time', 'category']):
    plot_data = df.groupby(col)['attended'].mean().sort_values(ascending=False)
    sns.barplot(x=plot_data.index, y=plot_data.values, ax=axes[idx], palette='viridis')
    axes[idx].set_title(f'Доля посещений по признаку: {col}')
    axes[idx].set_ylabel('Доля посещений')
    axes[idx].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()
     
/tmp/ipython-input-1292804211.py:6: FutureWarning: 

Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.

  sns.barplot(x=plot_data.index, y=plot_data.values, ax=axes[idx], palette='viridis')
/tmp/ipython-input-1292804211.py:6: FutureWarning: 

Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.

  sns.barplot(x=plot_data.index, y=plot_data.values, ax=axes[idx], palette='viridis')
/tmp/ipython-input-1292804211.py:6: FutureWarning: 

Passing `palette` without assigning `hue` is deprecated and will be removed in v0.14.0. Assign the `x` variable to `hue` and set `legend=False` for the same effect.

  sns.barplot(x=plot_data.index, y=plot_data.values, ax=axes[idx], palette='viridis')

Вывод:

Наивысшая доля посещений в воскресенье (Sun) и субботу (Sat). Понедельник (Mon) и среда (Wed) имеют низкую посещаемость.

Занятия утром (AM) посещают значительно чаще, чем вечером (PM).

Занятия Yoga, Cycling, Aqua имеют более высокую долю посещений. Strength и особенно HIIT — более низкую.

Для числовых признаков построим матрицу корреляций (Пирсона) и тепловую карту.

Рассчитаем корреляцию с целевой переменной.



num_cols = ['months_as_member', 'weight', 'days_before', 'attended']
corr_matrix = df[num_cols].corr()

plt.figure(figsize=(8,6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Матрица корреляций (числовые признаки)')
plt.show()

print("Корреляция признаков с Attended:")
print(corr_matrix['attended'].sort_values(ascending=False))
     

Корреляция признаков с Attended:
attended            1.000000
months_as_member    0.485526
days_before         0.024068
weight             -0.283259
Name: attended, dtype: float64
Наибольшая положительная корреляция с целевой переменной у months_as_member (~0.5).


import tensorflow as tf
from tensorflow import keras
from keras import layers, callbacks

def create_nn_model(input_dim):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc_roc'),
            keras.metrics.AUC(name='auc_pr', curve='PR')
        ]
    )
    return model


early_stopping = callbacks.EarlyStopping(
    monitor='val_auc_pr',
    patience=15,
    mode='max',
    restore_best_weights=True
)
     
Проверка кода


import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from io import StringIO

from google.colab import files
uploaded = files.upload()

df['days_before'] = df['days_before'].astype(str).str.extract(r'(\d+)').astype(float)

df['day_of_week'] = df['day_of_week'].replace({
    'Monday': 'Mon',
    'Wednesday': 'Wed',
    'Fri.': 'Fri',
    'Thursday': 'Thu',
    'Saturday': 'Sat',
    'Sunday': 'Sun'
})

df['attended'] = df['attended'].replace({-0: 0}).astype(int)

if df['weight'].dtype == object and df['weight'].str.contains('NA').any():
    df['weight'] = df['weight'].replace('NA', np.nan)
df['weight'] = pd.to_numeric(df['weight'], errors='coerce')
df['weight'] = df['weight'].fillna(df['weight'].median())

df['category'] = df['category'].replace('-', 'Unknown')

print("Первые 5 строк данных:")
print(df.head())
print(f"\nВсего строк: {len(df)}")

X = df.drop(['booking_id', 'attended'], axis=1)
y = df['attended']

categorical_features = ['day_of_week', 'time', 'category']
numeric_features = ['months_as_member', 'weight', 'days_before']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features)
])

X_processed = preprocessor.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print(f"\nРазмер тренировочной выборки: {X_train.shape}")
print(f"Размер тестовой выборки: {X_test.shape}")
print(f"Доля посещений в тренировочных данных: {y_train.mean():.2%}")

model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nАрхитектура модели:")
model.summary()

history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=30,
    batch_size=16,
    verbose=1
)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f'\nТочность на тестовых данных: {acc:.2%}')

new_client = pd.DataFrame({
    'months_as_member': [8],
    'weight': [82.5],
    'days_before': [4],
    'day_of_week': ['Wed'],
    'time': ['PM'],
    'category': ['Cycling']
})

new_client_processed = preprocessor.transform(new_client)
prediction = model.predict(new_client_processed, verbose=0)[0][0]

print(f"\nПрогноз для нового клиента:")
print(f"Вероятность посещения: {prediction:.1%}")
if prediction > 0.5:
    print("Клиент, скорее всего, ПРИДЕТ на занятие")
else:
    print("Клиент, скорее всего, НЕ ПРИДЕТ на занятие")
     
Upload widget is only available when the cell has been executed in the current browser session. Please rerun this cell to enable.
Saving fitness_class_2212 (1).csv to fitness_class_2212 (1) (2).csv
Первые 5 строк данных:
   booking_id  months_as_member  weight  days_before day_of_week time  \
0           1                17   79.56          8.0         Wed   PM   
1           2                10   79.01          2.0         Mon   AM   
2           3                16   74.53         14.0         Sun   AM   
3           4                 5   86.12         10.0         Fri   AM   
4           5                15   69.29          8.0         Thu   AM   

   category  attended  
0  Strength         0  
1      HIIT         0  
2  Strength         0  
3   Cycling         0  
4      HIIT         0  

Всего строк: 1500

Размер тренировочной выборки: (1050, 18)
Размер тестовой выборки: (450, 18)
Доля посещений в тренировочных данных: 30.29%

Архитектура модели:
/usr/local/lib/python3.12/dist-packages/keras/src/layers/core/dense.py:93: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
  super().__init__(activity_regularizer=activity_regularizer, **kwargs)
Model: "sequential_3"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ dense_9 (Dense)                 │ (None, 64)             │         1,216 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_2 (Dropout)             │ (None, 64)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_10 (Dense)                │ (None, 32)             │         2,080 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_3 (Dropout)             │ (None, 32)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_11 (Dense)                │ (None, 1)              │            33 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 3,329 (13.00 KB)
 Trainable params: 3,329 (13.00 KB)
 Non-trainable params: 0 (0.00 B)
Epoch 1/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 2s 8ms/step - accuracy: 0.6676 - loss: 0.6139 - val_accuracy: 0.7762 - val_loss: 0.5218
Epoch 2/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7529 - loss: 0.5479 - val_accuracy: 0.7810 - val_loss: 0.4979
Epoch 3/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7625 - loss: 0.4951 - val_accuracy: 0.7619 - val_loss: 0.4951
Epoch 4/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7774 - loss: 0.4724 - val_accuracy: 0.7667 - val_loss: 0.4897
Epoch 5/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.7759 - loss: 0.4707 - val_accuracy: 0.7714 - val_loss: 0.4826
Epoch 6/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.7786 - loss: 0.4493 - val_accuracy: 0.7810 - val_loss: 0.4865
Epoch 7/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 6ms/step - accuracy: 0.7862 - loss: 0.4372 - val_accuracy: 0.7714 - val_loss: 0.4840
Epoch 8/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 7ms/step - accuracy: 0.7882 - loss: 0.4565 - val_accuracy: 0.7667 - val_loss: 0.4826
Epoch 9/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 1s 6ms/step - accuracy: 0.7534 - loss: 0.4716 - val_accuracy: 0.7810 - val_loss: 0.4781
Epoch 10/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 1s 9ms/step - accuracy: 0.7824 - loss: 0.4707 - val_accuracy: 0.7714 - val_loss: 0.4809
Epoch 11/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7787 - loss: 0.4616 - val_accuracy: 0.7714 - val_loss: 0.4820
Epoch 12/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7795 - loss: 0.4630 - val_accuracy: 0.7714 - val_loss: 0.4839
Epoch 13/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7727 - loss: 0.4724 - val_accuracy: 0.7762 - val_loss: 0.4792
Epoch 14/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7790 - loss: 0.4470 - val_accuracy: 0.7667 - val_loss: 0.4816
Epoch 15/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7855 - loss: 0.4325 - val_accuracy: 0.7714 - val_loss: 0.4810
Epoch 16/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7810 - loss: 0.4611 - val_accuracy: 0.7714 - val_loss: 0.4809
Epoch 17/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7809 - loss: 0.4479 - val_accuracy: 0.7667 - val_loss: 0.4829
Epoch 18/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7915 - loss: 0.4436 - val_accuracy: 0.7667 - val_loss: 0.4883
Epoch 19/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.8211 - loss: 0.4125 - val_accuracy: 0.7667 - val_loss: 0.4905
Epoch 20/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7846 - loss: 0.4449 - val_accuracy: 0.7714 - val_loss: 0.4864
Epoch 21/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7812 - loss: 0.4745 - val_accuracy: 0.7667 - val_loss: 0.4871
Epoch 22/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7952 - loss: 0.4259 - val_accuracy: 0.7667 - val_loss: 0.4879
Epoch 23/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 5ms/step - accuracy: 0.7980 - loss: 0.4303 - val_accuracy: 0.7619 - val_loss: 0.4851
Epoch 24/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7972 - loss: 0.4216 - val_accuracy: 0.7619 - val_loss: 0.4854
Epoch 25/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7958 - loss: 0.4413 - val_accuracy: 0.7667 - val_loss: 0.4883
Epoch 26/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7821 - loss: 0.4345 - val_accuracy: 0.7667 - val_loss: 0.4919
Epoch 27/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.7925 - loss: 0.4322 - val_accuracy: 0.7667 - val_loss: 0.4973
Epoch 28/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.8102 - loss: 0.4005 - val_accuracy: 0.7619 - val_loss: 0.5008
Epoch 29/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.8122 - loss: 0.3975 - val_accuracy: 0.7667 - val_loss: 0.4949
Epoch 30/30
53/53 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.8028 - loss: 0.4256 - val_accuracy: 0.7714 - val_loss: 0.4948

Точность на тестовых данных: 76.00%
WARNING:tensorflow:6 out of the last 13 calls to <function TensorFlowTrainer.make_predict_function.<locals>.one_step_on_data_distributed at 0x7c88307c36a0> triggered tf.function retracing. Tracing is expensive and the excessive number of tracings could be due to (1) creating @tf.function repeatedly in a loop, (2) passing tensors with different shapes, (3) passing Python objects instead of tensors. For (1), please define your @tf.function outside of the loop. For (2), @tf.function has reduce_retracing=True option that can avoid unnecessary retracing. For (3), please refer to https://www.tensorflow.org/guide/function#controlling_retracing and https://www.tensorflow.org/api_docs/python/tf/function for  more details.
Прогноз для нового клиента:
Вероятность посещения: 3.6%
Клиент, скорее всего, НЕ ПРИДЕТ на занятие
