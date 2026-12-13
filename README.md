# Модель для прогнозирования оттока клиентов для сервиса доставки кофе
Модель, которая предсказывает отток клиентов кофейного сервиса. Для каждого клиента она считает вероятность ухода, чтобы бизнес мог вовремя запустить удерживающие акции.


```text
coffee-churn-predict/
├── .gitignore
├── README.md
├── data/
    └── coffee_churn_dataset.csv
├── models/
    ├── churn_model_v1.0.joblib
    ├── model_meta.json
    └── requirements_model.txt
└── requirements.txt
```


## Цели и задачи проекта
**Цель:** Построить модель бинарной классификации, которая спрогнозирует вероятность оттока каждого клиента в следующем месяце.

**Задачи:**
1. Подготовить среду и библиотеки
2. Провести мсследовательский анализ данных (EDA)
3. Провести предобработку данных
4. Обучить базовую модель и проанализировать метрики
5. Расширить поле новых признаков
6. Подобрать гиперпараметры для модели
7. Обучить финальную модели и подготовить артефакты

## Данные

- Файл `coffee_churn_dataset.csv`, 10 450 строк, 27 столбцов.
- Целевой признак `churn` (1 — клиент ушёл). Классы несбалансированы: ушедших около 6% (602 клиента).
- Признаки: частота и стоимость заказов, расходы за неделю и месяц, доля скидок, активность в приложении, оценки отзывов, подписка, тип телефона, геолокация и другие.

## Подготовка данных

- Удалено 414 дубликатов по всем признакам, кроме `userid`.
- Отрицательные значения в признаках, где они невозможны, заменены нулями.
- Удалены два экстремальных выброса по `total_spent_last_month` и `total_spent_last_week`.
- Пропуски заполняются внутри пайплайна: медианой для числовых и модой для категориальных признаков.
- Для отбора признаков использована корреляция PhiK. Из пар сильно связанных признаков убрано по одному (`total_spent_last_month`, `median_order_value`, `order_frequency_month`). Слабые признаки (`seasons`, `last_coffee_type`, `prefer_redroast` и другие) исключены.


## Модель

- Разбиение 80/20 со стратификацией: 8 027 строк на обучение и валидацию, 2 007 на тест. `random_state=42`.
- Препроцессинг: `SimpleImputer`, `StandardScaler`, `OneHotEncoder`. Геолокация (101 значение) кодируется с `max_categories=4`.
- Преобразования числовых признаков: корень из `total_spent_last_week` и `avg_order_value`, квадрат для `app_open_sperweek` и `app_crashes_last_month`.
- Алгоритм: `LogisticRegression(C=0.1, class_weight='balanced', solver='liblinear')`.
- Метрики: PR-AUC (основная) и F1. Кросс-валидация — `StratifiedKFold`, 5 фолдов.


## Стек
- Python: pandas, numpy, matplotlib, seaborn, phik
- Машинное обучение: scikit-learn (Pipeline, ColumnTransformer, LogisticRegression), joblib
- Инструменты: Jupyter Notebook, Git, GitHub


## Ключевые результаты
Кросс-валидация на train/val:

| Модель                                                                                | PR-AUC       | F1           |
| ------------------------------------------------------------------------------------- | ------------ | ------------ |
| Dummy                                                                                 | 0.06 ± 0.0   | 0.0 ± 0.0    |
| LogReg_v1 (base)                                                                      | 0.62 ± 0.05  | 0.425 ± 0.01 |
| LogReg_v2 (new_features)                                                              | 0.669 ± 0.04 | 0.469 ± 0.02 |
| LogReg_v3 (new_features+geo_bin)                                                      | 0.665 ± 0.04 | 0.47 ± 0.03  |
| LogReg_v4 (new_features+geo_bin+del_feat)                                             | 0.666 ± 0.04 | 0.47 ± 0.02  |
| LogReg_v5 (new_features+geo_bin+del_feat+del_other_feat)                              | 0.679 ± 0.04 | 0.483 ± 0.02 |
| LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=0.01+class_weight=None)     | 0.676 ± 0.04 | 0.486 ± 0.06 |
| LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=0.1+class_weight=None)      | 0.688 ± 0.04 | 0.558 ± 0.06 |
| LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=1+class_weight=None)        | 0.688 ± 0.04 | 0.573 ± 0.05 |
| LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=10+class_weight=None)       | 0.689 ± 0.04 | 0.576 ± 0.05 |
| LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=0.01+class_weight=balanced) | 0.685 ± 0.04 | 0.47 ± 0.02  |
| LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=0.1+class_weight=balanced)  | 0.682 ± 0.04 | 0.485 ± 0.02 |
| LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=1+class_weight=balanced)    | 0.679 ± 0.04 | 0.483 ± 0.02 |
| LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=10+class_weight=balanced)   | 0.679 ± 0.04 | 0.484 ± 0.02 |

Финальная оценка на отложенном тесте (порог 0.5) для модели LogReg_v6 (new_features+geo_bin+del_feat+del_other_feat+C=10+class_weight=None):

| Метрика | Значение |
|---|---|
| PR-AUC | 0.728 |
| F1 (класс 1) | 0.621 |
| Precision (класс 1) | 0.843 |
| Recall (класс 1) | 0.492 |


## Как запустить проект
git clone https://github.com/yageadvert/coffee-churn-predict.git \
cd game-sales-analysis\
pip install -r requirements.txt\
jupyter notebook


## Как запустить модель
```python
import joblib

loaded_model = joblib.load('models/churn_model_v1.0.joblib')

proba = loaded_model['model'].predict_proba(X_new)[:, 1]
pred = loaded_model['model'].predict(X_new)
```


## Автор
https://github.com/yageadvert

