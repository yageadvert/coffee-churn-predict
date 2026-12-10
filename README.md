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

- Удалено 814 дубликатов по всем признакам, кроме `userid`.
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

| Модель | PR-AUC | F1 |
|---|---|---|
| Dummy | 0.060 | 0.000 |
| LogReg v1 | 0.648 | 0.432 |
| LogReg v2 | 0.684 | 0.479 |
| LogReg v3 (C=0.1) | 0.685 | 0.477 |

Финальная оценка на отложенном тесте (порог 0.5):

| Метрика | Значение |
|---|---|
| PR-AUC | 0.730 |
| F1 (класс 1) | 0.489 |
| Precision (класс 1) | 0.341 |
| Recall (класс 1) | 0.867 |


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

