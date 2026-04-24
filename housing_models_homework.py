import ssl

import certifi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor


FEATURES = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms']


def print_section(title):
    print('\n' + '=' * 90)
    print(title)
    print('=' * 90)


def configure_ssl_certificates():
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())


def load_housing_data():
    configure_ssl_certificates()
    housing = fetch_california_housing(as_frame=True)
    x = housing.data[FEATURES]
    y = housing.target
    return x, y


def split_regression_data(x, y):
    return train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
    )


def task_1(x_train, x_test, y_train, y_test):
    print_section('Завдання 1. DecisionTreeRegressor')

    model = DecisionTreeRegressor(max_depth=4, random_state=42)
    model.fit(x_train, y_train)

    test_r2 = r2_score(y_test, model.predict(x_test))

    results = pd.DataFrame([
        {
            'Модель': 'DecisionTreeRegressor(max_depth=4)',
            'Test R²': round(test_r2, 4),
        }
    ])

    print(results.to_string(index=False))
    return test_r2


def task_2(x_train, x_test, y_train, y_test, tree_test_r2):
    print_section('Завдання 2. Decision Tree vs Random Forest')

    forest_model = RandomForestRegressor(n_estimators=100, random_state=42)
    forest_model.fit(x_train, y_train)

    forest_test_r2 = r2_score(y_test, forest_model.predict(x_test))

    results = pd.DataFrame([
        {
            'Модель': 'DecisionTreeRegressor',
            'Test R²': round(tree_test_r2, 4),
        },
        {
            'Модель': 'RandomForestRegressor',
            'Test R²': round(forest_test_r2, 4),
        },
    ])

    print(results.to_string(index=False))
    return forest_test_r2


def task_3(x_train, x_test, y_train, y_test, forest_test_r2):
    print_section('Завдання 3. XGBRegressor vs Random Forest')

    xgb_model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        objective='reg:squarederror',
        n_jobs=1,
        verbosity=0,
    )
    xgb_model.fit(x_train, y_train)

    xgb_test_r2 = r2_score(y_test, xgb_model.predict(x_test))

    results = pd.DataFrame([
        {
            'Модель': 'RandomForestRegressor',
            'Test R²': round(forest_test_r2, 4),
        },
        {
            'Модель': 'XGBRegressor',
            'Test R²': round(xgb_test_r2, 4),
        },
    ])

    print(results.to_string(index=False))

    if xgb_test_r2 > forest_test_r2:
        print('\nВисновок: XGBRegressor працює краще за Random Forest на цих даних.')
    elif xgb_test_r2 < forest_test_r2:
        print('\nВисновок: Random Forest працює краще за XGBRegressor на цих даних.')
    else:
        print('\nВисновок: обидві моделі мають однакову якість.')


def task_4(x, y):
    print_section('Завдання 4. Класифікація ціни житла через LogisticRegression')

    median_price = np.median(y)
    y_class = (y > median_price).astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y_class,
        test_size=0.2,
        random_state=42,
        stratify=y_class,
    )

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000)),
    ])
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)

    metrics = pd.DataFrame([
        {
            'Accuracy': round(accuracy_score(y_test, predictions), 4),
            'Precision': round(precision_score(y_test, predictions), 4),
            'Recall': round(recall_score(y_test, predictions), 4),
            'F1': round(f1_score(y_test, predictions), 4),
        }
    ])

    print(f'Медіана ціни житла: {median_price:.4f}')
    print('Клас 1: ціна вища за медіану')
    print('Клас 0: ціна нижча або дорівнює медіані\n')
    print(metrics.to_string(index=False))

    matrix = confusion_matrix(y_test, predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=['<= median', '> median'],
    )
    display.plot(cmap='Greens')
    plt.title('Confusion Matrix для LogisticRegression')
    plt.tight_layout()


def main():
    x, y = load_housing_data()
    x_train, x_test, y_train, y_test = split_regression_data(x, y)

    tree_test_r2 = task_1(x_train, x_test, y_train, y_test)
    forest_test_r2 = task_2(x_train, x_test, y_train, y_test, tree_test_r2)
    task_3(x_train, x_test, y_train, y_test, forest_test_r2)
    task_4(x, y)

    plt.show()


if __name__ == '__main__':
    main()
