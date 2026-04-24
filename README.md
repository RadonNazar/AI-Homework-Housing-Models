# Homework: Decision Trees, Ensembles and Classification

Усі 4 завдання виконані в одному Python-файлі:

```bash
housing_models_homework.py
```

## Запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python housing_models_homework.py
```

Якщо на macOS `XGBoost` покаже помилку про `libomp.dylib`, встановіть системну бібліотеку:

```bash
brew install libomp
```

## Завдання

- DecisionTreeRegressor для California Housing.
- Порівняння DecisionTreeRegressor та RandomForestRegressor.
- XGBRegressor і порівняння з Random Forest.
- LogisticRegression для бінарної класифікації ціни житла відносно медіани.
