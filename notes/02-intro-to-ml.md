# Kaggle Intro to Machine Learning — Cheat Sheet

Course: [Intro to Machine Learning](https://www.kaggle.com/learn/intro-to-machine-learning)

## 1. How Models Work

- A **model** learns patterns from data and uses them to predict.
- Decision tree: predicts by asking a series of yes/no questions about the data.
- **Features** = the inputs a model uses to decide (`Size`, `YearBuilt`, ...).
- Fitting = learning the rules from data; predicting = applying them to new cases.

```
Simplified tree:
Size > 1600 sqft?
├─ Yes → YearBuilt > 2000? → predict high
└─ No  → predict low
```

## 2. Basic Data Exploration

- Load a CSV into a **DataFrame** with `pd.read_csv`.
- `.head()` shows the first rows; `.describe()` summarizes numeric columns.
- `.describe()` output: `count`, `mean`, `std`, `min`, max + percentiles.
- Check columns & shape to understand what you have before modeling.

```python
import pandas as pd
home_data = pd.read_csv("train.csv")
home_data.columns
home_data.describe()
home_data.shape     # (rows, columns)
```

## 3. Your First Machine Learning Model

- Split your data into **target** and **features**:
  - `y` = target (what you predict, a Series).
  - `X` = features (inputs used for decisions, a DataFrame).
- Pick a model (`DecisionTreeRegressor`), then `fit` then `predict`.
- In this lesson you fit on ALL data (validation comes next lesson).
- `random_state=1` makes results reproducible.

```python
y = home_data.SalePrice

features = ['LotArea', 'YearBuilt', '1stFlrSF', '2ndFlrSF',
            'FullBath', 'BedroomAbvGr', 'TotRmsAbvGrd']
X = home_data[features]

from sklearn.tree import DecisionTreeRegressor
model = DecisionTreeRegressor(random_state=1)
model.fit(X, y)
predictions = model.predict(X)
```

## 4. Model Validation

- **Why it matters**: predicting on data the model already trained on looks perfect, but it "memorized" those rows. Real test = unseen data.
- **MAE (Mean Absolute Error)**: average absolute difference between predictions and actual values. Lower = better.
- **Solution**: `train_test_split` keeps some data (`val`) out of training.
- Fit on `train`, predict on `val`, compare with `val` actuals.
- MAE arguments are symmetric: `(actual, pred)` == `(pred, actual)`.

```python
from sklearn.model_selection import train_test_split

train_X, val_X, train_y, val_y = train_test_split(X, y, random_state=1)

model = DecisionTreeRegressor(random_state=1)
model.fit(train_X, train_y)
val_predictions = model.predict(val_X)

from sklearn.metrics import mean_absolute_error
val_mae = mean_absolute_error(val_predictions, val_y)
print(val_mae)
```

## 5. Underfitting and Overfitting

- `max_leaf_nodes` controls **tree size / complexity**.
  - Too small → **underfitting**: tree too simple to capture patterns → high error on both train and val.
  - Too large → **overfitting**: tree memorizes quirks/noise of training data → low train error, high val error.
- **Only use validation error to pick tree size** — never judge by training error alone.
- Tune by trying several sizes, keep the one with lowest val MAE.
- After choosing size, refit on ALL data for the final model.

```python
def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=0)
    model.fit(train_X, train_y)
    return mean_absolute_error(val_y, model.predict(val_X))

candidate = [5, 25, 50, 100, 250, 500]
scores = {n: get_mae(n, train_X, val_X, train_y, val_y) for n in candidate}
best_tree_size = min(scores, key=scores.get)

final_model = DecisionTreeRegressor(max_leaf_nodes=best_tree_size, random_state=1)
final_model.fit(X, y)   # refit on all data
```

## 6. Random Forests

- Rapid improvement over a single decision tree.
- **Ensemble**: many trees trained on data (with randomness), predictions are averaged.
- Averaging weakens overfitting — a single deep tree can memorize noise; many trees cancel it out.
- `n_estimators` = number of trees in the forest. Exercise uses `100`; not explained in the tutorial text, it's set in the exercise code.
- Same workflow: split → fit → predict → check MAE.

```python
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(n_estimators=100, random_state=1)
rf_model.fit(train_X, train_y)
pred_y = rf_model.predict(val_X)

rf_val_mae = mean_absolute_error(val_y, pred_y)
```

## 7. Machine Learning Competitions

- Data is split into `train` (has `SalePrice`) and `test` (no target). Goal: predict `test`, save to `submission.csv`, submit for a score.
- Workflow: ① train model on ALL data, ② read `test.csv` using the same features, ③ predict, ④ save as `Id` + `SalePrice`, ⑤ submit.
- **Why refit on all data**: validation was only for choosing the model; for final predictions use all data (more data → more accurate).
- Optional tuning: loop over `n_estimators` and pick the lowest MAE — same pattern as `max_leaf_nodes` (lesson 5).
- Kaggle suggests next: Intermediate ML (missing values, categorical variables, XGBoost) — but my path: Pandas first.

```python
rf_model_on_full_data = RandomForestRegressor(n_estimators=72, random_state=1)
rf_model_on_full_data.fit(X, y)          # refit on all data

test_X = test_data[features]             # same features, no target
test_preds = rf_model_on_full_data.predict(test_X)

output = pd.DataFrame({'Id': test_data.Id, 'SalePrice': test_preds})
output.to_csv('submission.csv', index=False)
```

## Gotchas

- Lesson 3 uses ALL data (no split); split appears in lesson 4.
- `random_state`: `=1` for both split and model in this course (keeps runs identical).
- `mean_absolute_error` order doesn't matter (symmetric) — course shows both `(pred, y)` and `(y, pred)`, stay consistent.
- `y` uses dot/attribute access (`home_data.SalePrice`); `X` uses a list of columns `home_data[features]`.
- Keep a hold-out `val` set: do not fit on it, or validation becomes meaningless (leakage).
- Competition final model is refit on ALL data (not just the train split).
- `test_X` must use the same feature columns used during training.
- `submission.csv` must contain the `Id` + `SalePrice` columns.