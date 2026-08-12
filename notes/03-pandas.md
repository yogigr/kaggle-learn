# Kaggle Pandas — Cheat Sheet

Course: [Pandas](https://www.kaggle.com/learn/pandas)

## 1. Creating, Reading and Writing

- Two core objects:
  - **Series** = 1D column (values + index + optional name).
  - **DataFrame** = 2D table (columns + index).
- Build by hand with dict: keys = columns.
- `index=` sets row labels; `name=` names a Series.
- Read/write CSV with `pd.read_csv` / `df.to_csv`.
- `index_col=0` uses the first column as the index (e.g. ID).

```python
fruits = pd.DataFrame({'Apples': [30], 'Bananas': [21]})

fruit_sales = pd.DataFrame({'Apples': [35, 41],
                            'Bananas': [21, 34]},
                           index=['2017 Sales', '2018 Sales'])

ingredients = pd.Series(['4 cups', '1 cup'], index=['Flour', 'Milk'], name='Dinner')

reviews = pd.read_csv("wine.csv")            # read file
reviews = pd.read_csv("wine.csv", index_col=0)  # first col becomes index
reviews.to_csv("wine.csv", index=False)      # write file
```

## 2. Indexing, Selecting and Assigning

- Select a column: `df.col` or `df["col"]` → returns a **Series**.
- **Native accessors** (position): `df["col"]`, `df[0:5]`, `df[df.col > 90]`.
- **`loc`** (label-based): `df.loc[index_label, column_name]` — includes the end.
- **`iloc`** (integer position): `df.iloc[0]`, `df.iloc[:, 0]` — excludes the end (like Python).
- `:` = all of that axis; `df.loc[:, "col"]` selects all rows of a column.
- Assigning: `df["new_col"] = ...` adds/updates a column.

```python
desc = reviews.description          # column → Series

first_description = reviews.description.iloc[0]   # 1st value by position
first_row = reviews.iloc[0]                       # 1st row → Series

reviews.iloc[0:3]                    # first 3 rows by position
reviews.loc[0:3]                     # rows with label 0..3 (inclusive!)
reviews.loc[:, "country":"province"] # columns label 0..2

df["col"] = other_values             # assign a new column
```

## 3. Summary Functions and Maps

- Summary: `df.col.median()`, `.mean()`, `.max()`, `.std()`, `.count()`, `.sum()`.
- `unique()` → distinct values; `value_counts()` → count per value.
- Column arithmetic works element-wise (e.g. center by subtracting mean).
- **map**: transform each value of a Series with a function.
- **apply**: apply a function that needs multiple columns / entire DataFrame.
- `lambda x: expr` — tiny inline function.

```python
median_points = reviews.points.median()      # 88.0

countries = reviews.country.unique()         # distinct values
reviews_per_country = reviews.country.value_counts()

centered_price = reviews.price - reviews.price.mean()   # element-wise

bargain = reviews.loc[(reviews.points / reviews.price).idxmax(), 'title']

tropical = reviews.description.map(lambda x: "tropical" in x).sum()

def rating(x):
    return "high" if x.points >= 90 else "low"
star_ratings = reviews.apply(rating, axis='columns')
```

## 4. Grouping and Sorting

- **groupby**: split data into groups by a column, then apply a fn per group.
- `groupby('col').size()` → count per group (reviews per category).
- `groupby('col').other.max()` → agg per group on another column.
- `agg([min, max])` → multiple aggregates into a DataFrame.
- `sort_values(by=[...])` → sort a DataFrame by column(s); `ascending=False` desc.
- `sort_index()` → sort by index (e.g. prices ascending).
- Multiple keys: `groupby(['col1', 'col2'])` = nested groups.

```python
reviews_written = reviews.groupby('taster_twitter_handle').size()

best_rating_per_price = reviews.groupby('price').points.max().sort_index()

price_extremes = reviews.groupby('variety').price.agg([min, max])

sorted_varieties = price_extremes.sort_values(by=['min', 'max'], ascending=False)

price_extremes.sort_values(by='min')     # ascending default

country_variety = reviews.groupby(['country', 'variety']).size().sort_values(ascending=False)
```

## 5. Data Types and Missing Values

- `dtype` = data type of a column/Series (`int64`, `float64`, `object`, `bool`).
- `astype('str')` (or `astype(int)`) converts column type.
- Missing values = `NaN` (represented as `None` in Python).
- Detect: `isnull()` → boolean Series; count with `.sum()`.
- Fill: `fillna(value)` replaces NaN with a value.
- Common pattern: fill missing + count values.

```python
reviews.points.dtype              # int64

point_strings = reviews.points.astype('str')

n_missing_prices = reviews.price.isnull().sum()     # 8996

reviews_per_region = reviews.region_1.fillna('Unknown').value_counts()
```

## 6. Renaming and Combining

- **rename** columns/index via `rename(columns={'old': 'new'})` (returns a copy).
- **concat**: stack multiple DataFrames vertically (same columns).
- **set_index**: promote a column to the index.
- **join**: combine two DataFrames on their index (keys).
- **merge** (alternative): combine on a column; `left_on`/`right_on` set keys.

```python
reviews.rename(columns={'region_1': 'region', 'region_2': 'locale'})

combined = pd.concat([df1, df2])                 # stack rows

combined = df1.set_index("Key").join(df2.set_index("Key"))   # join on index

df.merge(other, left_on="id", right_on="id")     # merge on a column
```

## Gotchas

- `df.col` works only for valid attribute names; `df["col"]` is safer and works for any name.
- **`loc` is inclusive** of the stop; **`iloc` is exclusive** (matches Python slicing).
- `loc`/`iloc` take `[rows, columns]` — order matters.
- `map` = Series only; `apply` = DataFrame rows/columns (`axis`).
- `value_counts()` drops NaN by default; `.describe()` summarizes numeric columns.
- Reading CSV: check `index_col` — otherwise an extra index column appears.
- `groupby` alone returns a lazy object — always chain an aggregation (`size`, `max`, `agg`, ...).
- `sort_values` uses column names (`by=`); `sort_index` sorts the index.
- `fillna` returns a copy — assign it or use `inplace=True` to keep changes.
- `rename` default also returns a copy (no mutation).
- `join` works on the index; `merge` works on columns — pick per use case.
- Check `dtype` before math: strings won't sum; convert with `astype`.
