# Kaggle Python — Cheat Sheet

Course: [Python](https://www.kaggle.com/learn/python)

## 1. Hello, Python

- Code is split into **cells**; the result of the last cell is shown.
- `print()` for explicit output.
- `help(obj)` & `obj?` — documentation in the notebook.
- Basic types: `int`, `float`, `bool`, `str`, `list`.

```python
print("Hello, world!")
```

## 2. Functions and Getting Help

- A function is a reusable block of code: `def name(param):`.
- Default argument: `def greet(name="world")`.
- `return` gives back a value; without `return` → `None`.
- **return** vs **print**: return stores a value, print only displays it.
- Arguments can be positional or keyword (`f(2, b=3)`).
- `help(f)` or `f?` to read the docstring.

```python
def add(a, b):
    return a + b

add(2, 3)     # 5
add(a=2, b=3) # keyword args
```

## 3. Booleans and Conditionals

- Operators: `==`, `!=`, `<`, `>`, `<=`, `>=`, `in`.
- Logic: `and`, `or`, `not` (words, not `&&`/`||`).
- `if / elif / else`, uses indentation, no parentheses.

```python
x = 5
if x > 0 and x < 10:
    print("small positive")
elif x == 0:
    print("zero")
else:
    print("other")
```

## 4. Lists

- Ordered, can mix types: `[1, "a", 2.5]`.
- Index starts at `0`; **negative** = from the end (`-1` is the last).
- Slice `l[start:stop:step]` — `stop` is exclusive.
- Mutating: `append`, `pop`, `remove`, `insert`, `+` (concat), `len`.
- Aliasing: `b = a` **copies the reference**; use `b = a.copy()` or `a[:]`.

```python
l = [1, 2, 3]
l[-1]        # 3
l[1:]        # [2, 3]
l.append(4)  # [1, 2, 3, 4]
len(l)       # 4
```

## 5. Loops and List Comprehensions

- `for x in seq:` / `while cond:`.
- `range(n)` for 0..n-1; `range(start, stop)`.
- `enumerate(seq)` → `(index, value)`.
- Comprehension: `[expr for x in seq if cond]` — replaces loop+append.

```python
for i, v in enumerate(["a", "b"]):
    print(i, v)

squares = [n**2 for n in range(5)]     # [0,1,4,9,16]
evens   = [n for n in range(10) if n % 2 == 0]
```

## 6. Strings and Dictionaries

- **Strings**:
  - Double/single quotes; f-string for interpolation: `f"x = {x}"`.
  - Common methods: `.upper()`, `.lower()`, `.strip()`, `.split(sep)`, `.replace(a,b)`, `s + s`, `len(s)`.
  - Slice & index same as lists.
- **Dictionaries** (`dict`):
  - key:value pairs, `{"key": value}`.
  - Access: `d["key"]`; safe: `d.get("key", default)`.
  - Mutating: `d["key"] = val`, `del d["key"]`.
  - Iterating: `d.items()` → `(key, value)`.

```python
name = "ogi"
f"Hello {name}"            # 'Hello ogi'

d = {"a": 1, "b": 2}
d.get("c", 0)              # 0, no error
for k, v in d.items():
    print(k, v)
```

## 7. Working with External Libraries

- Imports: `import numpy as np`, `from pandas import DataFrame`.
- Common ML libraries: **pandas** (data), **numpy** (numeric), **matplotlib** (plots), **sklearn** (ML).
- Standard aliases `as np`/`pd` for consistent code.
- Common DataFrame methods: `.head()`, `.shape`, `.info()`, `.describe()`, `.isnull().sum()`.

```python
import pandas as pd
df = pd.DataFrame({"col": [1, 2, 3]})
df.shape       # (3, 1)
df.describe()
```

## Gotchas

- `b = a` on a list is an **alias**, not a copy → use `a.copy()`.
- `return` vs `print` — don't expect a result from print.
- Mutable default args (`def f(x=[])`) are reused between calls → use `None`.
- Slice `stop` is **exclusive**: `l[0:2]` takes index 0,1.
- `%` is modulo, not percent.
- Keep indentation consistent (4 spaces) — Python is space-sensitive.
- `//` is floor division (rounds down).
