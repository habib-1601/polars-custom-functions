# polars-dropnulls

pandas-style `dropna` for [Polars](https://pola.rs), with a minimum-null-count option. One function, works on both `DataFrame` and `LazyFrame`.

```python
import polars as pl
from polars_dropnulls import drop_nulls_c

df = pl.DataFrame({"a": [1, None, 3, None], "b": [None, None, 3, None], "c": [1, 2, 3, 4]})

drop_nulls_c(df)                                      # rows with at least 1 null
drop_nulls_c(df, number_of_nulls=2)                   # rows with at least 2 nulls
drop_nulls_c(df, how="all")                           # rows that are entirely null
drop_nulls_c(df, subset=["a"])                        # look only at column "a"
drop_nulls_c(df, drop="columns")                      # columns with at least 1 null
drop_nulls_c(df, drop="columns", how="all")           # columns that are entirely null
drop_nulls_c(df, subset=[0, 1], drop="columns")       # columns with a null in row 0 or 1
drop_nulls_c(df.lazy(), drop="columns").collect()     # LazyFrame in, LazyFrame out
```

| argument | meaning |
|---|---|
| `dataset` | `DataFrame` or `LazyFrame`; the output has the same type |
| `subset` | `drop='rows'`: list of column names. `drop='columns'`: list of row indices (0-based, negatives allowed). `None` = everything. An empty list is an error |
| `drop` | `'rows'` (default) or `'columns'` |
| `how` | `'any'` (default): drop at least `number_of_nulls` nulls. `'all'`: drop only if every checked value is null |
| `number_of_nulls` | int >= 1, only used with `how='any'`. Default 1 |

Notes
- Only real nulls count. Float `NaN` is not null (use `fill_nan(None)` first if you want that).
- `drop='rows'` stays fully lazy. `drop='columns'` on a `LazyFrame` has to count nulls, so it runs one small query immediately; the returned frame is still lazy.
- Empty datasets (0 rows or 0 columns) are not special-cased, so check them yourself if it matters. With `drop='columns'` they are returned unchanged.
- Column names must not be `"\0height"` (used internally).
- Requires polars 1.41 or later (`LazyFrame.gather`).

## Install
```
pip install polars-dropnulls
```
MIT licensed.
