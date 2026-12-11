import polars as pl
from typing import Literal, List

def drop_nulls_c(dataset: pl.LazyFrame|pl.DataFrame, subset: None|List[str]|List[int] = None, 
        drop: Literal['rows', 'columns'] = 'rows', how: Literal['any', 'all'] = 'any',
        number_of_nulls: int = 1) -> pl.LazyFrame|pl.DataFrame:
    """
    Please ensure to have polars 1.41 version or later since LazyFrame.gather() doesn't work on earlier version.
    **Warning :** For an empty dataset (0 rows or 0 columns), the result may not be as expected. So, check if the 
    dataset is really non-empty!

    drop_nulls_c() deletes 'rows' or 'columns' based on the number of nulls they contain, checking either 
    all columns/rows or only the ones you choose.

        1) dataset : A DataFrame or LazyFrame. The output has the same type as the input.
        2) subset = For drop='rows', a list of column names. For drop='columns', a list of row indices
                    (0-based, negatives allowed). By default subset = None, which selects all columns
                    (drop='rows') or all rows (drop='columns').
        3) drop = 'rows' means delete rows, 'columns' means delete columns. default = 'rows'.
        4) how : 'any' drops a row/column that has at least `number_of_nulls` nulls (default 1).
                 'all' drops a row/column only if every checked value is null. Default = 'any'.
        5) number_of_nulls = Only used when how='any'. An int >= 1. Default = 1.

    Examples :
    ----------
    A row = [column_1_value, column_2_value, column_3_value ... column_m_value]

    Drop every row that contains at least one null :
        subset = None, drop = 'rows', how = 'any', number_of_nulls = 1
    Drop every row that is entirely nulls :
        subset = None, drop = 'rows', how = 'all'
    Drop every row whose column_1, column_3 and column_7 values contain at least one null :
        subset = [column_1, column_3, column_7], drop = 'rows', how = 'any', number_of_nulls = 1
    Drop every row whose column_1, column_3 and column_7 values are all nulls :
        subset = [column_1, column_3, column_7], drop = 'rows', how = 'all'
    ----------------------------------------------------------------------------------------------------
    
    A column = [row_1_value,
                row_2_value,
                row_3_value
                ... 
                row_n_value]

    Drop every column that contains at least 5 nulls :
        subset = None, drop = 'columns', how = 'any', number_of_nulls = 5
    Drop every column that is entirely nulls :
        subset = None, drop = 'columns', how = 'all'
    Drop every column whose row_1, row_3 and row_7 values contain at least one null :
        subset = [row_1, row_3, row_7], drop = 'columns', how = 'any', number_of_nulls = 1
    Drop every column whose row_1, row_3 and row_7 values are all nulls :
        subset = [row_1, row_3, row_7], drop = 'columns', how = 'all'

    Notes:
    - Only real nulls count. float NaN is not null according to polars.
    - On a LazyFrame, drop='columns' runs a small query immediately (the result is still lazy).
    - Before calling, check that the columns you want to process actually contain nulls.
    """
    if not isinstance(dataset, (pl.DataFrame, pl.LazyFrame)):
        raise ValueError("'dataset' must be a Polars DataFrame or LazyFrame.")
    

    # if subset is not None, then check if it's a non-list OR if it's a list, then check if empty list OR whether it
    # has any boolean value or non-str/int value depending on 'drop'. If it has, then raise ValueError(...) :
    if subset is not None and (not isinstance(subset, list) or subset == [] or
    any(isinstance(v, bool) or not isinstance(v, int if drop == 'columns' else str) for v in subset)):
        raise ValueError("'subset' must be None or a non-empty List[int] for drop='columns' or List[str] for drop='rows'.")
    
    if drop not in ('rows', 'columns'): raise ValueError("'drop' must be 'rows'|'columns'.")
    if how not in ('any', 'all'): raise ValueError("'how' must be 'any'|'all'.")
    if not isinstance(number_of_nulls, int) or number_of_nulls < 1:
        raise ValueError("'number_of_nulls' must be integer, greater than 0.")

    if subset: subset = list(dict.fromkeys(subset)) # unique subset. polars rejects duplicate column names.

    if drop == 'rows':
        if how == 'any':                           # pl.lit(0) is to handle empty dataset.
            return dataset.filter( pl.sum_horizontal(pl.lit(0), pl.col(subset or '*').is_null()) < number_of_nulls )
        return dataset.filter( ~pl.all_horizontal(pl.col(subset or '*').is_null()) )
                         
    # For drop == 'columns':
    if isinstance(dataset, pl.DataFrame):
        if subset: ds_subset = dataset[subset] # subset is list of row indices e.g., dataset[[0, 3, 8]]
        df_nullCount = (ds_subset if subset else dataset).null_count()
        dataset_height = ds_subset.height if subset else dataset.height
    else: # if isinstance(dataset, pl.LazyFrame):
        temp_df = ( (dataset.gather(subset) if subset else dataset) # equivalent to dataframe -> df[list_of_row_indices].
                    .select(pl.len().alias("\0height"), pl.all().null_count()) # (1, columns) shape.
                    .collect() )
        dataset_height, df_nullCount = temp_df["\0height"].item(), temp_df[:, 1:]

    if (dataset_height == 0) or (df_nullCount.width == 0):
        return dataset
    
    zip_of_cols_n_nulls = zip(df_nullCount.columns, df_nullCount.row(index=0))
    columns_to_drop = [col_name for (col_name, nulls) in zip_of_cols_n_nulls if (nulls >= number_of_nulls if how == 'any' else
                                                                                 nulls == dataset_height)]
    return dataset.drop(columns_to_drop)
