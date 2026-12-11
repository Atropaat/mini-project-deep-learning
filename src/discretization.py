
import pandas as pd


def discretize_column(series: pd.Series) -> pd.Series:

    unique_sorted = sorted(series.dropna().unique())
    mapping = {value: rank + 1 for rank, value in enumerate(unique_sorted)}
    return series.map(mapping).astype("Int64")


def discretize_dataframe(df: pd.DataFrame, columns: list) -> pd.DataFrame:

    result = df.copy()
    for col in columns:
        result[col] = discretize_column(df[col])
    return result


def discretization_mapping_table(df: pd.DataFrame, columns: list) -> pd.DataFrame:

    rows = []
    for col in columns:
        unique_sorted = sorted(df[col].dropna().unique())
        for rank, value in enumerate(unique_sorted):
            rows.append({"column": col, "original_value": value, "discrete_level": rank + 1})
    return pd.DataFrame(rows)
