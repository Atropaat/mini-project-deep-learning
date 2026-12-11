
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def iqr_outliers(df: pd.DataFrame, columns: list, multiplier: float = 1.5) -> pd.DataFrame:
    flags = pd.DataFrame(index=df.index)
    for col in columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
        flags[f"{col}_iqr_outlier"] = ~df[col].between(lower, upper)
    return flags


def lof_outliers(df: pd.DataFrame, columns: list, n_neighbors: int = 5, seed: int = 42) -> pd.Series:
    X = df[columns].to_numpy()
    n_neighbors = min(n_neighbors, len(df) - 1)
    lof = LocalOutlierFactor(n_neighbors=n_neighbors)
    labels = lof.fit_predict(X)  # -1 = پرت, 1 = عادی
    return pd.Series(labels == -1, index=df.index, name="lof_outlier")


def isolation_forest_outliers(df: pd.DataFrame, columns: list, contamination="auto", seed: int = 42) -> pd.Series:
    X = df[columns].to_numpy()
    model = IsolationForest(contamination=contamination, random_state=seed)
    labels = model.fit_predict(X)  # -1 = پرت, 1 = عادی
    return pd.Series(labels == -1, index=df.index, name="isolation_forest_outlier")


def combined_outlier_report(
    df: pd.DataFrame,
    columns: list,
    id_column: str = "No.",
    iqr_multiplier: float = 1.5,
    lof_n_neighbors: int = 5,
    if_contamination="auto",
    seed: int = 42,
) -> pd.DataFrame:

    iqr_flags = iqr_outliers(df, columns, iqr_multiplier)
    iqr_any = iqr_flags.any(axis=1).rename("iqr_outlier_any_column")

    lof_flags = lof_outliers(df, columns, lof_n_neighbors, seed)
    if_flags = isolation_forest_outliers(df, columns, if_contamination, seed)

    report = pd.DataFrame({
        id_column: df[id_column] if id_column in df.columns else df.index,
        "iqr_outlier_any_column": iqr_any,
        "lof_outlier": lof_flags,
        "isolation_forest_outlier": if_flags,
    })
    report["n_methods_flagged"] = report[
        ["iqr_outlier_any_column", "lof_outlier", "isolation_forest_outlier"]
    ].sum(axis=1)
    return pd.concat([report, iqr_flags.reset_index(drop=True)], axis=1)
