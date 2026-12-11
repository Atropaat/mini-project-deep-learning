
import pandas as pd
from scipy import stats


def correlation_matrix(df: pd.DataFrame, columns: list, method: str) -> pd.DataFrame:
    return df[columns].corr(method=method).round(4)


def pairwise_correlation_with_pvalues(df: pd.DataFrame, columns: list, method: str, alpha: float = 0.05) -> pd.DataFrame:

    func_map = {
        "pearson": stats.pearsonr,
        "spearman": stats.spearmanr,
        "kendall": stats.kendalltau,
    }
    func = func_map[method]

    records = []
    for i, col_a in enumerate(columns):
        for col_b in columns[i + 1:]:
            clean = df[[col_a, col_b]].dropna()
            if clean[col_a].nunique() <= 1 or clean[col_b].nunique() <= 1:
                coef, p_value = float("nan"), float("nan")
            else:
                coef, p_value = func(clean[col_a], clean[col_b])
            records.append({
                "var_1": col_a,
                "var_2": col_b,
                "coefficient": coef,
                "p_value": p_value,
                "significant": (p_value < alpha) if p_value == p_value else False,
            })
    return pd.DataFrame(records).round(4)


def all_correlation_tables(df: pd.DataFrame, columns: list, alpha: float = 0.05) -> dict:
    return {
        method: pairwise_correlation_with_pvalues(df, columns, method, alpha)
        for method in ("pearson", "spearman", "kendall")
    }
