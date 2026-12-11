
import numpy as np
import pandas as pd
from scipy import stats


def _mode(series: pd.Series):
    m = series.mode()
    return m.iloc[0] if not m.empty else np.nan


def describe_column(series: pd.Series) -> dict:
    clean = series.dropna()
    is_constant = clean.nunique() <= 1
    return {
        "n": len(clean),
        "mean": clean.mean(),
        "median": clean.median(),
        "mode": _mode(clean),
        "variance": clean.var(ddof=1),
        "std": clean.std(ddof=1),
        "min": clean.min(),
        "max": clean.max(),
        "range": clean.max() - clean.min(),
        # برای ستون ثابت، چولگی/کشیدگی تعریف‌نشده است (نه صفر)
        "skewness": np.nan if is_constant else stats.skew(clean, bias=False),
        "kurtosis": np.nan if is_constant else stats.kurtosis(clean, bias=False),  # excess kurtosis (نرمال = 0)
        "cv_percent": (clean.std(ddof=1) / clean.mean() * 100) if clean.mean() != 0 else np.nan,
    }


def describe_dataframe(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    rows = {col: describe_column(df[col]) for col in columns}
    result = pd.DataFrame(rows).T
    result.index.name = "column"
    return result.round(4)


def kendall_confidence_interval(x: pd.Series, y: pd.Series, confidence: float = 0.95) -> dict:

    clean = pd.concat([x, y], axis=1).dropna()
    n = len(clean)
    tau, p_value = stats.kendalltau(clean.iloc[:, 0], clean.iloc[:, 1])

    if n < 4 or np.isnan(tau) or abs(tau) >= 1:
        return {"tau": tau, "p_value": p_value, "ci_low": np.nan, "ci_high": np.nan, "n": n}

    se = np.sqrt((2 * (2 * n + 5)) / (9 * n * (n - 1)))
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    z_tau = np.arctanh(np.clip(tau, -0.999999, 0.999999))
    lo, hi = np.tanh(z_tau - z * se), np.tanh(z_tau + z * se)

    return {"tau": tau, "p_value": p_value, "ci_low": lo, "ci_high": hi, "n": n}


def kendall_ci_table(df: pd.DataFrame, columns: list, confidence: float = 0.95) -> pd.DataFrame:
    records = []
    for i, col_a in enumerate(columns):
        for col_b in columns[i + 1:]:
            res = kendall_confidence_interval(df[col_a], df[col_b], confidence)
            records.append({"var_1": col_a, "var_2": col_b, **res})
    return pd.DataFrame(records).round(4)
