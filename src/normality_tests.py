
import numpy as np
import pandas as pd
from scipy import stats


def _is_constant(series: pd.Series) -> bool:
    return series.dropna().nunique() <= 1


def shapiro_wilk(series: pd.Series, alpha: float = 0.05) -> dict:
    clean = series.dropna()
    if _is_constant(clean):
        return {"statistic": np.nan, "p_value": np.nan, "is_normal": np.nan}
    stat, p_value = stats.shapiro(clean)
    return {"statistic": stat, "p_value": p_value, "is_normal": p_value > alpha}


def anderson_darling(series: pd.Series, alpha: float = 0.05) -> dict:
    clean = series.dropna()
    if _is_constant(clean):
        return {"statistic": np.nan, "critical_value_5pct": np.nan, "is_normal": np.nan}
    result = stats.anderson(clean, dist="norm")
    sig_levels = result.significance_level
    idx = np.argmin(np.abs(sig_levels - alpha * 100))
    critical_value = result.critical_values[idx]
    return {
        "statistic": result.statistic,
        "critical_value_5pct": critical_value,
        "is_normal": result.statistic < critical_value,
    }


def kolmogorov_smirnov(series: pd.Series, alpha: float = 0.05) -> dict:
    clean = series.dropna()
    if _is_constant(clean):
        return {"statistic": np.nan, "p_value": np.nan, "is_normal": np.nan}
    standardized = (clean - clean.mean()) / clean.std(ddof=1)
    stat, p_value = stats.kstest(standardized, "norm")
    return {"statistic": stat, "p_value": p_value, "is_normal": p_value > alpha}


def run_all_normality_tests(df: pd.DataFrame, columns: list, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for col in columns:
        series = df[col]
        sw = shapiro_wilk(series, alpha)
        ad = anderson_darling(series, alpha)
        ks = kolmogorov_smirnov(series, alpha)
        rows.append({
            "column": col,
            "shapiro_stat": sw["statistic"], "shapiro_p": sw["p_value"], "shapiro_normal": sw["is_normal"],
            "anderson_stat": ad["statistic"], "anderson_critical_5pct": ad["critical_value_5pct"],
            "anderson_normal": ad["is_normal"],
            "ks_stat": ks["statistic"], "ks_p": ks["p_value"], "ks_normal": ks["is_normal"],
        })
    result = pd.DataFrame(rows).set_index("column")
    flag_cols = ["shapiro_normal", "anderson_normal", "ks_normal"]
    result["n_tests_agree_normal"] = result[flag_cols].astype(float).sum(axis=1)
    return result.round(4)
