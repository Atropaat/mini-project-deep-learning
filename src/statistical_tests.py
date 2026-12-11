import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def compare_single_vs_multi(single_df: pd.DataFrame, multi_df: pd.DataFrame) -> dict:

    merged = multi_df.merge(
        single_df[["dataset", "target", "model", "test_r2_mean"]].rename(
            columns={"test_r2_mean": "single_r2"}
        ),
        on=["dataset", "target", "model"], how="inner",
    )
    merged = merged.rename(columns={"test_r2_mean": "multi_r2"})
    merged["diff_multi_minus_single"] = merged["multi_r2"] - merged["single_r2"]

    diffs = merged["diff_multi_minus_single"].values
    n_nonzero = np.sum(diffs != 0)
    if n_nonzero < 1:
        stat, p_value = np.nan, np.nan
    else:
        stat, p_value = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")

    n_multi_better = int(np.sum(diffs > 0))
    n_single_better = int(np.sum(diffs < 0))
    n_tied = int(np.sum(diffs == 0))

    summary = {
        "n_pairs": len(merged),
        "n_multi_better": n_multi_better,
        "n_single_better": n_single_better,
        "n_tied": n_tied,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "wilcoxon_statistic": float(stat) if not np.isnan(stat) else None,
        "p_value": float(p_value) if not np.isnan(p_value) else None,
        "significant_at_0.05": bool(p_value < 0.05) if not np.isnan(p_value) else None,
    }
    return {"pairs_table": merged, "summary": summary}


def friedman_test_models(summary_df: pd.DataFrame, metric_col: str = "test_r2_mean") -> dict:

    pivot = summary_df.pivot_table(index=["dataset", "target"], columns="model", values=metric_col)
    pivot = pivot.dropna(axis=0, how="any")  # فقط بلوک‌هایی که هر ۱۱ مدل مقدار دارند

    stat, p_value = friedmanchisquare(*[pivot[col].values for col in pivot.columns])

    return {
        "pivot_table": pivot,
        "n_blocks": len(pivot),
        "n_models": pivot.shape[1],
        "statistic": float(stat),
        "p_value": float(p_value),
        "significant_at_0.05": bool(p_value < 0.05),
    }


def nemenyi_posthoc(pivot_table: pd.DataFrame) -> pd.DataFrame:

    import scikit_posthocs as sp

    return sp.posthoc_nemenyi_friedman(pivot_table.values)
