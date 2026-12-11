
import pandas as pd

INTERPRETABILITY_PROXY = {
    "linear_regression": 1.00,
    "ridge": 0.95,
    "elasticnet": 0.95,
    "gpr": 0.60,
    "random_forest": 0.55,
    "extra_trees": 0.55,
    "gradient_boosting": 0.50,
    "xgboost": 0.50,
    "lightgbm": 0.50,
    "svr_rbf": 0.40,
    "ann": 0.30,
}


def _minmax_normalize(series: pd.Series, higher_is_better: bool) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(1.0, index=series.index)
    norm = (series - lo) / (hi - lo)
    return norm if higher_is_better else (1 - norm)


def compute_multi_criteria_ranking(
    pipeline_summary: pd.DataFrame, prediction_intervals: pd.DataFrame
) -> pd.DataFrame:

    perf = pipeline_summary.groupby("model").agg(
        test_r2_mean=("test_r2_mean", "mean"),
        test_rmse_mean=("test_rmse_mean", "mean"),
        test_mae_mean=("test_mae_mean", "mean"),
        overfit_gap_r2_mean=("overfit_gap_r2_mean", "mean"),
        cv_fold_std_r2_mean=("cv_fold_std_r2_mean", "mean"),
    )

    unc = prediction_intervals.groupby("model").agg(
        pi_mean_width=("pi_mean_width", "mean"),
        pi_coverage=("pi_coverage", "mean"),
    )
    unc["pi_calibration_quality"] = 1 - (unc["pi_coverage"] - 0.95).abs()

    table = perf.join(unc, how="left")
    table["interpretability_proxy"] = table.index.map(INTERPRETABILITY_PROXY)

    table["score_performance"] = (
        _minmax_normalize(table["test_r2_mean"], True)
        + _minmax_normalize(table["test_rmse_mean"], False)
        + _minmax_normalize(table["test_mae_mean"], False)
    ) / 3
    table["score_generalization"] = _minmax_normalize(table["overfit_gap_r2_mean"], False)
    table["score_stability"] = _minmax_normalize(table["cv_fold_std_r2_mean"], False)
    table["score_uncertainty"] = (
        _minmax_normalize(table["pi_mean_width"], False) * 0.5
        + _minmax_normalize(table["pi_calibration_quality"], True) * 0.5
    )
    table["score_interpretability"] = table["interpretability_proxy"]

    table["composite_score"] = table[
        ["score_performance", "score_generalization", "score_stability",
         "score_uncertainty", "score_interpretability"]
    ].mean(axis=1)

    return table.sort_values("composite_score", ascending=False)
