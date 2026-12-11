
import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    y_range = y_true.max() - y_true.min()

    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": rmse,
        "nrmse": rmse / y_range if y_range > 0 else np.nan,
        "mae": mean_absolute_error(y_true, y_pred),
    }


def bootstrap_prediction_interval(pipeline, X_train, y_train, X_test, n_boot=200, confidence=0.95, seed=42):

    rng = np.random.default_rng(seed)
    n_train = len(X_train)
    preds = np.zeros((n_boot, len(X_test)))

    for b in range(n_boot):
        idx = rng.integers(0, n_train, n_train)
        X_bs = X_train.iloc[idx]
        y_bs = y_train.iloc[idx]

        model_bs = clone(pipeline)
        model_bs.fit(X_bs, y_bs)
        preds[b] = model_bs.predict(X_test)

    alpha = (1 - confidence) / 2
    lower = np.percentile(preds, 100 * alpha, axis=0)
    upper = np.percentile(preds, 100 * (1 - alpha), axis=0)
    return lower, upper


def gpr_prediction_interval(fitted_pipeline, X_test, confidence=0.95):
    z = stats.norm.ppf(1 - (1 - confidence) / 2)

    X_transformed = X_test
    for _, step in fitted_pipeline.steps[:-1]:
        X_transformed = step.transform(X_transformed)

    mean_pred, std_pred = fitted_pipeline.named_steps["model"].predict(X_transformed, return_std=True)
    return mean_pred - z * std_pred, mean_pred + z * std_pred


def prediction_interval_coverage(y_true, lower, upper) -> float:
    y_true = np.asarray(y_true, dtype=float)
    inside = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(inside))
