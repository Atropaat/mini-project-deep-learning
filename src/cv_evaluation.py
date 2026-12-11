
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor

from src.metrics import regression_metrics
from src.models import SUPPORTS_NATIVE_MULTIOUTPUT
from src.preprocessing import build_pipeline, fit_pipeline


def run_cv_single_output(df, feature_cols, target_col, model_name, seed=42, n_splits=5):
    X = df[feature_cols].reset_index(drop=True)
    y = df[target_col].reset_index(drop=True)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_rows = []

    for fold_i, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipeline = fit_pipeline(model_name, seed, X_train, y_train)

        train_metrics = regression_metrics(y_train, pipeline.predict(X_train))
        test_metrics = regression_metrics(y_test, pipeline.predict(X_test))

        fold_rows.append({
            "fold": fold_i, "seed": seed, "model": model_name, "target": target_col,
            "n_train": len(train_idx), "n_test": len(test_idx),
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        })

    fold_df = pd.DataFrame(fold_rows)
    fold_df["overfit_gap_r2"] = fold_df["train_r2"] - fold_df["test_r2"]
    return fold_df


def run_cv_multi_output(df, feature_cols, target_cols, model_name, seed=42, n_splits=5):

    X = df[feature_cols].reset_index(drop=True)
    Y = df[target_cols].reset_index(drop=True)

    uses_native = SUPPORTS_NATIVE_MULTIOUTPUT.get(model_name, False)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_rows = []

    for fold_i, (train_idx, test_idx) in enumerate(kf.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        Y_train, Y_test = Y.iloc[train_idx], Y.iloc[test_idx]

        base_pipeline = build_pipeline(model_name, seed)
        multi_model = base_pipeline if uses_native else MultiOutputRegressor(base_pipeline)
        multi_model.fit(X_train, Y_train)

        train_pred = multi_model.predict(X_train)
        test_pred = multi_model.predict(X_test)

        for j, target_col in enumerate(target_cols):
            train_metrics = regression_metrics(Y_train.iloc[:, j], train_pred[:, j])
            test_metrics = regression_metrics(Y_test.iloc[:, j], test_pred[:, j])
            fold_rows.append({
                "fold": fold_i, "seed": seed, "model": model_name, "target": target_col,
                "uses_native_multioutput": uses_native,
                "n_train": len(train_idx), "n_test": len(test_idx),
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
            })

    fold_df = pd.DataFrame(fold_rows)
    fold_df["overfit_gap_r2"] = fold_df["train_r2"] - fold_df["test_r2"]
    return fold_df


def summarize_cv(fold_df: pd.DataFrame) -> dict:
    return {
        "model": fold_df["model"].iloc[0],
        "target": fold_df["target"].iloc[0],
        "seed": fold_df["seed"].iloc[0],
        "test_r2_mean": fold_df["test_r2"].mean(),
        "test_r2_std": fold_df["test_r2"].std(),
        "test_rmse_mean": fold_df["test_rmse"].mean(),
        "test_rmse_std": fold_df["test_rmse"].std(),
        "test_nrmse_mean": fold_df["test_nrmse"].mean(),
        "test_nrmse_std": fold_df["test_nrmse"].std(),
        "test_mae_mean": fold_df["test_mae"].mean(),
        "test_mae_std": fold_df["test_mae"].std(),
        "overfit_gap_r2_mean": fold_df["overfit_gap_r2"].mean(),
    }
