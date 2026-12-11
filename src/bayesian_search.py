

import pandas as pd
import optuna

from src.metrics import regression_metrics
from src.preprocessing import build_pipeline
from sklearn.model_selection import KFold

optuna.logging.set_verbosity(optuna.logging.WARNING)

BAYESIAN_MODELS = ["gpr", "xgboost", "gradient_boosting"]


def _suggest_params(trial, model_name):
    if model_name == "gpr":
        return {
            "model__alpha": trial.suggest_float("alpha", 1e-4, 1e0, log=True),
        }
    if model_name == "gradient_boosting":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "model__max_depth": trial.suggest_int("max_depth", 1, 4),
            "model__learning_rate": trial.suggest_float("learning_rate", 1e-2, 3e-1, log=True),
            "model__subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "model__min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
        }
    if model_name == "xgboost":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "model__max_depth": trial.suggest_int("max_depth", 1, 4),
            "model__learning_rate": trial.suggest_float("learning_rate", 1e-2, 3e-1, log=True),
            "model__subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 1e1, log=True),
        }
    if model_name == "lightgbm":
        return {
            "model__n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "model__num_leaves": trial.suggest_int("num_leaves", 4, 20),
            "model__max_depth": trial.suggest_int("max_depth", 1, 5),
            "model__learning_rate": trial.suggest_float("learning_rate", 1e-2, 3e-1, log=True),
            "model__subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "model__colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "model__reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 1e1, log=True),
        }
    raise ValueError(
        f"Bayesian Search is not defined for model '{model_name}'; it is only "
        f"enabled for {BAYESIAN_MODELS} (the top 3 models from Phase 3)."
    )


def nested_bayesian_search(
    df, feature_cols, target_col, model_name, seed=42, n_trials=15, outer_splits=5, inner_splits=3
):

    X = df[feature_cols].reset_index(drop=True)
    y = df[target_col].reset_index(drop=True)

    outer_kf = KFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    fold_rows = []

    for fold_i, (train_idx, test_idx) in enumerate(outer_kf.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        inner_kf = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)

        def objective(trial):
            params = _suggest_params(trial, model_name)
            pipeline = build_pipeline(model_name, seed)
            pipeline.set_params(**params)
            scores = []
            for in_train_idx, in_val_idx in inner_kf.split(X_train):
                pipeline.fit(X_train.iloc[in_train_idx], y_train.iloc[in_train_idx])
                pred = pipeline.predict(X_train.iloc[in_val_idx])
                scores.append(regression_metrics(y_train.iloc[in_val_idx], pred)["r2"])
            return sum(scores) / len(scores)

        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best_pipeline = build_pipeline(model_name, seed)
        best_params = {f"model__{k}": v for k, v in study.best_params.items()}
        best_pipeline.set_params(**best_params)
        best_pipeline.fit(X_train, y_train)

        train_metrics = regression_metrics(y_train, best_pipeline.predict(X_train))
        test_metrics = regression_metrics(y_test, best_pipeline.predict(X_test))

        fold_rows.append({
            "fold": fold_i, "seed": seed, "model": model_name, "target": target_col,
            "n_train": len(train_idx), "n_test": len(test_idx),
            "best_params": str(study.best_params),
            "inner_cv_best_r2": study.best_value,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        })

    fold_df = pd.DataFrame(fold_rows)
    fold_df["overfit_gap_r2"] = fold_df["train_r2"] - fold_df["test_r2"]
    return fold_df
