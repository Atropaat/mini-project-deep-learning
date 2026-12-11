
import pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV

from src.metrics import regression_metrics
from src.preprocessing import build_pipeline
from src.search_spaces import PARAM_DISTRIBUTIONS


def nested_random_search(
    df, feature_cols, target_col, model_name, seed=42, n_iter=20, outer_splits=5, inner_splits=3
):

    if model_name not in PARAM_DISTRIBUTIONS:
        raise ValueError(
            f"Model '{model_name}' does not have a hyperparameter search space "
            f"(linear_regression has no tunable hyperparameters for overfitting)."
        )

    X = df[feature_cols].reset_index(drop=True)
    y = df[target_col].reset_index(drop=True)

    outer_kf = KFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    fold_rows = []

    for fold_i, (train_idx, test_idx) in enumerate(outer_kf.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipeline = build_pipeline(model_name, seed)
        inner_kf = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)

        search = RandomizedSearchCV(
            pipeline,
            param_distributions=PARAM_DISTRIBUTIONS[model_name],
            n_iter=n_iter,
            cv=inner_kf,
            scoring="r2",
            random_state=seed,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_

        train_metrics = regression_metrics(y_train, best_pipeline.predict(X_train))
        test_metrics = regression_metrics(y_test, best_pipeline.predict(X_test))

        fold_rows.append({
            "fold": fold_i, "seed": seed, "model": model_name, "target": target_col,
            "n_train": len(train_idx), "n_test": len(test_idx),
            "best_params": str(search.best_params_),
            "inner_cv_best_r2": search.best_score_,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        })

    fold_df = pd.DataFrame(fold_rows)
    fold_df["overfit_gap_r2"] = fold_df["train_r2"] - fold_df["test_r2"]
    return fold_df


def select_final_hyperparams(df, feature_cols, target_col, model_name, seed=42, n_iter=30, cv_splits=5):

    X = df[feature_cols].reset_index(drop=True)
    y = df[target_col].reset_index(drop=True)

    pipeline = build_pipeline(model_name, seed)
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    search = RandomizedSearchCV(
        pipeline, param_distributions=PARAM_DISTRIBUTIONS[model_name],
        n_iter=n_iter, cv=cv, scoring="r2", random_state=seed, n_jobs=1,
    )
    search.fit(X, y)
    return search.best_params_, search.best_score_
