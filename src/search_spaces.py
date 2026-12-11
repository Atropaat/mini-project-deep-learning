from scipy.stats import loguniform, randint, uniform

PARAM_DISTRIBUTIONS = {
    "ridge": {
        "model__alpha": loguniform(1e-2, 1e2),
    },
    "elasticnet": {
        "model__alpha": loguniform(1e-3, 1e1),
        "model__l1_ratio": uniform(0.05, 0.9),
    },
    "svr_rbf": {
        "model__C": loguniform(1e-1, 1e2),
        "model__epsilon": loguniform(1e-3, 1e0),
        "model__gamma": loguniform(1e-3, 1e0),
    },
    "gpr": {
        "model__alpha": loguniform(1e-4, 1e0),
    },
    "random_forest": {
        "model__n_estimators": randint(80, 220),
        "model__max_depth": randint(2, 8),
        "model__min_samples_leaf": randint(1, 6),
        "model__max_features": uniform(0.4, 0.6),
    },
    "extra_trees": {
        "model__n_estimators": randint(80, 220),
        "model__max_depth": randint(2, 8),
        "model__min_samples_leaf": randint(1, 6),
        "model__max_features": uniform(0.4, 0.6),
    },
    "gradient_boosting": {
        "model__n_estimators": randint(50, 300),
        "model__max_depth": randint(1, 4),
        "model__learning_rate": loguniform(1e-2, 3e-1),
        "model__subsample": uniform(0.6, 0.4),
        "model__min_samples_leaf": randint(1, 6),
    },
    "xgboost": {
        "model__n_estimators": randint(50, 300),
        "model__max_depth": randint(1, 4),
        "model__learning_rate": loguniform(1e-2, 3e-1),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(1e-1, 1e1),
    },
    "lightgbm": {
        "model__n_estimators": randint(50, 300),
        "model__num_leaves": randint(4, 20),
        "model__max_depth": randint(1, 5),
        "model__learning_rate": loguniform(1e-2, 3e-1),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_lambda": loguniform(1e-1, 1e1),
    },
    "ann": {
        "model__hidden_layer_sizes": [(8,), (16,), (24,), (32,), (16, 8)],
        "model__alpha": loguniform(1e-2, 1e1),
    },
}

SEARCHABLE_MODELS = list(PARAM_DISTRIBUTIONS.keys())
