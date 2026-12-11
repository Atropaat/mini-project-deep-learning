
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models import REQUIRES_SCALING, get_model

EARLY_STOPPING_MODELS = ("xgboost", "lightgbm")
EARLY_STOPPING_ROUNDS = 20
EARLY_STOPPING_VAL_FRACTION = 0.15
EARLY_STOPPING_MAX_ESTIMATORS = 500


def build_pipeline(model_name: str, seed: int = 42) -> Pipeline:
    model = get_model(model_name, seed)
    steps = []
    if REQUIRES_SCALING.get(model_name, True):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def fit_pipeline(model_name: str, seed: int, X_train, y_train) -> Pipeline:
    pipeline = build_pipeline(model_name, seed)

    if model_name not in EARLY_STOPPING_MODELS:
        pipeline.fit(X_train, y_train)
        return pipeline

    X_sub, X_val, y_sub, y_val = train_test_split(
        X_train, y_train, test_size=EARLY_STOPPING_VAL_FRACTION, random_state=seed
    )

    if "scaler" in pipeline.named_steps:
        scaler = pipeline.named_steps["scaler"]
        scaler.fit(X_sub)
        X_sub_t = scaler.transform(X_sub)
        X_val_t = scaler.transform(X_val)
    else:
        X_sub_t, X_val_t = X_sub, X_val

    model = pipeline.named_steps["model"]

    if model_name == "xgboost":
        model.set_params(n_estimators=EARLY_STOPPING_MAX_ESTIMATORS, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
        model.fit(X_sub_t, y_sub, eval_set=[(X_val_t, y_val)], verbose=False)
    elif model_name == "lightgbm":
        import lightgbm as lgb
        model.set_params(n_estimators=EARLY_STOPPING_MAX_ESTIMATORS)
        model.fit(
            X_sub_t, y_sub, eval_set=[(X_val_t, y_val)],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )

    return pipeline
