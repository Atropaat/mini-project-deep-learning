
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

MODEL_NAMES = [
    "linear_regression", "ridge", "elasticnet", "svr_rbf", "gpr",
    "random_forest", "extra_trees", "gradient_boosting",
    "xgboost", "lightgbm", "ann",
]

REQUIRES_SCALING = {
    "linear_regression": True, "ridge": True, "elasticnet": True,
    "svr_rbf": True, "gpr": True, "ann": True,
    "random_forest": False, "extra_trees": False,
    "gradient_boosting": False, "xgboost": False, "lightgbm": False,
}

SUPPORTS_NATIVE_MULTIOUTPUT = {
    "linear_regression": True, "ridge": True, "elasticnet": True,
    "svr_rbf": False, "gpr": True,
    "random_forest": True, "extra_trees": True,
    "gradient_boosting": False, "xgboost": False, "lightgbm": False,
    "ann": True,
}


def get_model(name: str, seed: int = 42):
    if name == "linear_regression":
        return LinearRegression()

    if name == "ridge":
        return Ridge(alpha=1.0, random_state=seed)

    if name == "elasticnet":
        return ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=seed)

    if name == "svr_rbf":
        return SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")

    if name == "gpr":
        kernel = (
            ConstantKernel(1.0, (1e-2, 1e2))
            * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
            + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-3, 1e1))
        )
        return GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=3, random_state=seed
        )

    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=2, random_state=seed
        )

    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=200, max_depth=5, min_samples_leaf=2, random_state=seed
        )

    if name == "gradient_boosting":
        return GradientBoostingRegressor(
            n_estimators=500, max_depth=2, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=3, random_state=seed,
            validation_fraction=0.15, n_iter_no_change=10, tol=1e-4,
        )

    if name == "xgboost":

        return XGBRegressor(
            n_estimators=150, max_depth=2, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=seed, verbosity=0
        )

    if name == "lightgbm":

        return LGBMRegressor(
            n_estimators=150, max_depth=3, num_leaves=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            min_child_samples=5, random_state=seed, verbose=-1
        )

    if name == "ann":
        return MLPRegressor(
            hidden_layer_sizes=(16,), activation="relu", solver="lbfgs",
            alpha=1.0, max_iter=3000, random_state=seed
        )

    raise ValueError(f"Unknown model: {name}. Valid models: {MODEL_NAMES}")

if __name__ == "__main__":
    for model_name in MODEL_NAMES:
        model = get_model(model_name, seed=42)
        print(f"{model_name:18s} -> {type(model).__name__} (scaling={REQUIRES_SCALING[model_name]})")
