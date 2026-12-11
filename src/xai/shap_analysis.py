

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

TREE_MODELS = ("xgboost", "gradient_boosting", "random_forest", "extra_trees", "lightgbm")


def get_shap_explanation(model_name: str, fitted_pipeline, X_background, X_explain=None):

    if X_explain is None:
        X_explain = X_background

    if model_name in TREE_MODELS:
        model = fitted_pipeline.named_steps["model"]
        if "scaler" in fitted_pipeline.named_steps:
            scaler = fitted_pipeline.named_steps["scaler"]
            X_exp_t = pd.DataFrame(scaler.transform(X_explain), columns=X_explain.columns)
        else:
            X_exp_t = X_explain
        explainer = shap.TreeExplainer(model)
        return explainer(X_exp_t), explainer

    background_summary = shap.sample(X_background, min(30, len(X_background)))
    explainer = shap.Explainer(fitted_pipeline.predict, background_summary)
    return explainer(X_explain), explainer


def plot_shap_bar(explanation, title, save_path):
    fig = plt.figure(figsize=(8, 5))
    shap.plots.bar(explanation, show=False)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_beeswarm(explanation, title, save_path):
    fig = plt.figure(figsize=(8, 5))
    shap.plots.beeswarm(explanation, show=False)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_waterfall(explanation_row, title, save_path):
    fig = plt.figure(figsize=(8, 5))
    shap.plots.waterfall(explanation_row, show=False)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shap_dependence(explanation, feature_name, title, save_path, interaction_index="auto"):
    fig = plt.figure(figsize=(7, 5))
    shap.plots.scatter(explanation[:, feature_name], color=explanation, show=False)
    plt.title(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compute_feature_importance_table(explanation, feature_names) -> pd.DataFrame:
    mean_abs = np.abs(explanation.values).mean(axis=0)
    table = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def compute_shap_interaction_values(model_name: str, tree_explainer, fitted_pipeline, X):
    if model_name not in TREE_MODELS or tree_explainer is None:
        return None
    if "scaler" in fitted_pipeline.named_steps:
        X_t = fitted_pipeline.named_steps["scaler"].transform(X)
    else:
        X_t = X
    try:
        return tree_explainer.shap_interaction_values(X_t)
    except Exception:
        return None
