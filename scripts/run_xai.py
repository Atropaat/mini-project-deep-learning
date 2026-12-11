import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src import data_loader
from src.preprocessing import build_pipeline, fit_pipeline
from src.xai.shap_analysis import (
    compute_feature_importance_table,
    compute_shap_interaction_values,
    get_shap_explanation,
    plot_shap_bar,
    plot_shap_beeswarm,
    plot_shap_dependence,
    plot_shap_waterfall,
)
from src.xai.permutation_importance_analysis import compute_permutation_importance, plot_permutation_importance
from src.xai.lime_analysis import build_lime_explainer, explain_instance, save_lime_plot
from src.xai.tree_interpreter_analysis import tree_interpreter_table

DATASET_KEY = "0136"
TARGETS = ["Hardness (HV)", "wear rate", "Elongation (%)"]
TOP_MODELS = config.TOP_K_MODELS_FOR_BAYESIAN  # ["gpr", "xgboost", "gradient_boosting"]


def get_fig_dir(target_col: str, model_name: str = None) -> Path:
    safe_target = target_col.split(" (")[0].replace(" ", "_")
    d = config.FIGURES_DIR / "xai" / DATASET_KEY / safe_target
    if model_name:
        d = d / model_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_for_target(target_col: str) -> dict:
    print(f"\n{'=' * 70}\nXAI -- Dataset {DATASET_KEY} -- Target: {target_col}\n{'=' * 70}")

    df = data_loader.load_dataset(DATASET_KEY)
    feature_cols = data_loader.get_feature_columns(DATASET_KEY)
    X = df[feature_cols]
    y = df[target_col]

    all_importance_rows = []
    all_permutation_rows = []
    interaction_summaries = {}
    local_instance_rows = []

    for model_name in TOP_MODELS:
        print(f"\n--- Model: {model_name} ---")
        pipe = fit_pipeline(model_name, config.RANDOM_SEED, X, y)
        pred = pipe.predict(X)
        residuals = np.abs(y.values - pred)
        best_idx = int(np.argmin(residuals))
        worst_idx = int(np.argmax(residuals))

        fig_dir = get_fig_dir(target_col, model_name)

        # --- SHAP Global ---
        explanation, tree_explainer = get_shap_explanation(model_name, pipe, X)
        importance_table = compute_feature_importance_table(explanation, feature_cols)
        importance_table["model"] = model_name
        importance_table["target"] = target_col
        all_importance_rows.append(importance_table)

        plot_shap_bar(explanation, f"{model_name} -- {target_col} -- SHAP Feature Importance",
                      fig_dir / "shap_bar.png")
        plot_shap_beeswarm(explanation, f"{model_name} -- {target_col} -- SHAP Beeswarm",
                           fig_dir / "shap_beeswarm.png")
        top_feature = importance_table.iloc[0]["feature"]
        plot_shap_dependence(explanation, top_feature, f"{model_name} -- {target_col} -- Dependence: {top_feature}",
                             fig_dir / "shap_dependence_top_feature.png")

        # --- SHAP Local (best and worst predicted samples) ---
        plot_shap_waterfall(explanation[best_idx], f"{model_name} -- {target_col} -- Best prediction sample",
                            fig_dir / "shap_waterfall_best.png")
        plot_shap_waterfall(explanation[worst_idx], f"{model_name} -- {target_col} -- Worst prediction sample",
                            fig_dir / "shap_waterfall_worst.png")

        # --- SHAP Interaction (tree-based models only) ---
        if tree_explainer is not None:
            interaction_values = compute_shap_interaction_values(model_name, tree_explainer, pipe, X)
            if interaction_values is not None:
                mean_abs_interaction = np.abs(interaction_values).mean(axis=0)
                np.fill_diagonal(mean_abs_interaction, 0)  # diagonal = main effect, not Interaction
                interaction_df = pd.DataFrame(mean_abs_interaction, index=feature_cols, columns=feature_cols)
                interaction_summaries[model_name] = interaction_df

                fig, ax = plt.subplots(figsize=(5.5, 5))
                im = ax.imshow(interaction_df.values, cmap="Reds")
                ax.set_xticks(range(len(feature_cols)))
                ax.set_xticklabels(feature_cols, rotation=45, ha="right", fontsize=8)
                ax.set_yticks(range(len(feature_cols)))
                ax.set_yticklabels(feature_cols, fontsize=8)
                ax.set_title(f"{model_name} -- {target_col} -- SHAP Interaction (mean absolute)", fontsize=10)
                fig.colorbar(im)
                fig.tight_layout()
                fig.savefig(fig_dir / "shap_interaction_heatmap.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

        # --- Permutation Importance ---
        perm_table = compute_permutation_importance(pipe, X, y, n_repeats=30, seed=config.RANDOM_SEED)
        perm_table["model"] = model_name
        perm_table["target"] = target_col
        all_permutation_rows.append(perm_table)
        plot_permutation_importance(perm_table, f"{model_name} -- {target_col} -- Permutation Importance",
                                    fig_dir / "permutation_importance.png")

        # --- LIME (same two local instances) ---
        lime_explainer = build_lime_explainer(X, feature_cols)
        for label, idx in [("best", best_idx), ("worst", worst_idx)]:
            exp, lime_table = explain_instance(lime_explainer, pipe, X.iloc[idx], num_features=len(feature_cols))
            save_lime_plot(exp, fig_dir / f"lime_{label}.png",
                           title=f"{model_name} -- {target_col} -- LIME ({label})")
            lime_table["model"] = model_name
            lime_table["target"] = target_col
            lime_table["instance"] = label
            local_instance_rows.append(lime_table)

        print(f"  Top feature (SHAP): {top_feature} | "
              f"Best sample={best_idx} (error={residuals[best_idx]:.3f}) | "
              f"Worst sample={worst_idx} (error={residuals[worst_idx]:.3f})")

    # --- Tree Interpreter (once, on Random Forest, complementary to SHAP TreeExplainer for XGBoost/GB) ---
    pipe_rf = fit_pipeline("random_forest", config.RANDOM_SEED, X, y) if "random_forest" not in TOP_MODELS else None
    if pipe_rf is None:
        from src.preprocessing import build_pipeline as _bp
        pipe_rf = _bp("random_forest", config.RANDOM_SEED)
        pipe_rf.fit(X, y)
    pred_rf = pipe_rf.predict(X)
    residuals_rf = np.abs(y.values - pred_rf)
    best_idx_rf = int(np.argmin(residuals_rf))
    ti_table, ti_pred = tree_interpreter_table(pipe_rf, X, feature_cols, sample_index=best_idx_rf)
    ti_dir = get_fig_dir(target_col, "random_forest_tree_interpreter")
    ti_table.to_csv(ti_dir / "tree_interpreter_best_instance.csv", encoding="utf-8-sig")

    importance_df = pd.concat(all_importance_rows, ignore_index=True)
    permutation_df = pd.concat(all_permutation_rows, ignore_index=True)
    local_df = pd.concat(local_instance_rows, ignore_index=True)

    return {
        "importance_df": importance_df,
        "permutation_df": permutation_df,
        "local_df": local_df,
        "interaction_summaries": interaction_summaries,
        "tree_interpreter_table": ti_table,
    }


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Interpretability analysis (XAI) on the top 3 models").parse_args()

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    all_importance, all_permutation, all_local = [], [], []

    for target in TARGETS:
        result = run_for_target(target)
        all_importance.append(result["importance_df"])
        all_permutation.append(result["permutation_df"])
        all_local.append(result["local_df"])

    pd.concat(all_importance, ignore_index=True).to_csv(
        config.TABLES_DIR / "xai_shap_feature_importance.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(all_permutation, ignore_index=True).to_csv(
        config.TABLES_DIR / "xai_permutation_importance.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(all_local, ignore_index=True).to_csv(
        config.TABLES_DIR / "xai_lime_local_explanations.csv", index=False, encoding="utf-8-sig"
    )
    print("\nAll XAI summary tables saved in reports/tables/.")