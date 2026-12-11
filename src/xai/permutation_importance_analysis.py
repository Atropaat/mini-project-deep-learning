

import pandas as pd
from sklearn.inspection import permutation_importance


def compute_permutation_importance(fitted_pipeline, X, y, n_repeats=30, seed=42):
    result = permutation_importance(
        fitted_pipeline, X, y, n_repeats=n_repeats, random_state=seed, scoring="r2"
    )
    table = pd.DataFrame({
        "feature": X.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def plot_permutation_importance(table: pd.DataFrame, title: str, save_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ordered = table.sort_values("importance_mean")
    ax.barh(ordered["feature"], ordered["importance_mean"], xerr=ordered["importance_std"], color="#4C72B0")
    ax.set_xlabel("افت R² هنگام Shuffle شدن ویژگی (بالاتر = مهم‌تر)")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
