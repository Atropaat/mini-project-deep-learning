

import lime.lime_tabular
import pandas as pd


def build_lime_explainer(X_train, feature_names):
    return lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=feature_names,
        mode="regression",
        discretize_continuous=True,
    )


def explain_instance(explainer, fitted_pipeline, X_instance_row, num_features=4):
    exp = explainer.explain_instance(
        X_instance_row.values, fitted_pipeline.predict, num_features=num_features
    )
    table = pd.DataFrame(exp.as_list(), columns=["rule", "contribution"])
    return exp, table


def save_lime_plot(exp, save_path, title=None):
    fig = exp.as_pyplot_figure()
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
