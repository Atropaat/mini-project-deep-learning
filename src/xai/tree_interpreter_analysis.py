
import numpy as np
import pandas as pd
from treeinterpreter import treeinterpreter as ti


def tree_interpreter_predict(fitted_pipeline, X):
    if "scaler" in fitted_pipeline.named_steps:
        X_t = fitted_pipeline.named_steps["scaler"].transform(X)
    else:
        X_t = X
    model = fitted_pipeline.named_steps["model"]
    prediction, bias, contributions = ti.predict(model, np.asarray(X_t))
    return prediction.ravel(), bias.ravel(), contributions


def tree_interpreter_table(fitted_pipeline, X, feature_names, sample_index=0):
    prediction, bias, contributions = tree_interpreter_predict(fitted_pipeline, X)
    row_contrib = contributions[sample_index]
    table = pd.DataFrame({"feature": feature_names, "contribution": row_contrib})
    table = table.sort_values("contribution", key=abs, ascending=False).reset_index(drop=True)
    table.loc["bias"] = ["bias (میانگین کل نمونه‌های Train)", bias[sample_index]]
    return table, prediction[sample_index]
