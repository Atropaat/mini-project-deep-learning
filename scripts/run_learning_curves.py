"""
تولید Learning Curve و Validation Curve برای ۳ مدل برتر پروژه -- بخش
الزامی فاز ۸ سند ("تحلیل Learning/Validation Curves برای کنترل Overfitting").

Learning Curve: امتیاز Train/Test را در برابر *حجم* داده آموزش نشان می‌دهد
-- به ما می‌گوید آیا مدل از داده بیشتر سود می‌برد (Underfitting/نیاز به
داده بیشتر) یا شکاف Train/Test با افزایش داده کم نمی‌شود (نشانه
Overfitting ساختاری).

Validation Curve: امتیاز Train/Test را در برابر مقدار یک ابرپارامتر کلیدی
(مثلاً عمق درخت) نشان می‌دهد -- دقیقاً نقطه‌ای که مدل شروع به Overfit شدن
می‌کند (Train بالا می‌رود ولی Test صاف/نزولی می‌شود) را تصویری می‌کند.

اجرا روی دیتاست ۰۱۳۶، خروجی Hardness (HV) -- خروجی با بهترین/باثبات‌ترین
عملکرد در پروژه، مناسب‌ترین گزینه برای نمایش تمیز این دو نمودار.
"""

import sys
import warnings
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold, learning_curve, validation_curve

import config
from src import data_loader
from src.preprocessing import build_pipeline

DATASET_KEY = "0136"
TARGET_COL = "Hardness (HV)"


def plot_learning_curve(model_name, X, y, save_path):
    pipeline = build_pipeline(model_name, config.RANDOM_SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
    train_sizes, train_scores, test_scores = learning_curve(
        pipeline, X, y, cv=cv, scoring="r2",
        train_sizes=np.linspace(0.3, 1.0, 6), random_state=config.RANDOM_SEED,
    )

    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    test_mean, test_std = test_scores.mean(axis=1), test_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(train_sizes, train_mean, "o-", color="#4C72B0", label="امتیاز Train")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#4C72B0")
    ax.plot(train_sizes, test_mean, "o-", color="#C44E52", label="امتیاز Test (CV)")
    ax.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.15, color="#C44E52")
    ax.set_xlabel("تعداد نمونه آموزش")
    ax.set_ylabel("R²")
    ax.set_title(f"Learning Curve -- {model_name} -- {TARGET_COL}")
    ax.legend()
    ax.set_ylim(-0.2, 1.05)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    gap_at_max = train_mean[-1] - test_mean[-1]
    return {"model": model_name, "final_train_r2": train_mean[-1], "final_test_r2": test_mean[-1],
            "gap_at_max_data": gap_at_max}


VALIDATION_CURVE_CONFIG = {
    "xgboost": ("model__max_depth", np.arange(1, 9)),
    "gradient_boosting": ("model__max_depth", np.arange(1, 9)),
    "gpr": ("model__alpha", np.logspace(-4, 1, 10)),
}


def plot_validation_curve(model_name, X, y, save_path):
    param_name, param_range = VALIDATION_CURVE_CONFIG[model_name]
    pipeline = build_pipeline(model_name, config.RANDOM_SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)

    train_scores, test_scores = validation_curve(
        pipeline, X, y, param_name=param_name, param_range=param_range, cv=cv, scoring="r2",
    )
    train_mean, train_std = train_scores.mean(axis=1), train_scores.std(axis=1)
    test_mean, test_std = test_scores.mean(axis=1), test_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x_vals = param_range
    is_log = "alpha" in param_name
    plot_fn = ax.semilogx if is_log else ax.plot
    plot_fn(x_vals, train_mean, "o-", color="#4C72B0", label="امتیاز Train")
    ax.fill_between(x_vals, train_mean - train_std, train_mean + train_std, alpha=0.15, color="#4C72B0")
    plot_fn(x_vals, test_mean, "o-", color="#C44E52", label="امتیاز Test (CV)")
    ax.fill_between(x_vals, test_mean - test_std, test_mean + test_std, alpha=0.15, color="#C44E52")
    ax.set_xlabel(param_name.replace("model__", ""))
    ax.set_ylabel("R²")
    ax.set_title(f"Validation Curve -- {model_name} -- {TARGET_COL}")
    ax.legend()
    ax.set_ylim(-0.2, 1.05)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    best_idx = np.argmax(test_mean)
    overfit_idx = np.argmax(train_mean - test_mean)
    return {
        "model": model_name, "param_name": param_name,
        "best_param_value": param_range[best_idx], "best_test_r2": test_mean[best_idx],
        "overfit_starts_at": param_range[overfit_idx], "max_gap": (train_mean - test_mean)[overfit_idx],
    }


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="تولید Learning/Validation Curve برای ۳ مدل برتر").parse_args()

    df = data_loader.load_dataset(DATASET_KEY)
    feature_cols = data_loader.get_feature_columns(DATASET_KEY)
    X, y = df[feature_cols], df[TARGET_COL]

    out_dir = config.FIGURES_DIR / "learning_curves"
    out_dir.mkdir(parents=True, exist_ok=True)

    lc_results, vc_results = [], []
    for model_name in config.TOP_K_MODELS_FOR_BAYESIAN:
        lc_res = plot_learning_curve(model_name, X, y, out_dir / f"learning_curve_{model_name}.png")
        lc_results.append(lc_res)
        print("Learning curve:", lc_res)

        vc_res = plot_validation_curve(model_name, X, y, out_dir / f"validation_curve_{model_name}.png")
        vc_results.append(vc_res)
        print("Validation curve:", vc_res)

    import pandas as pd
    pd.DataFrame(lc_results).to_csv(config.TABLES_DIR / "learning_curve_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(vc_results).to_csv(config.TABLES_DIR / "validation_curve_summary.csv", index=False, encoding="utf-8-sig")
    print("\nذخیره شد در reports/figures/learning_curves/ و reports/tables/")
