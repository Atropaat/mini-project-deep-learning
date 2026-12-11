"""
اسکریپت اصلی بهینه‌سازی ابرپارامتر (فاز ۴): Random Search روی همه مدل‌های
قابل‌تنظیم + Bayesian Search (Optuna) روی ۳ مدل برتر فاز ۳، هر دو داخل یک
چارچوب Nested Cross-Validation.

استفاده:
    python scripts/run_hyperparameter_search.py --dataset 0136
    python scripts/run_hyperparameter_search.py --dataset all

نکات مهم درباره محدوده اجرا (برای شفافیت مستندسازی می‌شود):
  - فقط حالت Single-output (نه Multi-output) تنظیم می‌شود؛ بهینه‌سازی
    ابرپارامتر برای Multi-output به‌عنوان توسعه آینده باقی می‌ماند.
  - فقط با seed پایه (config.RANDOM_SEED=42) اجرا می‌شود، نه هر ۵ seed --
    هدف این فاز پیدا کردن یک ست ابرپارامتر مناسب است، نه برآورد نهایی
    عملکرد (که در فاز ۳ با ۵ seed انجام شده)؛ تکرار جست‌وجوی کامل با ۵ seed
    از نظر محاسباتی روی این محیط (۱ هسته CPU) عملی نبود.
  - linear_regression بدون ابرپارامتر قابل‌تنظیم است (رجوع کنید به
    src/search_spaces.py) و از این اسکریپت حذف شده؛ مقدار baseline آن همان
    نتیجه فاز ۳ است.
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))

import pandas as pd
import config
from src import data_loader, mlflow_tracking
from src.bayesian_search import BAYESIAN_MODELS, nested_bayesian_search
from src.hyperparameter_search import nested_random_search
from src.search_spaces import SEARCHABLE_MODELS


def run_hyperparam_search_for_dataset(dataset_key: str, target_filter: str = None) -> pd.DataFrame:
    print(f"\n{'=' * 60}\nبهینه‌سازی ابرپارامتر -- دیتاست {dataset_key}\n{'=' * 60}")

    df = data_loader.load_dataset(dataset_key)
    feature_cols = data_loader.get_feature_columns(dataset_key)
    output_cols = data_loader.get_output_columns(dataset_key)
    if target_filter is not None:
        output_cols = [c for c in output_cols if c == target_filter]
        if not output_cols:
            raise ValueError(f"خروجی '{target_filter}' در دیتاست {dataset_key} یافت نشد.")

    all_folds = []
    summaries = []

    for target_col in output_cols:
        for model_name in SEARCHABLE_MODELS:
            fold_df = nested_random_search(
                df, feature_cols, target_col, model_name,
                seed=config.RANDOM_SEED, n_iter=config.N_RANDOM_SEARCH_ITER,
                outer_splits=config.N_SPLITS, inner_splits=config.N_INNER_CV_SPLITS,
            )
            fold_df["search_method"] = "random_search"
            all_folds.append(fold_df)

            summary = _summarize(dataset_key, target_col, model_name, "random_search", fold_df)
            summaries.append(summary)
            _log_to_mlflow(dataset_key, target_col, model_name, "random_search", summary)
            print(f"  [Random]   {target_col:35s} | {model_name:18s} | "
                  f"R2={summary['test_r2_mean']:.3f} | gap={summary['overfit_gap_r2_mean']:.3f}")

            if model_name in BAYESIAN_MODELS:
                fold_df_bo = nested_bayesian_search(
                    df, feature_cols, target_col, model_name,
                    seed=config.RANDOM_SEED, n_trials=config.N_BAYESIAN_TRIALS,
                    outer_splits=config.N_SPLITS, inner_splits=config.N_INNER_CV_SPLITS,
                )
                fold_df_bo["search_method"] = "bayesian_search"
                all_folds.append(fold_df_bo)

                summary_bo = _summarize(dataset_key, target_col, model_name, "bayesian_search", fold_df_bo)
                summaries.append(summary_bo)
                _log_to_mlflow(dataset_key, target_col, model_name, "bayesian_search", summary_bo)
                print(f"  [Bayesian] {target_col:35s} | {model_name:18s} | "
                      f"R2={summary_bo['test_r2_mean']:.3f} | gap={summary_bo['overfit_gap_r2_mean']:.3f}")

    folds_df = pd.concat(all_folds, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{dataset_key}" if target_filter is None else f"{dataset_key}__{target_filter.split(' (')[0].replace(' ', '_')}"
    folds_path = config.TABLES_DIR / f"hyperparam_search_folds_{suffix}.csv"
    summary_path = config.TABLES_DIR / f"hyperparam_search_summary_{suffix}.csv"
    folds_df.to_csv(folds_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nذخیره شد: {summary_path}")

    return summary_df


def _summarize(dataset_key, target_col, model_name, search_method, fold_df: pd.DataFrame) -> dict:
    return {
        "dataset": dataset_key, "target": target_col, "model": model_name,
        "search_method": search_method,
        "test_r2_mean": fold_df["test_r2"].mean(),
        "test_r2_std": fold_df["test_r2"].std(),
        "test_rmse_mean": fold_df["test_rmse"].mean(),
        "test_nrmse_mean": fold_df["test_nrmse"].mean(),
        "test_mae_mean": fold_df["test_mae"].mean(),
        "overfit_gap_r2_mean": fold_df["overfit_gap_r2"].mean(),
        "most_common_best_params": fold_df["best_params"].mode().iloc[0] if not fold_df.empty else None,
    }


def _log_to_mlflow(dataset_key, target_col, model_name, search_method, summary: dict):
    with mlflow_tracking.start_hyperparam_run(
        run_name=f"{search_method}_{dataset_key}_{target_col}_{model_name}",
        params={
            "dataset": dataset_key, "target": target_col,
            "model": model_name, "search_method": search_method,
        },
    ):
        mlflow_tracking.log_metrics(
            {k: v for k, v in summary.items() if isinstance(v, (int, float))}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="بهینه‌سازی ابرپارامتر (Random + Bayesian Search)")
    parser.add_argument("--dataset", choices=list(config.DATASETS.keys()) + ["all"], default="all")
    parser.add_argument("--target", default=None, help="فقط این خروجی مشخص را اجرا کن (برای اجرای تکه‌تکه)")
    args = parser.parse_args()

    keys = list(config.DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for key in keys:
        run_hyperparam_search_for_dataset(key, target_filter=args.target)
