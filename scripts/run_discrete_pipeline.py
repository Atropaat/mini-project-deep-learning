
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))

import pandas as pd
import config
from src import data_loader, mlflow_tracking
from src.cv_evaluation import run_cv_multi_output, run_cv_single_output, summarize_cv

TOP_MODELS = config.TOP_K_MODELS_FOR_BAYESIAN  # ["gpr", "xgboost", "gradient_boosting"]


def run_single_output_discrete(dataset_key: str) -> pd.DataFrame:
    print(f"\n{'=' * 60}\nDiscrete Single-output Pipeline -- Dataset {dataset_key}\n{'=' * 60}")

    df = data_loader.load_discrete_dataset(dataset_key)
    feature_cols = data_loader.get_feature_columns(dataset_key)
    output_cols = data_loader.get_output_columns(dataset_key)

    all_folds, summaries = [], []
    for target_col in output_cols:
        for model_name in TOP_MODELS:
            seed_summaries = []
            for seed in config.SEEDS:
                fold_df = run_cv_single_output(df, feature_cols, target_col, model_name, seed, config.N_SPLITS)
                fold_df["data_variant"] = "discrete"
                all_folds.append(fold_df)
                seed_summaries.append(summarize_cv(fold_df))

            seed_df = pd.DataFrame(seed_summaries)
            summary = {
                "dataset": dataset_key, "model": model_name, "target": target_col, "data_variant": "discrete",
                "test_r2_mean": seed_df["test_r2_mean"].mean(),
                "test_rmse_mean": seed_df["test_rmse_mean"].mean(),
                "test_nrmse_mean": seed_df["test_nrmse_mean"].mean(),
                "test_mae_mean": seed_df["test_mae_mean"].mean(),
                "overfit_gap_r2_mean": seed_df["overfit_gap_r2_mean"].mean(),
                "cv_fold_std_r2_mean": seed_df["test_r2_std"].mean(),
            }
            summaries.append(summary)

            with mlflow_tracking.start_pipeline_run(
                run_name=f"discrete_single_{dataset_key}_{target_col}_{model_name}",
                params={"dataset": dataset_key, "mode": "single_output", "data_variant": "discrete",
                        "model": model_name, "target": target_col},
            ):
                mlflow_tracking.log_metrics({k: v for k, v in summary.items() if isinstance(v, (int, float))})

            print(f"  {target_col:35s} | {model_name:18s} | R2={summary['test_r2_mean']:.3f}")

    folds_df = pd.concat(all_folds, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(config.TABLES_DIR / f"discrete_single_output_folds_{dataset_key}.csv", index=False, encoding="utf-8-sig")
    summary_path = config.TABLES_DIR / f"discrete_single_output_summary_{dataset_key}.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nذخیره شد: {summary_path}")
    return summary_df


def run_multi_output_discrete(dataset_key: str) -> pd.DataFrame:
    print(f"\n{'=' * 60}\nDiscrete Multi-output Pipeline -- Dataset {dataset_key}\n{'=' * 60}")

    df = data_loader.load_discrete_dataset(dataset_key)
    feature_cols = data_loader.get_feature_columns(dataset_key)
    target_cols = config.COMMON_OUTPUT_COLUMNS

    all_folds, summaries = [], []
    for model_name in TOP_MODELS:
        seed_summaries_per_target = {t: [] for t in target_cols}
        for seed in config.SEEDS:
            fold_df = run_cv_multi_output(df, feature_cols, target_cols, model_name, seed, config.N_SPLITS)
            fold_df["data_variant"] = "discrete"
            all_folds.append(fold_df)
            for target_col in target_cols:
                seed_summaries_per_target[target_col].append(
                    summarize_cv(fold_df[fold_df["target"] == target_col])
                )

        mlflow_metrics = {}
        for target_col in target_cols:
            seed_df = pd.DataFrame(seed_summaries_per_target[target_col])
            summary = {
                "dataset": dataset_key, "model": model_name, "target": target_col, "data_variant": "discrete",
                "test_r2_mean": seed_df["test_r2_mean"].mean(),
                "test_rmse_mean": seed_df["test_rmse_mean"].mean(),
                "test_nrmse_mean": seed_df["test_nrmse_mean"].mean(),
                "test_mae_mean": seed_df["test_mae_mean"].mean(),
                "overfit_gap_r2_mean": seed_df["overfit_gap_r2_mean"].mean(),
            }
            summaries.append(summary)
            print(f"  {target_col:35s} | {model_name:18s} | R2={summary['test_r2_mean']:.3f}")
            prefix = target_col.split(" (")[0].replace(" ", "_")
            for k, v in summary.items():
                if isinstance(v, (int, float)):
                    mlflow_metrics[f"{prefix}_{k}"] = v

        with mlflow_tracking.start_pipeline_run(
            run_name=f"discrete_multi_{dataset_key}_{model_name}",
            params={"dataset": dataset_key, "mode": "multi_output", "data_variant": "discrete", "model": model_name},
        ):
            mlflow_tracking.log_metrics(mlflow_metrics)

    folds_df = pd.concat(all_folds, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(config.TABLES_DIR / f"discrete_multi_output_folds_{dataset_key}.csv", index=False, encoding="utf-8-sig")
    summary_path = config.TABLES_DIR / f"discrete_multi_output_summary_{dataset_key}.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nذخیره شد: {summary_path}")
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run pipeline on Discrete datasets (top 3 models only)")
    parser.add_argument("--dataset", choices=list(config.DATASETS.keys()) + ["all"], default="all")
    parser.add_argument("--mode", choices=["single", "multi", "both"], default="both")
    args = parser.parse_args()

    keys = list(config.DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for key in keys:
        if args.mode in ("single", "both"):
            run_single_output_discrete(key)
        if args.mode in ("multi", "both"):
            run_multi_output_discrete(key)
