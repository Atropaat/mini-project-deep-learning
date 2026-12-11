
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))

import config
from src import data_loader, descriptive_stats, normality_tests, correlation_tests, outlier_detection, eda_plots, mlflow_tracking

def run_eda_for_dataset(dataset_key: str, save_figures: bool = True):
    print(f"\n{'=' * 60}\nEDA for Dataset {dataset_key}\n{'=' * 60}")

    df = data_loader.load_dataset(dataset_key)
    numeric_cols = data_loader.get_numeric_columns(dataset_key)
    fig_dir = config.FIGURES_DIR / dataset_key

    with mlflow_tracking.start_eda_run(dataset_key):
        mlflow_tracking.log_metrics({"n_samples": len(df), "n_columns": df.shape[1]})

        desc = descriptive_stats.describe_dataframe(df, numeric_cols)
        mlflow_tracking.log_dataframe_as_csv(desc, f"descriptive_stats_{dataset_key}.csv")
        print("\n-- Descriptive Statistics --")
        print(desc)

        kendall_ci = descriptive_stats.kendall_ci_table(df, numeric_cols)
        mlflow_tracking.log_dataframe_as_csv(kendall_ci, f"kendall_ci_{dataset_key}.csv")

        normality = normality_tests.run_all_normality_tests(df, numeric_cols, config.ALPHA)
        mlflow_tracking.log_dataframe_as_csv(normality, f"normality_tests_{dataset_key}.csv")
        print("\n-- Normality Tests --")
        print(normality[["shapiro_p", "ks_p", "n_tests_agree_normal"]])


        corr_tables = correlation_tests.all_correlation_tables(df, numeric_cols, config.ALPHA)
        for method, table in corr_tables.items():
            mlflow_tracking.log_dataframe_as_csv(table, f"correlation_{method}_{dataset_key}.csv")

        pearson_matrix = correlation_tests.correlation_matrix(df, numeric_cols, "pearson")
        spearman_matrix = correlation_tests.correlation_matrix(df, numeric_cols, "spearman")
        kendall_matrix = correlation_tests.correlation_matrix(df, numeric_cols, "kendall")

        outliers = outlier_detection.combined_outlier_report(
            df, numeric_cols, id_column=config.ID_COLUMN,
            iqr_multiplier=config.IQR_MULTIPLIER,
            lof_n_neighbors=config.LOF_N_NEIGHBORS,
            if_contamination=config.ISOLATION_FOREST_CONTAMINATION,
            seed=config.RANDOM_SEED,
        )
        mlflow_tracking.log_dataframe_as_csv(outliers, f"outlier_report_{dataset_key}.csv")
        n_flagged = (outliers["n_methods_flagged"] >= 2).sum()
        mlflow_tracking.log_metrics({"n_samples_flagged_by_2plus_methods": n_flagged})
        print(f"\n-- {n_flagged} نمونه توسط حداقل ۲ روش به‌عنوان پرت پرچم‌گذاری شدند --")

        if save_figures:
            for col in numeric_cols:
                fig = eda_plots.plot_column_overview(df, col, save_path=fig_dir / f"overview_{col.replace('/', '_')}.png")
                mlflow_tracking.log_figure(fig, f"overview_{col}.png")

            pair_fig = eda_plots.plot_pairplot(df, numeric_cols, save_path=fig_dir / "pairplot.png")
            mlflow_tracking.log_figure(pair_fig, "pairplot.png")

            heat_fig = eda_plots.plot_correlation_heatmap(
                pearson_matrix, f"Pearson Correlation - Dataset {dataset_key}",
                save_path=fig_dir / "heatmap_pearson.png")
            mlflow_tracking.log_figure(heat_fig, "heatmap_pearson.png")

            heat_fig_k = eda_plots.plot_correlation_heatmap(
                kendall_matrix, f"Kendall Correlation - Dataset {dataset_key}",
                save_path=fig_dir / "heatmap_kendall.png")
            mlflow_tracking.log_figure(heat_fig_k, "heatmap_kendall.png")

        print(f"\nخروجی‌ها ذخیره شدند در: {fig_dir} و {config.TABLES_DIR}")

    return {
        "descriptive": desc, "normality": normality, "correlations": corr_tables,
        "outliers": outliers, "pearson_matrix": pearson_matrix,
        "spearman_matrix": spearman_matrix, "kendall_matrix": kendall_matrix,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="اجرای EDA برای یک یا همه دیتاست‌ها")
    parser.add_argument("--dataset", choices=list(config.DATASETS.keys()) + ["all"], default="all")
    args = parser.parse_args()

    keys = list(config.DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for key in keys:
        run_eda_for_dataset(key)
