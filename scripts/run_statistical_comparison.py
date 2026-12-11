import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from src.statistical_tests import compare_single_vs_multi, friedman_test_models, nemenyi_posthoc

DATASET_KEYS = list(config.DATASETS.keys())


def load_all(pattern: str) -> pd.DataFrame:
    dfs = []
    for key in DATASET_KEYS:
        path = config.TABLES_DIR / f"{pattern}_{key}.csv"
        df = pd.read_csv(path, dtype={"dataset": str})
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)


def run_single_vs_multi_comparison():
    print(f"\n{'=' * 60}\n1. Single-output vs. Multi-output Comparison (Wilcoxon)\n{'=' * 60}")

    single_df = load_all("pipeline_single_output_summary")
    multi_df = load_all("pipeline_multi_output_summary")

    result = compare_single_vs_multi(single_df, multi_df)
    pairs_table = result["pairs_table"]
    summary = result["summary"]

    print(f"Number of pairs compared: {summary['n_pairs']}")
    print(f"Multi better: {summary['n_multi_better']} | Single better: {summary['n_single_better']} | Tied: {summary['n_tied']}")
    print(f"Mean difference (Multi - Single): {summary['mean_diff']:.4f}")
    print(f"Median difference: {summary['median_diff']:.4f}")
    print(f"Wilcoxon statistic: {summary['wilcoxon_statistic']}")
    print(f"p-value: {summary['p_value']:.4g}" if summary["p_value"] is not None else "p-value: N/A")
    print(f"Significant at 0.05 level: {summary['significant_at_0.05']}")

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pairs_table.to_csv(config.TABLES_DIR / "stat_single_vs_multi_pairs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([summary]).to_csv(
        config.TABLES_DIR / "stat_single_vs_multi_summary.csv", index=False, encoding="utf-8-sig"
    )

    # Breakdown by model -- which models benefit most from Multi-output?
    by_model = pairs_table.groupby("model")["diff_multi_minus_single"].agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
    print("\nMean difference breakdown by model:")
    print(by_model.round(4))
    by_model.to_csv(config.TABLES_DIR / "stat_single_vs_multi_by_model.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 5))
    order = by_model.index
    ax.barh(order, by_model["mean"], xerr=by_model["std"], color=["#55A868" if v > 0 else "#C44E52" for v in by_model["mean"]])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Mean (R²_Multi - R²_Single)")
    ax.set_title("Multi-output advantage/disadvantage relative to Single-output, by model")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "stat_single_vs_multi_by_model.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return result


def run_friedman_nemenyi(metric_col="test_r2_mean", data_variant="single"):
    print(f"\n{'=' * 60}\n2. Comparing all 11 models together (Friedman + Nemenyi) -- {data_variant}-output\n{'=' * 60}")

    pattern = "pipeline_single_output_summary" if data_variant == "single" else "pipeline_multi_output_summary"
    summary_df = load_all(pattern)

    friedman_result = friedman_test_models(summary_df, metric_col=metric_col)
    print(f"Number of blocks (dataset×output): {friedman_result['n_blocks']} | Number of models: {friedman_result['n_models']}")
    print(f"Friedman statistic: {friedman_result['statistic']:.4f} | p-value: {friedman_result['p_value']:.4g}")
    print(f"Significant at 0.05 level (i.e., at least one pair of models is truly different): {friedman_result['significant_at_0.05']}")

    pivot = friedman_result["pivot_table"]
    mean_rank = pivot.rank(axis=1, ascending=False).mean(axis=0).sort_values()
    print("\nMean rank per model (1 = best):")
    print(mean_rank.round(2))
    mean_rank.to_csv(config.TABLES_DIR / f"stat_friedman_mean_rank_{data_variant}.csv", encoding="utf-8-sig")

    if not friedman_result["significant_at_0.05"]:
        print("Friedman was not significant -- Nemenyi post-hoc will not be run.")
        return friedman_result, None

    nemenyi_p = nemenyi_posthoc(pivot)
    nemenyi_p.index = pivot.columns
    nemenyi_p.columns = pivot.columns
    nemenyi_p.to_csv(config.TABLES_DIR / f"stat_nemenyi_pvalues_{data_variant}.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(nemenyi_p, annot=True, fmt=".3f", cmap="coolwarm_r", vmin=0, vmax=0.1,
                ax=ax, cbar_kws={"label": "p-value (less than 0.05 = significant difference)"})
    ax.set_title(f"Nemenyi Post-hoc p-values -- {data_variant}-output (ordered by rank)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"stat_nemenyi_heatmap_{data_variant}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    n_significant_pairs = int((nemenyi_p.values < 0.05).sum() / 2)  # matrix is symmetric
    print(f"Number of model pairs for which Nemenyi shows a significant difference (p<0.05): {n_significant_pairs}")

    return friedman_result, nemenyi_p


def consolidate_uncertainty_quantification():
    print(f"\n{'=' * 60}\n3. Uncertainty Quantification Consolidation (prediction intervals)\n{'=' * 60}")

    pi_df = load_all("prediction_intervals")
    summary = pi_df.groupby("model").agg(
        mean_coverage=("pi_coverage", "mean"),
        std_coverage=("pi_coverage", "std"),
        mean_width=("pi_mean_width", "mean"),
    )
    summary["calibration_gap"] = (summary["mean_coverage"] - config.PI_CONFIDENCE).abs()
    summary = summary.sort_values("calibration_gap")
    print(f"(Nominal Coverage target: {config.PI_CONFIDENCE})")
    print(summary.round(4))
    summary.to_csv(config.TABLES_DIR / "stat_uncertainty_quantification_summary.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8, 5))
    ordered = summary.sort_values("mean_coverage")
    colors = ["#55A868" if abs(c - config.PI_CONFIDENCE) < 0.1 else "#C44E52" for c in ordered["mean_coverage"]]
    ax.barh(ordered.index, ordered["mean_coverage"], color=colors)
    ax.axvline(config.PI_CONFIDENCE, color="black", linestyle="--", label=f"Nominal target ({config.PI_CONFIDENCE})")
    ax.set_xlabel("Mean Actual Coverage")
    ax.set_title("Prediction interval calibration per model (closer to dashed line = better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "stat_uncertainty_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return summary


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Statistical comparison of Single/Multi-output and Uncertainty Quantification").parse_args()

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    sv_m_result = run_single_vs_multi_comparison()
    friedman_single, nemenyi_single = run_friedman_nemenyi(data_variant="single")
    friedman_multi, nemenyi_multi = run_friedman_nemenyi(data_variant="multi")
    uq_summary = consolidate_uncertainty_quantification()