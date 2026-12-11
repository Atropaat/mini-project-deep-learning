
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", font_scale=0.95)


def _save(fig, save_path):
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def plot_histogram_kde(df, column, save_path=None, ax=None):
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure

    sns.histplot(df[column].dropna(), kde=True, ax=ax, color="#4C72B0", edgecolor="white")
    ax.set_title(f"Histogram + KDE: {column}")
    ax.set_xlabel(column)

    if own_fig:
        _save(fig, save_path)
    return fig


def plot_boxplot(df, column, save_path=None, ax=None):
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(4, 4))
    else:
        fig = ax.figure

    sns.boxplot(y=df[column].dropna(), ax=ax, color="#DD8452")
    ax.set_title(f"Boxplot: {column}")

    if own_fig:
        _save(fig, save_path)
    return fig


def plot_qq(df, column, save_path=None, ax=None):
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(4, 4))
    else:
        fig = ax.figure

    stats.probplot(df[column].dropna(), dist="norm", plot=ax)
    ax.set_title(f"QQ Plot: {column}")
    ax.get_lines()[0].set_markerfacecolor("#4C72B0")
    ax.get_lines()[0].set_markeredgecolor("#4C72B0")
    ax.get_lines()[1].set_color("#C44E52")

    if own_fig:
        _save(fig, save_path)
    return fig


def plot_column_overview(df, column, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    plot_histogram_kde(df, column, ax=axes[0])
    plot_boxplot(df, column, ax=axes[1])
    plot_qq(df, column, ax=axes[2])
    fig.suptitle(column, fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_pairplot(df, columns, hue=None, save_path=None):
    grid = sns.pairplot(df[columns + ([hue] if hue and hue not in columns else [])],
                         hue=hue, corner=True, diag_kind="kde", plot_kws={"alpha": 0.7, "s": 35})
    grid.fig.suptitle("Pair Plot", y=1.02, fontsize=13, fontweight="bold")
    _save(grid.fig, save_path)
    return grid.fig


def plot_correlation_heatmap(corr_matrix, title, save_path=None):
    n = len(corr_matrix)
    cell_size = 0.9
    fig_side = max(6, n * cell_size)
    fig, ax = plt.subplots(figsize=(fig_side + 1, fig_side))

    annot_fontsize = max(7, min(11, 140 / n))
    label_fontsize = max(8, min(11, 130 / n))

    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
        annot_kws={"size": annot_fontsize},
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=label_fontsize + 2, fontweight="bold", pad=12)
    ax.tick_params(axis="x", labelsize=label_fontsize, rotation=45)
    ax.tick_params(axis="y", labelsize=label_fontsize, rotation=0)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")

    fig.tight_layout()
    _save(fig, save_path)
    return fig
