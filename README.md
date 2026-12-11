## Project Topic

The goal of this project is to build machine learning models (Surrogate Models) to predict the mechanical and
functional properties of composites produced via Friction Stir Processing.
The main challenge is that the data comes from real laboratory experiments and is very limited (36 to 72 samples).
Therefore, the entire project design is built around controlling overfitting, cross-fold stability,
prediction uncertainty, and model interpretability, rather than focusing solely on accuracy.

There are three raw datasets in the project:

| Dataset | Number of Samples | Composite Volume Fraction |
|---|---|---|
| `Dataset_0136.xlsx` | 36 | Constant = 0 (+ two additional outputs: Temperature and Strain) |
| `Dataset_0172.xlsx` | 72 | Variable (0 or 1) |
| `Dataset_3772.xlsx` | 36 | Constant = 1 |

**Important note:** The inputs *Tool Shape*, *Rotational Speed*, and *Plunging Speed*
in datasets 0136 and 3772 follow exactly the same 36-run Design of Experiments (DOE),
differing only in the *Composite Volume Fraction* level. Dataset 0172 repeats this same design
at both levels (0 and 1), resulting in 72 samples. This point has been examined in detail during the EDA.

**Translation:**

## Project Status

This repository has been completed up to the end of **Phase 7** (Statistical Comparison + Uncertainty Quantification):

- Phase 1 — Environment setup and MLOps
- Phase 2 — Complete EDA for all three datasets
- Phase 3 — Baseline pipelines (Single/Multi-output), 11 models × 5 seeds × 5-Fold CV
- Phase 4 — Hyperparameter optimization (Random Search for all models + Bayesian on Top-3, Nested CV)
- Phase 5 — Input discretization + repeating Single/Multi-output on the top 3 models
- Phase 6 — Interpretability (SHAP Global/Local, Permutation Importance, Tree Interpreter, LIME)
- Phase 7 — Statistical comparison of Single vs. Multi-output (Wilcoxon, Friedman + Nemenyi) + Uncertainty Quantification
- Phase 8 — Integrated final report (`reports/Final_Report_Phase8.docx`)


## Repository Structure

```
├── configs/
│   └── config.py              # Paths, seed, column metadata for each dataset
├── src/
│   ├── data_loader.py         # Reading and initial validation of datasets
│   ├── descriptive_stats.py   # Mean/median/mode/variance/skewness/kurtosis + Kendall CI
│   ├── normality_tests.py     # Shapiro-Wilk / Anderson-Darling / Kolmogorov-Smirnov
│   ├── correlation_tests.py   # Pearson / Spearman / Kendall
│   ├── outlier_detection.py   # IQR / LOF / Isolation Forest (report only, no removal)
│   ├── eda_plots.py           # Histogram+KDE, Boxplot, QQ Plot, Pair Plot
│   ├── models.py              # Registry of 11 models + overfitting-control hyperparameters (Phase 3)
│   ├── preprocessing.py       # Pipeline construction (Scaler + model) -- leak-proof
│   ├── metrics.py             # R², RMSE, NRMSE, MAE + prediction intervals (Bootstrap/GPR)
│   ├── cv_evaluation.py       # K-Fold CV execution for Single/Multi-output
│   ├── search_spaces.py       # Hyperparameter search space for Random Search (Phase 4)
│   ├── hyperparameter_search.py # Random Search within Nested CV (Phase 4)
│   ├── bayesian_search.py      # Bayesian Search (Optuna) on Top-3 models (Phase 4)
│   ├── discretization.py       # Discretization of inputs to integer levels 1,2,3,... (Phase 5)
│   ├── model_selection_criteria.py # Multi-criteria scoring for selecting top 3 models (Phase 5)
│   ├── xai/                    # Phase 6
│   │   ├── shap_analysis.py             # SHAP Global/Local (Bar, Beeswarm, Waterfall, Dependence, Interaction)
│   │   ├── permutation_importance_analysis.py
│   │   ├── tree_interpreter_analysis.py # RandomForest/ExtraTrees only (see documented limitation)
│   │   └── lime_analysis.py
│   ├── statistical_tests.py    # Wilcoxon, Friedman + Nemenyi (Phase 7)
│   └── mlflow_tracking.py     # Thin layer for logging experiments in MLflow (EDA + Pipeline + Hyperparam)
├── scripts/
│   ├── run_eda.py                    # Main EDA execution script (CLI)
│   ├── run_pipeline.py               # Main modeling pipeline execution script (CLI, Phase 3)
│   ├── run_hyperparameter_search.py  # Main hyperparameter optimization script (CLI, Phase 4)
│   ├── run_prediction_intervals.py   # Compute prediction intervals for all models/outputs
│   ├── build_discrete_datasets.py    # Build three Discrete-input datasets (CLI, Phase 5)
│   ├── run_discrete_pipeline.py      # Main Discrete pipeline script (CLI, Phase 5)
│   ├── run_xai.py                    # Main interpretability analysis script (CLI, Phase 6)
│   └── run_statistical_comparison.py # Statistical comparison of Single/Multi + UQ (CLI, Phase 7)
├── notebooks/
│   ├── 01_EDA_Dataset_0136.ipynb
│   ├── 02_EDA_Dataset_0172.ipynb
│   └── 03_EDA_Dataset_3772.ipynb
├── reports/
│   ├── figures/                # Output plots by dataset
│   ├── tables/                 # Output statistical tables (CSV)
│   └── EDA_Report_*.md         # Interpretive report for each dataset
├── data/raw/                   # Raw xlsx files
├── data/processed/             # Generated Discrete-input datasets (Phase 5)
├── requirements.txt
├── environment.yml
└── mlruns/ 
```