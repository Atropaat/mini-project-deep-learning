from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"  # Discrete datasets (Phase 5)
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"
MLRUNS_DIR = ROOT_DIR / "mlruns"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
SEEDS = [42, 7, 13, 21, 99]  # For repeating experiments with 5 different seeds in later phases

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
# The "No." column is just a sample number and is not used in analysis/modeling.
ID_COLUMN = "No."

INPUT_COLUMNS = [
    "Tool Shape",
    "Rotational Speed",
    "Plunging Speed",
    "Composite Volume Fraction (%)",
]

# Five outputs common to all three datasets (basis for cross-dataset comparison - Level B)
COMMON_OUTPUT_COLUMNS = [
    "Si Particle Size (um)",
    "Hardness (HV)",
    "wear rate",
    "Ultimate Compression Strength (MPa)",
    "Elongation (%)",
]

# Two outputs that exist only in Dataset 0136 (only in the dedicated analysis of that dataset - Level A)
DATASET_0136_EXTRA_OUTPUTS = ["Temperature (°C)", "Strain"]

DATASETS = {
    "0136": {
        "file_name": "Dataset_0136.xlsx",
        "n_samples_expected": 36,
        "output_columns": COMMON_OUTPUT_COLUMNS + DATASET_0136_EXTRA_OUTPUTS,
        # This feature is constant and equal to zero throughout the dataset -> no predictive power
        "constant_feature": "Composite Volume Fraction (%)",
        "constant_value": 0,
    },
    "0172": {
        "file_name": "Dataset_0172.xlsx",
        "n_samples_expected": 72,
        "output_columns": COMMON_OUTPUT_COLUMNS,
        # The only dataset where this feature is variable (0 or 1)
        "constant_feature": None,
        "constant_value": None,
    },
    "3772": {
        "file_name": "Dataset_3772.xlsx",
        "n_samples_expected": 36,
        "output_columns": COMMON_OUTPUT_COLUMNS,
        # This feature is constant and equal to one throughout the dataset -> no predictive power
        "constant_feature": "Composite Volume Fraction (%)",
        "constant_value": 1,
    },
}

# Persian display names for datasets for reports/plots
DATASET_LABELS = {
    "0136": "Dataset 0136 (36 samples)",
    "0172": "Dataset 0172 (72 samples)",
    "3772": "Dataset 3772 (36 samples)",
}

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI = f"file:{MLRUNS_DIR}"
MLFLOW_EDA_EXPERIMENT = "EDA_Exploratory_Analysis"
MLFLOW_PIPELINE_EXPERIMENT = "Pipeline_Modeling"

# ---------------------------------------------------------------------------
# Statistical thresholds
# ---------------------------------------------------------------------------
ALPHA = 0.05  # Significance level for normality and correlation tests
IQR_MULTIPLIER = 1.5
LOF_N_NEIGHBORS = 5  # With 36-72 sample datasets, smaller neighborhoods are more reasonable
ISOLATION_FOREST_CONTAMINATION = "auto"

# ---------------------------------------------------------------------------
# Modeling pipeline (Phase 3)
# ---------------------------------------------------------------------------
N_SPLITS = 5  # Number of folds in K-Fold Cross-Validation
N_BOOTSTRAP_PI = 200  # Number of Bootstrap iterations for Prediction Intervals
PI_CONFIDENCE = 0.95

# According to the model documentation table (page 4), 10 models are listed, but the
# Overfitting Control table (page 7) includes both XGBoost and LightGBM -> total 11 models.
# To be safe, all 11 models are implemented and run.
MODEL_NAMES = [
    "linear_regression", "ridge", "elasticnet", "svr_rbf", "gpr",
    "random_forest", "extra_trees", "gradient_boosting",
    "xgboost", "lightgbm", "ann",
]

# ---------------------------------------------------------------------------
# Hyperparameter optimization (Phase 4)
# ---------------------------------------------------------------------------
# With 23-58 training samples (depending on dataset and fold), common values from large
# datasets (n_iter=50 and above) would simply overfit to CV noise; the values below are
# deliberately chosen conservatively (also considering the single-core computational constraint).
N_RANDOM_SEARCH_ITER = 15  # Number of Random Search samples
N_INNER_CV_SPLITS = 3  # Number of inner folds for hyperparameter selection in each outer fold
N_BAYESIAN_TRIALS = 15  # Number of Optuna trials (for fair comparison, equal to n_iter for random search)
N_FINAL_SEARCH_ITER = 30  # For selecting a final set of hyperparameters (Phase 5 onward)

# The top three models on which Bayesian Search is run -- based on the actual average
# test_r2 from Phase 3 results *after* fixing true Early Stopping (see
# reports/tables/pipeline_single_output_summary_*.csv and project review).
TOP_K_MODELS_FOR_BAYESIAN = ["gpr", "xgboost", "gradient_boosting"]

MLFLOW_HYPERPARAM_EXPERIMENT = "Hyperparameter_Search"