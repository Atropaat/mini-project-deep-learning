
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))
import config

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False


def start_eda_run(dataset_key: str):
    if not MLFLOW_AVAILABLE:
        print("[Warning] mlflow is not installed; this run will continue without logging to MLflow. "
              "To enable: pip install mlflow")
        return _NullRun()

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EDA_EXPERIMENT)
    run = mlflow.start_run(run_name=f"EDA_dataset_{dataset_key}")
    mlflow.log_param("dataset", dataset_key)
    mlflow.log_param("random_seed", config.RANDOM_SEED)
    return run


def _start_run_in_experiment(experiment_name: str, run_name: str, params: dict):
    if not MLFLOW_AVAILABLE:
        return _NullRun()

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name)
    run = mlflow.start_run(run_name=run_name)
    mlflow.log_params(params)
    return run


def start_pipeline_run(run_name: str, params: dict):
    return _start_run_in_experiment(config.MLFLOW_PIPELINE_EXPERIMENT, run_name, params)


def start_hyperparam_run(run_name: str, params: dict):
    return _start_run_in_experiment(config.MLFLOW_HYPERPARAM_EXPERIMENT, run_name, params)


def log_dataframe_as_csv(df, artifact_name: str, subdir: str = "tables"):
    save_path = config.TABLES_DIR / artifact_name
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, encoding="utf-8-sig")

    if MLFLOW_AVAILABLE and mlflow.active_run() is not None:
        mlflow.log_artifact(str(save_path), artifact_path=subdir)
    return save_path


def log_figure(fig, artifact_name: str, subdir: str = "figures"):
    if MLFLOW_AVAILABLE and mlflow.active_run() is not None:
        mlflow.log_figure(fig, f"{subdir}/{artifact_name}")


def log_metrics(metrics: dict):
    if MLFLOW_AVAILABLE and mlflow.active_run() is not None:
        clean_metrics = {k: float(v) for k, v in metrics.items() if _is_number(v)}
        mlflow.log_metrics(clean_metrics)


def end_run():
    if MLFLOW_AVAILABLE and mlflow.active_run() is not None:
        mlflow.end_run()


def _is_number(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


class _NullRun:

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False
