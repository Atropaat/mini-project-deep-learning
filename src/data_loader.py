
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))
import config


def _normalize_key(dataset_key: str) -> str:
    return str(dataset_key).zfill(4)


def load_dataset(dataset_key: str) -> pd.DataFrame:

    dataset_key = _normalize_key(dataset_key)
    if dataset_key not in config.DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_key}")

    file_path = config.DATA_RAW_DIR / config.DATASETS[dataset_key]["file_name"]
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = pd.read_excel(file_path)
    _validate(df, dataset_key)
    return df


def _validate(df: pd.DataFrame, dataset_key: str) -> None:
    expected_n = config.DATASETS[dataset_key]["n_samples_expected"]
    if len(df) != expected_n:
        print(
            f"[Warning] The number of samples in dataset {dataset_key} is {len(df)}, "
            f"whereas {expected_n} samples were expected."
        )

    n_missing = df.isnull().sum().sum()
    if n_missing:
        print(f"[Warning] Dataset {dataset_key} contains {n_missing} missing values.")

    const_feat = config.DATASETS[dataset_key]["constant_feature"]
    if const_feat is not None:
        unique_vals = df[const_feat].unique()
        if len(unique_vals) != 1 or unique_vals[0] != config.DATASETS[dataset_key]["constant_value"]:
            print(
                f"[Warning] Column '{const_feat}' in dataset {dataset_key} was expected "
                f"to be constant and equal to {config.DATASETS[dataset_key]['constant_value']}, "
                f"but values {unique_vals} were observed."
            )


def get_feature_columns(dataset_key: str) -> list:
    return list(config.INPUT_COLUMNS)


def get_output_columns(dataset_key: str) -> list:
    return list(config.DATASETS[_normalize_key(dataset_key)]["output_columns"])


def get_numeric_columns(dataset_key: str) -> list:
    return get_feature_columns(dataset_key) + get_output_columns(dataset_key)


def load_discrete_dataset(dataset_key: str) -> pd.DataFrame:
    dataset_key = _normalize_key(dataset_key)
    if dataset_key not in config.DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_key}")

    file_path = config.DATA_PROCESSED_DIR / f"Dataset_{dataset_key}_discrete.xlsx"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Discrete dataset file not found: {file_path}\n"
            f"Please run first: python scripts/build_discrete_datasets.py"
        )

    df = pd.read_excel(file_path)
    _validate(df, dataset_key)
    return df


if __name__ == "__main__":
    for key in config.DATASETS:
        data = load_dataset(key)
        print(f"Dataset {key}: shape={data.shape}")
