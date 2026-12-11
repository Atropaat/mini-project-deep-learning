import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))

import config
from src import data_loader
from src.discretization import discretization_mapping_table, discretize_dataframe


def build_discrete_datasets():
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    mapping_rows = []

    for key in config.DATASETS:
        df = data_loader.load_dataset(key)
        feature_cols = data_loader.get_feature_columns(key)

        discrete_df = discretize_dataframe(df, feature_cols)
        out_path = config.DATA_PROCESSED_DIR / f"Dataset_{key}_discrete.xlsx"
        discrete_df.to_excel(out_path, index=False)
        print(f"Created: {out_path}  (shape={discrete_df.shape})")

        mapping = discretization_mapping_table(df, feature_cols)
        mapping.insert(0, "dataset", key)
        mapping_rows.append(mapping)

    import pandas as pd
    mapping_all = pd.concat(mapping_rows, ignore_index=True)
    mapping_path = config.TABLES_DIR / "discretization_mapping.csv"
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    mapping_all.to_csv(mapping_path, index=False, encoding="utf-8-sig")
    print(f"Discretization mapping table saved: {mapping_path}")


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="Build the three Discrete-input datasets").parse_args()
    build_discrete_datasets()