
import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "configs"))

import pandas as pd
from sklearn.model_selection import train_test_split

import config
from src import data_loader
from src.metrics import bootstrap_prediction_interval, gpr_prediction_interval, prediction_interval_coverage
from src.preprocessing import build_pipeline

N_BOOT = 50
TEST_SIZE = 0.2


def run_for_dataset(dataset_key: str) -> pd.DataFrame:
    print(f"\n{'=' * 60}\nPrediction Intervals -- Dataset {dataset_key}\n{'=' * 60}")

    df = data_loader.load_dataset(dataset_key)
    feature_cols = data_loader.get_feature_columns(dataset_key)
    output_cols = data_loader.get_output_columns(dataset_key)

    rows = []
    for target_col in output_cols:
        X = df[feature_cols]
        y = df[target_col]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=config.RANDOM_SEED
        )

        for model_name in config.MODEL_NAMES:
            pipeline = build_pipeline(model_name, config.RANDOM_SEED)
            pipeline.fit(X_train, y_train)

            if model_name == "gpr":
                lower, upper = gpr_prediction_interval(pipeline, X_test, confidence=config.PI_CONFIDENCE)
            else:
                lower, upper = bootstrap_prediction_interval(
                    pipeline, X_train, y_train, X_test,
                    n_boot=N_BOOT, confidence=config.PI_CONFIDENCE, seed=config.RANDOM_SEED,
                )

            coverage = prediction_interval_coverage(y_test, lower, upper)
            mean_width = float((upper - lower).mean())

            rows.append({
                "dataset": dataset_key, "target": target_col, "model": model_name,
                "n_test": len(y_test), "pi_confidence": config.PI_CONFIDENCE,
                "pi_coverage": coverage, "pi_mean_width": mean_width,
                "pi_method": "gpr_native" if model_name == "gpr" else "bootstrap",
            })
            print(f"  {target_col:35s} | {model_name:18s} | "
                  f"coverage={coverage:.2f} | mean_width={mean_width:.2f}")

    result_df = pd.DataFrame(rows)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.TABLES_DIR / f"prediction_intervals_{dataset_key}.csv"
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nذخیره شد: {out_path}")
    return result_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute prediction intervals for all models/outputs")
    parser.add_argument("--dataset", choices=list(config.DATASETS.keys()) + ["all"], default="all")
    args = parser.parse_args()

    keys = list(config.DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    for key in keys:
        run_for_dataset(key)
