import os

# has to be set before mlflow gets imported, otherwise the deprecation
# warnings from mlflow.sklearn.log_model still show up
os.environ["MLFLOW_LOGGING_LEVEL"] = "ERROR"

import pandas as pd
import numpy as np
import sys
import warnings
import logging
from sklearn.model_selection import train_test_split
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.ERROR)

# fix for windows console crashing on unicode chars
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.mlflow_utils import setup_mlflow, log_experiment
from src.train import get_models, cross_validate_model, fit_model
from src.evaluate import evaluate_validation, evaluate_test, get_confusion_matrix

# 1. FIX SEED FOR REPRODUCIBILITY
SEED = 42
np.random.seed(SEED)


def run_modeling_pipeline(df: pd.DataFrame, data_version: str):

    if "ChurnValue" not in df.columns:
        raise KeyError("Target column 'ChurnValue' not found.")

    X = df.drop(columns=["ChurnValue"])
    y = df["ChurnValue"]

    # 2. SPLIT DATA: TRAIN (70%), VALIDATION (15%), TEST (15%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, random_state=SEED, stratify=y_train_val
    )

    print(f" Dataset Version: {data_version}")
    print(f" Train shape: {X_train.shape} | Val shape: {X_val.shape} | Test shape: {X_test.shape}\n")

    models = get_models(seed=SEED)
    results_log = []

    for name, model in models.items():
        print(f" Training {name}...")

        # 3. CROSS VALIDATION (K-FOLD) ON TRAIN DATA
        cv_scores = cross_validate_model(model, X_train, y_train, seed=SEED)
        print(f"   -> 5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # 4. TRAIN ON TRAIN DATA & VALIDATE (Hyperparameter tuning/Selection)
        model = fit_model(model, X_train, y_train)
        val_acc = evaluate_validation(model, X_val, y_val)
        print(f"   -> Validation Accuracy: {val_acc:.4f}")

        # 5. FINAL EVALUATION ON TEST DATA (ONLY ONCE)
        metrics = evaluate_test(model, X_test, y_test, model_name=name, data_version=data_version, seed=SEED)
        cm = get_confusion_matrix(model, X_test, y_test)

        # 6. LOG TO REAL MLFLOW
        run_id = log_experiment(
            model=model,
            model_name=name,
            data_version=data_version,
            seed=SEED,
            cv_scores=cv_scores,
            val_accuracy=val_acc,
            test_metrics=metrics,
            cm=cm,
            input_example=X_train.head(2),
        )
        metrics["RunID"] = run_id
        print("-" * 50)

        results_log.append(metrics)

    df_results = pd.DataFrame(results_log)
    print("\nFINAL TEST RESULTS SUMMARY:")
    print(df_results.to_string(index=False))


if __name__ == "__main__":
    setup_mlflow(experiment_name="Telco_Customer_Churn")

    v2_path = os.path.join(project_root, "data", "v2", "churn_v2.csv")
    v3_path = os.path.join(project_root, "data", "v3", "churn_v3.csv")

    # 1. RUN FOR VERSION v2
    print("\n" + "=" * 60 + "\n          RUNNING PIPELINE FOR DATA VERSION: v2\n" + "=" * 60)
    try:
        if os.path.exists(v2_path):
            v2_df = pd.read_csv(v2_path)
            run_modeling_pipeline(v2_df, data_version="v2")
        else:
            print("Missing v2 data! Run preprocessing.py first.")
    except Exception as e:
        print(f"An error occurred during v2 modeling: {e}")

    # 2. RUN FOR VERSION v3
    print("\n" + "=" * 60 + "\n          RUNNING PIPELINE FOR DATA VERSION: v3\n" + "=" * 60)
    try:
        if os.path.exists(v3_path):
            v3_df = pd.read_csv(v3_path)
            run_modeling_pipeline(v3_df, data_version="v3")
        else:
            print("Missing v3 data! Run feature_engineering.py first.")
    except Exception as e:
        print(f"An error occurred during v3 modeling: {e}")
