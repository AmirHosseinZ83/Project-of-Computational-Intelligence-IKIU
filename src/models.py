import os

# Must be set BEFORE mlflow is imported anywhere, so its internal logger
# picks it up. This silences mlflow's own logging.warning() calls
# (e.g. "artifact_path is deprecated"), which the `warnings` module
# below cannot catch since they go through Python's `logging` module.
os.environ["MLFLOW_LOGGING_LEVEL"] = "ERROR"

import pandas as pd
import numpy as np
import sys
import warnings
import logging

# Suppress non-critical warnings that clutter the terminal but don't affect
# correctness (e.g. LogisticRegression convergence on unscaled v2 data,
# MLflow's internal deprecation/schema-inference notices).
warnings.filterwarnings("ignore")
logging.getLogger("mlflow").setLevel(logging.ERROR)
os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

# Force UTF-8 output so unicode characters (Persian text, symbols, etc.)
# don't crash on Windows consoles that default to 'charmap'/cp1252.
if sys.stdout.encoding is None or sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix
)

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.mlflow_utils import setup_mlflow, log_experiment

# 1. FIX SEED FOR REPRODUCIBILITY
SEED = 42
np.random.seed(SEED)

def run_modeling_pipeline(df: pd.DataFrame, data_version: str):

    if 'ChurnValue' not in df.columns:
        raise KeyError("Target column 'ChurnValue' not found.")

    X = df.drop(columns=['ChurnValue'])
    y = df['ChurnValue']

    # 2. SPLIT DATA: TRAIN (70%), VALIDATION (15%), TEST (15%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, random_state=SEED, stratify=y_train_val
    )
    
    print(f" Dataset Version: {data_version}")
    print(f" Train shape: {X_train.shape} | Val shape: {X_val.shape} | Test shape: {X_test.shape}\n")

    # 3. DEFINE MODELS WITH HYPERPARAMETERS
    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=SEED, eval_metric='logloss'),
        "CatBoost": CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_state=SEED, verbose=0)
    }

    results_log = []

    for name, model in models.items():
        print(f" Training {name}...")
        
        # 4. CROSS VALIDATION (K-FOLD) ON TRAIN DATA
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='accuracy')
        print(f"   -> 5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        # 5. TRAIN ON TRAIN DATA & VALIDATE (Hyperparameter tuning/Selection)
        model.fit(X_train, y_train)
        val_preds = model.predict(X_val)
        val_acc = accuracy_score(y_val, val_preds)
        print(f"   -> Validation Accuracy: {val_acc:.4f}")

        # 6. FINAL EVALUATION ON TEST DATA (ONLY ONCE)
        test_preds = model.predict(X_test)
        test_probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else test_preds

        # Calculate Metrics
        metrics = {
            "ModelName": name,
            "DataVersion": data_version,
            "Seed": SEED,
            "Accuracy": accuracy_score(y_test, test_preds),
            "Precision": precision_score(y_test, test_preds, zero_division=0),
            "Recall": recall_score(y_test, test_preds),
            "F1-Score": f1_score(y_test, test_preds),
            "ROC-AUC": roc_auc_score(y_test, test_probs)
        }
        
        cm = confusion_matrix(y_test, test_preds)
        
        # 7. LOG TO REAL MLFLOW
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
        
    # Display Summary Table
    df_results = pd.DataFrame(results_log)
    print("\nFINAL TEST RESULTS SUMMARY:")
    print(df_results.to_string(index=False))

if __name__ == "__main__":
    # Initialize real MLflow tracking (once, before any run)
    setup_mlflow(experiment_name="Telco_Customer_Churn")

    # Paths for both v2 and v3 datasets
    v2_path = os.path.join(project_root, "data", "v2", "churn_v2.csv")
    v3_path = os.path.join(project_root, "data", "v3", "churn_v3.csv")
    
    # 1. RUN FOR VERSION v2
    print("\n" + "="*60 + "\n          RUNNING PIPELINE FOR DATA VERSION: v2\n" + "="*60)
    try:
        if os.path.exists(v2_path):
            v2_df = pd.read_csv(v2_path)
            run_modeling_pipeline(v2_df, data_version="v2")
        else:
            print("Missing v2 data! Run preprocessing.py first.")
    except Exception as e:
        print(f"An error occurred during v2 modeling: {e}")

    # 2. RUN FOR VERSION v3
    print("\n" + "="*60 + "\n          RUNNING PIPELINE FOR DATA VERSION: v3\n" + "="*60)
    try:
        if os.path.exists(v3_path):
            v3_df = pd.read_csv(v3_path)
            run_modeling_pipeline(v3_df, data_version="v3")
        else:
            print("Missing v3 data! Run feature_engineering.py first.")
    except Exception as e:
        print(f"An error occurred during v3 modeling: {e}")