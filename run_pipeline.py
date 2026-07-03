import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.data_loader import load_raw_data
from src.preprocessing import clean_data
from src.features import engineer_features
from src.models import run_modeling_pipeline
from src.mlflow_utils import setup_mlflow


def load_data():
    raw_path = os.path.join(project_root, "data", "v1", "Telco_customer_churn.xlsx")
    return load_raw_data(raw_path)


def preprocess(raw_df):
    save_path = os.path.join(project_root, "data", "v2", "churn_v2.csv")
    return clean_data(raw_df, save_path)


def feature_engineering(v2_df):
    save_path = os.path.join(project_root, "data", "v3", "churn_v3.csv")
    return engineer_features(v2_df, save_path)


def train_models(v2_df, v3_df):
    run_modeling_pipeline(v2_df, data_version="v2")
    run_modeling_pipeline(v3_df, data_version="v3")


def main():
    # 1. load raw data (v1)
    print("\n" + "=" * 60 + "\n STEP 1: LOAD RAW DATA\n" + "=" * 60)
    raw_df = load_data()

    # 2. clean it (v2)
    print("\n" + "=" * 60 + "\n STEP 2: PREPROCESSING\n" + "=" * 60)
    v2_df = preprocess(raw_df)

    # 3. feature engineering (v3)
    print("\n" + "=" * 60 + "\n STEP 3: FEATURE ENGINEERING\n" + "=" * 60)
    v3_df = feature_engineering(v2_df)

    # 4. train + evaluate + log everything to mlflow
    print("\n" + "=" * 60 + "\n STEP 4: TRAIN / EVALUATE / LOG TO MLFLOW\n" + "=" * 60)
    setup_mlflow(experiment_name="Telco_Customer_Churn")
    train_models(v2_df, v3_df)

    print("\nPipeline finished.")


if __name__ == "__main__":
    main()