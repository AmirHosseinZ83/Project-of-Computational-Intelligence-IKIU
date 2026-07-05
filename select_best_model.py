import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

import mlflow
from src.mlflow_utils import setup_mlflow, get_best_run

MODEL_NAME = "ChurnPredictionModel"
LATEST_DATA_VERSION = "v3"

setup_mlflow(experiment_name="Telco_Customer_Churn")

best_run = get_best_run(
    experiment_name="Telco_Customer_Churn",
    metric="roc_auc",
    data_version=LATEST_DATA_VERSION,
)

run_id = best_run.info.run_id
model_uri = f"runs:/{run_id}/model"

print("Best model on latest dataset version:")
print(f"  model_name  : {best_run.data.tags.get('model_name')}")
print(f"  data_version: {best_run.data.tags.get('data_version')}")
print(f"  roc_auc     : {best_run.data.metrics.get('roc_auc')}")
print(f"  run_id      : {run_id}")

# register it in the mlflow model registry so we can build the docker
# image from a stable name instead of a run_id that changes every time
registered = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)

print()
print(f"Registered as '{MODEL_NAME}' version {registered.version}")
print()
print("Docker build command:")
print(f'  mlflow models build-docker -m "models:/{MODEL_NAME}/{registered.version}" -n churn-predictor')
