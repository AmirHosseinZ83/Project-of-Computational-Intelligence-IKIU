import os
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.catboost
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_mlflow(experiment_name: str = "Telco_Customer_Churn", tracking_uri: str = None):
    # newer mlflow versions dropped plain file store, need sqlite now
    if tracking_uri is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_dir, ".."))
        db_path = os.path.join(project_root, "mlflow.db").replace("\\", "/")
        tracking_uri = f"sqlite:///{db_path}"

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_dir, ".."))
        artifacts_dir = os.path.join(project_root, "mlruns_artifacts").replace("\\", "/")
        os.makedirs(artifacts_dir, exist_ok=True)
        mlflow.create_experiment(experiment_name, artifact_location=f"file:///{artifacts_dir}")

    mlflow.set_experiment(experiment_name)

    print(f"[MLflow] Tracking URI : {mlflow.get_tracking_uri()}")
    print(f"[MLflow] Experiment   : {experiment_name}")


def _plot_confusion_matrix(cm: np.ndarray, model_name: str, data_version: str, save_dir: str) -> str:
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")

    labels = ["No Churn", "Churn"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} | {data_version}")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    safe_name = model_name.replace(" ", "_")
    file_path = os.path.join(save_dir, f"cm_{safe_name}_{data_version}.png")
    fig.savefig(file_path, dpi=150)
    plt.close(fig)

    return file_path


def log_experiment(
    model,
    model_name: str,
    data_version: str,
    seed: int,
    cv_scores: np.ndarray,
    val_accuracy: float,
    test_metrics: dict,
    cm: np.ndarray,
    input_example=None,
    artifacts_tmp_dir: str = "mlflow_artifacts_tmp",
) -> str:

    run_name = f"{model_name}_{data_version}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("data_version", data_version)

        if hasattr(model, "get_params"):
            params = model.get_params()
            safe_params = {k: v for k, v in params.items() if isinstance(v, (str, int, float, bool, type(None)))}
            mlflow.log_params(safe_params)

        mlflow.log_param("seed", seed)
        mlflow.log_param("data_version", data_version)

        mlflow.log_metric("cv_accuracy_mean", float(cv_scores.mean()))
        mlflow.log_metric("cv_accuracy_std", float(cv_scores.std()))
        mlflow.log_metric("val_accuracy", float(val_accuracy))

        for key, value in test_metrics.items():
            if isinstance(value, (int, float, np.floating, np.integer)):
                metric_key = key.lower().replace("-", "_").replace(" ", "_")
                mlflow.log_metric(metric_key, float(value))

        cm_path = _plot_confusion_matrix(cm, model_name, data_version, artifacts_tmp_dir)
        mlflow.log_artifact(cm_path, artifact_path="confusion_matrix")

        try:
            if model_name == "XGBoost":
                mlflow.xgboost.log_model(model, artifact_path="model", input_example=input_example)
            elif model_name == "CatBoost":
                mlflow.catboost.log_model(model, artifact_path="model", input_example=input_example)
            else:
                mlflow.sklearn.log_model(model, artifact_path="model", input_example=input_example)
        except Exception as e:
            print(f"[MLflow] Warning: could not log model artifact for {model_name}: {e}")

        run_id = run.info.run_id
        print(f"[MLflow] Logged run '{run_name}' -> run_id={run_id}")
        return run_id


def get_best_run(experiment_name: str = "Telco_Customer_Churn", metric: str = "roc_auc", data_version: str = None):
    # helper for the docker deployment step - can filter to only look at
    # runs trained on a specific dataset version (e.g. the latest one)
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    filter_string = f"tags.data_version = '{data_version}'" if data_version else ""

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=filter_string,
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError("No runs found for this experiment/filter.")

    return runs[0]
