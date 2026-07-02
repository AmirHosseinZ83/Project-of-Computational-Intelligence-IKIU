"""
mlflow_utils.py
----------------
ماژول مسئول اتصال واقعی به MLflow (نه شبیه‌سازی).
شامل:
- راه‌اندازی Tracking URI و Experiment
- ثبت پارامترها، متریک‌ها، Confusion Matrix و خود مدل در هر Run
"""

import os
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.catboost
import matplotlib
matplotlib.use("Agg")  # جلوگیری از نیاز به نمایشگر گرافیکی هنگام اجرا
import matplotlib.pyplot as plt
import numpy as np


def setup_mlflow(experiment_name: str = "Telco_Customer_Churn", tracking_uri: str = None):
    """
    Tracking URI و Experiment را برای MLflow تنظیم می‌کند.

    نسخه‌های جدید MLflow دیگر از File Store خام (فقط 'file:./mlruns') پشتیبانی نمی‌کنند
    و نیاز به یک Backend مبتنی بر دیتابیس دارند. اینجا به‌صورت پیش‌فرض از SQLite در ریشه
    پروژه استفاده می‌کنیم (mlflow.db) و آرتیفکت‌ها (مدل‌ها، تصاویر) همچنان روی دیسک محلی
    در پوشه mlruns_artifacts ذخیره می‌شوند.
    """
    if tracking_uri is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_dir, ".."))

        db_path = os.path.join(project_root, "mlflow.db").replace("\\", "/")
        tracking_uri = f"sqlite:///{db_path}"

    mlflow.set_tracking_uri(tracking_uri)

    # اگر Experiment وجود نداشت، با یک artifact_location مشخص می‌سازیمش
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
    """
    Confusion Matrix را به‌صورت تصویر ذخیره می‌کند و مسیر فایل را برمی‌گرداند.
    """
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
    """
    یک Run کامل در MLflow ثبت می‌کند:
    - پارامترهای مدل
    - نسخه دیتاست و seed به‌عنوان تگ/پارامتر
    - متریک‌های CV، Validation و Test
    - تصویر Confusion Matrix به‌عنوان Artifact
    - خود مدل آموزش‌دیده (قابل استقرار با Docker در مرحله بعد)

    خروجی: run_id ثبت‌شده
    """
    run_name = f"{model_name}_{data_version}"

    with mlflow.start_run(run_name=run_name) as run:
        # ---- Tags (برای فیلتر کردن راحت‌تر در MLflow UI) ----
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("data_version", data_version)

        # ---- Params ----
        if hasattr(model, "get_params"):
            params = model.get_params()
            # فقط پارامترهای ساده (نه اشیاء پیچیده) را لاگ می‌کنیم
            safe_params = {k: v for k, v in params.items() if isinstance(v, (str, int, float, bool, type(None)))}
            mlflow.log_params(safe_params)

        mlflow.log_param("seed", seed)
        mlflow.log_param("data_version", data_version)

        # ---- CV Metrics ----
        mlflow.log_metric("cv_accuracy_mean", float(cv_scores.mean()))
        mlflow.log_metric("cv_accuracy_std", float(cv_scores.std()))

        # ---- Validation Metric ----
        mlflow.log_metric("val_accuracy", float(val_accuracy))

        # ---- Test Metrics ----
        for key, value in test_metrics.items():
            if isinstance(value, (int, float, np.floating, np.integer)):
                metric_key = key.lower().replace("-", "_").replace(" ", "_")
                mlflow.log_metric(metric_key, float(value))

        # ---- Confusion Matrix Artifact ----
        cm_path = _plot_confusion_matrix(cm, model_name, data_version, artifacts_tmp_dir)
        mlflow.log_artifact(cm_path, artifact_path="confusion_matrix")

        # ---- Log the trained model itself ----
        try:
            if model_name == "XGBoost":
                mlflow.xgboost.log_model(model, name="model", input_example=input_example)
            elif model_name == "CatBoost":
                mlflow.catboost.log_model(model, name="model", input_example=input_example)
            else:
                mlflow.sklearn.log_model(model, name="model", input_example=input_example)
        except Exception as e:
            print(f"[MLflow] Warning: could not log model artifact for {model_name}: {e}")

        run_id = run.info.run_id
        print(f"[MLflow] Logged run '{run_name}' -> run_id={run_id}")
        return run_id


def get_best_run(experiment_name: str = "Telco_Customer_Churn", metric: str = "roc_auc"):
    """
    بهترین Run ثبت‌شده در یک Experiment را بر اساس یک متریک مشخص برمی‌گرداند.
    برای استفاده در مرحله استقرار مدل (Docker) کاربرد دارد.
    """
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError("No runs found for this experiment.")

    return runs[0]
