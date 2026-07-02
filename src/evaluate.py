from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)


def evaluate_validation(model, X_val, y_val) -> float:
    # just for picking best model, not the final report
    val_preds = model.predict(X_val)
    return accuracy_score(y_val, val_preds)


def evaluate_test(model, X_test, y_test, model_name: str, data_version: str, seed: int) -> dict:
    # final eval, only run once per model
    test_preds = model.predict(X_test)
    test_probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else test_preds

    metrics = {
        "ModelName": model_name,
        "DataVersion": data_version,
        "Seed": seed,
        "Accuracy": accuracy_score(y_test, test_preds),
        "Precision": precision_score(y_test, test_preds, zero_division=0),
        "Recall": recall_score(y_test, test_preds),
        "F1-Score": f1_score(y_test, test_preds),
        "ROC-AUC": roc_auc_score(y_test, test_probs)
    }
    return metrics


def get_confusion_matrix(model, X_test, y_test):
    test_preds = model.predict(X_test)
    return confusion_matrix(y_test, test_preds)
