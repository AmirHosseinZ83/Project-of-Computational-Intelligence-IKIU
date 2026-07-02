from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


def get_models(seed: int) -> dict:
    # all 4 models with fixed hyperparams
    return {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, eval_metric="logloss"),
        "CatBoost": CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_state=seed, verbose=0)
    }


def cross_validate_model(model, X_train, y_train, seed: int, n_splits: int = 5):
    # 5-fold CV on train set
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_score(model, X_train, y_train, cv=kf, scoring="accuracy")


def fit_model(model, X_train, y_train):
    model.fit(X_train, y_train)
    return model
