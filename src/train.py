"""Train, compare, evaluate, track and persist classification pipelines."""
import json
import warnings

import joblib
import matplotlib
import mlflow
import mlflow.sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACT_DIR,
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REPORT_DIR,
    TARGET_COLUMN,
)
from src.data import download_dataset
from src.preprocessing import build_preprocessor


def load_data():
    if not RAW_DATA_PATH.exists():
        download_dataset()
    df = pd.read_csv(RAW_DATA_PATH)
    X = df[FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int)
    return X, y

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            {"classifier__C": [0.1, 1.0, 10.0]}
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"classifier__n_estimators": [200, 400], "classifier__max_depth": [None, 5, 10]}
        )
    }

    mlflow.set_experiment("heart-disease-classification")
    best_name, best_search, best_cv_auc = None, None, -1.0
    comparison = []

    for name, (estimator, grid) in candidates.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator)
        ])
        search = GridSearchCV(
            pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1,
            refit=True, return_train_score=False
        )
        with mlflow.start_run(run_name=f"{name}_grid_search"):
            mlflow.log_param("model_family", name)
            mlflow.log_param("cv_folds", 5)
            mlflow.log_param("selection_metric", "mean_cv_roc_auc")
            search.fit(X_train, y_train)
            cv_auc = float(search.best_score_)
            mlflow.log_params({f"best_{k}": v for k, v in search.best_params_.items()})
            mlflow.log_metric("best_mean_cv_roc_auc", cv_auc)
            mlflow.log_metric("best_cv_std", float(search.cv_results_["std_test_score"][search.best_index_]))
            mlflow.sklearn.log_model(
                search.best_estimator_,
                name="model",
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree"
                ]
            )
        comparison.append({
            "model": name,
            "mean_cv_roc_auc": cv_auc,
            "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "best_params": search.best_params_
        })
        if cv_auc > best_cv_auc:
            best_name, best_search, best_cv_auc = name, search, cv_auc

    model = best_search.best_estimator_
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]
    metrics = {
        "selected_model": best_name,
        "selection_cv_roc_auc": best_cv_auc,
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, y_score)),
        "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        "model_comparison": comparison,
        "test_rows": len(y_test),
        "random_state": RANDOM_STATE
    }
    joblib.dump({"model": model, "features": FEATURES, "selected_model": best_name}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues")
    ax.set_title("Test-set confusion matrix")
    fig.tight_layout()
    cm_path = REPORT_DIR / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_score, ax=ax)
    ax.set_title("Test-set ROC curve")
    fig.tight_layout()
    roc_path = REPORT_DIR / "roc_curve.png"
    fig.savefig(roc_path, dpi=160)
    plt.close(fig)

    with mlflow.start_run(run_name=f"final_test_evaluation_{best_name}"):
        mlflow.log_param("selected_model", best_name)
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, float(v))
        mlflow.log_artifact(str(METRICS_PATH))
        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(roc_path))
        mlflow.log_artifact(str(MODEL_PATH))

    print(json.dumps({k:v for k,v in metrics.items() if k != "classification_report"}, indent=2))
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")

if __name__ == "__main__":
    main()
