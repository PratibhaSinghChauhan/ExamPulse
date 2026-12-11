"""Train and compare regression and classification student models."""

import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
FEATURE_COLUMNS = [
    "study_hours",
    "attendance_pct",
    "previous_score",
    "sleep_hours",
]


def load_and_split_data(
    data_path: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Load data and create an 80/20 split stratified by pass/fail."""
    data = pd.read_csv(data_path)

    X = data.loc[:, FEATURE_COLUMNS]
    final_score = data["final_score"]
    pass_fail = data["pass_fail"]

    (
        X_train,
        X_test,
        final_score_train,
        final_score_test,
        pass_fail_train,
        pass_fail_test,
    ) = train_test_split(
        X,
        final_score,
        pass_fail,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=pass_fail,
    )
    return (
        X_train,
        X_test,
        final_score_train,
        final_score_test,
        pass_fail_train,
        pass_fail_test,
    )


def evaluate_regression(
    models: Dict[str, object],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[Dict[str, Dict[str, float]], Dict[str, object]]:
    """Train and evaluate all regression models."""
    metrics: Dict[str, Dict[str, float]] = {}
    fitted_models: Dict[str, object] = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics[model_name] = {
            "MAE": float(mean_absolute_error(y_test, predictions)),
            "RMSE": float(
                np.sqrt(mean_squared_error(y_test, predictions))
            ),
            "R2": float(r2_score(y_test, predictions)),
        }
        fitted_models[model_name] = model

    return metrics, fitted_models


def evaluate_classification(
    models: Dict[str, object],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[Dict[str, Dict[str, float]], Dict[str, object]]:
    """Train and evaluate all classification models."""
    metrics: Dict[str, Dict[str, float]] = {}
    fitted_models: Dict[str, object] = {}

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        metrics[model_name] = {
            "Accuracy": float(accuracy_score(y_test, predictions)),
            "Precision": float(
                precision_score(y_test, predictions, zero_division=0)
            ),
            "Recall": float(recall_score(y_test, predictions, zero_division=0)),
            "F1": float(f1_score(y_test, predictions, zero_division=0)),
            "ROC_AUC": float(roc_auc_score(y_test, probabilities)),
        }
        fitted_models[model_name] = model

    return metrics, fitted_models


def print_metrics(
    regression_metrics: Dict[str, Dict[str, float]],
    classification_metrics: Dict[str, Dict[str, float]],
) -> None:
    """Print full model comparisons to the console."""
    print("\nRegression comparison:")
    for model_name, model_metrics in regression_metrics.items():
        print(f"{model_name}:")
        for metric_name, value in model_metrics.items():
            print(f"  {metric_name}: {value:.6f}")

    print("\nClassification comparison:")
    for model_name, model_metrics in classification_metrics.items():
        print(f"{model_name}:")
        for metric_name, value in model_metrics.items():
            print(f"  {metric_name}: {value:.6f}")


def map_feature_importances(model: object) -> Dict[str, float]:
    """Map a fitted Random Forest feature importances to feature names."""
    importances = model.feature_importances_
    return {
        feature_name: float(importance)
        for feature_name, importance in zip(FEATURE_COLUMNS, importances)
    }


def main() -> None:
    """Train, evaluate, compare, and save student performance models."""
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "data" / "student_performance.csv"
    models_path = project_root / "models"
    models_path.mkdir(parents=True, exist_ok=True)

    (
        X_train,
        X_test,
        final_score_train,
        final_score_test,
        pass_fail_train,
        pass_fail_test,
    ) = load_and_split_data(data_path)

    regression_models = {
        "LinearRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
        ),
    }
    classification_models = {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(random_state=RANDOM_STATE),
                ),
            ]
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
        ),
    }

    regression_metrics, fitted_regressors = evaluate_regression(
        regression_models,
        X_train,
        X_test,
        final_score_train,
        final_score_test,
    )
    classification_metrics, fitted_classifiers = evaluate_classification(
        classification_models,
        X_train,
        X_test,
        pass_fail_train,
        pass_fail_test,
    )

    best_regressor_name = max(
        regression_metrics,
        key=lambda name: regression_metrics[name]["R2"],
    )
    best_classifier_name = max(
        classification_metrics,
        key=lambda name: classification_metrics[name]["F1"],
    )

    print_metrics(regression_metrics, classification_metrics)
    print(f"\nBest regressor: {best_regressor_name}")
    print(f"Best classifier: {best_classifier_name}")

    joblib.dump(
        fitted_regressors[best_regressor_name],
        models_path / "best_regressor.pkl",
    )
    joblib.dump(
        fitted_classifiers[best_classifier_name],
        models_path / "best_classifier.pkl",
    )

    metrics_summary = {
        "regression": regression_metrics,
        "classification": classification_metrics,
        "best_regressor": best_regressor_name,
        "best_classifier": best_classifier_name,
        "random_forest_feature_importances": {
            "regressor": map_feature_importances(
                fitted_regressors["RandomForestRegressor"]
            ),
            "classifier": map_feature_importances(
                fitted_classifiers["RandomForestClassifier"]
            ),
        },
    }
    with (models_path / "metrics_summary.json").open(
        "w",
        encoding="utf-8",
    ) as metrics_file:
        json.dump(metrics_summary, metrics_file, indent=2)

    print("\nSaved model artifacts:")
    print(f"- {models_path / 'best_regressor.pkl'}")
    print(f"- {models_path / 'best_classifier.pkl'}")
    print(f"- {models_path / 'metrics_summary.json'}")

    print(
        "\nVerification thresholds:"
        f"\n- R2 >= 0.85: "
        f"{'PASS' if regression_metrics[best_regressor_name]['R2'] >= 0.85 else 'FAIL'} "
        f"({regression_metrics[best_regressor_name]['R2']:.6f})"
        f"\n- Classification F1 >= 0.88: "
        f"{'PASS' if classification_metrics[best_classifier_name]['F1'] >= 0.88 else 'FAIL'} "
        f"({classification_metrics[best_classifier_name]['F1']:.6f})"
    )


if __name__ == "__main__":
    main()
