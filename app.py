"""Streamlit academic analytics platform for student performance."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
FEATURE_COLUMNS = [
    "study_hours",
    "attendance_pct",
    "previous_score",
    "sleep_hours",
]
RANDOM_STATE = 42


st.set_page_config(
    page_title="Student Exam Predictor",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def load_models() -> tuple[Any, Any]:
    """Load the selected regression and classification models."""
    regressor = joblib.load(PROJECT_ROOT / "models" / "best_regressor.pkl")
    classifier = joblib.load(PROJECT_ROOT / "models" / "best_classifier.pkl")
    return regressor, classifier


@st.cache_data
def load_metrics() -> dict[str, Any]:
    """Load model evaluation metrics and Random Forest feature importances."""
    metrics_path = PROJECT_ROOT / "models" / "metrics_summary.json"
    with metrics_path.open("r", encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the generated student performance dataset."""
    return pd.read_csv(PROJECT_ROOT / "data" / "student_performance.csv")


def pass_probability(classifier: Any, features: pd.DataFrame) -> np.ndarray:
    """Return class-1 probabilities for one or more student rows."""
    class_index = list(classifier.classes_).index(1)
    return classifier.predict_proba(features)[:, class_index]


def recommendation(
    study_hours: float,
    attendance_pct: float,
    sleep_hours: float,
) -> tuple[str, bool]:
    """Choose a practical tip based on the student's strongest bottleneck."""
    if sleep_hours < 5.5:
        return (
            "Sleep is your biggest opportunity: aim for at least 5.5 hours "
            "per night to support focus and recall.",
            True,
        )
    if sleep_hours > 9.5:
        return (
            "Your sleep is above the suggested range. Try a consistent "
            "schedule closer to 7–9 hours and use the extra time for study.",
            True,
        )
    if attendance_pct < 75:
        return (
            "Attendance is your biggest opportunity: aim for at least 75% "
            "to stay connected with lessons and review.",
            True,
        )
    if study_hours < 3.0:
        return (
            "Study time is your biggest opportunity: build toward at least "
            "3 focused hours with a regular study routine.",
            True,
        )
    return (
        "Your study, attendance, and sleep habits are in a strong range. "
        "Keep your routine consistent and review topics regularly.",
        False,
    )


def build_feature_importance_chart(metrics: dict[str, Any]) -> go.Figure:
    """Build a horizontal Random Forest importance chart for both tasks."""
    importance_data = metrics["random_forest_feature_importances"]
    regressor_importances = importance_data["regressor"]
    classifier_importances = importance_data["classifier"]
    feature_names = list(regressor_importances)
    ordered_features = sorted(
        feature_names,
        key=lambda feature: (
            regressor_importances[feature] + classifier_importances[feature]
        )
        / 2,
    )

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            name="Regressor",
            y=ordered_features,
            x=[regressor_importances[name] for name in ordered_features],
            orientation="h",
        )
    )
    figure.add_trace(
        go.Bar(
            name="Classifier",
            y=ordered_features,
            x=[classifier_importances[name] for name in ordered_features],
            orientation="h",
        )
    )
    figure.update_layout(
        title="Random Forest Feature Importances",
        xaxis_title="Importance",
        yaxis_title="Feature",
        yaxis={
            "categoryorder": "array",
            "categoryarray": ordered_features,
            "autorange": "reversed",
        },
        barmode="group",
        legend_title="Model",
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
    )
    return figure


def build_model_comparison_chart(metrics: dict[str, Any]) -> go.Figure:
    """Compare baseline and Random Forest scores for both prediction tasks."""
    regression_metrics = metrics["regression"]
    classification_metrics = metrics["classification"]
    categories = ["Regression R²", "Classification F1-Score"]
    baseline_values = [
        regression_metrics["LinearRegression"]["R2"],
        classification_metrics["LogisticRegression"]["F1"],
    ]
    forest_values = [
        regression_metrics["RandomForestRegressor"]["R2"],
        classification_metrics["RandomForestClassifier"]["F1"],
    ]

    figure = go.Figure(
        data=[
            go.Bar(name="Baseline", x=categories, y=baseline_values),
            go.Bar(name="Random Forest", x=categories, y=forest_values),
        ]
    )
    figure.update_layout(
        title="Baseline vs. Random Forest",
        xaxis_title="Evaluation Metric",
        yaxis_title="Test Score",
        yaxis={"range": [0, 1]},
        barmode="group",
        legend_title="Model",
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
    )
    return figure


def build_metrics_table(metrics: dict[str, Any]) -> pd.DataFrame:
    """Format all saved model metrics as a compact comparison table."""
    records = []
    for task_name in ("regression", "classification"):
        for model_name, model_metrics in metrics[task_name].items():
            records.append(
                {
                    "Task": task_name.title(),
                    "Model": model_name,
                    **model_metrics,
                }
            )
    return pd.DataFrame(records)


def make_sample_class_csv() -> bytes:
    """Generate a reproducible 25-student CSV for batch prediction."""
    rng = np.random.default_rng(RANDOM_STATE)
    sample_data = pd.DataFrame(
        {
            "student_id": [f"STU-{index:03d}" for index in range(1, 26)],
            "study_hours": np.round(rng.uniform(0.0, 12.0, 25), 1),
            "attendance_pct": np.round(rng.uniform(40.0, 100.0, 25), 1),
            "previous_score": np.round(rng.uniform(30.0, 100.0, 25), 1),
            "sleep_hours": np.round(rng.uniform(3.0, 11.0, 25), 1),
        }
    )
    return sample_data.to_csv(index=False).encode("utf-8")


def validate_batch_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame | None, str | None]:
    """Validate uploaded batch columns and values before model inference."""
    missing_columns = [
        column for column in FEATURE_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        return None, f"Missing required columns: {', '.join(missing_columns)}."
    if data.empty:
        return None, "The uploaded CSV contains no student rows."

    features = data.loc[:, FEATURE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )
    invalid_rows = features.isna().any(axis=1)
    if invalid_rows.any():
        return (
            None,
            "Input features must be numeric and non-empty. "
            f"Found invalid values in {int(invalid_rows.sum())} row(s).",
        )
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        return None, "Input features must contain only finite numeric values."
    return features, None


def highlight_failing_rows(row: pd.Series) -> list[str]:
    """Apply a light red background to predicted failing students."""
    color = "#FEE2E2" if row["predicted_status"] == "FAIL" else ""
    return [f"background-color: {color}" for _ in row]


def render_student_simulator(
    regressor: Any,
    classifier: Any,
    metrics: dict[str, Any],
    features: pd.DataFrame,
) -> None:
    """Render single-student predictions, sensitivity, and feature drivers."""
    predicted_score = float(regressor.predict(features)[0])
    predicted_status = int(classifier.predict(features)[0])
    probability = float(pass_probability(classifier, features)[0])

    score_column, outcome_column, probability_column = st.columns(3)
    score_column.metric("Predicted Final Score", f"{predicted_score:.1f} / 100")
    outcome_column.metric(
        "Exam Outcome",
        "PASS ✅" if predicted_status == 1 else "FAIL ⚠️",
    )
    probability_column.metric("Pass Probability", f"{probability:.1%}")

    tip, is_warning = recommendation(
        float(features.iloc[0]["study_hours"]),
        float(features.iloc[0]["attendance_pct"]),
        float(features.iloc[0]["sleep_hours"]),
    )
    if is_warning:
        st.warning(tip)
    else:
        st.info(tip)

    sensitivity_column, importance_column = st.columns(2)
    with sensitivity_column:
        study_sweep = np.linspace(0.0, 12.0, 49)
        sensitivity_features = pd.DataFrame(
            {
                "study_hours": study_sweep,
                "attendance_pct": features.iloc[0]["attendance_pct"],
                "previous_score": features.iloc[0]["previous_score"],
                "sleep_hours": features.iloc[0]["sleep_hours"],
            },
            columns=FEATURE_COLUMNS,
        )
        predicted_curve = regressor.predict(sensitivity_features)

        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=study_sweep,
                y=predicted_curve,
                mode="lines",
                name="Predicted score",
                line={"color": "#2563EB", "width": 3},
            )
        )
        figure.add_hline(
            y=60,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="Pass Threshold (60)",
            annotation_position="top left",
        )
        figure.add_trace(
            go.Scatter(
                x=[float(features.iloc[0]["study_hours"])],
                y=[predicted_score],
                mode="markers",
                name="Current student",
                marker={
                    "color": "#F59E0B",
                    "size": 13,
                    "line": {"color": "white", "width": 1},
                },
            )
        )
        figure.update_layout(
            title="What-If Sensitivity Curve",
            xaxis_title="Study Hours",
            yaxis_title="Predicted Final Score",
            yaxis={"range": [0, 100]},
            hovermode="x unified",
            margin={"l": 10, "r": 10, "t": 55, "b": 10},
        )
        st.plotly_chart(figure, width="stretch")

    with importance_column:
        st.plotly_chart(
            build_feature_importance_chart(metrics),
            width="stretch",
        )


def render_batch_predictor(
    regressor: Any,
    classifier: Any,
) -> None:
    """Render CSV upload, batch inference, summary KPIs, and export."""
    st.subheader("Educator Batch Predictor")
    st.write(
        "Upload a class CSV with one row per student and the four required "
        "input features."
    )
    st.download_button(
        "Download Sample Class CSV",
        data=make_sample_class_csv(),
        file_name="sample_class.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader(
        "Upload student data CSV",
        type=["csv"],
        key="batch_csv_upload",
    )
    if uploaded_file is None:
        st.caption(
            "Required columns: `study_hours`, `attendance_pct`, "
            "`previous_score`, `sleep_hours`."
        )
        return

    try:
        uploaded_data = pd.read_csv(uploaded_file)
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not read the uploaded CSV: {error}")
        return

    features, validation_error = validate_batch_data(uploaded_data)
    if validation_error:
        st.error(validation_error)
        return
    if features is None:
        st.error("Could not prepare valid student features from this CSV.")
        return

    predicted_scores = regressor.predict(features)
    predicted_classes = classifier.predict(features)
    probabilities = pass_probability(classifier, features)

    predictions = uploaded_data.copy()
    predictions["predicted_score"] = np.round(predicted_scores, 1)
    predictions["pass_probability_pct"] = np.round(probabilities * 100, 1)
    predictions["predicted_status"] = np.where(
        predicted_classes == 1,
        "PASS",
        "FAIL",
    )

    total_students = len(predictions)
    predicted_pass_rate = float(
        (predictions["predicted_status"] == "PASS").mean()
    )
    at_risk_students = int(
        (predictions["predicted_status"] == "FAIL").sum()
    )
    total_column, pass_rate_column, risk_column = st.columns(3)
    total_column.metric("Total Students", f"{total_students}")
    pass_rate_column.metric("Predicted Pass Rate", f"{predicted_pass_rate:.1%}")
    risk_column.metric("At-Risk Students Flagged", f"{at_risk_students}")

    st.dataframe(
        predictions.style.apply(highlight_failing_rows, axis=1),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download Predictions CSV",
        data=predictions.to_csv(index=False).encode("utf-8"),
        file_name="student_predictions.csv",
        mime="text/csv",
    )


def render_dataset_benchmarks(
    dataset: pd.DataFrame,
    metrics: dict[str, Any],
) -> None:
    """Render dataset exploration and saved model benchmark results."""
    st.subheader("Dataset Explorer")
    scatter_figure = px.scatter(
        dataset,
        x="study_hours",
        y="final_score",
        color="pass_fail",
        color_discrete_map={0: "#DC2626", 1: "#2563EB"},
        marginal_x="histogram",
        marginal_y="box",
        labels={
            "study_hours": "Study Hours",
            "final_score": "Final Score",
            "pass_fail": "Pass / Fail",
        },
        title="Study Hours vs. Final Score",
        hover_data=["attendance_pct", "previous_score", "sleep_hours"],
    )
    st.plotly_chart(scatter_figure, width="stretch")

    numeric_data = dataset.select_dtypes(include="number")
    correlation_figure = px.imshow(
        numeric_data.corr(),
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Correlation Heatmap — All Numeric Columns",
    )
    st.plotly_chart(correlation_figure, width="stretch")

    st.subheader("Model Benchmarks")
    st.caption(
        "Baseline is a simple straight-line starting model, while Random "
        "Forest combines 200 decision trees to capture real-world habits "
        "like sleep penalties."
    )
    st.caption(
        "R² Score measures how accurately the model predicts exact marks "
        "(closer to 1.0 is better); F1-Score measures how reliably it catches "
        "at-risk students."
    )
    chart_column, table_column = st.columns([1, 1.3])
    with chart_column:
        st.plotly_chart(
            build_model_comparison_chart(metrics),
            width="stretch",
        )
    with table_column:
        st.dataframe(
            build_metrics_table(metrics),
            width="stretch",
            hide_index=True,
        )


def main() -> None:
    """Render the three-tab academic analytics application."""
    st.title("Student Exam Predictor")
    st.subheader(
        "A student simulator and educator analytics workspace powered by "
        "Regression + Classification models."
    )

    with st.sidebar:
        st.header("Student Inputs")
        study_hours = st.slider(
            "Study hours",
            min_value=0.0,
            max_value=12.0,
            value=5.0,
            step=0.5,
        )
        attendance_pct = st.slider(
            "Attendance (%)",
            min_value=40.0,
            max_value=100.0,
            value=85.0,
            step=1.0,
        )
        previous_score = st.slider(
            "Previous score",
            min_value=30.0,
            max_value=100.0,
            value=72.0,
            step=1.0,
        )
        sleep_hours = st.slider(
            "Sleep hours",
            min_value=3.0,
            max_value=11.0,
            value=7.0,
            step=0.5,
        )

    regressor, classifier = load_models()
    metrics = load_metrics()
    tabs = st.tabs(
        [
            "Student Simulator & What-If",
            "Educator Batch Predictor",
            "Dataset & Model Benchmarks",
        ]
    )

    with tabs[0]:
        student_features = pd.DataFrame(
            [
                {
                    "study_hours": study_hours,
                    "attendance_pct": attendance_pct,
                    "previous_score": previous_score,
                    "sleep_hours": sleep_hours,
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        render_student_simulator(
            regressor,
            classifier,
            metrics,
            student_features,
        )

    with tabs[1]:
        render_batch_predictor(regressor, classifier)

    with tabs[2]:
        dataset = load_dataset()
        render_dataset_benchmarks(dataset, metrics)


if __name__ == "__main__":
    main()
