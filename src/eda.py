"""Perform exploratory data analysis on student performance data."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


RANDOM_STATE = 42
Z_SCORE_THRESHOLD = 3.0


def load_data(data_path: Path) -> pd.DataFrame:
    """Load the student performance CSV and validate required columns."""
    required_columns = {
        "study_hours",
        "attendance_pct",
        "previous_score",
        "sleep_hours",
        "final_score",
        "pass_fail",
    }
    data = pd.read_csv(data_path)
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {', '.join(sorted(missing_columns))}"
        )
    return data


def print_group_statistics(data: pd.DataFrame) -> None:
    """Print mean and median values grouped by pass/fail status."""
    feature_columns = [
        "study_hours",
        "attendance_pct",
        "previous_score",
        "sleep_hours",
        "final_score",
    ]
    grouped = data.groupby("pass_fail")[feature_columns]

    print("\nMean values grouped by pass_fail:")
    print(grouped.mean().round(2).to_string())
    print("\nMedian values grouped by pass_fail:")
    print(grouped.median().round(2).to_string())


def print_study_bracket_statistics(data: pd.DataFrame) -> None:
    """Create study-hour brackets and print score and pass-rate summaries."""
    bracketed = data.assign(
        study_hours_bracket=pd.cut(
            data["study_hours"],
            bins=[-np.inf, 2.0, 5.0, np.inf],
            labels=["<2 hrs", "2-5 hrs", ">5 hrs"],
            right=True,
            include_lowest=True,
        )
    )

    summary = (
        bracketed.groupby("study_hours_bracket", observed=True)
        .agg(
            average_final_score=("final_score", "mean"),
            pass_rate=("pass_fail", "mean"),
        )
        .rename(index=str)
    )
    summary["pass_rate"] = summary["pass_rate"].round(4)
    summary["average_final_score"] = summary["average_final_score"].round(2)

    print("\nStudy-hour bracket statistics:")
    print(summary.to_string())


def report_z_score_outliers(data: pd.DataFrame) -> pd.DataFrame:
    """Compute z-scores and report rows containing extreme numeric outliers."""
    numeric_columns = data.select_dtypes(include="number").columns
    values = data[numeric_columns].to_numpy(dtype=float)
    means = np.mean(values, axis=0)
    standard_deviations = np.std(values, axis=0)
    z_scores = np.divide(
        values - means,
        standard_deviations,
        out=np.zeros_like(values),
        where=standard_deviations != 0,
    )
    z_score_frame = pd.DataFrame(
        z_scores,
        columns=numeric_columns,
        index=data.index,
    )

    extreme_mask = z_score_frame.abs() > Z_SCORE_THRESHOLD
    extreme_rows = extreme_mask.any(axis=1)
    print(
        f"\nExtreme z-score outliers (|z| > {Z_SCORE_THRESHOLD:g}): "
        f"{int(extreme_rows.sum())} rows"
    )

    if extreme_rows.any():
        for row_index in data.index[extreme_rows]:
            outlier_columns = z_score_frame.loc[row_index]
            outliers = outlier_columns[
                outlier_columns.abs() > Z_SCORE_THRESHOLD
            ]
            details = ", ".join(
                f"{column}={value:.2f}"
                for column, value in outliers.items()
            )
            print(f"Row {row_index}: {details}")

    return z_score_frame


def print_correlation_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Compute and print the Pearson correlation matrix using pandas/numpy."""
    numeric_columns = data.select_dtypes(include="number")
    values = numeric_columns.to_numpy(dtype=float)
    correlation_matrix = np.corrcoef(values, rowvar=False)
    correlations = pd.DataFrame(
        correlation_matrix,
        index=numeric_columns.columns,
        columns=numeric_columns.columns,
    )
    print("\nPearson correlation matrix:")
    print(correlations.round(3).to_string())
    return correlations


def save_correlation_heatmap(
    data: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save an annotated Seaborn correlation heatmap to a PNG file."""
    columns = [
        "study_hours",
        "attendance_pct",
        "previous_score",
        "sleep_hours",
        "final_score",
    ]
    correlation = data[columns].corr(method="pearson")

    figure, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson correlation"},
        ax=axis,
    )
    axis.set_title("Student Performance Correlation Heatmap")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_study_vs_score(data: pd.DataFrame, output_path: Path) -> None:
    """Save a Seaborn scatter plot with a trendline and pass/fail colors."""
    figure, axis = plt.subplots(figsize=(10, 7))
    sns.scatterplot(
        data=data,
        x="study_hours",
        y="final_score",
        hue="pass_fail",
        palette={0: "#C44E52", 1: "#4C72B0"},
        alpha=0.65,
        ax=axis,
    )
    sns.regplot(
        data=data,
        x="study_hours",
        y="final_score",
        scatter=False,
        color="black",
        line_kws={"linewidth": 2, "label": "Trendline"},
        ax=axis,
    )
    axis.set_title("Study Hours vs. Final Score")
    axis.set_xlabel("Study Hours")
    axis.set_ylabel("Final Score")
    axis.legend(title="Pass / Fail", labels=["Fail", "Pass", "Trendline"])
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Run the complete exploratory analysis and save chart assets."""
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "student_performance.csv"
    assets_path = project_root / "assets"
    assets_path.mkdir(parents=True, exist_ok=True)

    data = load_data(data_path)
    print_group_statistics(data)
    print_study_bracket_statistics(data)
    report_z_score_outliers(data)
    print_correlation_matrix(data)
    save_correlation_heatmap(
        data,
        assets_path / "correlation_heatmap.png",
    )
    save_study_vs_score(
        data,
        assets_path / "study_vs_score.png",
    )
    print(
        "\nSaved assets:"
        f"\n- {assets_path / 'correlation_heatmap.png'}"
        f"\n- {assets_path / 'study_vs_score.png'}"
    )


if __name__ == "__main__":
    main()
