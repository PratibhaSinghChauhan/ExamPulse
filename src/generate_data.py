"""Generate a reproducible synthetic student performance dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_STATE = 42
RECORD_COUNT = 1_500


def generate_student_records(record_count: int = RECORD_COUNT) -> pd.DataFrame:
    """Generate realistic student features and derived target columns."""
    np.random.seed(RANDOM_STATE)

    study_hours = np.random.uniform(0.0, 12.0, record_count)
    attendance_pct = np.random.uniform(40.0, 100.0, record_count)
    previous_score = np.random.uniform(30.0, 100.0, record_count)
    sleep_hours = np.random.uniform(3.0, 11.0, record_count)

    low_sleep_penalty = np.where(
        sleep_hours < 5.0,
        4.0 * np.square(5.0 - sleep_hours),
        0.0,
    )
    high_sleep_penalty = np.where(
        sleep_hours > 9.5,
        5.0 * np.square(sleep_hours - 9.5),
        0.0,
    )

    gaussian_noise = np.random.normal(0.0, 2.5, record_count)
    final_score = (
        10.0
        + (2.2 * study_hours)
        + (0.25 * attendance_pct)
        + (0.25 * previous_score)
        + (1.5 * sleep_hours)
        - low_sleep_penalty
        - high_sleep_penalty
        + gaussian_noise
    )
    final_score = np.clip(final_score, 0.0, 100.0)

    student_data = pd.DataFrame(
        {
            "study_hours": np.round(study_hours, 1),
            "attendance_pct": np.round(attendance_pct, 1),
            "previous_score": np.round(previous_score, 1),
            "sleep_hours": np.round(sleep_hours, 1),
            "final_score": np.round(final_score, 1),
        }
    )
    student_data["pass_fail"] = (student_data["final_score"] >= 60.0).astype(int)
    return student_data


def save_student_data(output_path: Path) -> pd.DataFrame:
    """Save generated student records and return the resulting DataFrame."""
    student_data = generate_student_records()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    student_data.to_csv(output_path, index=False)
    return student_data


def main() -> None:
    """Generate the CSV in the project's data directory."""
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "data" / "student_performance.csv"
    student_data = save_student_data(output_path)
    pass_rate = student_data["pass_fail"].mean()
    print(
        f"Saved {len(student_data)} records to {output_path} "
        f"(pass rate: {pass_rate:.1%})"
    )


if __name__ == "__main__":
    main()
