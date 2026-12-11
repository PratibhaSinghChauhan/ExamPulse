# Student Exam Performance Predictor

A reproducible machine-learning project that predicts student exam performance from study hours, attendance, previous exam score, and sleep. It combines **regression** to estimate a final score with **classification** to estimate pass/fail risk, and presents both predictions in an interactive Streamlit dashboard.

> **Dataset note:** The included 1,500-row dataset is synthetic and generated for demonstration. Predictions and evaluation results should not be treated as evidence about real students.

## Project Overview

The project frames student performance as two related but distinct prediction tasks:

- **Regression — exact exam score:** Estimates a student's final score on a 0–100 scale.
- **Classification — pass/fail risk:** Predicts whether the student will pass (final score ≥ 60) and estimates the probability of passing.

Students and academic advisors can adjust the four input habits in the dashboard to explore how predictions change, review a personalized recommendation, and compare the models' key drivers. The classification models use only `study_hours`, `attendance_pct`, `previous_score`, and `sleep_hours`; `final_score` is not used as a classification input.

## Tech Stack

- **Python 3.10+**
- **Data:** pandas, NumPy
- **Modeling:** scikit-learn, joblib
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit

## Repository Structure

```text
.
├── .github/
│   └── copilot-instructions.md
├── .gitignore
├── assets/
│   ├── correlation_heatmap.png
│   └── study_vs_score.png
├── data/
│   └── student_performance.csv
├── models/
│   ├── best_classifier.pkl
│   ├── best_regressor.pkl
│   └── metrics_summary.json
├── src/
│   ├── eda.py
│   └── generate_data.py
├── app.py
├── README.md
├── requirements.txt
└── train.py
```

## Model Evaluation Results

Both tasks use an 80/20 train/test split with `random_state=42`, stratified by `pass_fail`. The Random Forest models below were selected for deployment based on their respective evaluation metrics.

### Regression — Final Score

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 3.376990679933331 | 4.409558368388483 | 0.8451844840163697 |
| **Random Forest Regressor** | **2.6542150000000104** | **3.3953596229511107** | **0.9082098979133383** |

The Random Forest regressor improved R² from **0.8452** to **0.9082** while reducing both MAE and RMSE, capturing non-linear relationships that the linear baseline does not represent as well.

### Classification — Pass/Fail

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8866666666666667 | 0.9068627450980392 | 0.925 | 0.9158415841584159 | 0.9480000000000001 |
| **Random Forest Classifier** | **0.91** | **0.909952606635071** | **0.96** | **0.9343065693430657** | **0.95765** |

The Random Forest classifier achieved higher accuracy, recall, F1-Score, and ROC-AUC than logistic regression, with a particularly strong improvement in recall.

## Web Application Features

The Streamlit application (`app.py`) is organized into three tabs:

### Tab 1 — Student Simulator & What-If Analysis

Get real-time final-score and Pass/Fail probability predictions, along with personalized bottleneck tips. Explore an interactive study-hours sensitivity curve that compares the predicted score to the 60-point pass threshold while keeping the other inputs fixed.

### Tab 2 — Educator Batch Predictor

Download a sample roster in one click or upload a class CSV for batch inference. The app validates the required schema, flags at-risk students with color-coded rows, and lets educators download the completed predictions.

### Tab 3 — Dataset & Model Benchmarks

Explore interactive EDA scatter and correlation visualizations, then compare Baseline and Random Forest metrics side by side for regression and classification.

## Exploratory Data Analysis

The heatmap shows the relationships between the input features and final score. Study hours have the strongest positive correlation with final score in this dataset (about **0.657**). The scatter plot also shows higher study hours generally aligning with higher scores, while illustrating the pass/fail threshold.

![Correlation Heatmap](assets/correlation_heatmap.png)

![Study Hours vs Score](assets/study_vs_score.png)

## How to Run Locally

From the repository root, create and activate a virtual environment, install dependencies, and run the project:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/generate_data.py
python train.py
streamlit run app.py
```

The generated dataset is saved to `data/student_performance.csv`. Model artifacts and evaluation metrics are written to `models/`. The dashboard opens in your browser and lets you change student inputs to see predictions, pass probability, recommendations, feature importances, and model comparisons.
