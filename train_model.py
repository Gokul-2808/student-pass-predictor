"""Train and save the Student Pass Predictor.

Run: python train_model.py
The generated model.joblib and model_info.json are loaded by app.py.
The bundled CSV is synthetic practice data, not real student records.
"""
import json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE / "ml_student_scores_v1.csv"
FEATURES = ["study_hours_per_week", "attendance_pct", "sleep_hours", "practice_tests_taken", "previous_score"]
LABELS = {
    "study_hours_per_week": "Study hours per week",
    "attendance_pct": "Attendance (%)",
    "sleep_hours": "Sleep hours per night",
    "practice_tests_taken": "Practice tests taken",
    "previous_score": "Previous score (0-100)",
}
STEPS = {"study_hours_per_week": 0.5, "attendance_pct": 1.0, "sleep_hours": 0.5,
         "practice_tests_taken": 1.0, "previous_score": 1.0}

def train():
    df = pd.read_csv(DATA)
    y = (df["final_score"] >= 40).astype(int)  # 1 = pass, 0 = fail
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], y, test_size=0.2, random_state=42, stratify=y
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 3),
        "precision_fail": round(float(precision_score(y_test, pred, pos_label=0)), 3),
        "recall_fail": round(float(recall_score(y_test, pred, pos_label=0)), 3),
        "precision_pass": round(float(precision_score(y_test, pred, pos_label=1)), 3),
        "recall_pass": round(float(recall_score(y_test, pred, pos_label=1)), 3),
        "f1_fail": round(float(f1_score(y_test, pred, pos_label=0)), 3),
        "baseline_accuracy": round(float((y_test == 1).mean()), 3),
        "confusion_matrix_labels": ["Fail", "Pass"],
        "confusion_matrix": cm.tolist(),
        "test_fail_count": int((y_test == 0).sum()),
        "test_pass_count": int((y_test == 1).sum()),
        "missed_failing_students": int(((y_test == 0) & (pred == 1)).sum()),
        "false_alarm_passing_students": int(((y_test == 1) & (pred == 0)).sum()),
    }
    info = {
        "app_name": "Student Pass Predictor",
        "purpose": "Estimate the modelled probability that a student passes (final score 40 or more) from five study-habit inputs.",
        "data_file": DATA.name,
        "data_rows": int(len(df)),
        "training_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split": {"test_size": 0.2, "random_state": 42, "stratify": True},
        "features": FEATURES,
        "labels": LABELS,
        "steps": STEPS,
        "ranges": {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES},
        "medians": {c: float(df[c].median()) for c in FEATURES},
        "missing_values": {c: int(df[c].isna().sum()) for c in FEATURES},
        "missing_values_total_features": int(df[FEATURES].isna().sum().sum()),
        "missing_value_handling": "Median imputation fitted on training rows only, inside the saved pipeline.",
        "label_rule": "Pass = final_score >= 40; Fail = final_score < 40.",
        "threshold": 0.5,
        "metrics": metrics,
        "class_counts": {"pass": int((y == 1).sum()), "fail": int((y == 0).sum())},
        "majority_class": "Pass",
        "scikit_learn": sklearn.__version__,
        "model_type": "Pipeline(SimpleImputer(median), StandardScaler, LogisticRegression(max_iter=1000))",
        "training_data_notice": "All records are synthetic and created for practice; not real student records.",
    }
    return model, info

if __name__ == "__main__":
    model, info = train()
    joblib.dump(model, HERE / "model.joblib")
    (HERE / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Saved model.joblib and model_info.json")
    print("Test metrics:", info["metrics"])
    print("scikit-learn:", info["scikit_learn"])
