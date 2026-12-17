"""Shared inference helpers for the Student Pass Predictor."""
from pathlib import Path
import json
import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model.joblib"
INFO_PATH = HERE / "model_info.json"

def load_artifacts():
    """Load the locally generated model and metadata. Only load trusted model files."""
    if not MODEL_PATH.exists() or not INFO_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. From this project folder run: python train_model.py"
        )
    model = joblib.load(MODEL_PATH)  # Never load joblib files from untrusted sources.
    info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    return model, info

def predict_probability(model, values: dict, features: list[str]) -> float:
    """Return the model-estimated probability of class 1 (pass)."""
    row = pd.DataFrame([{name: values[name] for name in features}], columns=features)
    class_index = list(model.classes_).index(1)
    return float(model.predict_proba(row)[0, class_index])
