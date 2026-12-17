# Student Pass Predictor

A small Streamlit app that estimates the model's probability that a student reaches a final score of 40 or more. It uses five study-habit inputs and a saved logistic-regression pipeline. This is an educational demonstration using **400 made-up student records**, not real student information.

The app is intended to demonstrate how a trained model can be saved, reused and explained. It must not be used to grade students, rank them, decide admissions, allocate opportunities, discipline anyone, or deny support.

## Run locally

Python 3.11 or newer is required by the pinned scikit-learn version. From this project folder:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows cmd.exe:    .venv\Scripts\activate.bat
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt
python train_model.py        # optional: rebuilds model.joblib and model_info.json
streamlit run app.py
```

The trained `model.joblib` and `model_info.json` are included, so you can start with `streamlit run app.py` after installing the packages. Run `train_model.py` to reproduce them from the bundled CSV. The model was saved with scikit-learn 1.8.0; the exact version is pinned in `requirements.txt` to avoid version-mismatch warnings.

## Model and data

- **Model:** scikit-learn pipeline with median imputation, standard scaling and logistic regression.
- **Inputs:** study hours per week, attendance percentage, sleep hours per night, practice tests taken, and previous score.
- **Target:** pass = `final_score >= 40`; fail = `final_score < 40`.
- **Data:** `ml_student_scores_v1.csv`, 400 synthetic rows; 320 training and 80 test rows. The split is stratified with `random_state=42`.
- **Missing values:** 33 across the five input columns; median imputation is fitted on training data only and saved as part of the pipeline.

## Held-out test results

| Measure | Result |
|---|---:|
| Accuracy | **90.0%** |
| Precision for fail | **85.7%** |
| Recall for fail | **66.7%** |
| Always-predict-pass baseline accuracy | **77.5%** |

The confusion matrix (actual rows; predicted columns, order Fail then Pass) is:

| | Predicted fail | Predicted pass |
|---|---:|---:|
| Actual fail | 12 | 6 |
| Actual pass | 2 | 60 |

The model missed **6 of 18** failing students in the test set. A missed failing student is more concerning than a false alarm in this practice scenario because it may hide a need for support.

## Limits and fairness

This model was tested only on a small synthetic dataset. It may learn relationships that do not hold in real classrooms. Attendance, sleep and previous scores can reflect illness, disability, long commutes, caring responsibilities, money, school resources or other circumstances rather than effort. The dataset does not contain demographic or school-level information, so subgroup fairness has not been measured. A probability is not a fact about an individual.

**Safe-use rule:** use a low estimate only as a prompt for a supportive conversation and human review. Never use this model to make decisions about a real student's grades, access, opportunities or treatment.

## Files

- `app.py` - Streamlit user interface.
- `predictor.py` - model-loading and prediction helpers.
- `train_model.py` - reproducible training and evaluation script.
- `model.joblib` - saved preprocessing + logistic-regression pipeline.
- `model_info.json` - model metadata and metrics shown in the app.
- `ml_student_scores_v1.csv` - synthetic training dataset.
- `model-report.pdf` - one-page plain-language model report.
- `model-report.docx` - editable report source.

## Publish on GitHub

1. Create a new public GitHub repository (or use a private repository with reviewer access, if allowed).
2. Upload the files in this folder, excluding `.venv`, caches and local environment files.
3. Confirm `README.md`, `app.py`, `model-report.pdf`, `requirements.txt`, `model.joblib` and the CSV are present.
4. Open the repository in a signed-out/incognito window to verify public access.
5. Optional: deploy the repository through Streamlit Community Cloud and add the app URL here.

## Demo

No hosted app or demo video is included yet. Add the URL here after publishing.
