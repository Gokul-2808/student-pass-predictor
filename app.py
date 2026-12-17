"""Streamlit interface for the Student Pass Predictor.

Run from this directory with: streamlit run app.py
"""
import streamlit as st
import predictor

st.set_page_config(page_title="Student Pass Predictor", page_icon="📘", layout="centered")

@st.cache_resource
def get_artifacts():
    return predictor.load_artifacts()

try:
    model, info = get_artifacts()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.code("python train_model.py\nstreamlit run app.py")
    st.stop()

metrics = info["metrics"]

st.title("📘 Student Pass Predictor")
st.caption("A small supervised-learning demonstration built with synthetic practice data.")
st.info(
    f"**Purpose:** Estimate the model's probability of passing (score ≥ 40) from five study-habit inputs. "
    f"On the held-out test set it was correct **{metrics['accuracy']:.0%}** of the time. "
    f"It identified **{metrics['recall_fail']:.0%}** of students who failed, so it missed "
    f"{metrics['missed_failing_students']} of {metrics['test_fail_count']} failing test cases. "
    "**Important:** This is a learning demo, not a reliable assessment tool. Never use it to grade, "
    "rank, admit, discipline, or deny support to a real student."
)

st.subheader("Enter study-habit information")
st.write("The starting values are the dataset medians. Keep inputs within the ranges shown.")

features = info["features"]
labels = info["labels"]
steps = info["steps"]
ranges = info["ranges"]
medians = info["medians"]
values = {}
left, right = st.columns(2)
for i, feature in enumerate(features):
    low, high = ranges[feature]
    step = steps[feature]
    box = left if i % 2 == 0 else right
    if float(step).is_integer():
        values[feature] = box.number_input(
            labels[feature], min_value=int(low), max_value=int(high),
            value=int(round(medians[feature])), step=int(step), key=feature
        )
    else:
        values[feature] = box.number_input(
            labels[feature], min_value=float(low), max_value=float(high),
            value=float(medians[feature]), step=float(step), format="%.1f", key=feature
        )

p_pass = predictor.predict_probability(model, values, features)
p_fail = 1.0 - p_pass
st.divider()
st.subheader("Model output")
col1, col2 = st.columns(2)
col1.metric("Estimated chance of passing", f"{p_pass:.1%}")
col2.metric("Estimated chance of failing", f"{p_fail:.1%}")
st.progress(int(round(p_pass * 100)), text=f"Pass probability: {p_pass:.1%}")

if p_pass >= info.get("threshold", 0.5):
    st.success("At the 0.50 threshold, the model leans toward PASS.")
else:
    st.warning("At the 0.50 threshold, the model leans toward FAIL. A human should review the context and offer support.")

with st.expander("How was this model evaluated?"):
    st.write(
        f"Logistic regression was trained on {info['training_rows']} and tested on "
        f"{info['test_rows']} held-out synthetic student records. The label rule was "
        f"**{info['label_rule']}**. Missing input values in the training data were handled "
        "with median imputation learned from training rows only; the same saved pipeline is used for predictions."
    )
    st.table({
        "Test metric": ["Accuracy", "Precision for fail", "Recall for fail", "Always-pass baseline"],
        "Value": [
            f"{metrics['accuracy']:.3f}",
            f"{metrics['precision_fail']:.3f}",
            f"{metrics['recall_fail']:.3f}",
            f"{metrics['baseline_accuracy']:.3f}",
        ],
    })
    st.write("**Confusion matrix** (rows = actual, columns = predicted; order: Fail, Pass)")
    st.dataframe(
        {"Actual class": ["Fail", "Pass"],
         "Predicted Fail": [metrics["confusion_matrix"][0][0], metrics["confusion_matrix"][1][0]],
         "Predicted Pass": [metrics["confusion_matrix"][0][1], metrics["confusion_matrix"][1][1]]},
        hide_index=True,
        use_container_width=True,
    )
    st.caption(f"Saved model uses scikit-learn {info['scikit_learn']}.")

st.subheader("What this model cannot do")
st.markdown(
    "- It cannot know *why* a student has low attendance or study time. Health, disability, caring duties, "
    "travel time, finances, teaching quality and access to resources are not represented.\n"
    "- It learned patterns from only 400 made-up records. The results do not show how it would perform "
    "on real students or different schools.\n"
    "- Its probability is an estimate, not a promise or a diagnosis. Do not use it to make high-stakes decisions."
)
st.caption("Practice project • Synthetic data only • Predictions should start a supportive conversation, never replace one.")
