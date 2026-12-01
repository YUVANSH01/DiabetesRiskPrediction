import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.predict import (  # noqa: E402
    _apply_rare_rules,
    _load_artifacts,
    get_dropdown_options,
    get_feature_defaults,
    predict_risk,
)

REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Diabetes 30-Day Readmission Risk",
    page_icon="🏥",
    layout="wide",
)


@st.cache_data
def load_sidebar_info():
    with open(MODELS_DIR / "final_threshold.json", "r", encoding="utf-8") as f:
        thresh_info = json.load(f)
    model_name = thresh_info["model_name"]
    threshold = float(thresh_info["threshold"])

    roc_auc = None
    results_path = REPORTS_DIR / "final_test_results.csv"
    if results_path.exists():
        df_res = pd.read_csv(results_path)
        match = df_res[df_res["Model"] == model_name]
        if not match.empty:
            roc_auc = float(match.iloc[0]["ROC-AUC"])

    return model_name, threshold, roc_auc


def compute_top_factors(input_dict: dict, top_n: int = 5):
    """Compute top N SHAP feature contributions for the single prediction, if fast."""
    try:
        import shap

        model, preprocessor, rare_rules, _, num_cols, cat_cols, defaults, _ = _load_artifacts()
        feature_cols = num_cols + cat_cols
        row = {}
        for col in feature_cols:
            val = input_dict.get(col, defaults[col])
            row[col] = float(val) if col in num_cols else str(val)
        df_one = pd.DataFrame([row], columns=feature_cols)
        df_one = _apply_rare_rules(df_one, rare_rules)
        X_proc = preprocessor.transform(df_one)

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_proc)
        # RandomForest binary classifier: shap_vals can be list of 2 arrays or 3D array
        if isinstance(shap_vals, list):
            vals = shap_vals[1][0]
        elif shap_vals.ndim == 3:
            vals = shap_vals[0, :, 1]
        else:
            vals = shap_vals[0]

        feat_names = preprocessor.get_feature_names_out()
        contrib = pd.DataFrame({"feature": feat_names, "shap_value": vals})
        contrib["abs_val"] = contrib["shap_value"].abs()
        top = contrib.sort_values("abs_val", ascending=False).head(top_n)
        return top[["feature", "shap_value"]]
    except Exception:
        return None


def main():
    model_name, threshold, roc_auc = load_sidebar_info()

    # Sidebar
    with st.sidebar:
        st.header("Model Info")
        st.write(f"**Model:** {model_name}")
        if roc_auc is not None:
            st.metric("Test ROC-AUC", f"{roc_auc:.4f}")
        st.metric("Decision Threshold", f"{threshold:.2f}")
        st.divider()
        st.caption("Academic project. Not for clinical use.")

    # Title & one-line description
    st.title("🏥 Diabetes 30-Day Readmission Risk Predictor")
    st.write("Predicts the probability of 30-day hospital readmission for diabetic inpatients using clinical encounter features.")

    cat_cols_needed = ["gender", "race", "diag_1", "A1Cresult", "insulin", "change", "diabetesMed"]
    options = get_dropdown_options(cat_cols_needed)
    defaults = get_feature_defaults()

    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age (years)", min_value=5, max_value=95, value=int(defaults["age"]), step=10)
            gender = st.selectbox("Gender", options["gender"], index=options["gender"].index(defaults["gender"]) if defaults["gender"] in options["gender"] else 0)
            race = st.selectbox("Race", options["race"], index=options["race"].index(defaults["race"]) if defaults["race"] in options["race"] else 0)
            time_in_hospital = st.number_input("Time in Hospital (days)", min_value=1, max_value=14, value=int(defaults["time_in_hospital"]))
            num_lab_procedures = st.number_input("Number of Lab Procedures", min_value=1, max_value=132, value=int(defaults["num_lab_procedures"]))

        with col2:
            num_procedures = st.number_input("Number of Procedures", min_value=0, max_value=6, value=int(defaults["num_procedures"]))
            num_medications = st.number_input("Number of Medications", min_value=1, max_value=81, value=int(defaults["num_medications"]))
            number_outpatient = st.number_input("Outpatient Visits (past year)", min_value=0, max_value=42, value=int(defaults["number_outpatient"]))
            number_emergency = st.number_input("Emergency Visits (past year)", min_value=0, max_value=76, value=int(defaults["number_emergency"]))
            number_inpatient = st.number_input("Inpatient Visits (past year)", min_value=0, max_value=21, value=int(defaults["number_inpatient"]))

        with col3:
            number_diagnoses = st.number_input("Number of Diagnoses", min_value=1, max_value=16, value=int(defaults["number_diagnoses"]))
            diag_1 = st.selectbox("Primary Diagnosis Category", options["diag_1"], index=options["diag_1"].index(defaults["diag_1"]) if defaults["diag_1"] in options["diag_1"] else 0)
            A1Cresult = st.selectbox("A1C Result", options["A1Cresult"], index=options["A1Cresult"].index(defaults["A1Cresult"]) if defaults["A1Cresult"] in options["A1Cresult"] else 0)
            insulin = st.selectbox("Insulin", options["insulin"], index=options["insulin"].index(defaults["insulin"]) if defaults["insulin"] in options["insulin"] else 0)
            change = st.selectbox("Medication Change", options["change"], index=options["change"].index(defaults["change"]) if defaults["change"] in options["change"] else 0)
            diabetesMed = st.selectbox("Diabetes Medication Prescribed", options["diabetesMed"], index=options["diabetesMed"].index(defaults["diabetesMed"]) if defaults["diabetesMed"] in options["diabetesMed"] else 0)

        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        input_dict = {
            "age": age,
            "gender": gender,
            "race": race,
            "time_in_hospital": time_in_hospital,
            "num_lab_procedures": num_lab_procedures,
            "num_procedures": num_procedures,
            "num_medications": num_medications,
            "number_outpatient": number_outpatient,
            "number_emergency": number_emergency,
            "number_inpatient": number_inpatient,
            "number_diagnoses": number_diagnoses,
            "diag_1": diag_1,
            "A1Cresult": A1Cresult,
            "insulin": insulin,
            "change": change,
            "diabetesMed": diabetesMed,
        }

        result = predict_risk(input_dict)
        prob = result["probability"]
        band = result["risk_band"]

        st.divider()
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("30-Day Readmission Probability", f"{prob:.1%}")
            st.progress(min(max(prob, 0.0), 1.0))

        with c2:
            if band == "High":
                st.error(f"**Risk Band: {band}** — Above the {threshold:.0%} decision threshold. Elevated risk of 30-day readmission.")
            elif band == "Medium":
                st.warning(f"**Risk Band: {band}** — Approaching the {threshold:.0%} decision threshold. Moderate risk of 30-day readmission.")
            else:
                st.success(f"**Risk Band: {band}** — Below the {threshold:.0%} decision threshold. Lower risk of 30-day readmission.")

        top_factors = compute_top_factors(input_dict, top_n=5)
        if top_factors is not None and not top_factors.empty:
            st.subheader("Top Factors")
            for _, row_f in top_factors.iterrows():
                direction = "↑ increases risk" if row_f["shap_value"] > 0 else "↓ decreases risk"
                st.write(f"- `{row_f['feature']}`: {row_f['shap_value']:+.4f} ({direction})")

    st.divider()
    st.caption("Academic project. Not for clinical use.")


if __name__ == "__main__":
    main()
