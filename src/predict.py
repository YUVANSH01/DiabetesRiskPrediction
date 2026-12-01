import json
from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_data.csv"

ID_STR_COLS = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]


@lru_cache(maxsize=1)
def _load_artifacts():
    model = joblib.load(MODELS_DIR / "final_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    rare_rules = joblib.load(MODELS_DIR / "rare_category_rules.joblib")
    with open(MODELS_DIR / "final_threshold.json", "r", encoding="utf-8") as f:
        threshold_info = json.load(f)

    num_cols = list(preprocessor.transformers_[0][2])
    cat_cols = list(preprocessor.transformers_[1][2])
    feature_cols = num_cols + cat_cols

    df_ref = pd.read_csv(DATA_PATH, usecols=feature_cols)
    for col in ID_STR_COLS:
        if col in df_ref.columns:
            df_ref[col] = df_ref[col].astype(str)

    defaults = {}
    for col in num_cols:
        defaults[col] = float(df_ref[col].median())
    for col in cat_cols:
        defaults[col] = str(df_ref[col].mode(dropna=True).iloc[0])

    return model, preprocessor, rare_rules, threshold_info, num_cols, cat_cols, defaults, df_ref


def get_dropdown_options(cols: list[str]) -> dict[str, list[str]]:
    """Return sorted unique string options from cleaned_data.csv for each requested column."""
    _, _, _, _, _, _, _, df_ref = _load_artifacts()
    options = {}
    for col in cols:
        if col in df_ref.columns:
            vals = sorted(df_ref[col].dropna().astype(str).unique().tolist())
            options[col] = vals
    return options


def get_feature_defaults() -> dict:
    """Return the default median/mode values for all training features."""
    _, _, _, _, _, _, defaults, _ = _load_artifacts()
    return dict(defaults)


def _apply_rare_rules(df: pd.DataFrame, rare_rules: dict) -> pd.DataFrame:
    df_out = df.copy()
    for col, allowed_vals in rare_rules.items():
        if col in df_out.columns:
            allowed_str = {str(v) for v in allowed_vals}
            df_out[col] = df_out[col].astype(str).where(df_out[col].astype(str).isin(allowed_str), "Other")
    return df_out


def predict_risk(input_dict: dict) -> dict:
    """
    Predict 30-day hospital readmission risk for a single patient encounter.

    Risk band cut-offs (based on the optimized decision threshold T from final_threshold.json):
      - Low:    probability < 0.75 * T
      - Medium: 0.75 * T <= probability < T
      - High:   probability >= T
    """
    model, preprocessor, rare_rules, threshold_info, num_cols, cat_cols, defaults, _ = _load_artifacts()
    threshold = float(threshold_info["threshold"])
    feature_cols = num_cols + cat_cols

    row = {}
    for col in feature_cols:
        val = input_dict.get(col, None)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            val = defaults[col]
        if col in num_cols:
            row[col] = float(val)
        else:
            row[col] = str(val)

    df_one = pd.DataFrame([row], columns=feature_cols)
    df_one = _apply_rare_rules(df_one, rare_rules)

    X_proc = preprocessor.transform(df_one)
    prob = float(model.predict_proba(X_proc)[0, 1])
    predicted_class = int(prob >= threshold)

    if prob >= threshold:
        risk_band = "High"
    elif prob >= 0.75 * threshold:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    return {
        "probability": prob,
        "predicted_class": predicted_class,
        "risk_band": risk_band,
        "threshold": threshold,
    }
