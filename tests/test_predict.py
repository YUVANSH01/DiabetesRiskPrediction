import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.predict import predict_risk  # noqa: E402


def test_predict_risk_patients():
    # 1. Low-risk patient
    low_risk_patient = {
        "age": 35,
        "gender": "Female",
        "race": "Caucasian",
        "time_in_hospital": 2,
        "num_lab_procedures": 25,
        "num_procedures": 0,
        "num_medications": 8,
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 0,
        "number_diagnoses": 4,
        "diag_1": "Diabetes",
        "A1Cresult": "Norm",
        "insulin": "No",
        "change": "No",
        "diabetesMed": "Yes",
    }

    # 2. High-risk patient (with number_inpatient=5)
    high_risk_patient = {
        "age": 75,
        "gender": "Male",
        "race": "AfricanAmerican",
        "time_in_hospital": 10,
        "num_lab_procedures": 65,
        "num_procedures": 2,
        "num_medications": 25,
        "number_outpatient": 2,
        "number_emergency": 3,
        "number_inpatient": 5,
        "number_diagnoses": 9,
        "diag_1": "Circulatory",
        "A1Cresult": ">8",
        "insulin": "Up",
        "change": "Ch",
        "diabetesMed": "Yes",
    }

    # 3. Patient with an unusual/unseen category value
    unusual_category_patient = {
        "age": 55,
        "gender": "NonBinaryUnseen",
        "race": "MartianUnseen",
        "diag_1": "UnknownRareDiag",
        "admission_type_id": "999",
        "number_inpatient": 1,
    }

    res_low = predict_risk(low_risk_patient)
    res_high = predict_risk(high_risk_patient)
    res_unusual = predict_risk(unusual_category_patient)

    print(f"Low-risk patient probability:         {res_low['probability']:.4f} ({res_low['risk_band']})")
    print(f"High-risk patient probability:        {res_high['probability']:.4f} ({res_high['risk_band']})")
    print(f"Unusual-category patient probability: {res_unusual['probability']:.4f} ({res_unusual['risk_band']})")

    assert 0.0 <= res_low["probability"] <= 1.0
    assert 0.0 <= res_high["probability"] <= 1.0
    assert 0.0 <= res_unusual["probability"] <= 1.0
    assert res_high["probability"] > res_low["probability"], (
        f"Expected high-risk ({res_high['probability']}) > low-risk ({res_low['probability']})"
    )


if __name__ == "__main__":
    test_predict_risk_patients()
    print("All assertions passed!")
