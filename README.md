# Diabetes 30-Day Hospital Readmission Risk Prediction

> **Disclaimer:** Academic project. Not for clinical use.

## Problem Statement
Hospital readmissions within 30 days among diabetic patients represent a major clinical and financial burden. This project builds an end-to-end machine learning pipeline and interactive web application to predict whether a diabetic inpatient will be readmitted within 30 days, helping surface high-risk encounters for closer post-discharge follow-up.

## Dataset
- **Source:** UCI Machine Learning Repository — *Diabetes 130-US Hospitals for Years 1999–2008* (UCI ID 296).
- **Raw Size:** 101,766 clinical encounters and 50 features covering patient demographics, admission/discharge details, laboratory results, diagnoses (ICD-9), and diabetes medications.

## Method
1. **Step 1 — Data Loading:** Downloaded and inspected raw encounter data (`src/data_loader.py`).
2. **Step 2 — Data Cleaning:** Created binary `<30` readmission target, removed deceased/hospice discharges, deduplicated to first encounter per patient, dropped uninformative/constant columns, grouped ICD-9 codes, and converted age brackets to numeric midpoints (`src/cleaning.py`).
3. **Step 3 — Exploratory Data Analysis:** Analyzed target imbalance, numeric distributions, correlations, and readmission gradients across clinical categories (`src/eda.py`, `reports/figures/`).
4. **Step 4 — Preprocessing & Splitting:** Performed stratified 80/20 train/test split, grouped rare categories (<1% into `'Other'`), and fitted `StandardScaler` + `OneHotEncoder` (`src/preprocessing.py`).
5. **Step 5 — Model Training & Tuning:** Benchmarked Logistic Regression, Decision Tree, Random Forest, and XGBoost with 5-fold Stratified CV and 20-iteration `RandomizedSearchCV` (`src/modeling.py`).
6. **Step 6 — Final Evaluation:** Optimized decision thresholds for F2 score on out-of-fold probabilities and evaluated on the held-out test set (`src/evaluation.py`).
7. **Step 7 — Streamlit Application:** Built inference module (`src/predict.py`), interactive Streamlit app (`app/app.py`), and unit tests (`tests/test_predict.py`).

## Results (Final Model on Held-Out Test Set)
| Model | Threshold | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.41** | **0.5285** | **0.1248** | **0.7072** | **0.2122** | **0.3659** | **0.6585** | **0.1781** |

## How to Run

### 1. Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Regenerate Data, Models & Reports (Optional)
If `data/processed/` or `models/` are not present, run the full pipeline from raw data:
```powershell
python run_all.py
```

### 3. Launch the Streamlit App
```powershell
streamlit run app/app.py
```

### 4. Run Unit Tests
```powershell
python tests/test_predict.py
```

## Folder Structure
```text
DiabetesRiskPrediction/
├── app/
│   └── app.py                  # Streamlit web application
├── data/
│   ├── raw/                    # Raw UCI dataset
│   └── processed/              # Cleaned data and serialized splits
├── models/                     # Preprocessor, rare-category rules, trained models, thresholds
├── notebooks/                  # Step-by-step Jupyter notebooks (01–06)
├── reports/
│   ├── figures/                # EDA and evaluation plots + INDEX.md
│   ├── final_test_results.csv  # Held-out test metrics
│   └── project_summary.md      # One-page factual summary
├── src/                        # Modular Python pipeline (data_loader, cleaning, eda, preprocessing, modeling, evaluation, predict)
├── tests/
│   └── test_predict.py         # Unit tests for predict_risk()
├── run_all.py                  # End-to-end pipeline runner (Steps 1–6)
├── requirements.txt            # Pinned Python dependencies
└── README.md                   # Project documentation
```

## Team Members
- **Member 1:** [Name Placeholder]
- **Member 2:** [Name Placeholder]
- **Member 3:** [Name Placeholder]
- **Member 4:** [Name Placeholder]

## Limitations
- Historical US hospital data (1999–2008) may not generalize to modern clinical workflows or non-US populations.
- Severe class imbalance (~11% `<30` readmissions) limits precision at high-recall operating thresholds.
- Missingness in key clinical labs (`weight`, `A1Cresult`, `max_glu_serum`) constrains predictive power.

---
*Academic project. Not for clinical use.*
