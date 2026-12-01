# Diabetes 30-Day Readmission Prediction — Project Summary

> **Disclaimer:** Academic project. Not for clinical use.

## 1. Dataset & Cleaning
- **Source:** UCI Machine Learning Repository — *Diabetes 130-US Hospitals for Years 1999–2008* (ID 296).
- **Raw Dataset:** 101,766 encounters, 50 features (`<30` readmission rate: 11.16%).
- **Cleaning Steps:** Created binary target (`readmitted == '<30'`), removed deceased/hospice discharges, deduplicated to the first encounter per patient (`patient_nbr`), dropped uninformative/constant columns (`weight`, `examide`, `citoglipton`, etc.), grouped ICD-9 diagnosis codes into clinical categories, and converted age brackets to numeric midpoints.

## 2. Modeling & Imbalance Handling
- **Split:** Stratified 80/20 train/test split with rare-category grouping (<1% into `'Other'`), `StandardScaler` on numeric features, and `OneHotEncoder(handle_unknown='ignore')` on categorical features.
- **Models Compared:** Logistic Regression, Decision Tree, Random Forest, and XGBoost (5-fold Stratified CV comparing class weighting vs. SMOTE, followed by 20-iteration `RandomizedSearchCV` and out-of-fold F2 threshold optimization).

## 3. Held-Out Test Results (`reports/final_test_results.csv`)
| Model | Threshold | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.43 | 0.4770 | 0.1169 | 0.7359 | 0.2017 | 0.3574 | 0.6495 | 0.1679 |
| Decision Tree | 0.15 | 0.1675 | 0.0929 | 0.9443 | 0.1692 | 0.3334 | 0.5912 | 0.1277 |
| **Random Forest (Final)** | **0.41** | **0.5285** | **0.1248** | **0.7072** | **0.2122** | **0.3659** | **0.6585** | **0.1781** |
| XGBoost | 0.07 | 0.3958 | 0.1090 | 0.7979 | 0.1917 | 0.3523 | 0.6479 | 0.1794 |

## 4. Final Model Selection
- **Selected Model:** Random Forest with optimized decision threshold **0.41** (`models/final_model.joblib`, `models/final_threshold.json`).
- **Rationale:** Highest test ROC-AUC (`0.6585`), highest F2 score (`0.3659`) at threshold `0.41`, strong PR-AUC (`0.1781`), and `70.72%` recall without requiring extreme probability thresholds.
