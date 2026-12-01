# Diabetes Risk Prediction

A machine learning group project predicting whether diabetic patients will be readmitted to the hospital within 30 days, utilizing clinical encounter data from the UCI **"Diabetes 130-US Hospitals for Years 1999–2008"** dataset (UCI ID 296). By analyzing inpatient history, laboratory results, medications, and clinical diagnoses across 130 US hospitals, the project aims to develop predictive models to assist healthcare providers in identifying high-risk readmissions and improving patient outcomes.

---

## Folder Structure

```text
diabetes-risk-prediction/
├── data/
│   ├── raw/                  # Original unprocessed data (ignored by git)
│   └── processed/            # Cleaned data and serialized splits (cleaned_data.csv, split_data.joblib)
├── notebooks/                # Jupyter exploration and analysis notebooks
│   ├── 01_data_loading.ipynb # Step 1 data download and loading notebook
│   ├── 02_data_cleaning.ipynb# Step 2 data cleaning and target creation notebook
│   ├── 03_eda.ipynb          # Step 3 exploratory data analysis notebook
│   ├── 04_preprocessing.ipynb# Step 4 preprocessing, split, and imbalance notebook
│   └── 05_model_training.ipynb# Step 5 model training and hyperparameter tuning notebook
├── src/                      # Reusable Python source code modules
│   ├── __init__.py
│   ├── data_loader.py        # Data download, loading, and basic summary utilities
│   ├── cleaning.py           # Data cleaning pipeline and transformation functions
│   ├── eda.py                # EDA visualization and statistical diagnostics
│   ├── preprocessing.py      # Preprocessing, splitting, and imbalance handling pipeline
│   └── modeling.py           # Model definitions, CV benchmarks, and hyperparameter tuning
├── models/                   # Serialized preprocessors and trained model artifacts
│   ├── preprocessor.joblib   # Fitted ColumnTransformer (StandardScaler + OneHotEncoder)
│   ├── rare_category_rules.joblib # Rare category grouping rules dictionary
│   ├── best_logistic_regression.joblib # Tuned Logistic Regression model
│   ├── best_decision_tree.joblib       # Tuned Decision Tree model (SMOTE pipeline)
│   ├── best_random_forest.joblib       # Tuned Random Forest model
│   └── best_xgboost.joblib             # Tuned XGBoost model (SMOTE pipeline)
├── reports/
│   ├── baseline_cv_results.csv  # 5-fold CV comparison of imbalance strategies
│   ├── tuned_cv_results.csv     # Tuned model performance metrics comparison
│   ├── best_params.json         # Best hyperparameters and score records
│   └── figures/                 # Generated EDA and evaluation charts (20 figures)
├── app/                      # Streamlit web application
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation and setup guide
```

---

## Project Progress

- [x] **Step 1: Project setup and data loading** — Project scaffold, virtual environment setup, dependencies, modular data loader (`src/data_loader.py`), initial summary notebook (`01_data_loading.ipynb`), and git initialization.
- [x] **Step 2: Data cleaning and target creation** — Binary target creation (`<30`), deceased/hospice filtering, single-encounter patient deduplication, removal of uninformative/constant features, missing value imputation, ICD-9 diagnosis code grouping, age conversion (`src/cleaning.py`, `02_data_cleaning.ipynb`), and processed data export (`data/processed/cleaned_data.csv`).
- [x] **Step 3: Exploratory Data Analysis (EDA)** — Comprehensive visual and statistical exploration (`src/eda.py`, `03_eda.ipynb`), evaluating target imbalance, numeric distributions, correlation structures, categorical readmission gradients, age/utilization trends, skewness, and IQR outliers (19 figures saved to `reports/figures/`).
- [x] **Step 4: Preprocessing, split, and imbalance handling** — Leakage-free stratified 80/20 train/test split, rare-category grouping (<1% threshold into `'Other'`), ColumnTransformer fitting (`StandardScaler` + `OneHotEncoder`), class weight and `scale_pos_weight` computation, training-only SMOTE oversampling (`src/preprocessing.py`, `04_preprocessing.ipynb`), and artifact serialization (`preprocessor.joblib`, `rare_category_rules.joblib`, `split_data.joblib`).
- [x] **Step 5: Model training and hyperparameter tuning** — 5-fold Stratified CV comparing class weighting vs. SMOTE pipeline across Logistic Regression, Decision Tree, Random Forest, and XGBoost; `RandomizedSearchCV` (20 iterations) using winning strategies; overfitting gap diagnostics; and artifact serialization (`src/modeling.py`, `05_model_training.ipynb`, `tuned_cv_results.csv`, `best_params.json`).
- [ ] **Step 6: Streamlit Application & Reporting** (Upcoming)

---

## Setup Instructions

### 1. Prerequisites
Ensure you have **Python 3.10+** and **Git** installed on your system.

### 2. Create and Activate Virtual Environment
Open a terminal in the project root directory and run:

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
With the virtual environment activated, install all required packages:
```bash
pip install -r requirements.txt
```

### 4. Run the Data Loading Notebook
Launch Jupyter Notebook to view and run the Step 1 notebook:
```bash
jupyter notebook notebooks/01_data_loading.ipynb
```
Or run the loading script directly from Python:
```bash
python -c "from src.data_loader import download_dataset, load_raw_data, basic_summary; download_dataset(); df = load_raw_data(); basic_summary(df)"
```
