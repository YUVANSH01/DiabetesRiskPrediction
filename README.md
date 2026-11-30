# Diabetes Risk Prediction

A machine learning group project predicting whether diabetic patients will be readmitted to the hospital within 30 days, utilizing clinical encounter data from the UCI **"Diabetes 130-US Hospitals for Years 1999–2008"** dataset (UCI ID 296). By analyzing inpatient history, laboratory results, medications, and clinical diagnoses across 130 US hospitals, the project aims to develop predictive models to assist healthcare providers in identifying high-risk readmissions and improving patient outcomes.

---

## Folder Structure

```text
diabetes-risk-prediction/
├── data/
│   ├── raw/                  # Original unprocessed data (ignored by git)
│   └── processed/            # Cleaned and transformed datasets (cleaned_data.csv)
├── notebooks/                # Jupyter exploration and analysis notebooks
│   ├── 01_data_loading.ipynb # Step 1 data download and loading notebook
│   ├── 02_data_cleaning.ipynb# Step 2 data cleaning and target creation notebook
│   └── 03_eda.ipynb          # Step 3 exploratory data analysis notebook
├── src/                      # Reusable Python source code modules
│   ├── __init__.py
│   ├── data_loader.py        # Data download, loading, and basic summary utilities
│   ├── cleaning.py           # Data cleaning pipeline and transformation functions
│   └── eda.py                # EDA visualization and statistical diagnostics
├── models/                   # Serialized trained model files and artifacts
├── reports/
│   └── figures/              # Generated high-resolution EDA charts (19 figures)
├── app/                      # Streamlit web application
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation and setup guide
```

---

## Project Progress

- [x] **Step 1: Project setup and data loading** — Project scaffold, virtual environment setup, dependencies, modular data loader (`src/data_loader.py`), initial summary notebook (`01_data_loading.ipynb`), and git initialization.
- [x] **Step 2: Data cleaning and target creation** — Binary target creation (`<30`), deceased/hospice filtering, single-encounter patient deduplication, removal of uninformative/constant features, missing value imputation, ICD-9 diagnosis code grouping, age conversion (`src/cleaning.py`, `02_data_cleaning.ipynb`), and processed data export (`data/processed/cleaned_data.csv`).
- [x] **Step 3: Exploratory Data Analysis (EDA)** — Comprehensive visual and statistical exploration (`src/eda.py`, `03_eda.ipynb`), evaluating target imbalance, numeric distributions, correlation structures, categorical readmission gradients, age/utilization trends, skewness, and IQR outliers.
  - **Generated Figures (`reports/figures/`):**
    - `01_target_distribution.png`: Binary 30-day readmission class counts and percentages
    - `02_numeric_distributions.png`: 3x3 histograms with KDE for clinical numeric features
    - `03_numeric_vs_target.png`: 3x3 boxplots of numeric features stratified by target
    - `04_correlation_heatmap.png`: Pearson correlation matrix across numeric features and target
    - `05_rate_by_race.png`: 30-day readmission rate across racial groups
    - `05_rate_by_gender.png`: Readmission rate by gender
    - `05_rate_by_admission_type_id.png`: Readmission rate by admission type
    - `05_rate_by_discharge_disposition_id.png`: Readmission rate by discharge destination
    - `05_rate_by_admission_source_id.png`: Readmission rate by admission source
    - `05_rate_by_diag_1.png`: Readmission rate across primary ICD-9 diagnosis categories
    - `05_rate_by_A1Cresult.png`: Readmission rate by HbA1c test result
    - `05_rate_by_max_glu_serum.png`: Readmission rate by peak glucose test result
    - `05_rate_by_insulin.png`: Readmission rate by insulin dosage adjustment status
    - `05_rate_by_change.png`: Readmission rate by overall diabetes medication change
    - `05_rate_by_diabetesMed.png`: Readmission rate by diabetes medication prescription
    - `05_rate_by_medical_specialty.png`: Readmission rate across top 10 admitting medical specialties
    - `05_rate_by_payer_code.png`: Readmission rate by health insurance / payment source
    - `06_rate_by_age_group.png`: Readmission rate gradient by age midpoint
    - `07_rate_by_prior_inpatient.png`: Readmission rate across prior inpatient visit tiers (0, 1, 2, 3, 4+)
- [ ] **Step 4: Train/Test Split & Preprocessing Pipeline** (Upcoming)
- [ ] **Step 5: Model Training & Evaluation** (Upcoming)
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
