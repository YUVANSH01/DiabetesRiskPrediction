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
│   └── 02_data_cleaning.ipynb# Step 2 data cleaning and target creation notebook
├── src/                      # Reusable Python source code modules
│   ├── __init__.py
│   ├── data_loader.py        # Data download, loading, and basic summary utilities
│   └── cleaning.py           # Data cleaning pipeline and transformation functions
├── models/                   # Serialized trained model files and artifacts
├── reports/
│   └── figures/              # Generated visualizations and charts
├── app/                      # Streamlit web application
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation and setup guide
```

---

## Project Progress

- [x] **Step 1: Project setup and data loading** — Project scaffold, virtual environment setup, dependencies, modular data loader (`src/data_loader.py`), initial summary notebook (`01_data_loading.ipynb`), and git initialization.
- [x] **Step 2: Data cleaning and target creation** — Binary target creation (`<30`), deceased/hospice filtering, single-encounter patient deduplication, removal of uninformative/constant features, missing value imputation, ICD-9 diagnosis code grouping, age conversion (`src/cleaning.py`, `02_data_cleaning.ipynb`), and processed data export (`data/processed/cleaned_data.csv`).
- [ ] **Step 3: Exploratory Data Analysis (EDA) & Feature Engineering** (Upcoming)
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
