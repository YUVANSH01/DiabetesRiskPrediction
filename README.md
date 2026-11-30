# Diabetes Risk Prediction

A machine learning group project predicting whether diabetic patients will be readmitted to the hospital within 30 days, utilizing clinical encounter data from the UCI **"Diabetes 130-US Hospitals for Years 1999–2008"** dataset (UCI ID 296). By analyzing inpatient history, laboratory results, medications, and clinical diagnoses across 130 US hospitals, the project aims to develop predictive models to assist healthcare providers in identifying high-risk readmissions and improving patient outcomes.

---

## Folder Structure

```text
diabetes-risk-prediction/
├── data/
│   ├── raw/                  # Original unprocessed data (ignored by git)
│   └── processed/            # Cleaned and transformed datasets
├── notebooks/                # Jupyter exploration and analysis notebooks
│   └── 01_data_loading.ipynb # Step 1 data download and loading notebook
├── src/                      # Reusable Python source code modules
│   ├── __init__.py
│   └── data_loader.py        # Data download, loading, and basic summary utilities
├── models/                   # Serialized trained model files and artifacts
├── reports/
│   └── figures/              # Generated visualizations and charts
├── app/                      # Streamlit web application
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation and setup guide
```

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
