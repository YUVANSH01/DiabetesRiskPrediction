"""
Data cleaning and preprocessing module for the Diabetes Risk Prediction project.

Provides modular functions and a complete pipeline to clean the raw diabetic
patient encounter data, generate the binary target variable, handle missing
values, filter invalid or duplicate encounters, and transform clinical codes.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a binary target column 'target':
    1 if readmitted == '<30' (readmitted within 30 days),
    else 0 (for both 'NO' and '>30').

    Drops the original 'readmitted' column and prints the class distribution.

    Args:
        df: Input DataFrame containing the 'readmitted' column.

    Returns:
        pd.DataFrame: DataFrame with the 'target' column and 'readmitted' removed.
    """
    df = df.copy()
    if "readmitted" not in df.columns:
        raise KeyError("Column 'readmitted' not found in DataFrame.")

    print("\n--- 1. Creating Target Column ---")
    df["target"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])

    counts = df["target"].value_counts(dropna=False).sort_index()
    percentages = df["target"].value_counts(normalize=True, dropna=False).sort_index() * 100

    print("Class distribution of 'target':")
    for cls in counts.index:
        label = "Readmitted <30 days (Positive)" if cls == 1 else "Not readmitted <30 days (Negative)"
        print(f"  Class {cls} ({label}): {counts[cls]:,} rows ({percentages[cls]:.2f}%)")

    return df


def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops rows where:
    - gender is 'Unknown/Invalid'
    - discharge_disposition_id is in [11, 13, 14, 19, 20, 21] (deceased or hospice patients)

    Prints the number of rows removed by each rule.

    Args:
        df: Input DataFrame.

    Returns:
        pd.DataFrame: Cleaned DataFrame with invalid encounters removed.
    """
    df = df.copy()
    initial_rows = len(df)
    print("\n--- 2. Removing Invalid Rows ---")

    # Rule 1: Unknown/Invalid gender
    gender_invalid_mask = df["gender"] == "Unknown/Invalid"
    rows_gender_removed = int(gender_invalid_mask.sum())
    df = df[~gender_invalid_mask]
    print(f"Rule 1 (gender == 'Unknown/Invalid'): removed {rows_gender_removed:,} rows")

    # Rule 2: Deceased or hospice discharge disposition IDs
    # 11: Expired
    # 13: Hospice / home
    # 14: Hospice / medical facility
    # 19: Expired at home (hospice)
    # 20: Expired in a medical facility (hospice)
    # 21: Expired, place unknown
    deceased_hospice_ids = [11, 13, 14, 19, 20, 21]
    discharge_invalid_mask = df["discharge_disposition_id"].isin(deceased_hospice_ids)
    rows_discharge_removed = int(discharge_invalid_mask.sum())
    df = df[~discharge_invalid_mask]
    print(f"Rule 2 (deceased/hospice discharge IDs {deceased_hospice_ids}): removed {rows_discharge_removed:,} rows")

    total_removed = initial_rows - len(df)
    print(f"Total invalid rows removed: {total_removed:,} (Remaining rows: {len(df):,})")

    return df


def keep_first_encounter_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sorts by encounter_id, then keeps only the first encounter for each patient_nbr
    to eliminate duplicate patient records and prevent data leakage across splits.

    Prints rows before and after deduplication.

    Args:
        df: Input DataFrame containing 'encounter_id' and 'patient_nbr'.

    Returns:
        pd.DataFrame: DataFrame containing only the initial encounter per patient.
    """
    df = df.copy()
    rows_before = len(df)
    print("\n--- 3. Keeping First Encounter Per Patient ---")

    if "encounter_id" not in df.columns or "patient_nbr" not in df.columns:
        raise KeyError("'encounter_id' and 'patient_nbr' columns are required for deduplication.")

    df = df.sort_values("encounter_id").drop_duplicates(subset=["patient_nbr"], keep="first")
    rows_after = len(df)
    dropped = rows_before - rows_after

    print(f"Rows before deduplication: {rows_before:,}")
    print(f"Rows after deduplication:  {rows_after:,}")
    print(f"Dropped {dropped:,} repeat encounters (Unique patients retained: {rows_after:,})")

    return df


def drop_useless_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops:
    - 'encounter_id' and 'patient_nbr' (identifiers)
    - 'weight' (~97% missing values)
    - Any columns with only one unique value (detected programmatically, e.g. examide, citoglipton)

    Prints the dropped columns.

    Args:
        df: Input DataFrame.

    Returns:
        pd.DataFrame: DataFrame without uninformative columns.
    """
    df = df.copy()
    print("\n--- 4. Dropping Useless Columns ---")

    cols_to_drop = []

    # Specific requested columns
    for col in ["encounter_id", "patient_nbr", "weight"]:
        if col in df.columns:
            cols_to_drop.append(col)

    # Programmatic detection of single-value columns (zero variance)
    single_val_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    for c in single_val_cols:
        if c not in cols_to_drop:
            cols_to_drop.append(c)

    df = df.drop(columns=cols_to_drop)

    print(f"Dropped {len(cols_to_drop)} columns:")
    for col in cols_to_drop:
        reason = "identifier" if col in ["encounter_id", "patient_nbr"] else (
            "~97% missing" if col == "weight" else "constant (single unique value)"
        )
        print(f"  - {col}: {reason}")

    print(f"Remaining columns count: {len(df.columns)}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handles missing values by:
    - Filling 'payer_code' missing values with 'Unknown'
    - Filling 'medical_specialty' missing values with 'Unknown'
    - Filling 'race' missing values with 'Unknown'
    - Checking and printing missing value counts for all remaining columns
      (diagnosis columns diag_1, diag_2, diag_3 are handled in group_diagnosis_codes).

    Args:
        df: Input DataFrame.

    Returns:
        pd.DataFrame: DataFrame with specified categorical missing values imputed.
    """
    df = df.copy()
    print("\n--- 5. Handling Missing Values ---")

    for col in ["payer_code", "medical_specialty", "race"]:
        if col in df.columns:
            num_missing = int(df[col].isna().sum())
            df[col] = df[col].fillna("Unknown")
            print(f"Imputed '{col}': filled {num_missing:,} missing values with 'Unknown'")

    # Check remaining columns for missing values
    missing_series = df.isna().sum()
    remaining_missing = missing_series[missing_series > 0].sort_values(ascending=False)

    print("\nRemaining columns with missing values:")
    if remaining_missing.empty:
        print("  None. All missing values resolved.")
    else:
        for col, count in remaining_missing.items():
            pct = (count / len(df)) * 100
            note = " (handled in step 6)" if col in ["diag_1", "diag_2", "diag_3"] else ""
            print(f"  - {col}: {count:,} ({pct:.2f}%){note}")

    return df


def _map_icd9_code(code) -> str:
    """
    Maps an individual ICD-9 code string to a broad clinical category:
    - Circulatory: 390-459, 785
    - Respiratory: 460-519, 786
    - Digestive: 520-579, 787
    - Diabetes: 250.xx
    - Injury: 800-999
    - Musculoskeletal: 710-739
    - Genitourinary: 580-629, 788
    - Neoplasms: 140-239
    - Other: everything else (including 'V' or 'E' codes)
    - Missing/NaN: 'Unknown'
    """
    if pd.isna(code):
        return "Unknown"

    code_str = str(code).strip()
    if not code_str or code_str in ["?", "nan", "None"]:
        return "Unknown"

    # V-codes and E-codes go to Other
    if code_str.startswith(("V", "E", "v", "e")):
        return "Other"

    # Diabetes codes start with 250
    if code_str.startswith("250"):
        return "Diabetes"

    try:
        val_int = int(float(code_str))
        if (390 <= val_int <= 459) or val_int == 785:
            return "Circulatory"
        elif (460 <= val_int <= 519) or val_int == 786:
            return "Respiratory"
        elif (520 <= val_int <= 579) or val_int == 787:
            return "Digestive"
        elif 800 <= val_int <= 999:
            return "Injury"
        elif 710 <= val_int <= 739:
            return "Musculoskeletal"
        elif (580 <= val_int <= 629) or val_int == 788:
            return "Genitourinary"
        elif 140 <= val_int <= 239:
            return "Neoplasms"
        else:
            return "Other"
    except (ValueError, TypeError):
        return "Other"


def group_diagnosis_codes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts diag_1, diag_2, diag_3 into broad categories using ICD-9 ranges:
    - Circulatory (390-459, 785)
    - Respiratory (460-519, 786)
    - Digestive (520-579, 787)
    - Diabetes (250.xx)
    - Injury (800-999)
    - Musculoskeletal (710-739)
    - Genitourinary (580-629, 788)
    - Neoplasms (140-239)
    - Other (everything else, including codes starting with 'V' or 'E')
    - Unknown (missing values)

    Overwrites diag_1, diag_2, diag_3 with the category names.

    Args:
        df: Input DataFrame containing diagnosis columns.

    Returns:
        pd.DataFrame: DataFrame with grouped diagnosis categories.
    """
    df = df.copy()
    print("\n--- 6. Grouping Diagnosis Codes (ICD-9 Ranges) ---")

    for col in ["diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            df[col] = df[col].apply(_map_icd9_code)
            top_cats = df[col].value_counts().to_dict()
            print(f"Grouped '{col}' into {df[col].nunique()} categories (top: {list(top_cats.keys())[:3]})")

    return df


def convert_age(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts categorical age brackets such as '[0-10)', '[10-20)' into their
    numeric midpoint (5, 15, 25, ...) and keeps 'age' as a numeric column.

    Args:
        df: Input DataFrame containing 'age'.

    Returns:
        pd.DataFrame: DataFrame with numeric 'age'.
    """
    df = df.copy()
    print("\n--- 7. Converting Age Brackets to Numeric Midpoints ---")

    age_mapping = {
        "[0-10)": 5,
        "[10-20)": 15,
        "[20-30)": 25,
        "[30-40)": 35,
        "[40-50)": 45,
        "[50-60)": 55,
        "[60-70)": 65,
        "[70-80)": 75,
        "[80-90)": 85,
        "[90-100)": 95,
    }

    if "age" in df.columns:
        unmapped = df["age"][~df["age"].isin(age_mapping.keys())].unique()
        if len(unmapped) > 0:
            print(f"Warning: Unexpected age categories found: {unmapped}")
        df["age"] = df["age"].map(age_mapping).astype(int)
        print(f"Converted 'age' to integer midpoints. Summary: min={df['age'].min()}, median={df['age'].median()}, max={df['age'].max()}")

    return df


def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes the complete data cleaning pipeline in order:
    1. create_target(df)
    2. remove_invalid_rows(df)
    3. keep_first_encounter_per_patient(df)
    4. drop_useless_columns(df)
    5. handle_missing_values(df)
    6. group_diagnosis_codes(df)
    7. convert_age(df)

    Args:
        df: Raw pandas DataFrame.

    Returns:
        pd.DataFrame: Cleaned DataFrame ready for processed data storage.
    """
    print("==================================================")
    print("STARTING DATA CLEANING PIPELINE")
    print(f"Initial shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print("==================================================")

    df_cleaned = df.copy()
    df_cleaned = create_target(df_cleaned)
    df_cleaned = remove_invalid_rows(df_cleaned)
    df_cleaned = keep_first_encounter_per_patient(df_cleaned)
    df_cleaned = drop_useless_columns(df_cleaned)
    df_cleaned = handle_missing_values(df_cleaned)
    df_cleaned = group_diagnosis_codes(df_cleaned)
    df_cleaned = convert_age(df_cleaned)

    print("\n==================================================")
    print("DATA CLEANING PIPELINE COMPLETED")
    print(f"Final shape: {df_cleaned.shape[0]:,} rows, {df_cleaned.shape[1]} columns")
    print("==================================================")
    return df_cleaned
