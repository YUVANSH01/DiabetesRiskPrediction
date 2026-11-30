"""
Data loader module for the Diabetes Risk Prediction project.

Provides utilities to download the UCI Diabetes 130-US Hospitals (1999-2008) dataset,
load the raw CSV into a pandas DataFrame treating '?' as missing values,
and display a concise basic summary of the dataset.
"""

from pathlib import Path
import sys
import pandas as pd


def _get_project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parent.parent


def download_dataset() -> Path:
    """
    Downloads the UCI Diabetes 130-US Hospitals dataset (UCI id 296) using the ucimlrepo package,
    and saves it as data/raw/diabetic_data.csv.

    Skips the download if the file already exists. If the download fails,
    prints clear instructions for downloading diabetic_data.csv manually from
    the UCI repository and placing it in data/raw/.

    Returns:
        Path: Path to the downloaded or existing diabetic_data.csv file.
    """
    project_root = _get_project_root()
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_csv = raw_dir / "diabetic_data.csv"

    if target_csv.exists() and target_csv.stat().st_size > 0:
        print(f"Dataset already exists at: {target_csv}. Skipping download.")
        return target_csv

    print("Downloading UCI Diabetes 130-US Hospitals dataset (id: 296) via ucimlrepo...")
    try:
        from ucimlrepo import fetch_ucirepo  # type: ignore

        dataset = fetch_ucirepo(id=296)

        # Check for original DataFrame or combine features and targets
        if hasattr(dataset.data, "original") and dataset.data.original is not None:
            df = dataset.data.original
        else:
            features = dataset.data.features
            targets = dataset.data.targets
            if targets is not None:
                df = pd.concat([features, targets], axis=1)
            else:
                df = features

        df.to_csv(target_csv, index=False)
        print(f"Dataset successfully downloaded and saved to: {target_csv}")
        return target_csv

    except Exception as exc:
        print("\n" + "=" * 70)
        print("ERROR: Automatic download via ucimlrepo failed!")
        print(f"Details: {exc}")
        print("-" * 70)
        print("MANUAL DOWNLOAD INSTRUCTIONS:")
        print("1. Visit the UCI Machine Learning Repository:")
        print("   https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008")
        print("2. Download the dataset archive ('dataset_diabetes.zip').")
        print("3. Extract the zip archive and locate 'diabetic_data.csv'.")
        print(f"4. Place 'diabetic_data.csv' directly into:")
        print(f"   {raw_dir.resolve()}")
        print("=" * 70 + "\n")
        raise RuntimeError("Failed to download dataset. Please follow manual download instructions.") from exc


def load_raw_data(filepath: str | Path | None = None) -> pd.DataFrame:
    """
    Reads data/raw/diabetic_data.csv into a pandas DataFrame and returns it.
    Treats the '?' character as a missing value (NaN) while reading.

    Args:
        filepath: Optional path to diabetic_data.csv. If None, uses default project path.

    Returns:
        pd.DataFrame: Loaded dataset with missing values parsed as NaN.
    """
    if filepath is None:
        target_csv = _get_project_root() / "data" / "raw" / "diabetic_data.csv"
    else:
        target_csv = Path(filepath)

    if not target_csv.exists():
        raise FileNotFoundError(
            f"Raw data file not found at: {target_csv.resolve()}.\n"
            "Please run download_dataset() first or manually place diabetic_data.csv in data/raw/."
        )

    print(f"Loading raw data from: {target_csv} (treating '?' as NaN)...")
    df = pd.read_csv(target_csv, na_values="?", low_memory=False)
    print(f"Successfully loaded {len(df):,} rows and {len(df.columns)} columns.")
    return df


def basic_summary(df: pd.DataFrame) -> None:
    """
    Prints the shape, column names with data types, the number of missing values
    per column (only columns with missing values, sorted high to low),
    the number of duplicate rows, and the value counts of the 'readmitted' column.

    Args:
        df: Pandas DataFrame containing the diabetic patient data.
    """
    print("\n" + "=" * 50)
    print("DATASET BASIC SUMMARY")
    print("=" * 50)

    # 1. Shape
    print(f"\n1. Shape: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # 2. Column names with data types
    print("\n2. Columns and Data Types:")
    for col, dtype in df.dtypes.items():
        print(f"   - {col}: {dtype}")

    # 3. Missing values per column (only columns with missing values, sorted high to low)
    print("\n3. Missing Values per Column (sorted high to low):")
    missing_series = df.isna().sum()
    missing_cols = missing_series[missing_series > 0].sort_values(ascending=False)
    if missing_cols.empty:
        print("   No missing values found.")
    else:
        for col, count in missing_cols.items():
            pct = (count / len(df)) * 100
            print(f"   - {col}: {count:,} ({pct:.2f}%)")

    # 4. Number of duplicate rows
    num_duplicates = df.duplicated().sum()
    print(f"\n4. Duplicate Rows: {num_duplicates:,}")

    # 5. Value counts of the 'readmitted' column
    print("\n5. Value Counts of 'readmitted' column:")
    if "readmitted" in df.columns:
        counts = df["readmitted"].value_counts(dropna=False)
        for val, count in counts.items():
            pct = (count / len(df)) * 100
            print(f"   - {val}: {count:,} ({pct:.2f}%)")
    else:
        print("   'readmitted' column not found in DataFrame.")
    print("=" * 50 + "\n")
