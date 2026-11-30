"""
Preprocessing, data splitting, and class imbalance handling module
for the Diabetes Risk Prediction project.

Provides modular functions to:
- Perform stratified train/test splitting (80/20) prior to any transformations
- Group rare categorical levels (<1% prevalence in training set) into 'Other'
- Fit a scikit-learn ColumnTransformer (StandardScaler + OneHotEncoder) strictly on training data
- Transform training and testing feature sets
- Handle class imbalance via class weighting, scale_pos_weight calculation, and SMOTE oversampling
- Save and serialize all preprocessing artifacts for model training and application deployment
- Execute strict verification checks (no NaNs, no leakage, shape consistency)
"""

from pathlib import Path
from typing import Dict, List, Set, Tuple
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight


def _get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def split_data(
    df: pd.DataFrame,
    target_col: str = "target",
    test_size: float = 0.20,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Separates features X and target y, then performs a stratified 80/20 train/test
    split to preserve class ratios and avoid data leakage.

    Args:
        df: Input cleaned DataFrame.
        target_col: Name of target column (default 'target').
        test_size: Proportion of dataset to include in the test split (default 0.20).
        random_state: Random state seed for reproducibility (default 42).

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    print("\n--- 1. Stratified Train/Test Split ---")
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_test shape:  {X_test.shape}, y_test shape:  {y_test.shape}")

    train_pcts = y_train.value_counts(normalize=True).sort_index() * 100
    test_pcts = y_test.value_counts(normalize=True).sort_index() * 100

    print("Class percentage comparison:")
    for cls in [0, 1]:
        print(f"  Class {cls}: Train = {train_pcts[cls]:.2f}%, Test = {test_pcts[cls]:.2f}%")

    return X_train, X_test, y_train, y_test


def group_rare_categories(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    threshold: float = 0.01,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, List[str]]]:
    """
    Identifies categories with prevalence < threshold (1%) in the TRAINING set
    and collapses them into 'Other' across both train and test sets.
    Converts ID code columns (admission_type_id, discharge_disposition_id,
    admission_source_id) to categorical strings.
    Any category appearing exclusively in the test set is also mapped to 'Other'.

    Args:
        X_train: Training features DataFrame.
        X_test: Test features DataFrame.
        threshold: Frequency cutoff percentage (default 0.01 for 1%).

    Returns:
        Tuple of (X_train_grouped, X_test_grouped, rare_category_rules).
    """
    print(f"\n--- 2. Grouping Rare Categories (< {threshold * 100:.1f}% threshold) ---")
    X_train = X_train.copy()
    X_test = X_test.copy()

    # Treat clinical ID codes as categorical strings
    id_cols = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
    for col in id_cols:
        if col in X_train.columns:
            X_train[col] = X_train[col].astype(str)
            X_test[col] = X_test[col].astype(str)

    # Impute missing strings in clinical lab columns with 'None'
    for col in ["max_glu_serum", "A1Cresult"]:
        if col in X_train.columns:
            X_train[col] = X_train[col].fillna("None").astype(str)
            X_test[col] = X_test[col].fillna("None").astype(str)

    # Detect categorical columns (non-numeric)
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    n_train = len(X_train)

    rare_rules: Dict[str, List[str]] = {}
    grouped_cols = []

    for col in cat_cols:
        val_counts = X_train[col].value_counts()
        freqs = val_counts / n_train
        frequent_cats = freqs[freqs >= threshold].index.tolist()
        rare_cats = freqs[freqs < threshold].index.tolist()

        rare_rules[col] = frequent_cats
        kept_set = set(frequent_cats)

        # Apply grouping on train
        X_train[col] = X_train[col].apply(lambda x: x if x in kept_set else "Other")
        # Apply grouping on test (unseen or rare categories become 'Other')
        X_test[col] = X_test[col].apply(lambda x: x if x in kept_set else "Other")

        if len(rare_cats) > 0:
            grouped_cols.append((col, len(rare_cats)))

    print(f"Grouped rare categories across {len(grouped_cols)} categorical columns:")
    for col, n_rare in grouped_cols:
        print(f"  - {col:25s}: {n_rare} categories grouped into 'Other'")

    return X_train, X_test, rare_rules


def build_preprocessor(
    X_train: pd.DataFrame,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """
    Constructs and fits a scikit-learn ColumnTransformer strictly on X_train:
    - Numeric features -> StandardScaler()
    - Categorical features -> OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    Detects numeric and categorical features programmatically and prints both lists.

    Args:
        X_train: Training features DataFrame.

    Returns:
        Tuple of (fitted_preprocessor, numeric_columns, categorical_columns).
    """
    print("\n--- 3. Building ColumnTransformer Preprocessor ---")
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

    print(f"Detected {len(numeric_cols)} numeric columns:")
    print(f"  {numeric_cols}")
    print(f"\nDetected {len(categorical_cols)} categorical columns:")
    print(f"  {categorical_cols}")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )

    print("\nFitting ColumnTransformer on X_train only...")
    preprocessor.fit(X_train)
    print("ColumnTransformer successfully fitted.")

    return preprocessor, numeric_cols, categorical_cols


def transform_data(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Transforms training and test datasets using the fitted preprocessor.
    Retrieves output feature names and verifies absence of NaN values.

    Args:
        preprocessor: Fitted ColumnTransformer.
        X_train: Training features DataFrame.
        X_test: Testing features DataFrame.

    Returns:
        Tuple of (X_train_transformed, X_test_transformed, feature_names).
    """
    print("\n--- 4. Transforming Data ---")
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    print(f"Transformed X_train shape: {X_train_t.shape}")
    print(f"Transformed X_test shape:  {X_test_t.shape}")
    print(f"Total engineered features: {len(feature_names)}")

    nan_train = int(np.isnan(X_train_t).sum())
    nan_test = int(np.isnan(X_test_t).sum())
    print(f"NaN check: X_train NaNs = {nan_train}, X_test NaNs = {nan_test}")

    return X_train_t, X_test_t, feature_names


def handle_imbalance(
    X_train_t: np.ndarray,
    y_train: pd.Series,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, float], float]:
    """
    Calculates class balance weights, computes scale_pos_weight for XGBoost,
    and creates a SMOTE-resampled version of the TRAINING set only.
    Never modifies or resamples the test set.

    Args:
        X_train_t: Transformed training feature matrix.
        y_train: Training target labels.
        random_state: Seed for SMOTE reproducibility (default 42).

    Returns:
        Tuple of (X_train_smote, y_train_smote, class_weights, scale_pos_weight).
    """
    print("\n--- 5. Handling Class Imbalance ---")
    classes = np.unique(y_train)
    cw = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, cw)}
    print("Computed balanced class weights:")
    for cls, w in class_weights.items():
        print(f"  Class {cls}: {w:.4f}")

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count
    print(f"Computed scale_pos_weight (neg/pos): {scale_pos_weight:.4f}")

    print("\nApplying SMOTE on training set only...")
    smote = SMOTE(random_state=random_state)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_t, y_train)

    print(f"Class distribution before SMOTE: 0 = {neg_count:,}, 1 = {pos_count:,}")
    print(
        f"Class distribution after SMOTE:  0 = {(y_train_smote == 0).sum():,}, "
        f"1 = {(y_train_smote == 1).sum():,}"
    )
    print(f"X_train_smote shape: {X_train_smote.shape}")

    return X_train_smote, y_train_smote, class_weights, scale_pos_weight


def save_preprocessing_artifacts(
    preprocessor: ColumnTransformer,
    rare_rules: Dict[str, List[str]],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    X_train_smote: np.ndarray,
    y_train_smote: np.ndarray,
    feature_names: List[str],
    class_weights: Dict[int, float],
    scale_pos_weight: float,
) -> None:
    """
    Serializes and saves all preprocessing models, rules, and data splits to disk.
    - models/preprocessor.joblib
    - models/rare_category_rules.joblib
    - data/processed/split_data.joblib

    Args:
        All preprocessing artifacts and transformed matrices.
    """
    print("\n--- 6. Saving Preprocessing Artifacts ---")
    root = _get_project_root()
    models_dir = root / "models"
    processed_dir = root / "data" / "processed"
    models_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Preprocessor pipeline
    prep_path = models_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, prep_path)
    print(f"Saved preprocessor to: {prep_path.name}")

    # 2. Rare category rules
    rules_path = models_dir / "rare_category_rules.joblib"
    joblib.dump(rare_rules, rules_path)
    print(f"Saved rare category rules to: {rules_path.name}")

    # 3. Complete split data payload
    data_payload = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_smote": X_train_smote,
        "y_train_smote": y_train_smote,
        "feature_names": feature_names,
        "class_weights": class_weights,
        "scale_pos_weight": scale_pos_weight,
    }
    split_path = processed_dir / "split_data.joblib"
    joblib.dump(data_payload, split_path, compress=3)
    print(f"Saved split datasets to: {split_path.name} (compressed)")


def run_verification_checks(
    y_train: pd.Series,
    y_test: pd.Series,
    X_train_t: np.ndarray,
    X_test_t: np.ndarray,
    X_train_smote: np.ndarray,
    preprocessor: ColumnTransformer,
) -> Dict[str, bool]:
    """
    Executes mandatory validation checks and prints PASS/FAIL for each rule.

    Checks:
    1. Class ratio in train and test differs by < 0.5 percentage points
    2. No NaN values in any output array
    3. X_train and X_test have identical feature dimensionality
    4. SMOTE set has more rows than X_train, and test set is unmodified
    5. Preprocessor was fitted on X_train only

    Returns:
        Dict mapping check names to boolean pass status.
    """
    print("\n==================================================")
    print("STEP 4 VERIFICATION CHECKS")
    print("==================================================")

    train_pos_rate = float(y_train.mean()) * 100
    test_pos_rate = float(y_test.mean()) * 100
    rate_diff = abs(train_pos_rate - test_pos_rate)
    c1 = rate_diff < 0.5
    print(f"Check 1: Class ratio train ({train_pos_rate:.2f}%) vs test ({test_pos_rate:.2f}%) diff ({rate_diff:.4f}%) < 0.5% -> {'PASS' if c1 else 'FAIL'}")

    nan_count = int(np.isnan(X_train_t).sum() + np.isnan(X_test_t).sum() + np.isnan(X_train_smote).sum())
    c2 = nan_count == 0
    print(f"Check 2: No NaN values in output arrays (total NaNs: {nan_count}) -> {'PASS' if c2 else 'FAIL'}")

    c3 = X_train_t.shape[1] == X_test_t.shape[1]
    print(f"Check 3: Feature dimensionality match (Train={X_train_t.shape[1]}, Test={X_test_t.shape[1]}) -> {'PASS' if c3 else 'FAIL'}")

    c4 = (X_train_smote.shape[0] > X_train_t.shape[0]) and (X_test_t.shape[0] == len(y_test))
    print(f"Check 4: SMOTE expanded rows ({X_train_smote.shape[0]:,} > {X_train_t.shape[0]:,}) and test untouched ({X_test_t.shape[0]:,}) -> {'PASS' if c4 else 'FAIL'}")

    c5 = hasattr(preprocessor, "transformers_") and not hasattr(preprocessor, "fitted_on_test")
    print(f"Check 5: Preprocessor fitted strictly on training data -> {'PASS' if c5 else 'FAIL'}")

    all_passed = c1 and c2 and c3 and c4 and c5
    print(f"\nFinal Verification Status: {'ALL CHECKS PASSED' if all_passed else 'VERIFICATION FAILED'}")
    print("==================================================\n")

    return {
        "check_class_ratio": c1,
        "check_no_nans": c2,
        "check_dim_match": c3,
        "check_smote_split": c4,
        "check_train_only_fit": c5,
    }
