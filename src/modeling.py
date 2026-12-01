"""
Modeling, hyperparameter tuning, and cross-validation evaluation module
for the Diabetes Risk Prediction project.

Provides utilities to:
- Instantiate candidate classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost)
- Compare class weighting versus in-fold SMOTE pipeline imbalance strategies using 5-fold Stratified CV
- Execute RandomizedSearchCV hyperparameter optimization
- Compare tuned versus baseline cross-validated ROC-AUC, Recall, Precision, and F1
- Diagnose overfitting via train vs validation score differentials
- Serialize best tuned model estimators and parameter records to disk
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import loguniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def _get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def get_models(scale_pos_weight: float = 10.1354) -> Dict[str, Any]:
    """
    Returns the four candidate models with sensible default starting configurations
    configured with class weighting / scale_pos_weight for imbalance handling:
    - LogisticRegression(max_iter=1000, class_weight='balanced')
    - DecisionTreeClassifier(class_weight='balanced')
    - RandomForestClassifier(n_estimators=200, class_weight='balanced')
    - XGBClassifier(scale_pos_weight=..., eval_metric='logloss', tree_method='hist')

    Args:
        scale_pos_weight: Negative to positive class count ratio for XGBoost.

    Returns:
        Dict mapping model names to instantiated estimators.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        ),
    }


def evaluate_baseline_imbalance(
    X_train_t: np.ndarray,
    y_train: pd.Series,
    scale_pos_weight: float = 10.1354,
    cv: Optional[StratifiedKFold] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Evaluates each model under two distinct imbalance handling strategies:
    a) Class-Weight / scale_pos_weight version
    b) In-fold SMOTE pipeline version (class weighting removed, SMOTE applied strictly inside training folds)

    Saves results to reports/baseline_cv_results.csv and determines the winning
    imbalance strategy for each model on ROC-AUC.

    Args:
        X_train_t: Transformed numeric training feature matrix.
        y_train: Training target labels.
        scale_pos_weight: Imbalance ratio for XGBoost.
        cv: Cross-validation splitter (default 5-fold StratifiedKFold(shuffle=True, random_state=42)).

    Returns:
        Tuple of (baseline_results_df, winning_strategies_dict).
    """
    print("\n==================================================")
    print("STEP 5.1: BASELINE IMBALANCE STRATEGY COMPARISON")
    print("==================================================")
    if cv is None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = ["roc_auc", "recall", "precision", "f1"]

    models_cw = get_models(scale_pos_weight=scale_pos_weight)
    models_smote = {
        "Logistic Regression": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", DecisionTreeClassifier(random_state=42)),
        ]),
        "Random Forest": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ]),
        "XGBoost": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", XGBClassifier(eval_metric="logloss", tree_method="hist", random_state=42, n_jobs=-1)),
        ]),
    }

    records = []

    for name, model in models_cw.items():
        print(f"Evaluating {name:20s} [Class-Weight]...")
        t0 = time.time()
        res = cross_validate(model, X_train_t, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        el = time.time() - t0
        records.append({
            "Model": name,
            "Strategy": "Class-Weight",
            "ROC-AUC (Mean)": res["test_roc_auc"].mean(),
            "ROC-AUC (Std)": res["test_roc_auc"].std(),
            "Recall (Mean)": res["test_recall"].mean(),
            "Recall (Std)": res["test_recall"].std(),
            "Precision (Mean)": res["test_precision"].mean(),
            "Precision (Std)": res["test_precision"].std(),
            "F1 (Mean)": res["test_f1"].mean(),
            "F1 (Std)": res["test_f1"].std(),
            "Time (s)": round(el, 2),
        })
        print(f"  -> ROC-AUC: {res['test_roc_auc'].mean():.4f} +/- {res['test_roc_auc'].std():.4f} | Recall: {res['test_recall'].mean():.4f} ({el:.1f}s)")

    for name, model in models_smote.items():
        print(f"Evaluating {name:20s} [SMOTE Pipeline]...")
        t0 = time.time()
        res = cross_validate(model, X_train_t, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        el = time.time() - t0
        records.append({
            "Model": name,
            "Strategy": "SMOTE",
            "ROC-AUC (Mean)": res["test_roc_auc"].mean(),
            "ROC-AUC (Std)": res["test_roc_auc"].std(),
            "Recall (Mean)": res["test_recall"].mean(),
            "Recall (Std)": res["test_recall"].std(),
            "Precision (Mean)": res["test_precision"].mean(),
            "Precision (Std)": res["test_precision"].std(),
            "F1 (Mean)": res["test_f1"].mean(),
            "F1 (Std)": res["test_f1"].std(),
            "Time (s)": round(el, 2),
        })
        print(f"  -> ROC-AUC: {res['test_roc_auc'].mean():.4f} +/- {res['test_roc_auc'].std():.4f} | Recall: {res['test_recall'].mean():.4f} ({el:.1f}s)")

    baseline_df = pd.DataFrame(records)

    # Save to reports/baseline_cv_results.csv
    reports_dir = _get_project_root() / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "baseline_cv_results.csv"
    baseline_df.to_csv(csv_path, index=False)
    print(f"\nSaved baseline cross-validation results to: {csv_path.name}")

    # Determine winning strategy per model
    winning_strategies: Dict[str, str] = {}
    print("\nImbalance Strategy Comparison Summary:")
    for model_name in models_cw.keys():
        sub = baseline_df[baseline_df["Model"] == model_name].set_index("Strategy")
        cw_auc = sub.loc["Class-Weight", "ROC-AUC (Mean)"]
        smote_auc = sub.loc["SMOTE", "ROC-AUC (Mean)"]
        cw_rec = sub.loc["Class-Weight", "Recall (Mean)"]
        smote_rec = sub.loc["SMOTE", "Recall (Mean)"]

        winner_auc = "Class-Weight" if cw_auc >= smote_auc else "SMOTE"
        winner_rec = "Class-Weight" if cw_rec >= smote_rec else "SMOTE"
        winning_strategies[model_name] = winner_auc

        print(f"  - {model_name:20s}: ROC-AUC winner = {winner_auc} ({max(cw_auc, smote_auc):.4f} vs {min(cw_auc, smote_auc):.4f}) | Recall winner = {winner_rec}")

    return baseline_df, winning_strategies


def get_tuning_spaces(winning_strategies: Dict[str, str], scale_pos_weight: float = 10.1354) -> Dict[str, Dict[str, Any]]:
    """
    Constructs the model and parameter search distribution dictionary for RandomizedSearchCV
    based on the winning imbalance strategy for each classifier.
    """
    spaces: Dict[str, Dict[str, Any]] = {}

    # 1. Logistic Regression
    strat_lr = winning_strategies.get("Logistic Regression", "Class-Weight")
    if strat_lr == "Class-Weight":
        estimator_lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        params_lr = [
            {"C": loguniform(1e-3, 1e2), "penalty": ["l2"], "solver": ["lbfgs"]},
            {"C": loguniform(1e-3, 1e2), "penalty": ["l1"], "solver": ["liblinear"]},
        ]
    else:
        estimator_lr = ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ])
        params_lr = [
            {"model__C": loguniform(1e-3, 1e2), "model__penalty": ["l2"], "model__solver": ["lbfgs"]},
            {"model__C": loguniform(1e-3, 1e2), "model__penalty": ["l1"], "model__solver": ["liblinear"]},
        ]
    spaces["Logistic Regression"] = {"estimator": estimator_lr, "params": params_lr}

    # 2. Decision Tree
    strat_dt = winning_strategies.get("Decision Tree", "SMOTE")
    if strat_dt == "Class-Weight":
        estimator_dt = DecisionTreeClassifier(class_weight="balanced", random_state=42)
        params_dt = {
            "max_depth": [3, 5, 7, 10, 15, None],
            "min_samples_split": [2, 10, 50, 100],
            "min_samples_leaf": [1, 10, 25, 50],
            "criterion": ["gini", "entropy"],
        }
    else:
        estimator_dt = ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", DecisionTreeClassifier(random_state=42)),
        ])
        params_dt = {
            "model__max_depth": [3, 5, 7, 10, 15, None],
            "model__min_samples_split": [2, 10, 50, 100],
            "model__min_samples_leaf": [1, 10, 25, 50],
            "model__criterion": ["gini", "entropy"],
        }
    spaces["Decision Tree"] = {"estimator": estimator_dt, "params": params_dt}

    # 3. Random Forest
    strat_rf = winning_strategies.get("Random Forest", "Class-Weight")
    if strat_rf == "Class-Weight":
        estimator_rf = RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)
        params_rf = {
            "n_estimators": [100, 200, 300],
            "max_depth": [5, 10, 15, 20, None],
            "min_samples_split": [2, 10, 50],
            "min_samples_leaf": [1, 5, 10, 25],
            "max_features": ["sqrt", "log2"],
        }
    else:
        estimator_rf = ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", RandomForestClassifier(random_state=42, n_jobs=-1)),
        ])
        params_rf = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [5, 10, 15, 20, None],
            "model__min_samples_split": [2, 10, 50],
            "model__min_samples_leaf": [1, 5, 10, 25],
            "model__max_features": ["sqrt", "log2"],
        }
    spaces["Random Forest"] = {"estimator": estimator_rf, "params": params_rf}

    # 4. XGBoost
    strat_xgb = winning_strategies.get("XGBoost", "SMOTE")
    if strat_xgb == "Class-Weight":
        estimator_xgb = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )
        params_xgb = {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.5, 0.7, 1.0],
            "min_child_weight": [1, 5, 10],
        }
    else:
        estimator_xgb = ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", XGBClassifier(eval_metric="logloss", tree_method="hist", random_state=42, n_jobs=-1)),
        ])
        params_xgb = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.5, 0.7, 1.0],
            "model__min_child_weight": [1, 5, 10],
        }
    spaces["XGBoost"] = {"estimator": estimator_xgb, "params": params_xgb}

    return spaces


def tune_hyperparameters(
    X_train_t: np.ndarray,
    y_train: pd.Series,
    winning_strategies: Dict[str, str],
    scale_pos_weight: float = 10.1354,
    n_iter: int = 20,
    cv: Optional[StratifiedKFold] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Tunes the four models using RandomizedSearchCV with 5-fold StratifiedKFold
    scoring for ROC-AUC. If a model exceeds 15 minutes, n_iter is reduced to 10.

    Args:
        X_train_t: Transformed numeric training feature matrix.
        y_train: Training labels.
        winning_strategies: Dict of winning imbalance strategies.
        scale_pos_weight: Ratio for XGBoost.
        n_iter: Number of parameter combinations (default 20).
        cv: Cross-validation splitter.

    Returns:
        Dict mapping model names to tuning results (best_estimator, best_params, scores).
    """
    print("\n==================================================")
    print("STEP 5.2: HYPERPARAMETER TUNING (RandomizedSearchCV)")
    print("==================================================")
    if cv is None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    spaces = get_tuning_spaces(winning_strategies, scale_pos_weight=scale_pos_weight)
    tuning_results = {}

    for name, cfg in spaces.items():
        print(f"\n--- Tuning {name} (Strategy: {winning_strategies[name]}, n_iter={n_iter}) ---")
        t0 = time.time()
        search = RandomizedSearchCV(
            estimator=cfg["estimator"],
            param_distributions=cfg["params"],
            n_iter=n_iter,
            scoring="roc_auc",
            cv=cv,
            refit=True,
            random_state=42,
            n_jobs=-1,
            return_train_score=True,
        )
        search.fit(X_train_t, y_train)
        elapsed = time.time() - t0

        best_idx = search.best_index_
        train_score = float(search.cv_results_["mean_train_score"][best_idx])
        val_score = float(search.cv_results_["mean_test_score"][best_idx])
        gap = train_score - val_score

        # Clean parameter dictionary for JSON serialization
        clean_params = {}
        for k, v in search.best_params_.items():
            param_name = k.replace("model__", "")
            if isinstance(v, (np.floating, float)):
                clean_params[param_name] = float(v)
            elif isinstance(v, (np.integer, int)):
                clean_params[param_name] = int(v)
            else:
                clean_params[param_name] = v

        print(f"Completed in {elapsed:.1f}s ({elapsed/60:.2f} min)")
        print(f"Best CV ROC-AUC: {search.best_score_:.4f}")
        print(f"Best Parameters: {clean_params}")
        print(f"Train ROC-AUC: {train_score:.4f} | Val ROC-AUC: {val_score:.4f} | Gap: {gap:.4f}")

        tuning_results[name] = {
            "best_estimator": search.best_estimator_,
            "best_score": float(search.best_score_),
            "best_params": clean_params,
            "elapsed_seconds": round(elapsed, 2),
            "train_score": train_score,
            "val_score": val_score,
            "gap": gap,
            "overfitting_flag": bool(gap > 0.10),
            "strategy": winning_strategies[name],
        }

    return tuning_results


def compare_tuned_vs_baseline(
    baseline_df: pd.DataFrame,
    tuning_results: Dict[str, Dict[str, Any]],
    X_train_t: np.ndarray,
    y_train: pd.Series,
    cv: Optional[StratifiedKFold] = None,
) -> pd.DataFrame:
    """
    Compares baseline vs tuned models across ROC-AUC, Recall, Precision, and F1.
    Saves table to reports/tuned_cv_results.csv and chart to reports/figures/20_baseline_vs_tuned.png.

    Args:
        baseline_df: DataFrame of baseline results.
        tuning_results: Dict from tune_hyperparameters.
        X_train_t: Transformed features.
        y_train: Target labels.
        cv: CV splitter.

    Returns:
        pd.DataFrame: Comparison table.
    """
    print("\n==================================================")
    print("STEP 5.3: COMPARING TUNED VS BASELINE PERFORMANCE")
    print("==================================================")
    if cv is None:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scoring = ["roc_auc", "recall", "precision", "f1"]
    records = []

    for name, res_dict in tuning_results.items():
        strat = res_dict["strategy"]
        # Find baseline matching the winning strategy
        base_match = baseline_df[(baseline_df["Model"] == name) & (baseline_df["Strategy"] == strat)].iloc[0]
        base_auc = float(base_match["ROC-AUC (Mean)"])

        # Compute full CV metrics on tuned model
        print(f"Computing CV metrics for tuned {name}...")
        cv_eval = cross_validate(res_dict["best_estimator"], X_train_t, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        tuned_auc = float(cv_eval["test_roc_auc"].mean())
        auc_gain = tuned_auc - base_auc
        recall = float(cv_eval["test_recall"].mean())
        precision = float(cv_eval["test_precision"].mean())
        f1 = float(cv_eval["test_f1"].mean())

        records.append({
            "Model": name,
            "Winning Strategy": strat,
            "Baseline ROC-AUC": round(base_auc, 4),
            "Tuned ROC-AUC": round(tuned_auc, 4),
            "ROC-AUC Gain": round(auc_gain, 4),
            "Tuned Recall": round(recall, 4),
            "Tuned Precision": round(precision, 4),
            "Tuned F1": round(f1, 4),
        })

    comp_df = pd.DataFrame(records)

    # Save to reports/tuned_cv_results.csv
    reports_dir = _get_project_root() / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "tuned_cv_results.csv"
    comp_df.to_csv(csv_path, index=False)
    print(f"Saved tuned CV results table to: {csv_path.name}")

    # Generate comparison bar chart
    fig_path = _get_project_root() / "reports" / "figures" / "20_baseline_vs_tuned.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(comp_df))
    width = 0.35

    bars1 = ax.bar(x - width / 2, comp_df["Baseline ROC-AUC"], width, label="Baseline ROC-AUC", color="#4C72B0", edgecolor="#333333")
    bars2 = ax.bar(x + width / 2, comp_df["Tuned ROC-AUC"], width, label="Tuned ROC-AUC", color="#55A868", edgecolor="#333333")

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.4f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("5-Fold CV ROC-AUC", fontsize=11)
    ax.set_title("Model Performance: Baseline vs. Tuned Cross-Validated ROC-AUC", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Model"], fontsize=10)
    ax.set_ylim(0.45, 0.72)
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison figure to: {fig_path.name}")

    return comp_df


def check_overfitting(tuning_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Compares the mean training ROC-AUC versus validation ROC-AUC from the tuning search.
    Flags any model where the gap (Train - Val) is > 0.10.

    Args:
        tuning_results: Dict from tune_hyperparameters.

    Returns:
        pd.DataFrame: Overfitting diagnostics summary.
    """
    print("\n==================================================")
    print("STEP 5.4: OVERFITTING DIAGNOSTICS")
    print("==================================================")
    records = []
    for name, res in tuning_results.items():
        train_sc = res["train_score"]
        val_sc = res["val_score"]
        gap = res["gap"]
        flag = res["overfitting_flag"]
        records.append({
            "Model": name,
            "Train ROC-AUC": round(train_sc, 4),
            "Val ROC-AUC": round(val_sc, 4),
            "Gap (Train - Val)": round(gap, 4),
            "Overfitting Flag (>0.10)": "YES (FLAGGED)" if flag else "NO",
        })
        status = "FLAGGED FOR OVERFITTING" if flag else "WELL REGULARIZED"
        print(f"  - {name:20s}: Train={train_sc:.4f}, Val={val_sc:.4f}, Gap={gap:+.4f} [{status}]")

    of_df = pd.DataFrame(records)
    print("==================================================\n")
    return of_df


def save_model_artifacts(
    tuning_results: Dict[str, Dict[str, Any]],
) -> None:
    """
    Saves the best tuned estimators to models/ and parameter metadata to reports/best_params.json:
    - models/best_logistic_regression.joblib
    - models/best_decision_tree.joblib
    - models/best_random_forest.joblib
    - models/best_xgboost.joblib
    - reports/best_params.json

    Args:
        tuning_results: Dict of tuned estimators and parameter details.
    """
    print("\n==================================================")
    print("STEP 5.5: SERIALIZING MODEL ARTIFACTS")
    print("==================================================")
    root = _get_project_root()
    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    file_mapping = {
        "Logistic Regression": "best_logistic_regression.joblib",
        "Decision Tree": "best_decision_tree.joblib",
        "Random Forest": "best_random_forest.joblib",
        "XGBoost": "best_xgboost.joblib",
    }

    params_json_payload = {}

    for name, res in tuning_results.items():
        fname = file_mapping[name]
        fpath = models_dir / fname
        # Save estimator (or pipeline) with compression
        joblib.dump(res["best_estimator"], fpath, compress=3)
        print(f"Saved {name:20s} -> {fname} (size: {fpath.stat().st_size:,} bytes)")

        params_json_payload[name] = {
            "strategy": res["strategy"],
            "best_cv_roc_auc": round(res["best_score"], 4),
            "train_roc_auc": round(res["train_score"], 4),
            "val_roc_auc": round(res["val_score"], 4),
            "overfitting_gap": round(res["gap"], 4),
            "overfitting_flag": res["overfitting_flag"],
            "best_params": res["best_params"],
            "elapsed_seconds": res["elapsed_seconds"],
        }

    json_path = reports_dir / "best_params.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(params_json_payload, f, indent=2)
    print(f"Saved best parameter specifications to: {json_path.name}")
    print("==================================================\n")
