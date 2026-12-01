"""
Final model evaluation, threshold optimization, bootstrap confidence intervals,
and model interpretation module for the Diabetes Risk Prediction project.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sns.set_theme(style="whitegrid", palette="deep")


def _get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


def load_evaluation_assets() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """
    Loads preprocessed train/test splits and the four tuned models.

    Returns:
        Tuple of (X_train_t, X_test_t, y_train, y_test, feature_names, models_dict).
    """
    root = _get_project_root()
    data = joblib.load(root / "data" / "processed" / "split_data.joblib")
    preprocessor = joblib.load(root / "models" / "preprocessor.joblib")

    X_train_t = preprocessor.transform(data["X_train"])
    X_test_t = preprocessor.transform(data["X_test"])
    y_train = np.asarray(data["y_train"])
    y_test = np.asarray(data["y_test"])
    feature_names = list(data["feature_names"])

    models = {
        "Logistic Regression": joblib.load(root / "models" / "best_logistic_regression.joblib"),
        "Decision Tree": joblib.load(root / "models" / "best_decision_tree.joblib"),
        "Random Forest": joblib.load(root / "models" / "best_random_forest.joblib"),
        "XGBoost": joblib.load(root / "models" / "best_xgboost.joblib"),
    }
    return X_train_t, X_test_t, y_train, y_test, feature_names, models


def optimize_f2_thresholds(
    models: Dict[str, Any],
    X_train_t: np.ndarray,
    y_train: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """
    Computes 5-fold stratified out-of-fold probabilities on X_train and selects the
    probability threshold in [0.05, 0.95] (step 0.01) that maximizes F2 score.
    Saves the resulting thresholds to models/thresholds.json.

    Args:
        models: Dictionary mapping model names to fitted estimators.
        X_train_t: Transformed training feature matrix.
        y_train: Training binary target array.

    Returns:
        Dict mapping model names to {'threshold': float, 'oof_f2': float}.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidate_thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    thresholds_out: Dict[str, Dict[str, float]] = {}

    for name, model in models.items():
        oof_probs = cross_val_predict(
            clone(model),
            X_train_t,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]

        best_thresh = 0.50
        best_f2 = -1.0
        for th in candidate_thresholds:
            preds = (oof_probs >= th).astype(int)
            score = fbeta_score(y_train, preds, beta=2, zero_division=0)
            if score > best_f2:
                best_f2 = float(score)
                best_thresh = float(th)

        thresholds_out[name] = {
            "threshold": best_thresh,
            "oof_f2": round(best_f2, 4),
        }
        print(f"  {name:20s}: best threshold = {best_thresh:.2f} (OOF F2 = {best_f2:.4f})")

    out_path = _get_project_root() / "models" / "thresholds.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(thresholds_out, f, indent=2)
    print(f"Saved thresholds to: {out_path.name}")
    return thresholds_out


def evaluate_on_test(
    models: Dict[str, Any],
    X_test_t: np.ndarray,
    y_test: np.ndarray,
    thresholds: Dict[str, Dict[str, float]],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Evaluates all models on the untouched test set at both threshold 0.50 and
    each model's F2-optimized training threshold. Saves reports/final_test_results.csv.

    Returns:
        Tuple of (results_df, test_probs_dict).
    """
    records = []
    test_probs: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        probs = model.predict_proba(X_test_t)[:, 1]
        test_probs[name] = probs

        roc_auc = roc_auc_score(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        opt_th = thresholds[name]["threshold"]

        for label, th in [("Default (0.50)", 0.50), (f"Optimized ({opt_th:.2f})", opt_th)]:
            preds = (probs >= th).astype(int)
            records.append({
                "Model": name,
                "Threshold Type": label,
                "Threshold": th,
                "Accuracy": round(accuracy_score(y_test, preds), 4),
                "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
                "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
                "F1": round(f1_score(y_test, preds, zero_division=0), 4),
                "F2": round(fbeta_score(y_test, preds, beta=2, zero_division=0), 4),
                "ROC-AUC": round(roc_auc, 4),
                "PR-AUC": round(pr_auc, 4),
            })

    results_df = pd.DataFrame(records)
    out_path = _get_project_root() / "reports" / "final_test_results.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)
    print(f"Saved final test results to: {out_path.name}")
    return results_df, test_probs


def plot_roc_curves(
    y_test: np.ndarray,
    test_probs: Dict[str, np.ndarray],
    filename: str = "21_roc_curves.png",
) -> None:
    """Plots ROC curves for all models on the test set."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, probs in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_val:.4f})")

    ax.plot([0, 1], [0, 1], color="#666666", linestyle="--", lw=1.2, label="Random Chance (AUC = 0.5000)")
    ax.set_title("Test Set ROC Curves", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.legend(loc="lower right", frameon=True)

    out_path = _get_project_root() / "reports" / "figures" / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path.name}")


def plot_pr_curves(
    y_test: np.ndarray,
    test_probs: Dict[str, np.ndarray],
    filename: str = "22_pr_curves.png",
) -> None:
    """Plots Precision-Recall curves for all models with positive-rate baseline."""
    fig, ax = plt.subplots(figsize=(8, 6))
    pos_rate = float(np.mean(y_test))

    for name, probs in test_probs.items():
        precision, recall, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax.plot(recall, precision, lw=2, label=f"{name} (PR-AUC = {ap:.4f})")

    ax.axhline(pos_rate, color="#D9534F", linestyle="--", lw=1.5, label=f"Baseline Positive Rate ({pos_rate:.4f})")
    ax.set_title("Test Set Precision-Recall Curves", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.5)
    ax.legend(loc="upper right", frameon=True)

    out_path = _get_project_root() / "reports" / "figures" / filename
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path.name}")


def plot_confusion_matrices(
    y_test: np.ndarray,
    test_probs: Dict[str, np.ndarray],
    thresholds: Dict[str, Dict[str, float]],
    filename: str = "23_confusion_matrices.png",
) -> None:
    """Plots a 2x2 grid of confusion matrices at each model's chosen F2 threshold."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.flatten()

    for ax, (name, probs) in zip(axes, test_probs.items()):
        th = thresholds[name]["threshold"]
        preds = (probs >= th).astype(int)
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"],
        )
        ax.set_title(f"{name} (Threshold = {th:.2f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.suptitle("Test Set Confusion Matrices at F2-Optimized Thresholds", fontsize=13, fontweight="bold", y=1.01)
    out_path = _get_project_root() / "reports" / "figures" / filename
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path.name}")


def bootstrap_roc_auc_ci(
    y_test: np.ndarray,
    test_probs: Dict[str, np.ndarray],
    n_resamples: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Computes 95% bootstrap confidence intervals of test ROC-AUC for the top two models.
    Reports whether the confidence intervals overlap.
    """
    aucs = {name: roc_auc_score(y_test, probs) for name, probs in test_probs.items()}
    top_two = sorted(aucs.items(), key=lambda x: x[1], reverse=True)[:2]

    rng = np.random.RandomState(random_state)
    n = len(y_test)
    rows = []

    for name, point_auc in top_two:
        probs = test_probs[name]
        boot_scores = []
        for _ in range(n_resamples):
            idx = rng.randint(0, n, size=n)
            y_b = y_test[idx]
            if len(np.unique(y_b)) < 2:
                continue
            boot_scores.append(roc_auc_score(y_b, probs[idx]))
        lower = float(np.percentile(boot_scores, 2.5))
        upper = float(np.percentile(boot_scores, 97.5))
        rows.append({
            "Model": name,
            "Test ROC-AUC": round(point_auc, 4),
            "95% CI Lower": round(lower, 4),
            "95% CI Upper": round(upper, 4),
        })

    ci_df = pd.DataFrame(rows)
    overlap = not (ci_df.iloc[0]["95% CI Upper"] < ci_df.iloc[1]["95% CI Lower"] or
                   ci_df.iloc[1]["95% CI Upper"] < ci_df.iloc[0]["95% CI Lower"])
    print("\n=== 95% Bootstrap ROC-AUC Confidence Intervals (Top 2 Models) ===")
    print(ci_df.to_string(index=False))
    print(f"Intervals overlap: {'YES' if overlap else 'NO'}")
    return ci_df


def plot_feature_importance(
    final_model: Any,
    X_test_t: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    filename: str = "24_feature_importance.png",
) -> pd.DataFrame:
    """
    Plots the top 15 feature importances for the final model (native feature_importances_,
    abs(coef_), or permutation importance on a 3000-row test sample as fallback).
    """
    est = final_model.named_steps["model"] if hasattr(final_model, "named_steps") else final_model
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]

    if hasattr(est, "feature_importances_"):
        importances = est.feature_importances_
        method_label = "Native Feature Importance"
    elif hasattr(est, "coef_"):
        importances = np.abs(est.coef_[0])
        method_label = "Absolute Logistic Coefficient (|coef|)"
    else:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_test_t), size=min(3000, len(X_test_t)), replace=False)
        perm = permutation_importance(
            final_model, X_test_t[idx], y_test[idx],
            n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=-1
        )
        importances = perm.importances_mean
        method_label = "Permutation Importance (ROC-AUC, 3000 test rows)"

    fi_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=fi_df, x="Importance", y="Feature", color="#4C72B0", edgecolor="#2B4366", ax=ax)
    ax.set_title(f"Top 15 Feature Importances ({method_label})", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(method_label, fontsize=10)
    ax.set_ylabel("Feature", fontsize=10)

    out_path = _get_project_root() / "reports" / "figures" / filename
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path.name}")
    return fi_df


def plot_shap_summary(
    final_model: Any,
    X_test_t: np.ndarray,
    feature_names: List[str],
    filename: str = "25_shap_summary.png",
) -> bool:
    """
    Attempts to generate a SHAP summary plot on 1000 random test rows.
    Returns True if successful, False if SHAP fails or is unavailable.
    """
    try:
        import shap
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_test_t), size=min(1000, len(X_test_t)), replace=False)
        X_sample = X_test_t[idx]
        clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]

        est = final_model.named_steps["model"] if hasattr(final_model, "named_steps") else final_model
        if hasattr(est, "coef_"):
            explainer = shap.LinearExplainer(est, X_sample)
            shap_values = explainer.shap_values(X_sample)
        else:
            explainer = shap.TreeExplainer(est)
            shap_values = explainer.shap_values(X_sample)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            elif getattr(shap_values, "ndim", 2) == 3:
                shap_values = shap_values[:, :, 1]

        plt.figure(figsize=(10, 7))
        shap.summary_plot(shap_values, X_sample, feature_names=clean_names, max_display=15, show=False)
        out_path = _get_project_root() / "reports" / "figures" / filename
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {out_path.name}")
        return True
    except Exception as exc:
        print(f"SHAP summary plot skipped due to error: {exc}")
        return False
