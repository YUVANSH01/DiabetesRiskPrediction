"""
End-to-end pipeline runner for Steps 1 to 6 using src/ modules.
Run this script to regenerate processed data, preprocessing artifacts,
trained models, and evaluation reports from raw data.
"""

from pathlib import Path
import joblib
import pandas as pd

from src.data_loader import download_dataset, load_raw_data, basic_summary
from src.cleaning import clean_pipeline
from src.eda import (
    plot_target_distribution,
    plot_numeric_distributions,
    plot_numeric_vs_target,
    plot_correlation_heatmap,
    plot_rate_by_age_group,
    plot_rate_by_prior_inpatient,
)
from src.preprocessing import (
    split_data,
    group_rare_categories,
    build_preprocessor,
    transform_data,
    handle_imbalance,
    save_preprocessing_artifacts,
)
from src.modeling import (
    evaluate_baseline_imbalance,
    tune_hyperparameters,
    save_model_artifacts,
)
from src.evaluation import (
    load_evaluation_assets,
    optimize_f2_thresholds,
    evaluate_on_test,
    plot_roc_curves,
    plot_pr_curves,
    plot_confusion_matrices,
)


def run_step_1() -> pd.DataFrame:
    print("=== Step 1: Data Loading ===")
    download_dataset()
    df_raw = load_raw_data()
    basic_summary(df_raw)
    return df_raw


def run_step_2(df_raw: pd.DataFrame) -> pd.DataFrame:
    print("\n=== Step 2: Data Cleaning ===")
    df_clean = clean_pipeline(df_raw)
    out_path = Path("data/processed/cleaned_data.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(out_path, index=False)
    print(f"Saved cleaned data to {out_path} ({df_clean.shape})")
    return df_clean


def run_step_3(df_clean: pd.DataFrame) -> None:
    print("\n=== Step 3: Exploratory Data Analysis ===")
    plot_target_distribution(df_clean)
    plot_numeric_distributions(df_clean)
    plot_numeric_vs_target(df_clean)
    plot_correlation_heatmap(df_clean)
    plot_rate_by_age_group(df_clean)
    plot_rate_by_prior_inpatient(df_clean)


def run_step_4(df_clean: pd.DataFrame) -> None:
    print("\n=== Step 4: Preprocessing & Splitting ===")
    X_train, X_test, y_train, y_test = split_data(df_clean)
    X_train_grp, X_test_grp, rare_rules = group_rare_categories(X_train, X_test)
    preprocessor = build_preprocessor(X_train_grp)
    X_train_proc, X_test_proc, feature_names = transform_data(
        preprocessor, X_train_grp, X_test_grp
    )
    imbalance_data = handle_imbalance(X_train_proc, y_train)
    save_preprocessing_artifacts(
        preprocessor=preprocessor,
        rare_rules=rare_rules,
        X_train_proc=X_train_proc,
        X_test_proc=X_test_proc,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_names,
        imbalance_data=imbalance_data,
    )


def run_step_5() -> None:
    print("\n=== Step 5: Model Training & Tuning ===")
    split_obj = joblib.load("data/processed/split_data.joblib")
    X_train = split_obj["X_train_proc"]
    y_train = split_obj["y_train"]
    baseline_df, winning_strategies = evaluate_baseline_imbalance(X_train, y_train)
    tuning_results = tune_hyperparameters(X_train, y_train, winning_strategies)
    save_model_artifacts(baseline_df, tuning_results)


def run_step_6() -> None:
    print("\n=== Step 6: Final Evaluation ===")
    X_train, X_test, y_train, y_test, feature_names, models = load_evaluation_assets()
    thresholds = optimize_f2_thresholds(models, X_train, y_train)
    evaluate_on_test(models, X_test, y_test, thresholds)
    plot_roc_curves(models, X_test, y_test)
    plot_pr_curves(models, X_test, y_test)
    plot_confusion_matrices(models, X_test, y_test, thresholds)


def main():
    df_raw = run_step_1()
    df_clean = run_step_2(df_raw)
    run_step_3(df_clean)
    run_step_4(df_clean)
    run_step_5()
    run_step_6()
    print("\nPipeline complete!")


if __name__ == "__main__":
    main()
