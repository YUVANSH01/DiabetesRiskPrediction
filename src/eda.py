"""
Exploratory Data Analysis (EDA) module for the Diabetes Risk Prediction project.

Provides specialized plotting and diagnostic functions to inspect:
- Target distribution and class imbalance
- Univariate and bivariate numeric distributions
- Feature correlations with the readmission target
- Categorical readmission rates with baseline benchmarking
- Age and prior inpatient healthcare utilization gradients
- Statistical data quality diagnostics (skewness, outliers, rare levels)

All plots follow consistent styling, save high-resolution figures to reports/figures/,
and close matplotlib figures cleanly.
"""

from pathlib import Path
from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set global seaborn styling
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def _get_figures_dir() -> Path:
    """Return the output directory for generated EDA figures."""
    project_root = Path(__file__).resolve().parent.parent
    fig_dir = project_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def plot_target_distribution(df: pd.DataFrame, filename: str = "01_target_distribution.png") -> None:
    """
    Plots a bar chart of the binary target counts with counts and percentages
    clearly annotated on each bar.

    Args:
        df: Cleaned DataFrame containing 'target'.
        filename: Destination filename within reports/figures/.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    target_counts = df["target"].value_counts().sort_index()
    total = len(df)
    labels = ["Not Readmitted <30d (0)", "Readmitted <30d (1)"]
    colors = ["#4C72B0", "#DD8452"]

    bars = ax.bar(labels, target_counts.values, color=colors, width=0.55, edgecolor="#333333", linewidth=1)

    for bar, count in zip(bars, target_counts.values):
        pct = (count / total) * 100
        height = bar.get_height()
        ax.annotate(
            f"{count:,}\n({pct:.2f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title("Target Distribution: 30-Day Hospital Readmission", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Encounters", fontsize=11, labelpad=8)
    ax.set_xlabel("Target Class", fontsize=11, labelpad=8)
    ax.set_ylim(0, max(target_counts.values) * 1.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{int(x):,}"))

    save_path = _get_figures_dir() / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path.name}")


def plot_numeric_distributions(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    filename: str = "02_numeric_distributions.png",
) -> None:
    """
    Plots a 3x3 grid of histograms with KDE overlays for continuous/discrete
    clinical numeric features.

    Args:
        df: Cleaned DataFrame.
        columns: List of columns to plot. Defaults to the 9 primary numeric features.
        filename: Destination filename within reports/figures/.
    """
    if columns is None:
        columns = [
            "age",
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses",
        ]

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()

    for i, col in enumerate(columns):
        ax = axes[i]
        sns.histplot(df[col], kde=True, ax=ax, color="#4C72B0", edgecolor="#2B4366", bins=20)
        ax.set_title(f"Distribution of {col}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{int(x):,}"))

    save_path = _get_figures_dir() / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path.name}")


def plot_numeric_vs_target(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    filename: str = "03_numeric_vs_target.png",
) -> None:
    """
    Plots boxplots for numeric features split by the target (0 vs 1).

    Args:
        df: Cleaned DataFrame containing 'target'.
        columns: Numeric columns to compare against target.
        filename: Destination filename within reports/figures/.
    """
    if columns is None:
        columns = [
            "age",
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses",
        ]

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()

    for i, col in enumerate(columns):
        ax = axes[i]
        sns.boxplot(
            data=df,
            x="target",
            y=col,
            ax=ax,
            palette=["#4C72B0", "#DD8452"],
            boxprops=dict(alpha=0.85),
            fliersize=2,
        )
        ax.set_title(f"{col} by Readmission Target", fontsize=11, fontweight="bold")
        ax.set_xlabel("Target (0 = No, 1 = Readmitted <30d)", fontsize=10)
        ax.set_ylabel(col, fontsize=10)

    save_path = _get_figures_dir() / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path.name}")


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    filename: str = "04_correlation_heatmap.png",
) -> None:
    """
    Computes and plots a Pearson correlation heatmap for numeric features and target.
    Prints the top 5 numeric features most correlated with target (absolute value).

    Args:
        df: Cleaned DataFrame containing numeric features and 'target'.
        columns: Columns to include in correlation matrix.
        filename: Destination filename within reports/figures/.
    """
    if columns is None:
        columns = [
            "age",
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses",
        ]

    all_cols = columns + ["target"]
    corr_matrix = df[all_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0,
        vmin=-0.2,
        vmax=0.6,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pearson Correlation Heatmap: Numeric Features & Target", fontsize=13, fontweight="bold", pad=12)

    save_path = _get_figures_dir() / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path.name}")

    # Top 5 correlated features with target (absolute value)
    target_corrs = corr_matrix["target"].drop("target").abs().sort_values(ascending=False)
    top_5 = target_corrs.head(5)
    print("\nTop 5 numeric features most correlated with target (|r|):")
    for feat in top_5.index:
        actual_r = corr_matrix.loc[feat, "target"]
        print(f"  1. {feat:20s}: r = {actual_r:+.4f} (|r| = {top_5[feat]:.4f})")


def plot_rate_by_category(
    df: pd.DataFrame,
    column: str,
    top_n: Optional[int] = None,
    filename: Optional[str] = None,
) -> None:
    """
    Plots a bar chart showing the percentage of target=1 for each category
    of the specified column, sorted high to low, with the overall baseline
    readmission rate displayed as a dashed horizontal reference line.

    Args:
        df: Cleaned DataFrame.
        column: Categorical column to analyze.
        top_n: Optional limit to top N categories by frequency (e.g. for medical_specialty).
        filename: Optional output filename. Defaults to 05_rate_by_<column>.png.
    """
    if filename is None:
        filename = f"05_rate_by_{column}.png"

    plot_df = df.copy()
    # Handle NaN in clinical test columns like A1Cresult/max_glu_serum gracefully
    if column in ["A1Cresult", "max_glu_serum"]:
        plot_df[column] = plot_df[column].fillna("None / Not Tested")

    if top_n is not None:
        top_cats = plot_df[column].value_counts().head(top_n).index
        plot_df = plot_df[plot_df[column].isin(top_cats)]

    rate_series = plot_df.groupby(column)["target"].agg(["count", "mean"])
    rate_series["rate_pct"] = rate_series["mean"] * 100
    rate_series = rate_series.sort_values("rate_pct", ascending=False)

    overall_rate = df["target"].mean() * 100

    fig_height = 5 if len(rate_series) <= 8 else 6.5
    fig, ax = plt.subplots(figsize=(max(8, len(rate_series) * 0.9), fig_height))

    palette = sns.color_palette("mako", n_colors=len(rate_series))
    bars = ax.bar(
        [str(x) for x in rate_series.index],
        rate_series["rate_pct"].values,
        color=palette,
        edgecolor="#333333",
        linewidth=0.8,
    )

    # Reference dashed line for dataset baseline readmission rate
    ax.axhline(
        overall_rate,
        color="#D9534F",
        linestyle="--",
        linewidth=1.8,
        label=f"Overall Rate ({overall_rate:.2f}%)",
    )

    for bar, count, pct in zip(bars, rate_series["count"].values, rate_series["rate_pct"].values):
        ax.annotate(
            f"{pct:.1f}%\n(n={count:,})",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            rotation=0 if len(rate_series) <= 6 else 15,
        )

    title_suffix = f" (Top {top_n} by Count)" if top_n else ""
    ax.set_title(f"30-Day Readmission Rate by '{column}'{title_suffix}", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Readmission Rate (%)", fontsize=10, labelpad=6)
    ax.set_xlabel(column, fontsize=10, labelpad=6)
    ax.set_ylim(0, max(rate_series["rate_pct"].max() * 1.25, overall_rate * 1.35))
    ax.tick_params(axis="x", rotation=30 if len(str(rate_series.index[0])) > 5 or len(rate_series) > 5 else 0)
    ax.legend(loc="upper right", frameon=True)

    save_path = _get_figures_dir() / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path.name}")


def plot_rate_by_age_group(df: pd.DataFrame, filename: str = "06_rate_by_age_group.png") -> None:
    """
    Plots the readmission rate across age groups to evaluate age-associated risk.

    Args:
        df: Cleaned DataFrame containing 'age' and 'target'.
        filename: Destination filename within reports/figures/.
    """
    age_rate = df.groupby("age")["target"].agg(["count", "mean"]).reset_index()
    age_rate["rate_pct"] = age_rate["mean"] * 100
    overall_rate = df["target"].mean() * 100

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        [str(a) for a in age_rate["age"]],
        age_rate["rate_pct"],
        color="#4C72B0",
        edgecolor="#2B4366",
        width=0.6,
    )
    ax.plot(
        [str(a) for a in age_rate["age"]],
        age_rate["rate_pct"],
        color="#DD8452",
        marker="o",
        linewidth=2,
        markersize=6,
        label="Trend",
    )
    ax.axhline(
        overall_rate,
        color="#D9534F",
        linestyle="--",
        linewidth=1.5,
        label=f"Overall Baseline ({overall_rate:.2f}%)",
    )

    for bar, count, pct in zip(bars, age_rate["count"], age_rate["rate_pct"]):
        ax.annotate(
            f"{pct:.1f}%\n(n={count:,})",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_title("30-Day Readmission Rate by Patient Age (Midpoint)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Age (Numeric Midpoint)", fontsize=10, labelpad=6)
    ax.set_ylabel("Readmission Rate (%)", fontsize=10, labelpad=6)
    ax.set_ylim(0, max(age_rate["rate_pct"].max() * 1.25, overall_rate * 1.35))
    ax.legend(loc="upper left")

    save_path = _get_figures_dir() / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path.name}")


def plot_rate_by_prior_inpatient(
    df: pd.DataFrame,
    filename: str = "07_rate_by_prior_inpatient.png",
) -> None:
    """
    Plots the readmission rate for prior inpatient visits grouped as 0, 1, 2, 3, and 4+.

    Args:
        df: Cleaned DataFrame containing 'number_inpatient' and 'target'.
        filename: Destination filename within reports/figures/.
    """
    inpatient_grp = df["number_inpatient"].apply(lambda x: "4+" if x >= 4 else str(int(x)))
    order = ["0", "1", "2", "3", "4+"]
    inp_df = df.groupby(inpatient_grp)["target"].agg(["count", "mean"]).reindex(order)
    inp_df["rate_pct"] = inp_df["mean"] * 100
    overall_rate = df["target"].mean() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    bars = ax.bar(inp_df.index, inp_df["rate_pct"], color=colors, edgecolor="#333333", width=0.55)

    ax.axhline(
        overall_rate,
        color="#D9534F",
        linestyle="--",
        linewidth=1.6,
        label=f"Overall Rate ({overall_rate:.2f}%)",
    )

    for bar, count, pct in zip(bars, inp_df["count"], inp_df["rate_pct"]):
        ax.annotate(
            f"{pct:.2f}%\n(n={count:,})",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title("30-Day Readmission Rate by Prior Inpatient Admissions", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Prior Inpatient Visits (Grouped)", fontsize=10, labelpad=6)
    ax.set_ylabel("Readmission Rate (%)", fontsize=10, labelpad=6)
    ax.set_ylim(0, inp_df["rate_pct"].max() * 1.25)
    ax.legend(loc="upper left")

    save_path = _get_figures_dir() / filename
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {save_path.name}")


def check_numeric_skewness(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Calculates skewness for each numeric feature and displays a sorted diagnostics table.

    Args:
        df: Input DataFrame.
        columns: Numeric features.

    Returns:
        pd.DataFrame: Table with feature names and skewness coefficients.
    """
    if columns is None:
        columns = [
            "age",
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses",
        ]
    skew_series = df[columns].skew().sort_values(ascending=False)
    skew_df = pd.DataFrame({"Feature": skew_series.index, "Skewness": skew_series.values})
    print("\n=== Numeric Feature Skewness ===")
    print(skew_df.to_string(index=False))
    return skew_df


def check_iqr_outliers(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Computes outliers per numeric feature using the standard 1.5 * IQR rule.

    Args:
        df: Input DataFrame.
        columns: Numeric features.

    Returns:
        pd.DataFrame: Diagnostics summary of outlier counts, percentages, and IQR bounds.
    """
    if columns is None:
        columns = [
            "age",
            "time_in_hospital",
            "num_lab_procedures",
            "num_procedures",
            "num_medications",
            "number_outpatient",
            "number_emergency",
            "number_inpatient",
            "number_diagnoses",
        ]
    records = []
    total = len(df)
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        out_mask = (df[col] < lower) | (df[col] > upper)
        n_out = int(out_mask.sum())
        pct = (n_out / total) * 100
        records.append({
            "Feature": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "IQR": round(iqr, 2),
            "Lower Bound": round(lower, 2),
            "Upper Bound": round(upper, 2),
            "Outlier Count": n_out,
            "Outlier (%)": round(pct, 2),
        })
    out_df = pd.DataFrame(records).sort_values("Outlier Count", ascending=False)
    print("\n=== IQR Outlier Diagnostics (1.5 * IQR Rule) ===")
    print(out_df[["Feature", "Outlier Count", "Outlier (%)", "Lower Bound", "Upper Bound"]].to_string(index=False))
    return out_df


def check_rare_categories(df: pd.DataFrame, threshold_pct: float = 1.0) -> pd.DataFrame:
    """
    Identifies categorical columns with rare categories (frequency below threshold_pct).

    Args:
        df: Input DataFrame.
        threshold_pct: Frequency threshold percentage (default 1.0%).

    Returns:
        pd.DataFrame: Table of columns, rare category names, and frequencies.
    """
    num_cols = {
        "age",
        "time_in_hospital",
        "num_lab_procedures",
        "num_procedures",
        "num_medications",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "number_diagnoses",
        "target",
    }
    cat_cols = [c for c in df.columns if c not in num_cols]
    records = []
    total = len(df)
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False)
        for cat_val, count in vc.items():
            pct = (count / total) * 100
            if pct < threshold_pct:
                records.append({
                    "Column": col,
                    "Category": str(cat_val),
                    "Count": count,
                    "Percentage": round(pct, 3),
                })
    rare_df = pd.DataFrame(records)
    print(f"\n=== Rare Categories (< {threshold_pct}% of dataset) ===")
    if rare_df.empty:
        print("No rare categories found.")
    else:
        summary = rare_df.groupby("Column").size().reset_index(name="Num Rare Categories")
        print(summary.to_string(index=False))
    return rare_df
