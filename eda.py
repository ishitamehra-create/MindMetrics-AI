
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "StressLevelDataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "eda"

TARGET = "stress_level"
HIGH_CORRELATION_THRESHOLD = 0.90

# Label mapping supported by published research using this dataset:
# https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2026.1886274/full
STRESS_LABELS = {
    0: "Low",
    1: "Medium",
    2: "High",
}

# Expected feature ranges for the documented dataset.
EXPECTED_RANGES = {
    "anxiety_level": (0, 21),
    "self_esteem": (0, 30),
    "mental_health_history": (0, 1),
    "depression": (0, 27),
    "headache": (0, 5),
    "blood_pressure": (1, 3),
    "sleep_quality": (0, 5),
    "breathing_problem": (0, 5),
    "noise_level": (0, 5),
    "living_conditions": (0, 5),
    "safety": (0, 5),
    "basic_needs": (0, 5),
    "academic_performance": (0, 5),
    "study_load": (0, 5),
    "teacher_student_relationship": (0, 5),
    "future_career_concerns": (0, 5),
    "social_support": (0, 3),
    "peer_pressure": (0, 5),
    "extracurricular_activities": (0, 5),
    "bullying": (0, 5),
    "stress_level": (0, 2),
}


def main():
    # 1. Load and validate the dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    missing_columns = [
        column
        for column in EXPECTED_RANGES
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    non_numeric = [
        column
        for column in EXPECTED_RANGES
        if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if non_numeric:
        raise ValueError(
            f"Expected numeric columns are not numeric: {non_numeric}"
        )

    if df[TARGET].isna().any():
        raise ValueError(
            "The target contains missing values. "
            "Investigate them before continuing."
        )

    invalid_labels = (
        set(df[TARGET].unique()) - set(STRESS_LABELS)
    )

    if invalid_labels:
        raise ValueError(
            f"Unexpected target labels: {invalid_labels}. "
            f"Expected labels: {list(STRESS_LABELS)}"
        )

    # 2. Prepare output directory and basic checks
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_columns = [
        column for column in df.columns if column != TARGET
    ]

    duplicate_count = int(df.duplicated().sum())
    total_missing = int(df.isna().sum().sum())

    # 3. Feature profile and range validation
    profile_rows = []
    range_issues = []

    for column in df.columns:
        series = df[column]
        expected_min, expected_max = EXPECTED_RANGES[column]

        violations = int(
            (
                (series < expected_min)
                | (series > expected_max)
            ).sum()
        )

        profile_rows.append({
            "column": column,
            "data_type": str(series.dtype),
            "missing_values": int(series.isna().sum()),
            "unique_values": int(series.nunique()),
            "observed_min": series.min(),
            "observed_max": series.max(),
            "expected_min": expected_min,
            "expected_max": expected_max,
            "range_violations": violations,
        })

        if violations > 0:
            range_issues.append({
                "column": column,
                "violations": violations,
                "expected_range": (
                    f"{expected_min} to {expected_max}"
                ),
            })

    profile = pd.DataFrame(profile_rows)
    profile.to_csv(
        OUTPUT_DIR / "feature_profile.csv",
        index=False,
    )

    # 4. Target distribution and class imbalance
    counts = (
        df[TARGET]
        .value_counts()
        .reindex(list(STRESS_LABELS), fill_value=0)
    )

    class_summary = pd.DataFrame({
        "stress_code": list(STRESS_LABELS),
        "stress_label": [
            STRESS_LABELS[code] for code in STRESS_LABELS
        ],
        "student_records": counts.values,
        "percentage": (
            counts.values / len(df) * 100
        ).round(2),
    })

    if counts.min() == 0:
        imbalance_ratio = None
        print("WARNING: At least one expected class is absent.")
    else:
        imbalance_ratio = round(
            counts.max() / counts.min(), 3
        )

    class_summary.to_csv(
        OUTPUT_DIR / "stress_level_distribution.csv",
        index=False,
    )

    # 5. Numeric summary
    df.describe().T.to_csv(
        OUTPUT_DIR / "numerical_summary.csv"
    )

    # 6. Exploratory correlation and leakage screening
    # A high correlation is a review flag, not proof of leakage.
    # Do not automatically drop features based on this report.
    numeric_df = df.select_dtypes(include="number")

    correlation_matrix = numeric_df.corr(method="spearman")

    correlation_matrix.to_csv(
        OUTPUT_DIR / "spearman_correlation_matrix.csv"
    )

    leakage_rows = []

    for column in feature_columns:
        exact_target_match = bool(
            df[column].eq(df[TARGET]).all()
        )

        correlation = numeric_df[column].corr(
            numeric_df[TARGET],
            method="spearman",
        )

        high_correlation = (
            pd.notna(correlation)
            and abs(correlation) >= HIGH_CORRELATION_THRESHOLD
        )

        leakage_rows.append({
            "feature": column,
            "exact_target_match": exact_target_match,
            "spearman_with_target": correlation,
            "absolute_spearman": (
                abs(correlation)
                if pd.notna(correlation)
                else None
            ),
            "flag_for_review": (
                exact_target_match or high_correlation
            ),
        })

    leakage_screen = pd.DataFrame(leakage_rows)

    leakage_screen.to_csv(
        OUTPUT_DIR / "leakage_screen.csv",
        index=False,
    )

    # 7. Detect constant columns and undefined correlations
    constant_columns = [
        column
        for column in feature_columns
        if df[column].nunique(dropna=False) <= 1
    ]

    undefined_correlations = [
        column
        for column in numeric_df.columns
        if correlation_matrix[TARGET].isna().get(column, False)
    ]

    target_correlations = (
        leakage_screen[
            ["feature", "spearman_with_target", "absolute_spearman"]
        ]
        .dropna(subset=["spearman_with_target"])
        .sort_values("absolute_spearman", ascending=False)
    )

    target_correlations.to_csv(
        OUTPUT_DIR / "spearman_correlation_with_target.csv",
        index=False,
    )

    # 8. Plot target distribution
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        class_summary["stress_label"],
        class_summary["student_records"],
    )

    ax.set_title("Student Stress Level Distribution")
    ax.set_xlabel("Stress Level")
    ax.set_ylabel("Number of Records")
    ax.bar_label(bars, padding=3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "stress_level_distribution.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 9. Plot correlation heatmap
    fig, ax = plt.subplots(figsize=(15, 12))

    sns.heatmap(
        correlation_matrix,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
    )

    ax.set_title("Spearman Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "spearman_correlation_heatmap.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 10. Generate a readable text report
    flagged = leakage_screen[
        leakage_screen["flag_for_review"]
    ]

    report_lines = [
        "MINDMETRICS AI - DATA QUALITY REPORT",
        "=" * 45,
        f"Dataset shape: {df.shape}",
        f"Input features: {len(feature_columns)}",
        f"Target column: {TARGET}",
        f"Duplicate rows: {duplicate_count}",
        f"Total missing cells: {total_missing}",
        f"Class imbalance ratio (max/min): {imbalance_ratio}",
        "",
        "TARGET DISTRIBUTION",
        "-" * 25,
        class_summary.to_string(index=False),
        "",
        "RANGE VALIDATION",
        "-" * 25,
        (
            pd.DataFrame(range_issues).to_string(index=False)
            if range_issues
            else "No expected-range violations found."
        ),
        "",
        "POTENTIAL LEAKAGE / HIGH-CORRELATION FLAGS",
        "-" * 42,
        (
            flagged.to_string(index=False)
            if not flagged.empty
            else "No features were flagged by these screening rules."
        ),
        "",
        f"Constant features: {constant_columns}",
        f"Undefined target correlations: {undefined_correlations}",
        "",
        "IMPORTANT NOTES",
        "-" * 25,
        "Correlation flags require manual investigation.",
        "No rows or features are automatically removed by this script.",
        "EDA results are exploratory and are not model performance results.",
        "Do not use full-dataset correlations to select model features.",
        "Use stratified splitting and training-fitted pipelines during modelling.",
        "Consider macro-F1 alongside accuracy for model comparison.",
        "",
        "Target label source:",
        "https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2026.1886274/full",
    ]

    (OUTPUT_DIR / "data_quality_report.txt").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    # 11. Console summary
    print("EDA completed successfully.")
    print("Dataset shape:", df.shape)
    print("Input features:", len(feature_columns))
    print("Duplicate rows:", duplicate_count)
    print("Missing cells:", total_missing)
    print("Class imbalance ratio:", imbalance_ratio)

    print("\nStress level distribution:")
    print(class_summary.to_string(index=False))

    if range_issues:
        print("\nWARNING: Expected-range violations detected:")
        print(pd.DataFrame(range_issues).to_string(index=False))
    else:
        print("\nRange validation: passed.")

    if not flagged.empty:
        print("\nWARNING: Review these potential leakage/high-correlation flags:")
        print(flagged.to_string(index=False))
    else:
        print("\nLeakage screen: no features flagged by these basic checks.")

    if constant_columns:
        print("\nWARNING: Constant features:", constant_columns)

    if undefined_correlations:
        print("\nWARNING: Undefined target correlations:", undefined_correlations)

    print(f"\nReports and plots saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
