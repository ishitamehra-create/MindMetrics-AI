"""MindMetrics AI: leakage screening and diagnostic controls.

All feature screening and CV scores use training data only.
The saved test set is reserved for final model evaluation.
Flags indicate a need for investigation, not proof of leakage.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

from common import (
    EXPECTED_CLASSES,
    FEATURE_COLUMNS,
    N_SPLITS,
    RANDOM_STATE,
    TARGET,
    get_split,
    get_split_metadata,
    load_data,
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "screening"

TEST_SIZE = 0.20
MAX_BINS = 5

ABSOLUTE_F1_THRESHOLD = 0.90
HIGH_CORRELATION_THRESHOLD = 0.90
REFERENCE_FRACTION = 0.90
MIN_REFERENCE_LIFT = 0.05
MIN_FEATURE_LIFT = 0.05

MACRO_F1 = make_scorer(
    f1_score,
    average="macro",
    zero_division=0,
)


def make_linear_model():
    """Standard scaling is fitted separately inside every CV fold."""
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                max_iter=5000,
                solver="lbfgs",
            ),
        ),
    ])


def make_binned_model(n_bins):
    """Convert a numeric feature into bins to detect non-linear patterns."""
    return Pipeline([
        (
            "binning",
            KBinsDiscretizer(
                n_bins=n_bins,
                encode="onehot-dense",
                strategy="quantile",
            ),
        ),
        (
            "model",
            LogisticRegression(
                max_iter=5000,
                solver="lbfgs",
            ),
        ),
    ])


def evaluate_cv(model, X, y, folds):
    """Evaluate using exactly the same CV folds and macro-F1 scorer."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)

        scores = cross_val_score(
            model,
            X,
            y,
            cv=folds,
            scoring=MACRO_F1,
            error_score="raise",
        )

    return float(scores.mean()), float(scores.std()), scores


def get_flag_reasons(
    exact_match,
    correlation,
    linear_score,
    binned_score,
    baseline_score,
    full_score,
):
    """Apply consistent review rules to real features and test controls."""
    reasons = []

    best_score = max(linear_score, binned_score)
    lift = best_score - baseline_score

    if exact_match:
        reasons.append("Exact copy of target")

    if (
        pd.notna(correlation)
        and abs(correlation) >= HIGH_CORRELATION_THRESHOLD
    ):
        reasons.append(
            f"Absolute Spearman correlation >= "
            f"{HIGH_CORRELATION_THRESHOLD:.2f}"
        )

    if best_score >= ABSOLUTE_F1_THRESHOLD:
        reasons.append(
            f"Best single-feature macro-F1 >= "
            f"{ABSOLUTE_F1_THRESHOLD:.2f}"
        )

    if (
        full_score >= baseline_score + MIN_REFERENCE_LIFT
        and best_score >= REFERENCE_FRACTION * full_score
        and lift >= MIN_FEATURE_LIFT
    ):
        reasons.append(
            f"Score is within {REFERENCE_FRACTION:.0%} "
            "of the full-feature reference"
        )

    return reasons


def screen_feature(
    name,
    values,
    y,
    folds,
    baseline_score,
    full_score,
):
    """Apply both linear and binned checks to one feature."""
    feature = pd.Series(values).reset_index(drop=True)
    target = pd.Series(y).reset_index(drop=True)

    X_one = feature.to_frame(name=name)
    unique_count = int(feature.nunique(dropna=False))
    is_constant = unique_count <= 1

    linear_mean, linear_std, _ = evaluate_cv(
        make_linear_model(),
        X_one,
        target,
        folds,
    )

    if is_constant:
        # A constant feature carries no useful variation.
        binned_mean = baseline_score
        binned_std = 0.0
    else:
        bins = min(MAX_BINS, unique_count)

        binned_mean, binned_std, _ = evaluate_cv(
            make_binned_model(bins),
            X_one,
            target,
            folds,
        )

    exact_match = bool(
        np.array_equal(
            feature.to_numpy(),
            target.to_numpy(),
        )
    )

    correlation = feature.corr(
        target,
        method="spearman",
    )

    reasons = get_flag_reasons(
        exact_match=exact_match,
        correlation=correlation,
        linear_score=linear_mean,
        binned_score=binned_mean,
        baseline_score=baseline_score,
        full_score=full_score,
    )

    best_score = max(linear_mean, binned_mean)

    return {
        "feature": name,
        "n_unique": unique_count,
        "is_constant": is_constant,
        "exact_target_match": exact_match,
        "spearman_correlation": correlation,
        "linear_macro_f1": linear_mean,
        "linear_macro_f1_std": linear_std,
        "binned_macro_f1": binned_mean,
        "binned_macro_f1_std": binned_std,
        "best_single_feature_macro_f1": best_score,
        "lift_over_baseline": best_score - baseline_score,
        "flag_for_manual_review": bool(reasons),
        "review_reasons": "; ".join(reasons),
    }


def make_noisy_target(target, noise_fraction, seed):
    """Create a diagnostic feature by changing a fraction of target values."""
    rng = np.random.default_rng(seed)

    values = np.asarray(target).copy()
    classes = np.sort(np.unique(values))

    count = int(round(len(values) * noise_fraction))

    if count == 0:
        return pd.Series(values)

    positions = rng.choice(
        len(values),
        size=count,
        replace=False,
    )

    for position in positions:
        alternatives = classes[classes != values[position]]
        values[position] = rng.choice(alternatives)

    return pd.Series(values)


def make_non_monotonic_control(size):
    """Create a toy target with a middle-band pattern.

    This is only a diagnostic test, not project data or a model result.
    """
    x = (np.arange(size) + 0.5) / size

    # Across five bands, classes follow 0, 1, 2, 1, 0.
    band = np.digitize(
        x,
        bins=[0.2, 0.4, 0.6, 0.8],
        right=False,
    )

    labels = np.array([0, 1, 2, 1, 0])
    y_toy = labels[band]

    return pd.DataFrame({
        "synthetic_feature": x
    }), pd.Series(y_toy, name="synthetic_target")


def main():
    # 1. Load validated data and reuse the shared saved split.
    df = load_data()

    X_train, X_test, y_train, y_test = get_split(df)
    split_metadata = get_split_metadata(df)

    if list(X_train.columns) != FEATURE_COLUMNS:
        raise ValueError("Feature columns do not match common.py.")

    if X_train.isna().any().any():
        raise ValueError("Missing values found in training features.")

    if y_train.isna().any():
        raise ValueError("Missing training target values.")

    if not all(
        pd.api.types.is_numeric_dtype(X_train[column])
        for column in FEATURE_COLUMNS
    ):
        raise ValueError("All screening features must be numeric.")

    if set(y_train.unique()) != set(EXPECTED_CLASSES):
        raise ValueError("Unexpected target classes.")

    if y_train.value_counts().min() < N_SPLITS:
        raise ValueError(
            f"Every class must have at least {N_SPLITS} training rows."
        )

    # 2. Verify train/test split integrity by index.
    if not set(X_train.index).isdisjoint(set(X_test.index)):
        raise RuntimeError("Train and test indices overlap.")

    if len(X_train) + len(X_test) != len(df):
        raise RuntimeError("Train/test row counts do not match.")

    # 3. Verify there are no identical complete rows across the split.
    train_rows = pd.concat(
        [X_train.reset_index(drop=True),
         y_train.reset_index(drop=True)],
        axis=1,
    )

    test_rows = pd.concat(
        [X_test.reset_index(drop=True),
         y_test.reset_index(drop=True)],
        axis=1,
    )

    all_columns = FEATURE_COLUMNS + [TARGET]

    content_overlap = train_rows.merge(
        test_rows.drop_duplicates(),
        on=all_columns,
        how="inner",
    ).shape[0]

    if content_overlap:
        raise RuntimeError(
            f"{content_overlap} identical complete rows cross the split."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 4. Create identical folds for all comparisons.
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    folds = list(cv.split(X_train, y_train))

    # 5. Establish baseline and full-feature reference scores.
    baseline_mean, baseline_std, _ = evaluate_cv(
        DummyClassifier(strategy="most_frequent"),
        X_train,
        y_train,
        folds,
    )

    full_mean, full_std, _ = evaluate_cv(
        make_linear_model(),
        X_train,
        y_train,
        folds,
    )

    # 6. Screen each real feature with both model approaches.
    feature_rows = []

    for feature_name in FEATURE_COLUMNS:
        result = screen_feature(
            name=feature_name,
            values=X_train[feature_name],
            y=y_train,
            folds=folds,
            baseline_score=baseline_mean,
            full_score=full_mean,
        )

        feature_rows.append(result)

    feature_results = pd.DataFrame(feature_rows)

    # Deterministic ranking: alphabetical feature name breaks ties.
    feature_results = feature_results.sort_values(
        ["best_single_feature_macro_f1", "feature"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    feature_results.to_csv(
        OUTPUT_DIR / "single_feature_cv.csv",
        index=False,
    )

    # 7. Drop-top-k diagnostics. These do not prove absence of leakage.
    # A small score drop can simply mean a correlated proxy remains.
    ranked_features = feature_results["feature"].tolist()

    flagged_features = feature_results.loc[
        feature_results["flag_for_manual_review"],
        "feature",
    ].tolist()

    drop_groups = [
        ("drop_top_1", ranked_features[:1]),
        ("drop_top_3", ranked_features[:3]),
        ("drop_top_5", ranked_features[:5]),
        ("drop_all_flagged", flagged_features),
    ]

    drop_rows = [{
        "diagnostic": "full_feature_reference",
        "removed_features": "None",
        "macro_f1_mean": full_mean,
        "macro_f1_std": full_std,
        "change_vs_reference": 0.0,
    }]

    for diagnostic_name, removed in drop_groups:
        kept = [
            feature for feature in FEATURE_COLUMNS
            if feature not in removed
        ]

        if not removed:
            drop_rows.append({
                "diagnostic": diagnostic_name,
                "removed_features": "None",
                "macro_f1_mean": full_mean,
                "macro_f1_std": full_std,
                "change_vs_reference": 0.0,
            })
            continue

        if not kept:
            drop_rows.append({
                "diagnostic": diagnostic_name,
                "removed_features": ", ".join(removed),
                "macro_f1_mean": np.nan,
                "macro_f1_std": np.nan,
                "change_vs_reference": np.nan,
            })
            continue

        mean_score, std_score, _ = evaluate_cv(
            make_linear_model(),
            X_train[kept],
            y_train,
            folds,
        )

        drop_rows.append({
            "diagnostic": diagnostic_name,
            "removed_features": ", ".join(removed),
            "macro_f1_mean": mean_score,
            "macro_f1_std": std_score,
            "change_vs_reference": mean_score - full_mean,
        })

    pd.DataFrame(drop_rows).to_csv(
        OUTPUT_DIR / "drop_top_k_diagnostic.csv",
        index=False,
    )

    # 8. Synthetic controls use the same screening function and CV folds.
    rng = np.random.default_rng(RANDOM_STATE)

    control_inputs = [
        (
            "exact_target_copy",
            y_train.reset_index(drop=True).copy(),
        ),
        (
            "target_copy_5pct_noise",
            make_noisy_target(
                y_train.reset_index(drop=True),
                0.05,
                RANDOM_STATE + 1,
            ),
        ),
        (
            "target_copy_30pct_noise",
            make_noisy_target(
                y_train.reset_index(drop=True),
                0.30,
                RANDOM_STATE + 2,
            ),
        ),
        (
            "pure_random_noise",
            pd.Series(rng.normal(size=len(y_train))),
        ),
    ]

    control_rows = []

    for control_name, values in control_inputs:
        result = screen_feature(
            name=control_name,
            values=values,
            y=y_train.reset_index(drop=True),
            folds=folds,
            baseline_score=baseline_mean,
            full_score=full_mean,
        )

        control_rows.append({
            "control": control_name,
            **result,
        })

    control_results = pd.DataFrame(control_rows)

    control_results.to_csv(
        OUTPUT_DIR / "synthetic_control_scores.csv",
        index=False,
    )

    # Positive/negative control assertions.
    control_flags = control_results.set_index("control")[
        "flag_for_manual_review"
    ].to_dict()

    if not control_flags["exact_target_copy"]:
        raise AssertionError(
            "Screen failed: an exact target copy was not flagged."
        )

    if not control_flags["target_copy_5pct_noise"]:
        raise AssertionError(
            "Screen failed to flag the 5%-noise target-derived control."
        )

    if control_flags["pure_random_noise"]:
        raise AssertionError(
            "Screen flagged pure random noise. Review thresholds and results."
        )

    print("Synthetic control assertions: PASS")

    # 9. Non-monotonic positive control: compare linear vs binned screening.
    toy_X, toy_y = make_non_monotonic_control(len(y_train))

    toy_cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    toy_folds = list(toy_cv.split(toy_X, toy_y))

    toy_linear, _, _ = evaluate_cv(
        make_linear_model(),
        toy_X,
        toy_y,
        toy_folds,
    )

    toy_binned, _, _ = evaluate_cv(
        make_binned_model(5),
        toy_X,
        toy_y,
        toy_folds,
    )

    non_monotonic_pass = (
        toy_binned >= 0.85
        and toy_binned >= toy_linear + 0.20
    )

    if not non_monotonic_pass:
        raise AssertionError(
            "Non-monotonic control failed: investigate the binned model."
        )

    # 10. Save reproducibility and review metadata.
    train_class_counts = {
        str(key): int(value)
        for key, value in y_train.value_counts().sort_index().items()
    }

    class_counts = y_train.value_counts()

    imbalance_ratio = float(
        class_counts.max() / class_counts.min()
    )

    constant_features = [
        column for column in FEATURE_COLUMNS
        if X_train[column].nunique(dropna=False) <= 1
    ]

    metadata = {
        "dataset_rows_after_validation": int(len(df)),
        "training_rows": int(len(X_train)),
        "reserved_test_rows": int(len(X_test)),
        "target": TARGET,
        "feature_count": int(len(FEATURE_COLUMNS)),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": N_SPLITS,
        "scikit_learn_version": sklearn.__version__,
        "estimator_full_reference": "StandardScaler + LogisticRegression",
        "single_feature_estimators": [
            "StandardScaler + LogisticRegression",
            "Quantile KBinsDiscretizer + LogisticRegression",
        ],
        "target_labels": {
            str(key): value for key, value in {
                0: "Low",
                1: "Medium",
                2: "High",
            }.items()
        },
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
        "train_class_counts": train_class_counts,
        "train_class_imbalance_ratio": round(imbalance_ratio, 4),
        "duplicate_rows_after_cleaning": int(df.duplicated().sum()),
        "identical_rows_across_train_test": int(content_overlap),
        "thresholds": {
            "absolute_macro_f1": ABSOLUTE_F1_THRESHOLD,
            "absolute_spearman_correlation": HIGH_CORRELATION_THRESHOLD,
            "reference_fraction": REFERENCE_FRACTION,
            "minimum_reference_lift": MIN_REFERENCE_LIFT,
            "minimum_feature_lift": MIN_FEATURE_LIFT,
        },
        "baseline_macro_f1": baseline_mean,
        "full_feature_reference_macro_f1": full_mean,
        "test_set_used_for_performance_scoring": False,
        "test_set_used_for_integrity_checks": True,
        "non_monotonic_control": {
            "linear_macro_f1": toy_linear,
            "binned_macro_f1": toy_binned,
            "passed": bool(non_monotonic_pass),
        },
        "notes": [
            "Correlation and performance flags require manual review.",
            "No real project features are automatically removed.",
            "The reserved test set is not used for screening scores.",
            "Drop-top-k results do not prove that leakage is absent.",
            "Synthetic controls are diagnostics, not project findings.",
        ],
    }

    (OUTPUT_DIR / "screening_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    # 11. Print results.
    print("\nLeakage screening completed.")
    print("Training rows:", len(X_train))
    print("Reserved test rows:", len(X_test))
    print("Features checked:", len(FEATURE_COLUMNS))
    print("Scikit-learn version:", sklearn.__version__)
    print("Train class counts:", train_class_counts)
    print("Training class imbalance ratio:", round(imbalance_ratio, 4))
    print("Identical complete rows across splits:", content_overlap)

    print(
        f"\nMajority baseline macro-F1: "
        f"{baseline_mean:.3f} +/- {baseline_std:.3f}"
    )
    print(
        f"Full-feature reference macro-F1: "
        f"{full_mean:.3f} +/- {full_std:.3f}"
    )

    print("\nTop 5 single-feature results:")
    print(
        feature_results[
            [
                "feature",
                "n_unique",
                "is_constant",
                "linear_macro_f1",
                "binned_macro_f1",
                "best_single_feature_macro_f1",
                "spearman_correlation",
                "flag_for_manual_review",
            ]
        ].head(5).to_string(index=False)
    )

    flags = feature_results[
        feature_results["flag_for_manual_review"]
    ]

    print("\nFeatures flagged for manual investigation:")
    if flags.empty:
        print("None under the configured rules.")
    else:
        print(
            flags[["feature", "review_reasons"]].to_string(index=False)
        )

    print("\nSynthetic controls:")
    print(
        control_results[
            [
                "control",
                "linear_macro_f1",
                "binned_macro_f1",
                "spearman_correlation",
                "exact_target_match",
                "flag_for_manual_review",
            ]
        ].to_string(index=False)
    )

    print("\nNon-monotonic synthetic test:")
    print(f"Linear Logistic Regression macro-F1: {toy_linear:.3f}")
    print(f"Binned Logistic Regression macro-F1: {toy_binned:.3f}")
    print("Non-monotonic test: PASS")

    print("\nReports saved in:", OUTPUT_DIR)
    print("No project features were automatically removed.")
    print("The reserved test set was not used for performance scoring.")


if __name__ == "__main__":
    main()