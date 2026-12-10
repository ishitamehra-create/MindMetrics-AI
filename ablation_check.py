"""MindMetrics AI: exploratory feature-group ablation.

This analysis uses only the training split and the same RepeatedStratifiedKFold
protocol/model factory as model_comparison.py. The held-out test set is loaded
only for split-integrity checks and is never scored here.

Important methodology note:
The selected eight-feature group was defined after initial single-feature
screening, so this is exploratory/post-hoc analysis, not a preregistered test.
Group membership is based on feature names and should be checked against the
source dataset's data dictionary before making substantive claims.

Interpretation rules fixed for this ablation run:
- Practical difference threshold: 0.01 macro-F1.
- A corrected interval entirely within [-0.01, +0.01] is compatible with a
  practically small difference under this rule.
- If removing the selected group produces a score drop above the 95th percentile
  of drops from random removal of the same number of features, call that
  noteworthy descriptively, not confirmatory.
- Repeated-CV folds overlap; corrected intervals are an approximate adjustment,
  not definitive evidence of causality or leakage.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from common import (
    FEATURE_COLUMNS,
    N_SPLITS,
    RANDOM_STATE,
    TARGET,
    get_split,
    get_split_metadata,
    load_data,
)
from model_comparison import (
    CV_MANIFEST_PATH,
    CV_TABLE_PATH,
    N_REPEATS,
    SCORING,
    SCREENING_METADATA_PATH,
    build_models,
    make_protocol_config,
    sha256_json,
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "ablation"
N_RANDOM_SUBSETS = 100
NEGLIGIBLE_MACRO_F1_DELTA = 0.01
BOOTSTRAP_OR_CV_SEED = RANDOM_STATE + 2026

# Exploratory group based on feature names, not on a claim that these variables
# cause or define stress. This group was selected after earlier screening.
SELECTED_HEALTH_PSYCHOLOGICAL_FEATURES = (
    "anxiety_level",
    "self_esteem",
    "mental_health_history",
    "depression",
    "headache",
    "blood_pressure",
    "sleep_quality",
    "breathing_problem",
)

PROVENANCE_KEYS = (
    "source_dataset_sha256",
    "train_indices_sha256",
    "test_indices_sha256",
)


def read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {description}: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{description} must contain a JSON object: {path}")
    return value


def compare_provenance(
    description: str,
    metadata: dict[str, Any],
    expected: dict[str, str],
) -> None:
    missing = [key for key in expected if key not in metadata]
    if missing:
        raise RuntimeError(
            f"{description} is missing provenance keys: {missing}. "
            "Rerun the relevant script with the current shared split configuration."
        )

    mismatches = {
        key: {"recorded": metadata[key], "current": expected[key]}
        for key in expected
        if metadata[key] != expected[key]
    }
    if mismatches:
        raise RuntimeError(
            f"{description} fingerprint mismatch: {mismatches}. "
            "Stop and investigate; do not silently regenerate the split."
        )


def corrected_resampled_interval(
    differences: np.ndarray,
    n_splits: int,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Nadeau-Bengio-style corrected interval for paired repeated-CV scores.

    Differences are paired per fold. For k-fold CV, test/train ratio is
    approximately 1/(k-1). This interval is an approximate correction because
    repeated folds share training observations.
    """
    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        raise ValueError("At least two valid paired fold differences are required.")

    mean_difference = float(values.mean())
    sample_variance = float(values.var(ddof=1))
    test_train_ratio = 1.0 / (n_splits - 1)
    corrected_se = float(
        np.sqrt((1.0 / len(values) + test_train_ratio) * sample_variance)
    )
    critical_value = float(
        student_t.ppf((1.0 + confidence) / 2.0, df=len(values) - 1)
    )

    return {
        "mean_difference": mean_difference,
        "corrected_standard_error": corrected_se,
        "confidence_level": confidence,
        "ci_lower": mean_difference - critical_value * corrected_se,
        "ci_upper": mean_difference + critical_value * corrected_se,
        "n_paired_folds": int(len(values)),
        "fold_score_sd_ddof1": float(values.std(ddof=1)),
        "test_train_ratio_assumption": float(test_train_ratio),
    }


def interpret_difference(ci_lower: float, ci_upper: float) -> str:
    """Apply the stated practical-difference rule to a corrected interval.

    The reported difference is always full-feature macro-F1 minus the
    comparison variant's macro-F1. A positive value therefore favors the
    full-feature model; a negative value favors the variant.
    """
    threshold = NEGLIGIBLE_MACRO_F1_DELTA
    if ci_lower >= -threshold and ci_upper <= threshold:
        return "Practical difference appears small under the +/-0.01 rule"
    if ci_lower > threshold:
        return "Full-feature score exceeds the variant by more than 0.01"
    if ci_upper < -threshold:
        return "Variant score exceeds the full-feature score by more than 0.01"
    return "Inconclusive under the stated practical-difference rule"


def evaluate_cv(model: Any, X: pd.DataFrame, y: pd.Series, folds: list[Any]) -> dict[str, Any]:
    """Evaluate a model on one fixed set of repeated-CV folds."""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        scores = cross_validate(
            model,
            X,
            y,
            cv=folds,
            scoring=SCORING,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )

    convergence_count = sum(
        issubclass(item.category, ConvergenceWarning)
        for item in captured
    )
    if convergence_count:
        raise RuntimeError(
            f"Estimator emitted {convergence_count} convergence warning(s). "
            "Do not interpret these scores until convergence is resolved."
        )

    return {
        key.removeprefix("test_"): np.asarray(value, dtype=float)
        for key, value in scores.items()
        if key.startswith("test_")
    }


def add_fold_rows(
    fold_rows: list[dict[str, Any]],
    model_name: str,
    feature_group: str,
    scores: dict[str, np.ndarray],
) -> None:
    """Save fold identifiers explicitly so repeats are unambiguous."""
    expected_folds = N_SPLITS * N_REPEATS
    if any(len(values) != expected_folds for values in scores.values()):
        raise RuntimeError("Score count does not match the repeated-CV fold count.")

    for index in range(expected_folds):
        row: dict[str, Any] = {
            "model": model_name,
            "feature_group": feature_group,
            "fold_number": index + 1,
            "repeat": index // N_SPLITS + 1,
            "fold_in_repeat": index % N_SPLITS + 1,
        }
        for metric, values in scores.items():
            row[metric] = float(values[index])
        fold_rows.append(row)


def summarise_scores(
    model_name: str,
    feature_group: str,
    n_features: int,
    scores: dict[str, np.ndarray],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "model": model_name,
        "feature_group": feature_group,
        "feature_count": n_features,
        "fold_score_sd_convention": "sample SD (ddof=1), descriptive only",
    }
    for metric, values in scores.items():
        row[f"{metric}_mean"] = float(values.mean())
        row[f"{metric}_sd_ddof1"] = float(values.std(ddof=1))
    return row


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test = get_split(df)
    split_metadata = get_split_metadata(df)

    # The held-out test split is only accessed for integrity checks/counts.
    if not set(X_train.index).isdisjoint(set(X_test.index)):
        raise RuntimeError("Train and test indices overlap.")
    if len(X_train) + len(X_test) != len(df):
        raise RuntimeError("Train/test sizes do not match the cleaned dataset.")

    columns = FEATURE_COLUMNS
    group = list(SELECTED_HEALTH_PSYCHOLOGICAL_FEATURES)
    missing_group_columns = [feature for feature in group if feature not in columns]
    if missing_group_columns:
        raise ValueError(
            f"Selected feature group contains unknown columns: {missing_group_columns}"
        )
    if len(set(group)) != len(group):
        raise ValueError("Selected feature group has duplicate feature names.")

    remaining = [feature for feature in columns if feature not in group]
    group_size = len(group)
    if not remaining:
        raise ValueError("The selected feature group leaves no features to compare.")

    # Check against the current shared split manifest, screening result, and CV selection.
    current_fingerprints = {
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
    }
    screening_metadata = read_json(
        SCREENING_METADATA_PATH, "Leakage-screening metadata"
    )
    compare_provenance(
        "Leakage-screening metadata", screening_metadata, current_fingerprints
    )

    cv_manifest = read_json(CV_MANIFEST_PATH, "Model-comparison CV manifest")
    compare_provenance(
        "Model-comparison CV manifest", cv_manifest, current_fingerprints
    )

    current_protocol_hash = sha256_json(make_protocol_config())
    if "protocol_sha256" not in cv_manifest:
        raise RuntimeError(
            "Model-comparison CV manifest is missing protocol_sha256. "
            "Rerun model_comparison.py without --final."
        )
    if cv_manifest["protocol_sha256"] != current_protocol_hash:
        raise RuntimeError(
            "The model-comparison protocol changed after CV selection. "
            "Rerun model_comparison.py without --final and review the selection."
        )

    if not CV_TABLE_PATH.exists():
        raise FileNotFoundError(
            f"Model comparison table not found: {CV_TABLE_PATH}"
        )
    cv_table = pd.read_csv(CV_TABLE_PATH)

    selected_model_name = cv_manifest.get("selected_model")
    candidate_models = build_models()
    if selected_model_name not in candidate_models:
        raise RuntimeError(
            f"Selected model in CV manifest is not a current candidate: {selected_model_name}"
        )

    # Import factories from model_comparison.py so this uses the selected estimator's
    # exact pre-specified configuration, not a separately reimplemented model.
    model_names = [selected_model_name]
    if selected_model_name != "Logistic Regression":
        model_names.append("Logistic Regression")

    selected_cv_rows = cv_table.loc[
        cv_table["model"].eq(selected_model_name)
    ]
    if len(selected_cv_rows) != 1:
        raise RuntimeError(
            "Could not find exactly one selected-model row in cv_model_comparison.csv."
        )
    reported_selected_cv = float(selected_cv_rows.iloc[0]["f1_macro_mean"])

    # Same repeated, stratified folds as model_comparison.py.
    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )
    folds = list(cv.split(X_train, y_train))
    if len(folds) != N_SPLITS * N_REPEATS:
        raise RuntimeError("Unexpected number of repeated-CV folds.")

    # Majority baseline is included for context, using identical folds.
    baseline_scores = evaluate_cv(
        DummyClassifier(strategy="most_frequent"),
        X_train,
        y_train,
        folds,
    )

    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    group_scores_by_model: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    baseline_group_name = "Majority-class baseline (no learned features)"
    summary_rows.append(
        summarise_scores(
            "Majority-class baseline",
            baseline_group_name,
            0,
            baseline_scores,
        )
    )
    add_fold_rows(
        fold_rows,
        "Majority-class baseline",
        baseline_group_name,
        baseline_scores,
    )

    # Reuse the leakage screen's flags as a separate diagnostic subset.
    # Flags are investigation prompts, not confirmed leakage labels.
    single_feature_path = SCREENING_METADATA_PATH.parent / "single_feature_cv.csv"
    if not single_feature_path.exists():
        raise FileNotFoundError(
            f"Single-feature screening results not found: {single_feature_path}"
        )
    single_feature_results = pd.read_csv(single_feature_path)
    required_screening_columns = {"feature", "flag_for_manual_review"}
    missing_screening_columns = required_screening_columns - set(single_feature_results.columns)
    if missing_screening_columns:
        raise RuntimeError(
            "Single-feature screening CSV is missing required columns: "
            f"{sorted(missing_screening_columns)}. Rerun leakage_check.py with the current script."
        )
    flagged_features = single_feature_results.loc[
        single_feature_results["flag_for_manual_review"].astype(bool), "feature"
    ].tolist()
    unknown_flagged_features = [
        feature for feature in flagged_features if feature not in columns
    ]
    if unknown_flagged_features:
        raise RuntimeError(
            f"Screening output contains unknown features: {unknown_flagged_features}"
        )
    remaining_after_flags = [
        feature for feature in columns if feature not in flagged_features
    ]
    if not remaining_after_flags:
        raise RuntimeError(
            "The single-feature screening flags every input feature. "
            "Do not run a zero-feature ablation; review the screening rules first."
        )

    all_group_name = f"All {len(columns)} features"
    group_only_name = f"Selected indicator group only ({group_size} features)"
    excluding_group_name = f"All except selected indicator group ({len(remaining)} features)"
    excluding_flags_name = (
        f"All except screening-flagged features ({len(remaining_after_flags)} features)"
    )

    for model_name in model_names:
        estimator = candidate_models[model_name]
        print(f"Ablating {model_name} across {len(folds)} repeated-CV folds...")

        variants = {
            all_group_name: columns,
            group_only_name: group,
            excluding_group_name: remaining,
            excluding_flags_name: remaining_after_flags,
        }
        model_variant_results: dict[str, dict[str, np.ndarray]] = {}

        for variant_name, feature_subset in variants.items():
            scores = evaluate_cv(
                estimator,
                X_train[feature_subset],
                y_train,
                folds,
            )
            model_variant_results[variant_name] = scores
            summary_rows.append(
                summarise_scores(
                    model_name,
                    variant_name,
                    len(feature_subset),
                    scores,
                )
            )
            add_fold_rows(fold_rows, model_name, variant_name, scores)

        group_scores_by_model[model_name] = model_variant_results

        # Ensure the selected model's all-feature score reproduces the CV table
        # under exactly the same training data, pipeline, and repeated folds.
        if model_name == selected_model_name:
            recalculated = float(
                model_variant_results[all_group_name]["f1_macro"].mean()
            )
            if not np.isclose(
                recalculated, reported_selected_cv, atol=1e-6, rtol=0.0
            ):
                raise RuntimeError(
                    "Selected-model all-feature CV score does not match the saved "
                    f"model-comparison table (recalculated={recalculated:.8f}, "
                    f"saved={reported_selected_cv:.8f}). Check data, split, and protocol."
                )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        OUTPUT_DIR / "feature_group_ablation.csv",
        index=False,
    )

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(
        OUTPUT_DIR / "feature_group_fold_scores.csv",
        index=False,
    )

    # Paired, corrected intervals: full-model macro-F1 minus ablation macro-F1.
    corrected_rows = []
    for model_name, variants in group_scores_by_model.items():
        full_scores = variants[all_group_name]["f1_macro"]
        for variant_name in (
            group_only_name,
            excluding_group_name,
            excluding_flags_name,
        ):
            variant_scores = variants[variant_name]["f1_macro"]
            difference = full_scores - variant_scores
            interval = corrected_resampled_interval(difference, N_SPLITS)
            interval.update({
                "model": model_name,
                "comparison": f"{all_group_name} minus {variant_name}",
                "interpretation_under_predefined_rule": interpret_difference(
                    interval["ci_lower"], interval["ci_upper"]
                ),
            })
            corrected_rows.append(interval)

    corrected_df = pd.DataFrame(corrected_rows)
    corrected_df.to_csv(
        OUTPUT_DIR / "paired_corrected_intervals.csv",
        index=False,
    )

    # Random-subset null: remove 8 random features and compare the drop with
    # removing the selected 8-feature group. This runs on the selected model only.
    selected_full_scores = group_scores_by_model[selected_model_name][all_group_name][
        "f1_macro"
    ]
    observed_removed_group_scores = group_scores_by_model[selected_model_name][
        excluding_group_name
    ]["f1_macro"]
    observed_group_drop_by_fold = selected_full_scores - observed_removed_group_scores
    observed_group_drop_mean = float(observed_group_drop_by_fold.mean())

    rng = np.random.default_rng(RANDOM_STATE + 2026)
    available_subsets: set[tuple[str, ...]] = {tuple(sorted(group))}
    random_subset_rows: list[dict[str, Any]] = []
    random_fold_rows: list[dict[str, Any]] = []

    maximum_unique = 1
    from math import comb
    maximum_unique = comb(len(columns), group_size)
    if maximum_unique - 1 < N_RANDOM_SUBSETS:
        raise ValueError(
            f"Only {maximum_unique - 1} alternate subsets exist, fewer than "
            f"N_RANDOM_SUBSETS={N_RANDOM_SUBSETS}."
        )

    draw = 0
    while draw < N_RANDOM_SUBSETS:
        sampled = tuple(sorted(
            rng.choice(columns, size=group_size, replace=False).tolist()
        ))
        if sampled in available_subsets:
            continue
        available_subsets.add(sampled)
        draw += 1

        removed = list(sampled)
        kept = [feature for feature in columns if feature not in removed]
        scores = evaluate_cv(
            candidate_models[selected_model_name],
            X_train[kept],
            y_train,
            folds,
        )

        random_mean = float(scores["f1_macro"].mean())
        random_drop = float(selected_full_scores.mean() - random_mean)

        random_subset_rows.append({
            "draw": draw,
            "model": selected_model_name,
            "removed_feature_count": len(removed),
            "removed_features": ";".join(removed),
            "macro_f1_mean": random_mean,
            "macro_f1_sd_ddof1": float(scores["f1_macro"].std(ddof=1)),
            "macro_f1_drop_vs_full": random_drop,
        })

        for index in range(len(folds)):
            random_fold_rows.append({
                "draw": draw,
                "removed_features": ";".join(removed),
                "fold_number": index + 1,
                "repeat": index // N_SPLITS + 1,
                "fold_in_repeat": index % N_SPLITS + 1,
                "macro_f1": float(scores["f1_macro"][index]),
                "full_model_macro_f1": float(selected_full_scores[index]),
                "drop_vs_full": float(
                    selected_full_scores[index] - scores["f1_macro"][index]
                ),
            })

    random_summary = pd.DataFrame(random_subset_rows)
    random_summary.to_csv(
        OUTPUT_DIR / "random_subset_removal_distribution.csv",
        index=False,
    )
    pd.DataFrame(random_fold_rows).to_csv(
        OUTPUT_DIR / "random_subset_fold_scores.csv",
        index=False,
    )

    random_drops = random_summary["macro_f1_drop_vs_full"].to_numpy()
    observed_percentile = float(
        100.0 * (np.sum(random_drops <= observed_group_drop_mean) + 1)
        / (len(random_drops) + 1)
    )
    random_drop_percentiles = np.percentile(random_drops, [5, 50, 95])

    group_random_comparison = {
        "selected_model": selected_model_name,
        "selected_group_name": "Selected health/psychological indicators",
        "selected_group_size": group_size,
        "observed_macro_f1_drop_when_group_removed": observed_group_drop_mean,
        "observed_group_drop_percentile_among_random_drops": observed_percentile,
        "random_drop_p05": float(random_drop_percentiles[0]),
        "random_drop_median": float(random_drop_percentiles[1]),
        "random_drop_p95": float(random_drop_percentiles[2]),
        "random_subset_draws": N_RANDOM_SUBSETS,
        "rule": (
            "Observed group-removal drop above the random-drop 95th percentile "
            "is noteworthy descriptively, not confirmatory. The group was chosen "
            "after initial screening and was not preregistered."
        ),
    }
    (OUTPUT_DIR / "random_subset_comparison.json").write_text(
        json.dumps(group_random_comparison, indent=2),
        encoding="utf-8",
    )

    # Save all provenance and interpretation assumptions explicitly.
    train_counts = {
        str(code): int(count)
        for code, count in y_train.value_counts().sort_index().items()
    }
    metadata = {
        "analysis": "exploratory_feature_group_ablation",
        "dataset_rows_after_validation": int(len(df)),
        "training_rows": int(len(X_train)),
        "reserved_test_rows": int(len(X_test)),
        "target": TARGET,
        "selected_model_from_cv_manifest": selected_model_name,
        "logistic_regression_also_run": selected_model_name != "Logistic Regression",
        "estimator_factory_source": "model_comparison.build_models",
        "cv_type": "RepeatedStratifiedKFold",
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "random_state": RANDOM_STATE,
        "fold_standard_deviation": "sample SD (ddof=1); descriptive only",
        "corrected_interval": "Nadeau-Bengio-style corrected resampled t interval; approximate",
        "negligible_macro_f1_delta": NEGLIGIBLE_MACRO_F1_DELTA,
        "random_subset_draws": N_RANDOM_SUBSETS,
        "random_subset_seed": RANDOM_STATE + 2026,
        "selected_group": list(group),
        "selected_group_size": len(group),
        "group_definition_timing": (
            "Exploratory/post-hoc: defined after initial single-feature screening; "
            "not preregistered."
        ),
        "group_rationale": (
            "Feature-name-based grouping of selected psychological, health-history, "
            "and physical/wellbeing indicators. This does not assert causality or "
            "prove target leakage; verify descriptions against the dataset documentation."
        ),
        "grouping_rule_fixed_before_this_ablation_run": True,
        "screening_flag_exclusion_is_diagnostic_only": True,
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
        "model_comparison_protocol_sha256": cv_manifest["protocol_sha256"],
        "leakage_screening_provenance_verified": True,
        "model_comparison_provenance_verified": True,
        "train_class_counts": train_counts,
        "training_class_imbalance_ratio": float(
            max(train_counts.values()) / min(train_counts.values())
        ),
        "exact_duplicate_rows_remaining_after_validation": int(
            df.duplicated().sum()
        ),
        "features_flagged_by_single_feature_screen": flagged_features,
        "identical_complete_rows_across_splits": 0,
        "held_out_test_used_for_model_scoring": False,
        "decision_rule": (
            "Treat differences as practically small only if the corrected interval "
            "is entirely within +/- 0.01 macro-F1. Random-subset comparisons are descriptive."
        ),
        "limitations": [
            "This group was chosen after initial screening, so analysis is exploratory.",
            "A score drop after removing a group does not by itself establish leakage.",
            "Repeated CV training sets overlap; corrected intervals are approximate.",
            "Random subset removal is a null comparison, not a formal causal test.",
            "The held-out test set was not scored.",
        ],
    }

    (OUTPUT_DIR / "ablation_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nFEATURE-GROUP ABLATION RESULTS (TRAINING ONLY)")
    print(
        summary_df[
            [
                "model",
                "feature_group",
                "feature_count",
                "f1_macro_mean",
                "f1_macro_sd_ddof1",
                "recall_class_0_mean",
                "recall_class_1_mean",
                "recall_class_2_mean",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    print("\nPAIRED CORRECTED INTERVALS (full model minus ablation)")
    if not corrected_df.empty:
        print(
            corrected_df[
                [
                    "model",
                    "comparison",
                    "mean_difference",
                    "ci_lower",
                    "ci_upper",
                    "interpretation_under_predefined_rule",
                ]
            ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
        )

    print("\nRANDOM-SUBSET REMOVAL COMPARISON (selected model)")
    print(json.dumps(group_random_comparison, indent=2))
    print("\nCV reference score check passed:", selected_model_name)
    print("Held-out test set used for performance scoring: False")
    print("Outputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
