"""MindMetrics AI: repeat-CV model comparison with gated final test evaluation.

Default run:
    python model_comparison.py
    Runs training-only cross-validation, records the selection, and does not
    call predict() on the reserved test set.

Final test evaluation (only after the protocol is frozen):
    python model_comparison.py --final

The --final mode requires matching CV and leakage-screening manifests. It
appends each deliberate final evaluation to a log for transparency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (
    EXPECTED_CLASSES,
    FEATURE_COLUMNS,
    N_SPLITS,
    RANDOM_STATE,
    STRESS_LABELS,
    TARGET,
    TEST_SIZE,
    get_split,
    get_split_metadata,
    load_data,
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "model_comparison"
SCREENING_METADATA_PATH = BASE_DIR / "outputs" / "screening" / "screening_metadata.json"
CV_TABLE_PATH = OUTPUT_DIR / "cv_model_comparison.csv"
CV_FOLDS_PATH = OUTPUT_DIR / "cv_fold_scores.csv"
PAIRED_DIFF_PATH = OUTPUT_DIR / "paired_cv_differences.csv"
CV_MANIFEST_PATH = OUTPUT_DIR / "cv_selection_manifest.json"
TEST_LOG_PATH = OUTPUT_DIR / "test_evaluation_log.csv"

# Model protocol must change when candidates, hyperparameters, CV, or selection
# policy changes. --final refuses to use a stale CV manifest.
PROTOCOL_VERSION = "mindmetrics-model-comparison-v2-2026-10-24"
N_REPEATS = 5
MLP_SEED_SENSITIVITY_SEEDS = (7, 21, 42, 84, 126)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_RANDOM_STATE = 20261024
ONE_STANDARD_ERROR_RULE = True

CLASS_ORDER = tuple(sorted(EXPECTED_CLASSES))
CLASS_NAMES = tuple(STRESS_LABELS[code] for code in CLASS_ORDER)
if len(CLASS_ORDER) != len(CLASS_NAMES):
    raise ValueError("Target codes and target names are inconsistent.")

SCORING: dict[str, Any] = {
    "accuracy": "accuracy",
    "precision_macro": make_scorer(
        precision_score, average="macro", zero_division=0
    ),
    "recall_macro": make_scorer(
        recall_score, average="macro", zero_division=0
    ),
    "f1_macro": make_scorer(
        f1_score, average="macro", zero_division=0
    ),
}
for code, name in zip(CLASS_ORDER, CLASS_NAMES):
    SCORING[f"recall_class_{code}"] = make_scorer(
        recall_score, labels=[code], average="macro", zero_division=0
    )

# Pre-specified, untuned candidate configurations. This is an initial fair
# protocol comparison, not a hyperparameter search.
MODEL_CONFIG: dict[str, dict[str, Any]] = {
    "Logistic Regression": {
        "estimator": "StandardScaler + LogisticRegression",
        "max_iter": 5000,
        "solver": "lbfgs",
    },
    "Gaussian Naive Bayes": {
        "estimator": "StandardScaler + GaussianNB",
        "var_smoothing": 1e-9,
    },
    "SVC": {
        "estimator": "StandardScaler + SVC",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
    },
    "MLP Neural Network": {
        "estimator": "StandardScaler + MLPClassifier",
        "hidden_layer_sizes": [64, 32],
        "activation": "relu",
        "solver": "adam",
        "max_iter": 800,
        "early_stopping": True,
        "validation_fraction": 0.10,
        "n_iter_no_change": 25,
        "random_state": RANDOM_STATE,
    },
}

# Simplicity preference supports the project's explainability objective.
SIMPLICITY_ORDER = {
    "Logistic Regression": 1,
    "Gaussian Naive Bayes": 2,
    "SVC": 3,
    "MLP Neural Network": 4,
}


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_protocol_config() -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "model_config": MODEL_CONFIG,
        "simplicity_order": SIMPLICITY_ORDER,
        "cv": {
            "type": "RepeatedStratifiedKFold",
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "random_state": RANDOM_STATE,
        },
        "scoring": [
            "accuracy",
            "macro precision",
            "macro recall",
            "macro F1",
            "per-class recall",
        ],
        "selection_rule": "simplest model within one approximate SE of highest mean macro-F1",
        "mlp_seed_sensitivity_seeds": list(MLP_SEED_SENSITIVITY_SEEDS),
        "test_size": TEST_SIZE,
    }


def build_models() -> dict[str, Any]:
    """Build fresh estimators using the pre-specified candidate settings."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, solver="lbfgs")),
        ]),
        "Gaussian Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB(var_smoothing=1e-9)),
        ]),
        "SVC": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ]),
        "MLP Neural Network": Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                max_iter=800,
                early_stopping=True,
                validation_fraction=0.10,
                n_iter_no_change=25,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def validate_provenance(df: pd.DataFrame) -> dict[str, Any]:
    """Compare split and dataset fingerprints with the leakage-screening run."""
    if not SCREENING_METADATA_PATH.exists():
        raise FileNotFoundError(
            "Leakage-screening metadata was not found at "
            f"{SCREENING_METADATA_PATH}. Rerun leakage_check.py first."
        )

    screening = json.loads(SCREENING_METADATA_PATH.read_text(encoding="utf-8"))
    split_metadata = get_split_metadata(df)

    expected = {
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
    }
    problems = {
        key: {
            "screening": screening.get(key),
            "current": value,
        }
        for key, value in expected.items()
        if screening.get(key) != value
    }
    if problems:
        raise RuntimeError(
            "Dataset/split fingerprints do not match the leakage-screening "
            f"run: {problems}. Rerun leakage_check.py with the current common.py."
        )

    return split_metadata


def append_test_log(row: dict[str, Any]) -> None:
    """Append one deliberate test evaluation; never silently overwrite history."""
    TEST_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if TEST_LOG_PATH.exists():
        prior = pd.read_csv(TEST_LOG_PATH)
        new_row = pd.concat([prior, new_row], ignore_index=True)
    new_row.to_csv(TEST_LOG_PATH, index=False)


def bootstrap_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_name: str,
    seed: int,
    n_replicates: int = BOOTSTRAP_REPLICATES,
) -> tuple[float, float]:
    """Percentile bootstrap interval conditional on this test's predictions."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []

    for _ in range(n_replicates):
        indices = rng.integers(0, n, size=n)
        truth = y_true[indices]
        predicted = y_pred[indices]

        if metric_name == "accuracy":
            value = accuracy_score(truth, predicted)
        elif metric_name == "macro_f1":
            value = f1_score(
                truth,
                predicted,
                labels=list(CLASS_ORDER),
                average="macro",
                zero_division=0,
            )
        else:
            raise ValueError(f"Unsupported bootstrap metric: {metric_name}")
        values.append(float(value))

    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def run_mlp_seed_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Check whether MLP scores vary substantially across five seeds.

    This is a diagnostic 5-fold CV analysis. It is not used to select or tune
    the final estimator; the main selection remains the pre-specified repeated CV.
    """
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds = list(cv.split(X_train, y_train))
    rows = []

    for seed in MLP_SEED_SENSITIVITY_SEEDS:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                max_iter=800,
                early_stopping=True,
                validation_fraction=0.10,
                n_iter_no_change=25,
                random_state=seed,
            )),
        ])

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            scores = cross_validate(
                model,
                X_train,
                y_train,
                cv=folds,
                scoring=SCORING,
                n_jobs=1,
                error_score="raise",
                return_train_score=False,
            )

        warning_count = sum(
            issubclass(item.category, ConvergenceWarning)
            for item in captured
        )

        rows.append({
            "mlp_random_state": seed,
            "cv_f1_macro_mean": float(scores["test_f1_macro"].mean()),
            "cv_f1_macro_std": float(scores["test_f1_macro"].std(ddof=1)),
            "convergence_warning_count": int(warning_count),
            "fold_f1_macro": ";".join(
                f"{float(value):.8f}"
                for value in scores["test_f1_macro"]
            ),
        })

    result = pd.DataFrame(rows).sort_values("mlp_random_state")
    result.to_csv(OUTPUT_DIR / "mlp_seed_sensitivity.csv", index=False)
    return result


def run_cv_selection(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    split_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Run repeated CV only. It never predicts on the reserved test rows."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )
    folds = list(cv.split(X_train, y_train))
    if len(folds) != N_SPLITS * N_REPEATS:
        raise RuntimeError("Repeated CV did not generate the expected fold count.")

    candidate_models = build_models()
    fold_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    convergence_problems: dict[str, int] = {}

    baseline = DummyClassifier(strategy="most_frequent")
    baseline_scores = cross_validate(
        baseline,
        X_train,
        y_train,
        cv=folds,
        scoring=SCORING,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )
    baseline_f1 = baseline_scores["test_f1_macro"]

    for model_name, estimator in candidate_models.items():
        print(f"Cross-validating {model_name} across {len(folds)} folds...")
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always", ConvergenceWarning)
            scores = cross_validate(
                estimator,
                X_train,
                y_train,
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
        convergence_problems[model_name] = int(convergence_count)
        eligible = convergence_count == 0

        row: dict[str, Any] = {
            "model": model_name,
            "simplicity_rank": SIMPLICITY_ORDER[model_name],
            "convergence_warning_count": int(convergence_count),
            "eligible_for_selection": bool(eligible),
            "fold_count": int(len(folds)),
            "mean_fit_time_seconds": float(scores["fit_time"].mean()),
        }
        for metric_name in SCORING:
            key = f"test_{metric_name}"
            values = scores[key]
            row[f"{metric_name}_mean"] = float(np.mean(values))
            row[f"{metric_name}_std"] = float(np.std(values, ddof=1))
            row[f"{metric_name}_fold_values"] = ";".join(
                f"{float(value):.8f}" for value in values
            )

        summary_rows.append(row)

        for fold_number in range(len(folds)):
            fold_row = {
                "fold_number": fold_number + 1,
                "model": model_name,
            }
            for metric_name in SCORING:
                fold_row[metric_name] = float(
                    scores[f"test_{metric_name}"][fold_number]
                )
            fold_rows.append(fold_row)

    # Evaluate the MLP with five seeds separately; this diagnostic does not
    # influence the candidate selection or access the held-out test set.
    mlp_seed_results = run_mlp_seed_sensitivity(X_train, y_train)

    summary = pd.DataFrame(summary_rows)
    summary = summary.sort_values(
        ["f1_macro_mean", "simplicity_rank", "model"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    eligible = summary[summary["eligible_for_selection"]]
    if eligible.empty:
        raise RuntimeError(
            "No model completed every CV fit without convergence warnings. "
            "Review the warnings and model configuration before proceeding."
        )

    best_by_mean = eligible.iloc[0]
    best_mean = float(best_by_mean["f1_macro_mean"])
    best_std = float(best_by_mean["f1_macro_std"])
    approximate_se = best_std / np.sqrt(N_SPLITS * N_REPEATS)
    one_se_cutoff = best_mean - approximate_se

    within_one_se = eligible[
        eligible["f1_macro_mean"] >= one_se_cutoff
    ].sort_values(
        ["simplicity_rank", "model"],
        ascending=[True, True],
        kind="mergesort",
    )
    selected_name = str(within_one_se.iloc[0]["model"])

    summary["one_se_cutoff"] = one_se_cutoff
    summary["within_one_se_of_best"] = (
        summary["f1_macro_mean"] >= one_se_cutoff
    ) & summary["eligible_for_selection"]
    summary["selected_by_one_se_rule"] = summary["model"].eq(selected_name)
    summary.to_csv(CV_TABLE_PATH, index=False)

    fold_table = pd.DataFrame(fold_rows)
    fold_table.to_csv(CV_FOLDS_PATH, index=False)

    # Paired fold-by-fold score differences vs the highest-mean eligible model.
    reference_scores = fold_table.loc[
        fold_table["model"].eq(str(best_by_mean["model"])),
        ["fold_number", "f1_macro"],
    ].rename(columns={"f1_macro": "reference_f1_macro"})
    paired = fold_table.merge(reference_scores, on="fold_number", how="left")
    paired["reference_model_by_mean"] = str(best_by_mean["model"])
    paired["f1_macro_difference_vs_reference"] = (
        paired["f1_macro"] - paired["reference_f1_macro"]
    )
    paired.to_csv(PAIRED_DIFF_PATH, index=False)

    protocol_config = make_protocol_config()
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": sha256_json(protocol_config),
        "protocol_config": protocol_config,
        "scikit_learn_version": sklearn.__version__,
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
        "training_rows": int(len(X_train)),
        "reserved_test_rows": None,
        "cv_type": "RepeatedStratifiedKFold",
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "baseline_macro_f1_mean": float(np.mean(baseline_f1)),
        "highest_mean_model": str(best_by_mean["model"]),
        "highest_mean_macro_f1": best_mean,
        "highest_mean_macro_f1_std_across_folds": best_std,
        "approximate_one_se": float(approximate_se),
        "one_se_cutoff": float(one_se_cutoff),
        "selection_rule": "Choose the simplest eligible model within one approximate SE of the highest mean CV macro-F1.",
        "selected_model": selected_name,
        "convergence_warning_counts": convergence_problems,
        "candidate_hyperparameters_tuned": False,
        "mlp_seed_sensitivity_seeds": list(MLP_SEED_SENSITIVITY_SEEDS),
        "mlp_seed_sensitivity_f1_min": float(mlp_seed_results["cv_f1_macro_mean"].min()),
        "mlp_seed_sensitivity_f1_max": float(mlp_seed_results["cv_f1_macro_mean"].max()),
        "mlp_seed_sensitivity_f1_range": float(mlp_seed_results["cv_f1_macro_mean"].max() - mlp_seed_results["cv_f1_macro_mean"].min()),
        "test_set_used_for_performance_scoring": False,
        "note_on_uncertainty": (
            "Fold scores are correlated under repeated CV; the one-SE value is "
            "a pragmatic selection heuristic, not a formal confidence interval."
        ),
    }
    CV_MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\nTRAINING-ONLY REPEATED CV RESULTS")
    columns = [
        "model",
        "accuracy_mean",
        "precision_macro_mean",
        "recall_macro_mean",
        "f1_macro_mean",
        "f1_macro_std",
        "recall_class_0_mean",
        "recall_class_1_mean",
        "recall_class_2_mean",
        "convergence_warning_count",
        "eligible_for_selection",
        "within_one_se_of_best",
        "selected_by_one_se_rule",
    ]
    print(summary[columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nMajority baseline mean CV macro-F1: {np.mean(baseline_f1):.4f}")
    print(f"Highest mean CV model: {best_by_mean['model']} ({best_mean:.4f})")
    print(f"Approximate one-SE cutoff: {one_se_cutoff:.4f}")
    print(f"Selected by one-SE simplicity rule: {selected_name}")
    print("\nMLP seed sensitivity (5-fold CV; diagnostic only):")
    print(mlp_seed_results[
        ["mlp_random_state", "cv_f1_macro_mean", "cv_f1_macro_std", "convergence_warning_count"]
    ].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("No held-out test predictions were made in this mode.")
    print("CV outputs saved in:", OUTPUT_DIR)

    return manifest


def run_final_test_evaluation(
    df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    split_metadata: dict[str, Any],
) -> None:
    """Evaluate the frozen CV-selected estimator on the reserved test set."""
    if not CV_MANIFEST_PATH.exists() or not CV_TABLE_PATH.exists():
        raise FileNotFoundError(
            "No saved CV selection found. First run `python model_comparison.py` "
            "without --final, review the results, and freeze the protocol."
        )

    manifest = json.loads(CV_MANIFEST_PATH.read_text(encoding="utf-8"))
    current_protocol_hash = sha256_json(make_protocol_config())

    if manifest.get("protocol_sha256") != current_protocol_hash:
        raise RuntimeError(
            "The candidate/configuration protocol has changed since CV selection. "
            "Do not use the old selection. If the test has already been viewed, "
            "do not use it to guide further tuning."
        )

    for key, current_value in {
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
    }.items():
        if manifest.get(key) != current_value:
            raise RuntimeError(
                f"CV manifest provenance mismatch for {key}. "
                "Rerun the approved CV protocol only if the test result has not been used for tuning."
            )

    selected_name = manifest.get("selected_model")
    candidates = build_models()
    if selected_name not in candidates:
        raise RuntimeError(f"Unknown selected model in manifest: {selected_name}")

    previous_test_runs = 0
    if TEST_LOG_PATH.exists():
        try:
            previous_test_runs = len(pd.read_csv(TEST_LOG_PATH))
        except (OSError, pd.errors.EmptyDataError):
            previous_test_runs = 0
    if previous_test_runs:
        print(
            f"WARNING: test_evaluation_log.csv already contains {previous_test_runs} "
            "prior test evaluation(s). This run will append another record."
        )

    print("\nFINAL TEST MODE: evaluating the frozen selected model.")
    print("Selected model from saved CV manifest:", selected_name)
    print("Do not change candidates/hyperparameters based on these test results.")

    final_model = candidates[selected_name]
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        final_model.fit(X_train, y_train)

    convergence_count = sum(
        issubclass(item.category, ConvergenceWarning)
        for item in captured
    )
    if convergence_count:
        raise RuntimeError(
            f"Selected model emitted {convergence_count} convergence warning(s) "
            "during final training. Do not report test metrics until resolved."
        )

    # Only this explicitly requested mode predicts on X_test.
    predictions = final_model.predict(X_test)
    y_true = y_test.to_numpy()
    y_pred = np.asarray(predictions)

    metrics = {
        "n_test": int(len(y_test)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(
            y_true, y_pred, labels=list(CLASS_ORDER),
            average="macro", zero_division=0,
        )),
        "macro_recall": float(recall_score(
            y_true, y_pred, labels=list(CLASS_ORDER),
            average="macro", zero_division=0,
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=list(CLASS_ORDER),
            average="macro", zero_division=0,
        )),
        "quadratic_weighted_kappa": float(cohen_kappa_score(
            y_true, y_pred, labels=list(CLASS_ORDER), weights="quadratic",
        )),
        "mean_absolute_error_on_codes": float(mean_absolute_error(y_true, y_pred)),
        "two_step_errors_low_high": int(np.sum(np.abs(y_true - y_pred) == 2)),
    }

    accuracy_ci = bootstrap_interval(
        y_true, y_pred, "accuracy", BOOTSTRAP_RANDOM_STATE
    )
    macro_f1_ci = bootstrap_interval(
        y_true, y_pred, "macro_f1", BOOTSTRAP_RANDOM_STATE + 1
    )
    metrics["accuracy_ci95_low"] = accuracy_ci[0]
    metrics["accuracy_ci95_high"] = accuracy_ci[1]
    metrics["macro_f1_ci95_low"] = macro_f1_ci[0]
    metrics["macro_f1_ci95_high"] = macro_f1_ci[1]

    cm = confusion_matrix(y_true, y_pred, labels=list(CLASS_ORDER))
    expected_row_counts = (
        pd.Series(y_true).value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
        .to_numpy()
    )
    if not np.array_equal(cm.sum(axis=1), expected_row_counts):
        raise RuntimeError("Confusion-matrix class order/counts failed validation.")

    class_labels = [f"{code}_{STRESS_LABELS[code]}" for code in CLASS_ORDER]
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{name}" for name in class_labels],
        columns=[f"Predicted_{name}" for name in class_labels],
    )
    cm_df.to_csv(OUTPUT_DIR / "selected_model_confusion_matrix.csv")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(CLASS_ORDER),
        target_names=list(CLASS_NAMES),
        zero_division=0,
        digits=4,
    )
    (OUTPUT_DIR / "selected_model_classification_report.txt").write_text(
        report,
        encoding="utf-8",
    )

    pd.DataFrame({
        "cleaned_row_position": X_test.index,
        "actual_stress_level": y_true,
        "predicted_stress_level": y_pred,
    }).to_csv(
        OUTPUT_DIR / "selected_model_test_predictions.csv",
        index=False,
    )

    joblib.dump(final_model, OUTPUT_DIR / "selected_model.joblib")

    test_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "selected_model": selected_name,
        "protocol_sha256": manifest["protocol_sha256"],
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
        **metrics,
    }
    append_test_log(test_record)

    # Store per-class recalls in the test metrics report too.
    per_class_report = classification_report(
        y_true,
        y_pred,
        labels=list(CLASS_ORDER),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    per_class_recalls = {
        name: float(per_class_report[name]["recall"])
        for name in CLASS_NAMES
    }

    test_report = {
        "selected_model": selected_name,
        "selection_method": "repeated training CV + one-SE simplicity rule",
        "test_metrics": metrics,
        "test_per_class_recall": per_class_recalls,
        "class_order": [
            {"code": code, "name": STRESS_LABELS[code]}
            for code in CLASS_ORDER
        ],
        "limitations": [
            "Bootstrap intervals are conditional on this test set's predictions.",
            "Test data must not be used to tune or choose models.",
            "Stress-level codes are treated as ordinal only for error summaries.",
            "This is not a clinical diagnostic tool.",
        ],
    }
    (OUTPUT_DIR / "final_test_metrics.json").write_text(
        json.dumps(test_report, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL HELD-OUT TEST METRICS")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    print("\nPer-class report:")
    print(report)
    print("\nPer-class recall:", per_class_recalls)
    print("Test evaluation history appended to:", TEST_LOG_PATH)
    print("Results saved in:", OUTPUT_DIR)
    print("Keep the selected protocol frozen after inspecting these test results.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final",
        action="store_true",
        help="Run the reserved test evaluation using a frozen prior CV selection.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = get_split(df)
    split_metadata = validate_provenance(df)

    # Data validation and content-overlap checks are permitted in either mode.
    if not set(X_train.index).isdisjoint(set(X_test.index)):
        raise RuntimeError("Train and test DataFrame indices overlap.")
    if len(X_train) + len(X_test) != len(df):
        raise RuntimeError("Train/test sizes do not sum to cleaned dataset size.")

    if args.final:
        run_final_test_evaluation(
            df, X_train, X_test, y_train, y_test, split_metadata
        )
    else:
        run_cv_selection(X_train, y_train, split_metadata)


if __name__ == "__main__":
    main()
