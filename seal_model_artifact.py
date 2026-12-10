"""Seal the already-evaluated MindMetrics AI model artifact to its provenance.

This script does NOT retrain the model, recompute test metrics, or select a
model. It verifies that the saved Logistic Regression pipeline reproduces the
already-saved test predictions, then adds a SHA-256 artifact fingerprint to the
existing CV manifest, test report, and matching test-evaluation log row.

Use this once for an existing run whose metadata predates artifact hashing.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import (
    FEATURE_COLUMNS,
    STRESS_LABELS,
    get_split,
    get_split_metadata,
    load_data,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "outputs" / "model_comparison"
MODEL_PATH = MODEL_DIR / "selected_model.joblib"
CV_MANIFEST_PATH = MODEL_DIR / "cv_selection_manifest.json"
FINAL_REPORT_PATH = MODEL_DIR / "final_test_metrics.json"
TEST_LOG_PATH = MODEL_DIR / "test_evaluation_log.csv"
PREDICTIONS_PATH = MODEL_DIR / "selected_model_test_predictions.csv"

REQUIRED_HASH_KEYS = (
    "source_dataset_sha256",
    "train_indices_sha256",
    "test_indices_sha256",
)

METRICS_TO_MATCH = (
    "n_test",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "quadratic_weighted_kappa",
    "mean_absolute_error_on_codes",
    "two_step_errors_low_high",
    "accuracy_ci95_low",
    "accuracy_ci95_high",
    "macro_f1_ci95_low",
    "macro_f1_ci95_high",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {description}: {path}") from exc
    if not isinstance(result, dict):
        raise RuntimeError(f"{description} must contain a JSON object.")
    return result


def check_report_metric_match(report_metrics: dict[str, Any], log_row: pd.Series) -> bool:
    for key in METRICS_TO_MATCH:
        if key not in report_metrics or key not in log_row.index:
            return False
        try:
            actual = float(log_row[key])
            expected = float(report_metrics[key])
        except (TypeError, ValueError):
            return False
        if not np.isclose(actual, expected, rtol=1e-10, atol=1e-12):
            return False
    return True


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved selected model not found: {MODEL_PATH}")
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(
            f"Saved test predictions not found: {PREDICTIONS_PATH}. "
            "Do not rerun final test evaluation just to seal metadata."
        )
    if not TEST_LOG_PATH.is_file():
        raise FileNotFoundError(
            f"Test evaluation log not found: {TEST_LOG_PATH}. "
            "Cannot verify this already-completed test run."
        )

    df = load_data()
    X_train, X_test, y_train, y_test = get_split(df)
    split_metadata = get_split_metadata(df)

    cv_manifest = read_json(CV_MANIFEST_PATH, "CV selection manifest")
    final_report = read_json(FINAL_REPORT_PATH, "Final test report")

    selected_cv = cv_manifest.get("selected_model")
    selected_final = final_report.get("selected_model")
    if selected_cv is None:
        raise RuntimeError("CV selection manifest is missing required key 'selected_model'.")
    if selected_final is None:
        raise RuntimeError("Final test report is missing required key 'selected_model'.")
    if selected_cv != selected_final:
        raise RuntimeError(
            f"Selected-model mismatch: CV={selected_cv!r}, final={selected_final!r}."
        )
    if selected_cv != "Logistic Regression":
        raise RuntimeError(
            f"This sealing script expects Logistic Regression, got {selected_cv!r}."
        )

    if cv_manifest.get("scikit_learn_version") != sklearn.__version__:
        raise RuntimeError(
            "scikit-learn version mismatch with CV manifest. "
            f"Recorded={cv_manifest.get('scikit_learn_version')!r}, "
            f"current={sklearn.__version__!r}. Do not load an incompatible model artifact."
        )

    current_hashes = {
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
    }

    for key in REQUIRED_HASH_KEYS:
        if key not in cv_manifest:
            raise RuntimeError(f"CV selection manifest is missing provenance key {key!r}.")
        if cv_manifest[key] != current_hashes[key]:
            raise RuntimeError(
                f"CV selection manifest provenance mismatch for {key}: "
                f"recorded={cv_manifest[key]!r}, current={current_hashes[key]!r}."
            )
        if key in final_report and final_report[key] != current_hashes[key]:
            raise RuntimeError(
                f"Final test report provenance mismatch for {key}: "
                f"recorded={final_report[key]!r}, current={current_hashes[key]!r}."
            )

    if "protocol_sha256" not in cv_manifest:
        raise RuntimeError("CV selection manifest is missing 'protocol_sha256'.")
    if (
        "protocol_sha256" in final_report
        and final_report["protocol_sha256"] != cv_manifest["protocol_sha256"]
    ):
        raise RuntimeError("Final report protocol hash does not match the CV manifest.")

    if final_report.get("test_metrics", {}).get("n_test") != len(X_test):
        raise RuntimeError(
            "Final report test-row count does not match the shared test split."
        )

    predictions_df = pd.read_csv(PREDICTIONS_PATH)
    required_prediction_columns = {
        "cleaned_row_position",
        "actual_stress_level",
        "predicted_stress_level",
    }
    if not required_prediction_columns.issubset(predictions_df.columns):
        raise RuntimeError(
            "Saved predictions are missing expected columns: "
            f"{sorted(required_prediction_columns - set(predictions_df.columns))}."
        )

    if len(predictions_df) != len(X_test):
        raise RuntimeError("Saved prediction count does not match the test split.")

    if not np.array_equal(
        predictions_df["cleaned_row_position"].to_numpy(),
        X_test.index.to_numpy(),
    ):
        raise RuntimeError("Saved prediction row positions do not match the shared test split.")

    if not np.array_equal(
        predictions_df["actual_stress_level"].to_numpy(),
        y_test.to_numpy(),
    ):
        raise RuntimeError("Saved actual labels do not match the shared test split.")

    # Verify the current saved estimator matches the persisted predictions.
    # This performs inference only; it does NOT recompute any test metrics.
    pipeline = joblib.load(MODEL_PATH)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Saved model artifact is not a scikit-learn Pipeline.")
    if "scaler" not in pipeline.named_steps or "model" not in pipeline.named_steps:
        raise RuntimeError("Model pipeline must contain 'scaler' and 'model' steps.")
    classifier = pipeline.named_steps["model"]
    if not isinstance(classifier, LogisticRegression):
        raise TypeError("Saved pipeline does not contain LogisticRegression.")
    if list(map(int, classifier.classes_)) != sorted(STRESS_LABELS):
        raise RuntimeError("Saved model class order does not match STRESS_LABELS.")

    model_feature_names = getattr(pipeline, "feature_names_in_", None)
    if model_feature_names is not None and list(model_feature_names) != FEATURE_COLUMNS:
        raise RuntimeError("Saved model feature order does not match FEATURE_COLUMNS.")

    current_predictions = pipeline.predict(X_test)
    saved_predictions = predictions_df["predicted_stress_level"].to_numpy()
    if not np.array_equal(current_predictions, saved_predictions):
        raise RuntimeError(
            "The saved model does not reproduce the persisted test predictions. "
            "The artifact will not be sealed."
        )

    log_df = pd.read_csv(TEST_LOG_PATH)
    log_required = {
        "selected_model",
        "protocol_sha256",
        *REQUIRED_HASH_KEYS,
        *METRICS_TO_MATCH,
    }
    missing_log_columns = sorted(log_required - set(log_df.columns))
    if missing_log_columns:
        raise RuntimeError(
            f"Test evaluation log is missing columns: {missing_log_columns}."
        )

    matches = []
    report_metrics = final_report.get("test_metrics")
    if not isinstance(report_metrics, dict):
        raise RuntimeError("Final test report is missing the 'test_metrics' object.")

    for row_index, row in log_df.iterrows():
        if row["selected_model"] != selected_cv:
            continue
        if row["protocol_sha256"] != cv_manifest["protocol_sha256"]:
            continue
        if any(row[key] != current_hashes[key] for key in REQUIRED_HASH_KEYS):
            continue
        if check_report_metric_match(report_metrics, row):
            matches.append(row_index)

    if not matches:
        raise RuntimeError(
            "No test-evaluation log row matches the selected model, split hashes, "
            "protocol hash, and saved test metrics. Refusing to seal an unverified artifact."
        )

    # Hash current artifact after proving it reproduces the saved predictions.
    model_hash = sha256_file(MODEL_PATH)
    for description, metadata in (
        ("CV selection manifest", cv_manifest),
        ("Final test report", final_report),
    ):
        recorded_hash = metadata.get("model_artifact_sha256")
        if recorded_hash is not None and recorded_hash != model_hash:
            raise RuntimeError(
                f"{description} has a different recorded model artifact hash. "
                "Refusing to overwrite a provenance mismatch."
            )

    for description, metadata in (
        ("CV selection manifest", cv_manifest),
        ("Final test report", final_report),
    ):
        recorded_version = metadata.get("scikit_learn_version")
        if recorded_version is not None and recorded_version != sklearn.__version__:
            raise RuntimeError(
                f"{description} scikit-learn version mismatch: "
                f"recorded={recorded_version!r}, current={sklearn.__version__!r}."
            )

    sealed_at = datetime.now(timezone.utc).isoformat()

    # This is an explicit migration for an already-completed run. No metrics are rerun.
    for key, value in current_hashes.items():
        final_report[key] = value
    final_report["protocol_sha256"] = cv_manifest["protocol_sha256"]
    final_report["model_artifact_sha256"] = model_hash
    final_report["scikit_learn_version"] = sklearn.__version__
    final_report["provenance_sealed_at_utc"] = sealed_at
    final_report["artifact_hash_note"] = (
        "Artifact hash was attached after the original final evaluation. "
        "The saved pipeline was checked to reproduce the saved test predictions; "
        "test metrics were not recalculated during sealing."
    )

    cv_manifest["model_artifact_sha256"] = model_hash
    cv_manifest["provenance_sealed_at_utc"] = sealed_at
    cv_manifest["artifact_hash_note"] = (
        "This fitted artifact hash was attached after the final evaluation run; "
        "the CV selection and protocol were not changed."
    )

    log_df["model_artifact_sha256"] = log_df.get("model_artifact_sha256", pd.Series(index=log_df.index, dtype="object"))
    log_df["artifact_hash_sealed_at_utc"] = log_df.get(
        "artifact_hash_sealed_at_utc",
        pd.Series(index=log_df.index, dtype="object"),
    )
    matching_row = matches[-1]
    log_df.at[matching_row, "model_artifact_sha256"] = model_hash
    log_df.at[matching_row, "artifact_hash_sealed_at_utc"] = sealed_at

    CV_MANIFEST_PATH.write_text(
        json.dumps(cv_manifest, indent=2), encoding="utf-8"
    )
    FINAL_REPORT_PATH.write_text(
        json.dumps(final_report, indent=2), encoding="utf-8"
    )
    log_df.to_csv(TEST_LOG_PATH, index=False)

    print("Artifact provenance sealed successfully.")
    print("Selected model:", selected_cv)
    print("Test rows verified against saved predictions:", len(predictions_df))
    print("Test metrics were NOT recalculated.")
    print("Dataset SHA-256:", current_hashes["source_dataset_sha256"])
    print("Train split SHA-256:", current_hashes["train_indices_sha256"])
    print("Test split SHA-256:", current_hashes["test_indices_sha256"])
    print("Model artifact SHA-256:", model_hash)
    print("Sealed metadata:", CV_MANIFEST_PATH, FINAL_REPORT_PATH)


if __name__ == "__main__":
    main()
