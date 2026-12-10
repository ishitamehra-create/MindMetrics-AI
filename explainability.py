"""Post-hoc SHAP explanations for the frozen MindMetrics AI model.

This script does not train, tune, select a model, or recalculate test metrics.
SHAP values explain class-specific raw decision scores, not probability points.
They do not establish causation or clinical validity. The global summaries are
computed over the reserved test inputs after model selection, for description
only; they must not be used to tune the frozen model.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import (
    EXPECTED_CLASSES,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    STRESS_LABELS,
    TARGET,
    get_split,
    get_split_metadata,
    load_data,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "outputs" / "model_comparison"
EXPLAIN_DIR = BASE_DIR / "outputs" / "explainability"
MODEL_PATH = MODEL_DIR / "selected_model.joblib"
CV_MANIFEST_PATH = MODEL_DIR / "cv_selection_manifest.json"
FINAL_METRICS_PATH = MODEL_DIR / "final_test_metrics.json"
PREDICTIONS_PATH = MODEL_DIR / "selected_model_test_predictions.csv"

ADDITIVITY_TOLERANCE = 1e-5
REQUIRED_PROVENANCE_KEYS = (
    "source_dataset_sha256",
    "train_indices_sha256",
    "test_indices_sha256",
    "protocol_sha256",
    "model_artifact_sha256",
    "scikit_learn_version",
    "selected_model",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {description}: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{description} must contain a JSON object.")
    return value


def require_provenance_keys(metadata: dict[str, Any], description: str) -> None:
    missing = [key for key in REQUIRED_PROVENANCE_KEYS if key not in metadata]
    if missing:
        raise RuntimeError(f"{description} is missing required keys: {missing}")


def normalize_shap_arrays(
    explanation: Any,
    n_samples: int,
    n_features: int,
    n_outputs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize SHAP's version-dependent multi-output shapes."""
    raw_values = explanation.values
    if isinstance(raw_values, list):
        values = np.stack([np.asarray(item) for item in raw_values], axis=-1)
    else:
        values = np.asarray(raw_values)

    expected_values_shape = (n_samples, n_features, n_outputs)
    if values.shape == (n_outputs, n_samples, n_features):
        values = np.transpose(values, (1, 2, 0))
    elif values.shape == (n_samples, n_outputs, n_features):
        values = np.transpose(values, (0, 2, 1))

    if values.shape != expected_values_shape:
        raise RuntimeError(
            f"Unexpected SHAP values shape {values.shape}; "
            f"expected {expected_values_shape}. Check the installed SHAP version."
        )

    raw_bases = explanation.base_values
    if isinstance(raw_bases, list):
        base_values = np.column_stack(
            [np.asarray(item).reshape(-1) for item in raw_bases]
        )
    else:
        base_values = np.asarray(raw_bases)

    if base_values.ndim == 1 and base_values.shape == (n_outputs,):
        base_values = np.tile(base_values, (n_samples, 1))

    if base_values.shape != (n_samples, n_outputs):
        raise RuntimeError(
            f"Unexpected SHAP base-value shape {base_values.shape}; "
            f"expected {(n_samples, n_outputs)}."
        )

    return values, base_values


def validate_provenance(
    df: pd.DataFrame,
    split_metadata: dict[str, Any],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cv_manifest = load_json(CV_MANIFEST_PATH, "CV selection manifest")
    final_report = load_json(FINAL_METRICS_PATH, "Final test metrics report")
    require_provenance_keys(cv_manifest, "CV selection manifest")
    require_provenance_keys(final_report, "Final test metrics report")

    expected = {
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
        "scikit_learn_version": sklearn.__version__,
    }
    for description, metadata in (
        ("CV selection manifest", cv_manifest),
        ("Final test metrics report", final_report),
    ):
        for key, current_value in expected.items():
            if metadata[key] != current_value:
                raise RuntimeError(
                    f"{description} provenance mismatch for {key}: "
                    f"recorded={metadata[key]!r}, current={current_value!r}."
                )

    if cv_manifest["selected_model"] != final_report["selected_model"]:
        raise RuntimeError("CV manifest and final report selected-model names differ.")
    if cv_manifest["selected_model"] != "Logistic Regression":
        raise RuntimeError(
            "This SHAP implementation supports the selected Logistic Regression model only. "
            f"Manifest contains {cv_manifest['selected_model']!r}."
        )
    if cv_manifest["protocol_sha256"] != final_report["protocol_sha256"]:
        raise RuntimeError("CV and final report protocol fingerprints differ.")
    if cv_manifest["model_artifact_sha256"] != final_report["model_artifact_sha256"]:
        raise RuntimeError("CV and final report model hashes differ.")
    if sha256_file(MODEL_PATH) != cv_manifest["model_artifact_sha256"]:
        raise RuntimeError("Saved model artifact hash does not match the CV manifest.")

    test_metrics = final_report.get("test_metrics")
    if not isinstance(test_metrics, dict) or test_metrics.get("n_test") != len(X_test):
        raise RuntimeError("Final test report does not match the current test-row count.")
    if cv_manifest.get("training_rows") != len(X_train):
        raise RuntimeError("CV manifest training-row count does not match the split.")
    if len(df) != len(X_train) + len(X_test):
        raise RuntimeError("Train/test row counts do not cover the cleaned dataset.")

    return cv_manifest, final_report


def validate_saved_predictions(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    pipeline: Pipeline,
) -> pd.DataFrame:
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(f"Saved test predictions not found: {PREDICTIONS_PATH}")

    saved = pd.read_csv(PREDICTIONS_PATH)
    required = {
        "cleaned_row_position",
        "actual_stress_level",
        "predicted_stress_level",
    }
    missing = sorted(required - set(saved.columns))
    if missing:
        raise RuntimeError(f"Saved predictions are missing columns: {missing}")
    if len(saved) != len(X_test):
        raise RuntimeError("Saved prediction count does not match the test split.")
    if not np.array_equal(saved["cleaned_row_position"].to_numpy(), X_test.index.to_numpy()):
        raise RuntimeError("Saved prediction row positions do not match the current split.")
    if not np.array_equal(saved["actual_stress_level"].to_numpy(), y_test.to_numpy()):
        raise RuntimeError("Saved actual labels do not match the current split.")
    if not np.array_equal(pipeline.predict(X_test), saved["predicted_stress_level"].to_numpy()):
        raise RuntimeError("Saved model does not reproduce persisted test predictions.")
    return saved


def save_summary_plot(values: np.ndarray, display_data: pd.DataFrame, class_name: str, path: Path) -> None:
    shap.summary_plot(
        values,
        features=display_data,
        feature_names=list(FEATURE_COLUMNS),
        max_display=15,
        show=False,
    )
    fig = plt.gcf()
    fig.set_size_inches(11, 8)
    fig.suptitle(f"SHAP Summary — {class_name} decision score", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    X_train, X_test, y_train, y_test = get_split(df)
    split_metadata = get_split_metadata(df)
    cv_manifest, final_report = validate_provenance(df, split_metadata, X_train, X_test)

    pipeline = joblib.load(MODEL_PATH)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Saved model is not a scikit-learn Pipeline.")
    if not {"scaler", "model"}.issubset(pipeline.named_steps):
        raise RuntimeError("Expected pipeline steps named 'scaler' and 'model'.")
    if not isinstance(pipeline.named_steps["model"], LogisticRegression):
        raise TypeError("Saved pipeline does not contain Logistic Regression.")
    if list(pipeline.feature_names_in_) != list(FEATURE_COLUMNS):
        raise RuntimeError("Saved model feature order does not match FEATURE_COLUMNS.")

    scaler = pipeline.named_steps["scaler"]
    classifier = pipeline.named_steps["model"]
    class_codes = [int(value) for value in classifier.classes_]
    if class_codes != sorted(STRESS_LABELS) or class_codes != sorted(EXPECTED_CLASSES):
        raise RuntimeError(f"Unexpected class order: {class_codes}.")

    saved_predictions = validate_saved_predictions(X_test, y_test, pipeline)

    # Use every training row as the shared background, eliminating sampling noise.
    background_scaled = scaler.transform(X_train)
    max_scaled_training_mean = float(np.abs(background_scaled.mean(axis=0)).max())
    if max_scaled_training_mean > 1e-7:
        raise RuntimeError(
            "The full scaled training background is not centered as expected; "
            f"maximum absolute feature mean={max_scaled_training_mean:.8g}."
        )

    masker = shap.maskers.Independent(
        background_scaled,
        max_samples=len(background_scaled),
    )
    explainer = shap.LinearExplainer(classifier, masker)

    # First, validate additivity on a seeded sample of training rows.
    rng = np.random.default_rng(RANDOM_STATE)
    verify_count = min(200, len(X_train))
    verify_positions = np.sort(rng.choice(len(X_train), size=verify_count, replace=False))
    train_verify_scaled = scaler.transform(X_train.iloc[verify_positions])
    verify_raw_explanation = explainer(train_verify_scaled)
    verify_values, verify_bases = normalize_shap_arrays(
        verify_raw_explanation,
        n_samples=verify_count,
        n_features=len(FEATURE_COLUMNS),
        n_outputs=len(class_codes),
    )
    verify_scores = np.asarray(classifier.decision_function(train_verify_scaled))
    if verify_scores.shape != (verify_count, len(class_codes)):
        raise RuntimeError(f"Unexpected training verification score shape: {verify_scores.shape}")
    verify_error = float(np.max(np.abs(verify_values.sum(axis=1) + verify_bases - verify_scores)))
    if verify_error > ADDITIVITY_TOLERANCE:
        raise RuntimeError(
            f"Training SHAP additivity check failed: {verify_error:.8g} > {ADDITIVITY_TOLERANCE}."
        )

    # Explain the already-evaluated test inputs for post-hoc interpretation only.
    X_explain = X_test.copy()
    X_explain_scaled = scaler.transform(X_explain)
    raw_explanation = explainer(X_explain_scaled)
    values, base_values = normalize_shap_arrays(
        raw_explanation,
        n_samples=len(X_explain),
        n_features=len(FEATURE_COLUMNS),
        n_outputs=len(class_codes),
    )

    decision_scores = np.asarray(classifier.decision_function(X_explain_scaled))
    if decision_scores.shape != (len(X_explain), len(class_codes)):
        raise RuntimeError(f"Unexpected decision-score shape: {decision_scores.shape}")
    max_additivity_error = float(
        np.max(np.abs(values.sum(axis=1) + base_values - decision_scores))
    )
    if max_additivity_error > ADDITIVITY_TOLERANCE:
        raise RuntimeError(
            f"Test-set SHAP additivity check failed: {max_additivity_error:.8g} > "
            f"{ADDITIVITY_TOLERANCE}."
        )

    class_names = [STRESS_LABELS[code] for code in class_codes]

    # Global mean absolute attribution. These summaries are computed on test inputs
    # after evaluation, for interpretation only; never use them to tune the model.
    importance = pd.DataFrame({"feature": FEATURE_COLUMNS})
    class_importances = []
    for index, class_name in enumerate(class_names):
        values_for_class = np.abs(values[:, :, index]).mean(axis=0)
        importance[f"mean_abs_shap_{class_name.lower()}"] = values_for_class
        class_importances.append(values_for_class)

    importance["mean_abs_shap_all_classes"] = np.mean(np.vstack(class_importances), axis=0)
    importance = importance.sort_values(
        ["mean_abs_shap_all_classes", "feature"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    global_csv_path = EXPLAIN_DIR / "shap_global_importance.csv"
    importance.to_csv(global_csv_path, index=False)

    for index, class_name in enumerate(class_names):
        save_summary_plot(
            values[:, :, index],
            X_explain,
            class_name,
            EXPLAIN_DIR / f"shap_summary_{class_name.lower()}.png",
        )

    # Use Figure directly for the custom global chart.
    global_plot_path = EXPLAIN_DIR / "shap_global_bar.png"
    global_fig = Figure(figsize=(10, 7), constrained_layout=True)
    global_ax = global_fig.subplots()
    plot_data = importance.head(15).sort_values("mean_abs_shap_all_classes", ascending=True)
    global_ax.barh(plot_data["feature"], plot_data["mean_abs_shap_all_classes"], color="#4C78A8")
    global_ax.set_title("Global SHAP Attribution Across Stress Classes")
    global_ax.set_xlabel("Mean absolute SHAP value (raw decision-score units)")
    global_ax.set_ylabel("Feature")
    global_fig.savefig(global_plot_path, dpi=180, bbox_inches="tight")

    # Deterministic local example: first row in the saved test split.
    local_position = 0
    prediction_code = int(saved_predictions.iloc[local_position]["predicted_stress_level"])
    actual_code = int(y_test.iloc[local_position])
    predicted_idx = class_codes.index(prediction_code)

    sorted_class_indices = np.argsort(decision_scores[local_position])
    runner_up_idx = int(sorted_class_indices[-2])
    runner_up_code = class_codes[runner_up_idx]

    local_table = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "raw_feature_value": X_explain.iloc[local_position].to_numpy(),
        "standardized_feature_value": X_explain_scaled[local_position],
    })
    for index, class_name in enumerate(class_names):
        local_table[f"shap_contribution_{class_name.lower()}_decision_score"] = values[local_position, :, index]

    local_table["absolute_contribution_for_predicted_class"] = np.abs(values[local_position, :, predicted_idx])
    local_csv_path = EXPLAIN_DIR / "shap_local_example.csv"
    local_table.sort_values(
        ["absolute_contribution_for_predicted_class", "feature"],
        ascending=[False, True],
        kind="mergesort",
    ).to_csv(local_csv_path, index=False)

    # Predicted class minus runner-up: this directly explains the relative score gap.
    contrast_values = values[local_position, :, predicted_idx] - values[local_position, :, runner_up_idx]
    contrast_base = base_values[local_position, predicted_idx] - base_values[local_position, runner_up_idx]
    observed_contrast = decision_scores[local_position, predicted_idx] - decision_scores[local_position, runner_up_idx]
    reconstructed_contrast = contrast_base + float(contrast_values.sum())
    contrast_error = abs(reconstructed_contrast - observed_contrast)

    if contrast_error > ADDITIVITY_TOLERANCE:
        raise RuntimeError(
            "Class-contrast SHAP additivity check failed: "
            f"{contrast_error:.8g} > {ADDITIVITY_TOLERANCE}."
        )

    contrast_table = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "raw_feature_value": X_explain.iloc[local_position].to_numpy(),
        "contrast_shap_predicted_minus_runner_up": contrast_values,
        "absolute_contrast_contribution": np.abs(contrast_values),
    }).sort_values(
        ["absolute_contrast_contribution", "feature"],
        ascending=[False, True],
        kind="mergesort",
    )
    contrast_csv_path = EXPLAIN_DIR / "shap_local_contrast.csv"
    contrast_table.to_csv(contrast_csv_path, index=False)

    contrast_plot_path = EXPLAIN_DIR / "shap_local_contrast.png"
    plot_table = contrast_table.head(12).sort_values(
        "contrast_shap_predicted_minus_runner_up", ascending=True
    )
    contrast_fig = Figure(figsize=(10, 7), constrained_layout=True)
    contrast_ax = contrast_fig.subplots()
    colors = [
        "#4C78A8" if value >= 0 else "#F28E2B"
        for value in plot_table["contrast_shap_predicted_minus_runner_up"]
    ]
    contrast_ax.barh(
        plot_table["feature"],
        plot_table["contrast_shap_predicted_minus_runner_up"],
        color=colors,
    )
    contrast_ax.axvline(0, color="#555555", linewidth=0.8)
    contrast_ax.set_title(
        f"Why {STRESS_LABELS[prediction_code]} rather than {STRESS_LABELS[runner_up_code]}?"
    )
    contrast_ax.set_xlabel(
        "Blue: raises predicted-vs-runner-up score; orange: lowers it"
    )
    contrast_plot_path.parent.mkdir(parents=True, exist_ok=True)
    contrast_fig.savefig(contrast_plot_path, dpi=180, bbox_inches="tight")

    # Save original class-specific waterfall for reference.
    shap_display = shap.Explanation(
        values=values[local_position, :, predicted_idx],
        base_values=base_values[local_position, predicted_idx],
        data=X_explain.iloc[local_position].to_numpy(),
        feature_names=list(FEATURE_COLUMNS),
    )
    shap.plots.waterfall(shap_display, max_display=15, show=False)
    waterfall_fig = plt.gcf()
    waterfall_fig.set_size_inches(11, 8)
    waterfall_fig.suptitle(
        f"SHAP Contributions to {STRESS_LABELS[prediction_code]} Decision Score",
        y=1.01,
    )
    waterfall_fig.tight_layout()
    waterfall_path = EXPLAIN_DIR / "shap_local_waterfall.png"
    waterfall_fig.savefig(waterfall_path, dpi=180, bbox_inches="tight")
    plt.close(waterfall_fig)

    # Hash every generated file the app may display or rely on.
    asset_paths = [
        global_csv_path,
        global_plot_path,
        EXPLAIN_DIR / "shap_summary_low.png",
        EXPLAIN_DIR / "shap_summary_medium.png",
        EXPLAIN_DIR / "shap_summary_high.png",
        local_csv_path,
        contrast_csv_path,
        contrast_plot_path,
        waterfall_path,
    ]
    artifact_hashes = {path.name: sha256_file(path) for path in asset_paths}

    metadata = {
        "selected_model": cv_manifest["selected_model"],
        "source_dataset_sha256": split_metadata["source_sha256"],
        "train_indices_sha256": split_metadata["train_indices_sha256"],
        "test_indices_sha256": split_metadata["test_indices_sha256"],
        "protocol_sha256": cv_manifest["protocol_sha256"],
        "model_artifact_sha256": sha256_file(MODEL_PATH),
        "scikit_learn_version": sklearn.__version__,
        "shap_version": shap.__version__,
        "target_column": TARGET,
        "class_order": [
            {"code": code, "label": STRESS_LABELS[code]}
            for code in class_codes
        ],
        "global_importance_data_source": "reserved test input rows, post-hoc after final evaluation; not used for model selection",
        "global_explained_rows": int(len(X_explain)),
        "background_rows_from_training_set": int(len(X_train)),
        "background_sampling_seed": None,
        "max_abs_scaled_training_background_mean": max_scaled_training_mean,
        "training_additivity_validation_rows": int(verify_count),
        "max_training_additivity_error": verify_error,
        "max_test_additivity_error": max_additivity_error,
        "local_contrast_additivity_error": float(contrast_error),
        "actual_stress_code": actual_code,
        "actual_stress_label": STRESS_LABELS[actual_code],
        "predicted_stress_code": prediction_code,
        "predicted_stress_label": STRESS_LABELS[prediction_code],
        "runner_up_stress_code": runner_up_code,
        "runner_up_stress_label": STRESS_LABELS[runner_up_code],
        "shap_output_space": "class-specific raw Logistic Regression decision scores, not probabilities",
        "feature_dependence_assumption": "Independent masker; correlated features may share or shift attribution",
        "test_data_used_for_metrics_or_selection_by_this_script": False,
        "test_data_used_for_posthoc_explanations": True,
        "artifact_sha256": artifact_hashes,
        "provenance_verified": True,
        "notes": [
            "This script does not train, tune, or select the model.",
            "Global importance is computed over held-out test input rows post-hoc, for interpretation only.",
            "SHAP values are score contributions, not probability points.",
            "SHAP contributions do not establish causation or clinical validity.",
            "The input features may be correlated; Independent masking can redistribute their attribution.",
        ],
    }
    (EXPLAIN_DIR / "explainability_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("SHAP explainability completed successfully.")
    print("Selected model:", cv_manifest["selected_model"])
    print("Training rows used as SHAP background:", len(X_train))
    print("Test rows explained post-hoc:", len(X_explain))
    print("Training additivity check rows:", verify_count)
    print("Max training additivity error:", f"{verify_error:.8g}")
    print("Max test additivity error:", f"{max_additivity_error:.8g}")
    print("Contrast additivity error:", f"{contrast_error:.8g}")
    print("Global plot SHA-256:", artifact_hashes[global_plot_path.name])
    print("Global CSV SHA-256:", artifact_hashes[global_csv_path.name])
    print("SHAP version:", shap.__version__)
    print("Outputs saved in:", EXPLAIN_DIR)
    print("The model was not retrained and test metrics were not recalculated.")


if __name__ == "__main__":
    main()
