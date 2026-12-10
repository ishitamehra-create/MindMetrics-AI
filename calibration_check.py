
"""MindMetrics AI: training-only calibration diagnostics.

Primary metrics are calculated separately for each repeated-CV repeat.
Repeat-averaged OOF scores are used only for reliability displays. This script
never scores the reserved test set, modifies the frozen model, or calibrates it.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold

from common import (
    EXPECTED_CLASSES, N_SPLITS, RANDOM_STATE, STRESS_LABELS,
    get_split, get_split_metadata, load_data,
)
from model_comparison import N_REPEATS, build_models, make_protocol_config, sha256_json

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "outputs" / "model_comparison"
OUT_DIR = ROOT / "outputs" / "calibration"
MANIFEST_PATH = MODEL_DIR / "cv_selection_manifest.json"
REPORT_PATH = MODEL_DIR / "final_test_metrics.json"
MODEL_PATH = MODEL_DIR / "selected_model.joblib"
N_BINS = 10
N_NOISE_SIMULATIONS = 1000
NOISE_RANDOM_STATE = 20261025
WILSON_Z = 1.959963984540054


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def estimator_signature(estimator: BaseEstimator) -> dict[str, Any]:
    """Fingerprint estimator classes and hyperparameters, excluding learned state."""
    def normalise(value: Any) -> Any:
        if isinstance(value, BaseEstimator):
            return estimator_signature(value)
        if isinstance(value, dict):
            return {
                str(k): normalise(v)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            }
        if isinstance(value, (tuple, list)):
            return [normalise(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return repr(value)

    return {
        "class": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
        "params": {
            k: normalise(v)
            for k, v in sorted(estimator.get_params(deep=False).items())
        },
    }


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    z2 = WILSON_Z**2
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = WILSON_Z * np.sqrt(
        p * (1 - p) / n + z2 / (4 * n**2)
    ) / denominator
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def bins(scores: np.ndarray):
    for b in range(N_BINS):
        low, high = b / N_BINS, (b + 1) / N_BINS
        if b == N_BINS - 1:
            mask = (scores >= low) & (scores <= high)
        else:
            mask = (scores >= low) & (scores < high)
        yield b, low, high, mask


def ece(scores: np.ndarray, outcomes: np.ndarray) -> float:
    result = 0.0
    for _, _, _, mask in bins(np.asarray(scores, dtype=float)):
        n = int(mask.sum())
        if n:
            result += (
                n / len(scores)
                * abs(float(scores[mask].mean()) - float(outcomes[mask].mean()))
            )
    return float(result)


def classwise_ece(
    y: np.ndarray, p: np.ndarray, codes: list[int]
) -> dict[str, float]:
    return {
        STRESS_LABELS[c]: ece(p[:, j], (y == c).astype(int))
        for j, c in enumerate(codes)
    }


def top_label_ece(y: np.ndarray, p: np.ndarray) -> float:
    return ece(p.max(axis=1), (p.argmax(axis=1) == y).astype(int))


def brier_score(
    y: np.ndarray, p: np.ndarray, codes: list[int]
) -> float:
    one_hot = np.column_stack([y == c for c in codes]).astype(float)
    # Sum convention: mean over rows of the sum of squared class errors.
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def ranked_probability_score(
    y: np.ndarray, p: np.ndarray, codes: list[int]
) -> float:
    cum_p = np.cumsum(p, axis=1)[:, :-1]
    cum_y = np.column_stack([y <= c for c in codes[:-1]]).astype(float)
    return float(np.mean(np.sum((cum_p - cum_y) ** 2, axis=1)))


def sample_labels(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(len(p))
    cols = (u[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    return np.minimum(cols, p.shape[1] - 1).astype(int)


def reliability_tables(
    y: np.ndarray, p: np.ndarray, codes: list[int]
):
    """Build reliability tables from repeat-averaged OOF scores for display only."""
    class_rows = []
    for col, code in enumerate(codes):
        scores = p[:, col]
        outcomes = (y == code).astype(int)

        for b, low, high, mask in bins(scores):
            n = int(mask.sum())
            positives = int(outcomes[mask].sum())

            if n:
                mean_score = float(scores[mask].mean())
                observed = positives / n
                ci_low, ci_high = wilson_interval(positives, n)
                gap = abs(mean_score - observed)
            else:
                mean_score = observed = ci_low = ci_high = gap = float("nan")

            class_rows.append({
                "score_source": "repeat_averaged_oof_display_only",
                "class_code": code,
                "class_label": STRESS_LABELS[code],
                "bin_index": b,
                "bin_lower": low,
                "bin_upper": high,
                "count": n,
                "positive_count": positives,
                "mean_predicted_score": mean_score,
                "observed_class_frequency": observed,
                "wilson95_low": ci_low,
                "wilson95_high": ci_high,
                "absolute_gap": gap,
            })

    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(int)
    top_rows = []

    for b, low, high, mask in bins(confidence):
        n = int(mask.sum())
        successes = int(correct[mask].sum())

        if n:
            mean_confidence = float(confidence[mask].mean())
            accuracy = successes / n
            ci_low, ci_high = wilson_interval(successes, n)
            gap = abs(mean_confidence - accuracy)
        else:
            mean_confidence = accuracy = ci_low = ci_high = gap = float("nan")

        top_rows.append({
            "score_source": "repeat_averaged_oof_display_only",
            "bin_index": b,
            "bin_lower": low,
            "bin_upper": high,
            "count": n,
            "correct_count": successes,
            "mean_top_score": mean_confidence,
            "observed_accuracy": accuracy,
            "wilson95_low": ci_low,
            "wilson95_high": ci_high,
            "absolute_gap": gap,
        })

    return pd.DataFrame(class_rows), pd.DataFrame(top_rows)


def make_plots(
    class_table: pd.DataFrame, top_table: pd.DataFrame
) -> list[Path]:
    outputs = []

    class_path = OUT_DIR / "reliability_by_class.png"
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "--", linewidth=1.2, label="Ideal reference")

    for label in ("Low", "Medium", "High"):
        sub = class_table[
            (class_table.class_label == label) & (class_table["count"] > 0)
        ].sort_values("bin_index")

        if not sub.empty:
            x = sub.mean_predicted_score.to_numpy(dtype=float)
            ax.plot(x, sub.observed_class_frequency, marker="o", label=label)
            ax.fill_between(
                x,
                sub.wilson95_low.to_numpy(dtype=float),
                sub.wilson95_high.to_numpy(dtype=float),
                alpha=0.12,
            )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean OOF score (averaged across repeats)",
        ylabel="Observed class frequency",
        title="One-vs-rest reliability — display diagnostic",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(class_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    outputs.append(class_path)

    top_path = OUT_DIR / "top_label_reliability.png"
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.plot([0, 1], [0, 1], "--", linewidth=1.2, label="Ideal reference")
    sub = top_table[top_table["count"] > 0].sort_values("bin_index")

    if not sub.empty:
        x = sub.mean_top_score.to_numpy(dtype=float)
        ax.plot(x, sub.observed_accuracy, marker="o", label="Top-label accuracy")
        ax.fill_between(
            x,
            sub.wilson95_low.to_numpy(dtype=float),
            sub.wilson95_high.to_numpy(dtype=float),
            alpha=0.15,
        )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean top-class score (averaged across repeats)",
        ylabel="Observed accuracy",
        title="Top-label reliability — display diagnostic",
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(top_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    outputs.append(top_path)

    return outputs


def main() -> None:
    for path in (MANIFEST_PATH, REPORT_PATH, MODEL_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required project file is missing: {path}")

    df = load_data()
    if df.duplicated().any():
        raise RuntimeError("Exact duplicate rows remain after shared dataset validation.")

    X_train, X_test, y_train, _unused_test_target = get_split(df)
    split_meta = get_split_metadata(df)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    if manifest.get("selected_model") != report.get("selected_model"):
        raise RuntimeError("CV manifest and final report disagree on selected model.")

    selected_name = manifest.get("selected_model")
    templates = build_models()
    if selected_name not in templates:
        raise RuntimeError(f"Unknown selected model: {selected_name}")

    protocol = make_protocol_config()
    if manifest.get("protocol_sha256") != sha256_json(protocol):
        raise RuntimeError("Model-comparison protocol hash changed after selection.")

    # Construct CV from the frozen model-comparison protocol, then cross-check
    # against the shared project constants and the stored manifest.
    cv_config = protocol.get("cv", {})

    if cv_config.get("type") != "RepeatedStratifiedKFold":
        raise RuntimeError("Expected RepeatedStratifiedKFold in frozen protocol.")

    n_splits = int(cv_config.get("n_splits", -1))
    n_repeats = int(cv_config.get("n_repeats", -1))
    cv_seed = int(cv_config.get("random_state", -1))

    if (n_splits, n_repeats, cv_seed) != (N_SPLITS, N_REPEATS, RANDOM_STATE):
        raise RuntimeError(
            "CV settings do not match the frozen protocol and shared constants."
        )

    if (manifest.get("n_splits"), manifest.get("n_repeats")) != (
        n_splits, n_repeats
    ):
        raise RuntimeError(
            "Saved manifest split/repeat counts do not match the frozen protocol."
        )

    fingerprints = {
        "source_dataset_sha256": split_meta["source_sha256"],
        "train_indices_sha256": split_meta["train_indices_sha256"],
        "test_indices_sha256": split_meta["test_indices_sha256"],
    }
    model_hash = sha256_file(MODEL_PATH)

    for name, record in (
        ("CV manifest", manifest),
        ("final report", report),
    ):
        for key, value in fingerprints.items():
            if record.get(key) != value:
                raise RuntimeError(f"{name} mismatch for {key}; stopping safely.")

        if record.get("scikit_learn_version") != sklearn.__version__:
            raise RuntimeError(f"Installed scikit-learn does not match {name}.")

        if record.get("model_artifact_sha256") != model_hash:
            raise RuntimeError(f"Saved model hash does not match {name}.")

    saved_model = joblib.load(MODEL_PATH)
    template = templates[selected_name]

    if estimator_signature(saved_model) != estimator_signature(template):
        raise RuntimeError(
            "Saved estimator/hyperparameters do not match build_models()."
        )

    estimator_hash = sha256_json(estimator_signature(template))
    codes = sorted(int(c) for c in EXPECTED_CLASSES)

    if y_train.value_counts().min() < n_splits:
        raise ValueError("Not enough training rows in a class for the CV split count.")

    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=cv_seed,
    )
    folds = list(cv.split(X_train, y_train))

    oof = np.full((n_repeats, len(X_train), len(codes)), np.nan)
    prior_oof = np.full_like(oof, np.nan)
    seen = np.zeros((n_repeats, len(X_train)), dtype=int)

    print(
        f"Training-only OOF diagnostics: {n_repeats} repeats x "
        f"{n_splits} folds = {len(folds)} fits"
    )

    for fold_idx, (fit_idx, valid_idx) in enumerate(folds):
        repeat_idx = fold_idx // n_splits
        model = clone(template)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])

        convergence = [
            str(w.message)
            for w in caught
            if issubclass(w.category, ConvergenceWarning)
        ]

        if convergence:
            raise RuntimeError(
                f"ConvergenceWarning in fold {fold_idx + 1}: "
                + " | ".join(convergence)
            )

        fold_p = model.predict_proba(X_train.iloc[valid_idx])
        fold_codes = [int(c) for c in model.named_steps["model"].classes_]
        order = [fold_codes.index(c) for c in codes]
        oof[repeat_idx, valid_idx, :] = fold_p[:, order]

        # Prior-only baseline: each validation fold uses class frequencies
        # calculated exclusively from that fold's fitting rows.
        fit_y = y_train.iloc[fit_idx].to_numpy().astype(int)
        counts = np.array([(fit_y == c).sum() for c in codes], dtype=float)
        prior_oof[repeat_idx, valid_idx, :] = counts / counts.sum()
        seen[repeat_idx, valid_idx] += 1

        if (fold_idx + 1) % n_splits == 0:
            print(f"Completed {fold_idx + 1}/{len(folds)} fits")

    if (
        not np.all(seen == 1)
        or not np.isfinite(oof).all()
        or not np.isfinite(prior_oof).all()
    ):
        raise RuntimeError("OOF coverage or finite-score check failed.")

    if not np.allclose(oof.sum(axis=2), 1, atol=1e-7):
        raise RuntimeError("OOF score rows do not sum to one.")

    if not np.allclose(prior_oof.sum(axis=2), 1, atol=1e-7):
        raise RuntimeError("Prior-only baseline rows do not sum to one.")

    y = y_train.to_numpy().astype(int)
    metric_rows = []
    repeat_macro_ece = []
    repeat_top_ece = []

    for r in range(n_repeats):
        p, base = oof[r], prior_oof[r]
        model_log = float(log_loss(y, p, labels=codes))
        base_log = float(log_loss(y, base, labels=codes))
        model_brier = brier_score(y, p, codes)
        base_brier = brier_score(y, base, codes)
        skill = float(1 - model_brier / base_brier) if base_brier > 0 else float("nan")
        model_rps = ranked_probability_score(y, p, codes)
        base_rps = ranked_probability_score(y, base, codes)
        class_ece = classwise_ece(y, p, codes)
        macro_ece = float(np.mean(list(class_ece.values())))
        top_ece = top_label_ece(y, p)

        repeat_macro_ece.append(macro_ece)
        repeat_top_ece.append(top_ece)

        metric_rows.append({
            "repeat": r + 1,
            "model_log_loss": model_log,
            "prior_only_log_loss": base_log,
            "model_brier_score_sum": model_brier,
            "prior_only_brier_score_sum": base_brier,
            "brier_skill_score_vs_prior": skill,
            "model_ranked_probability_score": model_rps,
            "prior_only_ranked_probability_score": base_rps,
            "mean_classwise_ece": macro_ece,
            "top_label_ece": top_ece,
            **{f"ece_{label.lower()}": val for label, val in class_ece.items()},
        })

    metrics_df = pd.DataFrame(metric_rows)

    # Simulated ECE noise floor: sample synthetic labels from each repeat's
    # OOF score vectors. This is a sampling-noise diagnostic, not proof of calibration.
    rng = np.random.default_rng(NOISE_RANDOM_STATE)
    noise_rows = []

    for sim in range(N_NOISE_SIMULATIONS):
        sim_class_eces = []
        sim_top_eces = []

        for r in range(n_repeats):
            sampled_y = sample_labels(oof[r], rng)
            sim_ce = classwise_ece(sampled_y, oof[r], codes)
            sim_class_eces.append(float(np.mean(list(sim_ce.values()))))
            sim_top_eces.append(top_label_ece(sampled_y, oof[r]))

        noise_rows.append({
            "simulation": sim + 1,
            "simulated_mean_classwise_ece": float(np.mean(sim_class_eces)),
            "simulated_top_label_ece": float(np.mean(sim_top_eces)),
        })

    noise_df = pd.DataFrame(noise_rows)
    observed_ece = float(np.mean(repeat_macro_ece))
    observed_top_ece = float(np.mean(repeat_top_ece))
    noise_p95 = float(noise_df.simulated_mean_classwise_ece.quantile(0.95))
    top_noise_p95 = float(noise_df.simulated_top_label_ece.quantile(0.95))

    ece_decision = (
        "ABOVE_SIMULATED_NOISE_FLOOR"
        if observed_ece > noise_p95
        else "NOT_ABOVE_SIMULATED_NOISE_FLOOR"
    )

    # Averaged probabilities are for plots only; primary metrics above use
    # each repeat separately.
    averaged_p = oof.mean(axis=0)
    averaged_log = float(log_loss(y, averaged_p, labels=codes))
    mean_repeat_log = float(metrics_df.model_log_loss.mean())
    log_gap = mean_repeat_log - averaged_log

    if log_gap < -1e-6:
        raise RuntimeError(
            "Averaged-score log loss exceeds mean repeat log loss unexpectedly."
        )

    class_table, top_table = reliability_tables(y, averaged_p, codes)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "metrics_by_repeat.csv": metrics_df,
        "reliability_by_class.csv": class_table,
        "top_label_reliability.csv": top_table,
        "calibration_noise_floor.csv": noise_df,
    }
    output_paths = []

    for filename, frame in outputs.items():
        path = OUT_DIR / filename
        frame.to_csv(path, index=False, float_format="%.10g")
        output_paths.append(path)

    averaged_df = pd.DataFrame({
        "cleaned_row_position": X_train.index.to_numpy(),
        "actual_stress_level": y,
    })

    for col, code in enumerate(codes):
        averaged_df[f"mean_score_{STRESS_LABELS[code].lower()}"] = averaged_p[:, col]

    averaged_df["note"] = (
        "Averaged across repeat-specific OOF fits; display only, not one model's output."
    )
    display_path = OUT_DIR / "oof_scores_averaged_for_display_only.csv"
    averaged_df.to_csv(display_path, index=False, float_format="%.10g")
    output_paths.append(display_path)
    output_paths.extend(make_plots(class_table, top_table))
    output_hashes = {path.name: sha256_file(path) for path in output_paths}

    summary = {
        "selected_model": selected_name,
        "protocol_sha256": manifest["protocol_sha256"],
        "protocol_config": protocol,
        "estimator_signature_sha256": estimator_hash,
        "estimator_signature_matches_saved_artifact": True,
        **fingerprints,
        "model_artifact_sha256": model_hash,
        "scikit_learn_version": sklearn.__version__,
        "training_rows": int(len(X_train)),
        "reserved_test_rows_counted_but_not_scored": int(len(X_test)),
        "exact_duplicate_rows_after_validation": int(df.duplicated().sum()),
        "cv_type": "RepeatedStratifiedKFold",
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "n_fits": len(folds),
        "primary_metrics_are_per_repeat": True,
        "metrics_mean_and_sample_sd_across_repeats": {
            col: {
                "mean": float(metrics_df[col].mean()),
                "sample_sd": float(metrics_df[col].std(ddof=1)),
            }
            for col in metrics_df.columns if col != "repeat"
        },
        "prior_only_baseline_definition": (
            "Each CV fold predicts the class frequencies from its fit portion "
            "for all rows in that fold's validation portion."
        ),
        "multiclass_brier_definition": (
            "Mean over rows of the sum across classes of squared errors between "
            "class scores and one-hot labels; lower is better."
        ),
        "brier_skill_score_definition": (
            "1 - model Brier score / fold-prior baseline Brier score; "
            "positive indicates improvement over baseline."
        ),
        "ranked_probability_score_definition": (
            "Ordinal RPS for Low < Medium < High: mean row-wise sum of squared "
            "cumulative-probability errors over K-1 boundaries; lower is better."
        ),
        "noise_floor_simulations": N_NOISE_SIMULATIONS,
        "noise_floor_random_state": NOISE_RANDOM_STATE,
        "observed_mean_classwise_ece_across_repeats": observed_ece,
        "simulated_mean_classwise_ece_95th_percentile": noise_p95,
        "classwise_ece_noise_floor_decision": ece_decision,
        "observed_mean_top_label_ece_across_repeats": observed_top_ece,
        "simulated_top_label_ece_95th_percentile": top_noise_p95,
        "top_label_ece_above_noise_floor": bool(observed_top_ece > top_noise_p95),
        "predeclared_decision_rule": (
            "If observed mean classwise ECE exceeds the simulated 95th percentile, "
            "flag possible excess miscalibration. If not, this is not proof of calibration. "
            "Keep app scores labelled as model-estimated scores, not validated real-world "
            "likelihoods, until independent calibration evidence exists."
        ),
        "averaged_oof_scores_are_display_only": True,
        "mean_single_repeat_log_loss": mean_repeat_log,
        "averaged_oof_score_log_loss_display_diagnostic_only": averaged_log,
        "mean_repeat_minus_averaged_score_log_loss": float(log_gap),
        "all_fold_fits_had_no_convergence_warning": True,
        "reliability_bins": N_BINS,
        "wilson_interval_level": 0.95,
        "output_sha256": output_hashes,
        # Backward-compatible fields for the current Streamlit app.
        "oof_log_loss": float(metrics_df["model_log_loss"].mean()),
        "multiclass_brier_score_sum": float(metrics_df["model_brier_score_sum"].mean()),
        "mean_classwise_ece": observed_ece,
        "reliability_csv_sha256": output_hashes["reliability_by_class.csv"],
        "oof_scores_csv_sha256": output_hashes["oof_scores_averaged_for_display_only.csv"],
        "note": (
            "Training-only diagnostic. No held-out test prediction, final model "
            "retraining, or calibration correction. ECE simulation is a noise "
            "diagnostic, not proof of calibration. Scores are not validated "
            "real-world likelihoods or clinical measurements."
        ),
    }

    summary_path = OUT_DIR / "calibration_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nTRAINING-ONLY CALIBRATION DIAGNOSTICS")
    print("Selected model:", selected_name)
    print("Training rows:", len(y), "| Fits:", len(folds))
    print("Estimator/hyperparameters match saved artifact: yes")
    print("Protocol SHA-256:", manifest["protocol_sha256"])
    print("\nRepeat-wise mean +/- sample SD:")

    for column in (
        "model_log_loss", "prior_only_log_loss",
        "model_brier_score_sum", "prior_only_brier_score_sum",
        "brier_skill_score_vs_prior", "model_ranked_probability_score",
        "prior_only_ranked_probability_score", "mean_classwise_ece",
        "top_label_ece",
    ):
        print(
            f"{column}: {metrics_df[column].mean():.4f} +/- "
            f"{metrics_df[column].std(ddof=1):.4f}"
        )

    print("\nObserved mean classwise ECE:", f"{observed_ece:.4f}")
    print("Simulated ECE 95th percentile:", f"{noise_p95:.4f}")
    print("Noise-floor decision:", ece_decision)
    print(
        "Top-label ECE / simulated 95th percentile:",
        f"{observed_top_ece:.4f}", "/", f"{top_noise_p95:.4f}"
    )
    print("Mean repeat log loss:", f"{mean_repeat_log:.4f}")
    print("Averaged-score log loss (display-only diagnostic):", f"{averaged_log:.4f}")
    print("Mean-repeat minus averaged-score log-loss gap:", f"{log_gap:.6f}")
    print("Saved outputs:", OUT_DIR)
    print("Summary:", summary_path)
    print("Reserved test set was not scored; final model was not retrained.")
    print("App scores should be labelled as model-estimated scores, not validated probabilities.")


if __name__ == "__main__":
    main()
