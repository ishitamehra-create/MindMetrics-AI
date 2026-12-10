"""MindMetrics AI Streamlit demo.

Educational prototype only. Model outputs are uncalibrated and are not a
medical/psychological diagnosis or validated real-world risk probabilities.
"""
from __future__ import annotations

import hashlib
import json
import logging
import traceback
from logging.handlers import RotatingFileHandler
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
import streamlit as st
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from common import (
    EXPECTED_RANGES,
    FEATURE_COLUMNS,
    STRESS_LABELS,
    get_split,
    get_split_metadata,
    load_data,
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "model_comparison"
EXPLAIN_DIR = OUTPUT_DIR / "explainability"
CALIBRATION_DIR = OUTPUT_DIR / "calibration"

MODEL_PATH = MODEL_DIR / "selected_model.joblib"
CV_MANIFEST_PATH = MODEL_DIR / "cv_selection_manifest.json"
FINAL_REPORT_PATH = MODEL_DIR / "final_test_metrics.json"
SHAP_METADATA_PATH = EXPLAIN_DIR / "explainability_metadata.json"
GLOBAL_PLOT_PATH = EXPLAIN_DIR / "shap_global_bar.png"
GLOBAL_CSV_PATH = EXPLAIN_DIR / "shap_global_importance.csv"
CALIBRATION_SUMMARY_PATH = CALIBRATION_DIR / "calibration_summary.json"
RELIABILITY_CSV_PATH = CALIBRATION_DIR / "reliability_by_class.csv"
TOP_RELIABILITY_CSV_PATH = CALIBRATION_DIR / "top_label_reliability.csv"
APP_LOG_PATH = OUTPUT_DIR / "app_errors.log"
LOGO_PATH = BASE_DIR / "mindmetrics_logo.png"

CLASS_CODES = tuple(sorted(STRESS_LABELS))
CLASS_NAMES = tuple(STRESS_LABELS[code] for code in CLASS_CODES)
# Same-hue progression avoids implying that one stress category is a "good" outcome.
CLASS_PALETTE = {
    "Low": "#9CB8F4",
    "Medium": "#5F82E6",
    "High": "#303F9F",
}
CONTRIBUTION_POSITIVE = "#397BC8"
CONTRIBUTION_NEGATIVE = "#D98257"

FEATURE_LABELS = {
    "anxiety_level": "Anxiety level",
    "self_esteem": "Self-esteem score",
    "mental_health_history": "Mental health history code",
    "depression": "Depression score",
    "headache": "Headache score",
    "blood_pressure": "Blood pressure code",
    "sleep_quality": "Sleep quality score",
    "breathing_problem": "Breathing problem score",
    "noise_level": "Noise level",
    "living_conditions": "Living conditions",
    "safety": "Safety score",
    "basic_needs": "Basic needs score",
    "academic_performance": "Academic performance",
    "study_load": "Study load",
    "teacher_student_relationship": "Teacher-student relationship",
    "future_career_concerns": "Future career concerns",
    "social_support": "Social support code",
    "peer_pressure": "Peer pressure",
    "extracurricular_activities": "Extracurricular activities",
    "bullying": "Bullying score",
}

FEATURE_GROUPS = {
    "Psychological indicators": [
        "anxiety_level", "self_esteem", "mental_health_history", "depression"
    ],
    "Physical and sleep indicators": [
        "headache", "blood_pressure", "sleep_quality", "breathing_problem"
    ],
    "Environment and basic needs": [
        "noise_level", "living_conditions", "safety", "basic_needs"
    ],
    "Academic indicators": [
        "academic_performance", "study_load", "teacher_student_relationship",
        "future_career_concerns"
    ],
    "Social and activities indicators": [
        "social_support", "peer_pressure", "extracurricular_activities", "bullying"
    ],
}

st.set_page_config(page_title="MindMetrics AI", page_icon="🧠", layout="wide")

# Visual theme: calm navy + lavender + sky blue, with compact chart sizing.
st.markdown(
    """
    <style>
    :root {
      --mm-navy: #14264b;
      --mm-blue: #326bd6;
      --mm-purple: #7257d9;
      --mm-teal: #169c97;
      --mm-ink: #20365f;
      --mm-muted: #647797;
      --mm-border: #dbe5f7;
      --mm-card: rgba(255, 255, 255, .88);
    }
    [data-testid="stAppViewContainer"] {
      background: linear-gradient(135deg, #f7f9ff 0%, #eef5ff 54%, #f7f1ff 100%);
      color: var(--mm-ink);
    }
    [data-testid="stHeader"] { background: rgba(247, 249, 255, .78); }
    [data-testid="stSidebar"] {
      background: linear-gradient(180deg, #111d3b 0%, #1a3158 58%, #263f70 100%);
      border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #edf3ff; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #c5d4f2; }
    .block-container { padding-top: 1.05rem; padding-bottom: 2rem; max-width: 1540px; }
    h1, h2, h3 { color: var(--mm-navy); letter-spacing: -.025em; }
    h1 { font-weight: 800; }
    h2, h3 { font-weight: 720; }
    p, li { color: #536786; }
    div[data-testid="stMetric"] {
      background: var(--mm-card);
      border: 1px solid var(--mm-border);
      padding: 9px 12px;
      border-radius: 12px;
      box-shadow: 0 5px 18px rgba(41, 74, 132, .055);
    }
    div[data-testid="stMetricLabel"] { color: #637694; font-size: .82rem; }
    div[data-testid="stMetricValue"] { color: var(--mm-navy); font-weight: 760; font-size: 1.48rem; }
    [data-testid="stExpander"] {
      border: 1px solid var(--mm-border);
      border-radius: 13px;
      background: rgba(255,255,255,.62);
      overflow: hidden;
      margin-bottom: .3rem;
    }
    [data-testid="stExpander"] summary { color: var(--mm-navy); font-weight: 700; }
    [data-testid="stExpander"] details summary { padding-top: .52rem; padding-bottom: .52rem; }
    [data-testid="stForm"] {
      border: 1px solid var(--mm-border);
      border-radius: 16px;
      background: rgba(255,255,255,.82);
      padding: 15px 15px 10px 15px;
      box-shadow: 0 8px 24px rgba(40, 76, 139, .045);
    }
    [data-testid="stAlert"] { border-radius: 12px; }
    [data-testid="stDataFrame"] { border: 1px solid var(--mm-border); border-radius: 11px; overflow: hidden; font-size: .82rem; }
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
      border-radius: 9px; border-color: #cfddf5;
    }
    .stButton button, [data-testid="stFormSubmitButton"] button {
      background: linear-gradient(100deg, #6654d9 0%, #397de2 100%);
      color: white; border: 0; border-radius: 10px; font-weight: 700;
      min-height: 2.55rem; box-shadow: 0 5px 13px rgba(74, 93, 202, .18);
      transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton button:hover, [data-testid="stFormSubmitButton"] button:hover {
      color: white; border: 0; transform: translateY(-1px);
      box-shadow: 0 8px 16px rgba(74, 93, 202, .24);
    }
    .mm-brand-title { font-size: clamp(1.8rem, 2.3vw, 2.5rem); color: #162d5a; font-weight: 850; letter-spacing: -.045em; line-height: 1.08; }
    .mm-brand-title span { color: #7257d9; }
    .mm-brand-subtitle { color: #5d7195; font-size: .98rem; margin-top: .35rem; }
    .mm-brand-pill { text-align: right; color: #35558b; font-size: .82rem; line-height: 1.5; padding: 10px 12px; background: rgba(255,255,255,.7); border: 1px solid #dbe5fb; border-radius: 13px; }
    .mm-hero { margin: .75rem 0 1rem 0; padding: 14px 18px; border-radius: 15px; border: 1px solid #d5e2fa; background: linear-gradient(105deg, rgba(222,239,255,.94), rgba(239,232,255,.91)); color: #345581; }
    .mm-hero strong { color: #173b70; }
    .mm-side-note { padding: 12px; border-radius: 13px; background: rgba(255,255,255,.07); border: 1px solid rgba(222,234,255,.18); font-size: .82rem; line-height: 1.55; }
    .mm-section-note { color: #6b7d9d; font-size: .82rem; }
    .mm-panel-title { color: #182f5b; font-size: 1rem; font-weight: 800; margin: .02rem 0 .45rem 0; }
    .mm-mini-title { color: #35548a; font-size: .82rem; font-weight: 750; margin: .12rem 0 .32rem 0; }
    .mm-footer-note { color: #7183a3; font-size: .76rem; line-height: 1.45; }
    div[data-testid="stVerticalBlockBorderWrapper"] { background: rgba(255,255,255,.76); border-color: #dce6f8; border-radius: 15px; box-shadow: 0 5px 18px rgba(41,74,132,.035); }
    .mm-nav-link { display:block; margin:.22rem 0; padding:.54rem .62rem; border-radius:9px; color:#eaf0ff !important; text-decoration:none !important; font-size:.88rem; }
    .mm-nav-link:hover { background:rgba(135,158,255,.22); }
    @media (max-width: 900px) {
      .block-container { padding-top: .7rem; }
      .mm-brand-pill { text-align: left; margin-top: .45rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

class ExplanationVerificationError(RuntimeError):
    """Raised when a SHAP explanation fails numerical verification."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path, description: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"{description} is missing.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read {description} as valid JSON.") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"{description} must contain a JSON object.")
    return data


def log_internal_error(exc: Exception) -> None:
    """Write bounded local diagnostics when possible; never break the UI if logging fails."""
    try:
        logger = logging.getLogger("mindmetrics_ai")
        logger.setLevel(logging.ERROR)
        logger.propagate = False

        if not logger.handlers:
            try:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                handler = RotatingFileHandler(
                    APP_LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
                )
                handler.setFormatter(logging.Formatter(
                    "%(asctime)s UTC | %(levelname)s | %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                ))
                logger.addHandler(handler)
            except OSError:
                fallback = logging.StreamHandler()
                fallback.setFormatter(logging.Formatter(
                    "%(asctime)s | %(levelname)s | %(message)s"
                ))
                logger.addHandler(fallback)

        logger.error(
            "%s: %s",
            type(exc).__name__,
            exc,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
    except Exception:
        # Last-resort fallback must never raise from inside an exception handler.
        try:
            print(f"MindMetrics AI internal error: {type(exc).__name__}: {exc}")
            traceback.print_exception(type(exc), exc, exc.__traceback__)
        except Exception:
            pass


def cache_fingerprint() -> str:
    """Use inexpensive file metadata as a cache key; full hashes run on cache misses."""
    paths = [
        BASE_DIR / "app.py",
        BASE_DIR / "StressLevelDataset.csv",
        BASE_DIR / "common.py",
        BASE_DIR / "mindmetrics_logo.png",
        MODEL_PATH,
        CV_MANIFEST_PATH,
        FINAL_REPORT_PATH,
        SHAP_METADATA_PATH,
        GLOBAL_PLOT_PATH,
        GLOBAL_CSV_PATH,
        CALIBRATION_SUMMARY_PATH,
    ]

    # Include calibration files listed by the summary, without hashing their contents here.
    if CALIBRATION_SUMMARY_PATH.is_file():
        try:
            cal_meta = json.loads(
                CALIBRATION_SUMMARY_PATH.read_text(encoding="utf-8")
            )
            registered = cal_meta.get("output_sha256", {})
            if isinstance(registered, dict):
                for filename in registered:
                    if isinstance(filename, str) and Path(filename).name == filename:
                        paths.append(CALIBRATION_DIR / filename)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            # The verification step will provide the actionable error on cache miss.
            pass

    signatures = []
    for path in dict.fromkeys(paths):
        try:
            stat = path.stat()
            signatures.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
        except OSError:
            signatures.append(f"MISSING:{path.name}")

    return hashlib.sha256("|".join(signatures).encode("utf-8")).hexdigest()


def require_provenance_keys(record: dict, description: str) -> None:
    required = {
        "selected_model", "source_dataset_sha256", "train_indices_sha256",
        "test_indices_sha256", "protocol_sha256", "model_artifact_sha256",
        "scikit_learn_version",
    }
    missing = sorted(required - set(record))
    if missing:
        raise RuntimeError(f"{description} is missing required provenance fields: {missing}")


def verify_calibration_outputs(summary: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require hash-registered CSVs before any reliability data can be plotted."""
    output_hashes = summary.get("output_sha256")
    if not isinstance(output_hashes, dict) or not output_hashes:
        raise RuntimeError("Calibration output hashes are missing; rerun calibration_check.py.")

    required_files = (RELIABILITY_CSV_PATH.name, TOP_RELIABILITY_CSV_PATH.name)
    for filename in required_files:
        if filename not in output_hashes:
            raise RuntimeError(
                f"Calibration summary does not register {filename}; its plot is blocked. "
                "Rerun calibration_check.py."
            )

    verified_paths = {}
    for filename, expected_hash in output_hashes.items():
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise RuntimeError("Calibration summary contains an unsafe output filename.")
        path = CALIBRATION_DIR / filename
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise RuntimeError(f"Calibration output failed hash verification: {filename}.")
        verified_paths[filename] = path

    # Read only the exact files that were registered and successfully verified.
    reliability = pd.read_csv(verified_paths[RELIABILITY_CSV_PATH.name])
    top_reliability = pd.read_csv(verified_paths[TOP_RELIABILITY_CSV_PATH.name])
    return reliability, top_reliability


@st.cache_resource(show_spinner="Verifying the saved model and project outputs...")
def load_verified_artifacts(cache_token: str) -> dict:
    """Load only artifacts whose dataset, split, model and output hashes match."""
    del cache_token  # Streamlit uses this argument as the cache key.

    df = load_data()
    if df.duplicated().any():
        raise RuntimeError("Exact duplicate records remain after shared validation.")

    X_train, X_test, y_train, y_test = get_split(df)
    split_meta = get_split_metadata(df)

    cv_manifest = read_json(CV_MANIFEST_PATH, "CV selection manifest")
    final_report = read_json(FINAL_REPORT_PATH, "final test metrics report")
    shap_meta = read_json(SHAP_METADATA_PATH, "SHAP metadata")

    for title, record in (
        ("CV manifest", cv_manifest),
        ("Final test report", final_report),
        ("SHAP metadata", shap_meta),
    ):
        require_provenance_keys(record, title)

    expected = {
        "source_dataset_sha256": split_meta["source_sha256"],
        "train_indices_sha256": split_meta["train_indices_sha256"],
        "test_indices_sha256": split_meta["test_indices_sha256"],
        "scikit_learn_version": sklearn.__version__,
    }
    for title, record in (
        ("CV manifest", cv_manifest),
        ("Final test report", final_report),
        ("SHAP metadata", shap_meta),
    ):
        for key, value in expected.items():
            if record.get(key) != value:
                raise RuntimeError(f"{title} verification failed for {key}.")

    selected_names = {
        cv_manifest["selected_model"],
        final_report["selected_model"],
        shap_meta["selected_model"],
    }
    if len(selected_names) != 1:
        raise RuntimeError("Selected-model names differ across saved project reports.")

    protocol_hash = cv_manifest["protocol_sha256"]
    if final_report["protocol_sha256"] != protocol_hash or shap_meta["protocol_sha256"] != protocol_hash:
        raise RuntimeError("Saved model-protocol hashes do not match.")

    model_hash = sha256_file(MODEL_PATH)
    for title, record in (
        ("CV manifest", cv_manifest),
        ("Final test report", final_report),
        ("SHAP metadata", shap_meta),
    ):
        if record["model_artifact_sha256"] != model_hash:
            raise RuntimeError(f"Saved model hash does not match {title}.")

    if shap_meta.get("shap_version") != shap.__version__:
        raise RuntimeError(
            "Installed SHAP version differs from the version used for saved explanations."
        )

    shap_hashes = shap_meta.get("artifact_sha256")
    if not isinstance(shap_hashes, dict):
        raise RuntimeError("SHAP metadata is missing its artifact hash registry.")
    for path in (GLOBAL_PLOT_PATH, GLOBAL_CSV_PATH):
        expected_hash = shap_hashes.get(path.name)
        if not expected_hash or not path.is_file() or sha256_file(path) != expected_hash:
            raise RuntimeError(f"Saved SHAP asset failed hash verification: {path.name}.")

    # Check the row counts and provenance fields before making any global explanation claim.
    try:
        global_explained_rows = int(shap_meta["global_explained_rows"])
        background_rows = int(shap_meta["background_rows_from_training_set"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("SHAP metadata is missing valid global/background row counts.") from exc

    if global_explained_rows != len(X_test):
        raise RuntimeError(
            "SHAP metadata says a different number of rows were globally explained than the saved test split."
        )
    if background_rows != len(X_train):
        raise RuntimeError(
            "SHAP background row count does not match the full saved training split."
        )
    source_note = str(shap_meta.get("global_importance_data_source", ""))
    if "reserved test input rows" not in source_note or "post-hoc" not in source_note:
        raise RuntimeError("SHAP metadata does not verify that global explanations were post-hoc.")
    if shap_meta.get("test_data_used_for_posthoc_explanations") is not True:
        raise RuntimeError("SHAP metadata does not confirm the recorded explanation data source.")
    if shap_meta.get("test_data_used_for_metrics_or_selection_by_this_script") is not False:
        raise RuntimeError("SHAP metadata does not verify separation from model metrics/selection.")

    final_metrics = final_report.get("test_metrics")
    if not isinstance(final_metrics, dict):
        raise RuntimeError("Final test report has no test_metrics object.")
    for key in ("accuracy", "macro_f1", "n_test"):
        if key not in final_metrics or final_metrics[key] is None:
            raise RuntimeError(f"Final test metrics are missing required field: {key}.")
    if int(final_metrics["n_test"]) != len(X_test):
        raise RuntimeError("Final test report row count does not match the saved split.")

    recalls = final_report.get("test_per_class_recall")
    if not isinstance(recalls, dict) or any(label not in recalls for label in CLASS_NAMES):
        raise RuntimeError("Final test report is missing one or more per-class recall values.")

    pipeline = joblib.load(MODEL_PATH)
    if not isinstance(pipeline, Pipeline) or not {"scaler", "model"}.issubset(pipeline.named_steps):
        raise RuntimeError("Saved model is not the expected scaler-plus-classifier pipeline.")
    if not isinstance(pipeline.named_steps["model"], LogisticRegression):
        raise RuntimeError("The current local SHAP explanation supports Logistic Regression only.")
    if list(pipeline.feature_names_in_) != list(FEATURE_COLUMNS):
        raise RuntimeError("Saved model feature order does not match common.py.")
    if [int(c) for c in pipeline.named_steps["model"].classes_] != list(CLASS_CODES):
        raise RuntimeError("Saved model class order does not match the stress-label mapping.")

    # Additional safeguard: no identical full records should cross the split.
    train_rows = pd.concat(
        [X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1
    )
    test_rows = pd.concat(
        [X_test.reset_index(drop=True), y_test.reset_index(drop=True)], axis=1
    )
    overlap = train_rows.merge(
        test_rows.drop_duplicates(),
        on=list(FEATURE_COLUMNS) + ["stress_level"],
        how="inner",
    )
    if not overlap.empty:
        raise RuntimeError("Identical full records were detected across train and test splits.")

    calibration_summary = None
    reliability = None
    top_reliability = None
    if CALIBRATION_SUMMARY_PATH.is_file():
        calibration_summary = read_json(CALIBRATION_SUMMARY_PATH, "calibration summary")
        cal_expected = {
            **expected,
            "selected_model": cv_manifest["selected_model"],
            "protocol_sha256": protocol_hash,
            "model_artifact_sha256": model_hash,
        }
        for key, value in cal_expected.items():
            if calibration_summary.get(key) != value:
                raise RuntimeError(f"Calibration summary verification failed for {key}.")
        reliability, top_reliability = verify_calibration_outputs(calibration_summary)

    global_table = pd.read_csv(GLOBAL_CSV_PATH)
    if "feature" not in global_table.columns or "mean_abs_shap_all_classes" not in global_table.columns:
        raise RuntimeError("Global SHAP CSV does not contain the expected columns.")

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "cv_manifest": cv_manifest,
        "final_report": final_report,
        "shap_metadata": shap_meta,
        "global_importance": global_table,
        "calibration_summary": calibration_summary,
        "reliability": reliability,
        "top_reliability": top_reliability,
        "model_hash": model_hash,
    }


@st.cache_resource(show_spinner="Preparing local explanations...")
def build_cached_explainer(
    model_hash: str,
    train_split_hash: str,
    _pipeline: Pipeline,
    _X_train: pd.DataFrame,
):
    """Build SHAP from already verified model/data; hashes determine cache key."""
    del model_hash, train_split_hash
    scaler = _pipeline.named_steps["scaler"]
    classifier = _pipeline.named_steps["model"]
    background_scaled = scaler.transform(_X_train)
    max_mean = float(np.abs(background_scaled.mean(axis=0)).max())
    if max_mean > 1e-7:
        raise RuntimeError("The scaled full training background is not centered as expected.")
    masker = shap.maskers.Independent(
        background_scaled,
        max_samples=len(background_scaled),
    )
    return shap.LinearExplainer(classifier, masker), background_scaled


@st.cache_resource(show_spinner=False)
def get_ood_reference(
    model_hash: str,
    train_split_hash: str,
    _pipeline: Pipeline,
    _X_train: pd.DataFrame,
):
    """Cache a nearest-neighbour distance reference built from verified training data."""
    del model_hash, train_split_hash
    train_scaled = _pipeline.named_steps["scaler"].transform(_X_train)
    if len(train_scaled) < 2:
        raise RuntimeError("At least two training rows are required for novelty checks.")

    # Querying kneighbors with X=None excludes each training row from its own neighbors.
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(train_scaled)
    leave_one_out_distances = nn.kneighbors(X=None, return_distance=True)[0][:, 0]
    threshold = float(np.quantile(leave_one_out_distances, 0.95))
    return nn, threshold


def normalise_local_shap(explanation, n_features: int, n_classes: int):
    values = np.asarray(explanation.values)
    if values.shape == (n_classes, 1, n_features):
        values = np.transpose(values, (1, 2, 0))
    elif values.shape == (1, n_classes, n_features):
        values = np.transpose(values, (0, 2, 1))
    if values.shape != (1, n_features, n_classes):
        raise RuntimeError(f"Unexpected local SHAP value dimensions: {values.shape}")

    base_values = np.asarray(explanation.base_values)
    if base_values.ndim == 1 and base_values.shape[0] == n_classes:
        base_values = base_values.reshape(1, -1)
    if base_values.shape != (1, n_classes):
        raise RuntimeError(f"Unexpected local SHAP base-value dimensions: {base_values.shape}")
    return values, base_values


def display_number(value, fmt: str = ".4f") -> str:
    try:
        if value is None or pd.isna(value):
            return "n/a"
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return "n/a"


def show_top_kpis(assets: dict) -> None:
    """Display the core saved test metrics in a compact KPI row."""
    metrics = assets["final_report"]["test_metrics"]
    summary = assets["calibration_summary"]
    observed_ece = summary.get("observed_mean_classwise_ece_across_repeats") if summary else None
    threshold = summary.get("simulated_mean_classwise_ece_95th_percentile") if summary else None

    cols = st.columns(4, gap="small")
    cols[0].metric("Test accuracy", f"{float(metrics['accuracy']):.1%}")
    cols[1].metric("Macro-F1", f"{float(metrics['macro_f1']):.1%}")
    cols[2].metric("Test records", str(int(metrics["n_test"])))

    if observed_ece is not None and threshold is not None:
        observed_ece = float(observed_ece)
        threshold = float(threshold)
        relation = "above noise floor" if observed_ece > threshold else "not above noise floor"
        cols[3].metric(
            f"Mean classwise ECE · {relation}",
            f"{observed_ece:.4f}",
            delta=f"Reference threshold: {threshold:.4f}",
            delta_color="off",
        )
    else:
        cols[3].metric("Calibration", "Not checked")


def show_performance_panel(assets: dict) -> None:
    report = assets["final_report"]
    metrics = report["test_metrics"]
    counts = assets["y_test"].value_counts().reindex(CLASS_CODES, fill_value=0)
    recall_map = report["test_per_class_recall"]

    with st.container(border=True):
        st.markdown('<div class="mm-panel-title">📊 Model performance</div>', unsafe_allow_html=True)
        st.markdown('<div class="mm-mini-title">Per-class recall · held-out test set</div>', unsafe_allow_html=True)
        frame = pd.DataFrame({
            "Category": [STRESS_LABELS[code] for code in CLASS_CODES],
            "Test records": [int(counts.loc[code]) for code in CLASS_CODES],
            "Recall": [float(recall_map[STRESS_LABELS[code]]) for code in CLASS_CODES],
        })
        st.dataframe(
            frame.style.format({"Recall": "{:.1%}"}),
            hide_index=True,
            width="stretch",
            height=158,
        )
        small_cols = st.columns(2, gap="small")
        if metrics.get("accuracy_ci95_low") is not None and metrics.get("accuracy_ci95_high") is not None:
            small_cols[0].caption(
                f"Accuracy 95% CI: {float(metrics['accuracy_ci95_low']):.1%}–{float(metrics['accuracy_ci95_high']):.1%}"
            )
        if metrics.get("macro_f1_ci95_low") is not None and metrics.get("macro_f1_ci95_high") is not None:
            small_cols[1].caption(
                f"Macro-F1 95% CI: {float(metrics['macro_f1_ci95_low']):.1%}–{float(metrics['macro_f1_ci95_high']):.1%}"
            )
        if metrics.get("accuracy_ci95_low") is None or metrics.get("accuracy_ci95_high") is None:
            small_cols[0].caption("Accuracy interval: not available in the saved report.")
        if metrics.get("macro_f1_ci95_low") is None or metrics.get("macro_f1_ci95_high") is None:
            small_cols[1].caption("Macro-F1 interval: not available in the saved report.")
        st.markdown(
            '<div class="mm-footer-note">Results describe the saved test split. They do not guarantee performance on new populations, and the dataset labels are not clinical diagnoses.</div>',
            unsafe_allow_html=True,
        )


def show_calibration_panel(assets: dict) -> None:
    summary = assets["calibration_summary"]
    reliability = assets["reliability"]
    top_reliability = assets["top_reliability"]

    with st.container(border=True):
        st.markdown('<div class="mm-panel-title">🧭 Calibration diagnostics <span style="font-size:.76rem;font-weight:500;color:#7584a0">(training-only)</span></div>', unsafe_allow_html=True)
        if summary is None:
            st.info(
                "Calibration diagnostics are not available yet. Outputs remain uncalibrated model scores. "
                "Run calibration_check.py to generate diagnostics."
            )
            return

        repeat_stats = summary.get("metrics_mean_and_sample_sd_across_repeats", {})

        def formatted_stat(key: str) -> str:
            item = repeat_stats.get(key)
            if not isinstance(item, dict) or item.get("mean") is None:
                return "n/a"
            mean_text = display_number(item.get("mean"))
            sd_text = display_number(item.get("sample_sd"))
            return f"{mean_text} ± {sd_text}" if sd_text != "n/a" else f"{mean_text} ± n/a"

        metric_cols = st.columns(3, gap="small")
        metric_cols[0].metric("Log loss", formatted_stat("model_log_loss"))
        metric_cols[1].metric("Brier score", formatted_stat("model_brier_score_sum"))
        metric_cols[2].metric("Mean classwise ECE", formatted_stat("mean_classwise_ece"))

        observed = summary.get("observed_mean_classwise_ece_across_repeats")
        threshold = summary.get("simulated_mean_classwise_ece_95th_percentile")
        stored_decision = summary.get("classwise_ece_noise_floor_decision")

        if observed is None or threshold is None:
            st.warning("Calibration decision unavailable: the observed ECE or simulated threshold is missing.")
        else:
            observed = float(observed)
            threshold = float(threshold)
            numeric_decision = "ABOVE_SIMULATED_NOISE_FLOOR" if observed > threshold else "NOT_ABOVE_SIMULATED_NOISE_FLOOR"
            if stored_decision is not None and stored_decision != numeric_decision:
                st.error("Calibration metadata conflicts with the numeric values; the direct comparison is used.")
            elif stored_decision is None:
                st.warning("The saved calibration decision is missing; using a direct numeric comparison.")

            if observed > threshold:
                st.warning(
                    f"Observed ECE ({observed:.4f}) exceeds the simulated noise threshold ({threshold:.4f}). "
                    "This suggests possible excess miscalibration; use model-score wording, not calibrated-probability wording."
                )
            else:
                st.info(
                    f"Observed ECE ({observed:.4f}) is not above the simulated threshold ({threshold:.4f}). "
                    "This does not prove calibration; outputs remain uncalibrated scores."
                )

        st.markdown('<div class="mm-mini-title">Reliability checks</div>', unsafe_allow_html=True)
        chart_cols = st.columns(2, gap="small")

        with chart_cols[0]:
            class_rows = reliability.dropna(subset=["mean_predicted_score", "observed_class_frequency"])
            fig = Figure(figsize=(3.6, 2.35), constrained_layout=True)
            ax = fig.subplots()
            ax.plot([0, 1], [0, 1], "--", color="#8792a8", linewidth=1, label="Ideal")
            palette = CLASS_PALETTE
            for label in CLASS_NAMES:
                part = class_rows[class_rows["class_label"] == label].sort_values("bin_index")
                if not part.empty:
                    x = part["mean_predicted_score"].to_numpy(dtype=float)
                    y = part["observed_class_frequency"].to_numpy(dtype=float)
                    ax.plot(x, y, marker="o", markersize=2.7, linewidth=1.2, label=label, color=palette.get(label))
                    if {"wilson95_low", "wilson95_high"}.issubset(part.columns):
                        ax.fill_between(x, part["wilson95_low"].to_numpy(dtype=float), part["wilson95_high"].to_numpy(dtype=float), color=palette.get(label), alpha=.10)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean OOF score", ylabel="Observed frequency")
            ax.tick_params(labelsize=7)
            ax.grid(alpha=.18)
            ax.legend(fontsize=6.5, frameon=False, loc="best")
            st.pyplot(fig, width="content")
            st.caption("One-vs-rest · averaged OOF scores. Low → Medium → High use progressively darker blue shades.")

        with chart_cols[1]:
            top_rows = top_reliability.dropna(subset=["mean_top_score", "observed_accuracy"]).sort_values("bin_index")
            fig_top = Figure(figsize=(3.6, 2.35), constrained_layout=True)
            ax_top = fig_top.subplots()
            ax_top.plot([0, 1], [0, 1], "--", color="#8792a8", linewidth=1, label="Ideal")
            if not top_rows.empty:
                x = top_rows["mean_top_score"].to_numpy(dtype=float)
                y = top_rows["observed_accuracy"].to_numpy(dtype=float)
                ax_top.plot(x, y, marker="o", markersize=2.7, linewidth=1.2, color="#755fe3", label="Observed")
                if {"wilson95_low", "wilson95_high"}.issubset(top_rows.columns):
                    ax_top.fill_between(x, top_rows["wilson95_low"].to_numpy(dtype=float), top_rows["wilson95_high"].to_numpy(dtype=float), color="#755fe3", alpha=.12)
            ax_top.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean top-class score", ylabel="Observed accuracy")
            ax_top.tick_params(labelsize=7)
            ax_top.grid(alpha=.18)
            ax_top.legend(fontsize=6.5, frameon=False, loc="best")
            st.pyplot(fig_top, width="content")
            st.caption("Top-label · averaged OOF scores")

        st.markdown(
            '<div class="mm-footer-note">Repeat-level metrics are primary. Averaged OOF scores are used only for reliability plots and do not represent one single fitted model. The simulation is a noise diagnostic, not proof of calibration.</div>',
            unsafe_allow_html=True,
        )


def format_global_importance(table: pd.DataFrame) -> pd.DataFrame:
    display = table.copy()
    display["feature"] = display["feature"].map(
        lambda value: FEATURE_LABELS.get(str(value), str(value))
    )
    rename = {
        "feature": "Feature",
        "mean_abs_shap_low": "Mean |SHAP| — Low",
        "mean_abs_shap_medium": "Mean |SHAP| — Medium",
        "mean_abs_shap_high": "Mean |SHAP| — High",
        "mean_abs_shap_all_classes": "Mean |SHAP| — all classes",
    }
    display = display.rename(columns=rename)
    if "Mean |SHAP| — all classes" in display.columns:
        display = display.sort_values("Mean |SHAP| — all classes", ascending=False)
    return display



def render_branding() -> None:
    """Render compact branding and real in-page navigation links."""
    with st.sidebar:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=84)
        else:
            st.markdown("# 🧠")
        st.markdown(
            '<div style="font-size:1.3rem;font-weight:850;line-height:1.15;">MindMetrics <span style="color:#b8adff;">AI</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Explore labels · Inspect model behaviour")
        st.divider()
        st.markdown(
            '<nav aria-label="Dashboard sections">'
            '<a class="mm-nav-link" href="#overview">⌂ &nbsp; Overview</a>'
            '<a class="mm-nav-link" href="#model-performance">▥ &nbsp; Model performance</a>'
            '<a class="mm-nav-link" href="#calibration-diagnostics">◉ &nbsp; Calibration diagnostics</a>'
            '<a class="mm-nav-link" href="#student-prediction">⚙ &nbsp; Student prediction</a>'
            '<a class="mm-nav-link" href="#prediction-explanation">✦ &nbsp; Explainability (SHAP)</a>'
            '<a class="mm-nav-link" href="#global-explanation">◎ &nbsp; Global explanation</a>'
            '</nav>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="mm-side-note"><b>Educational demo only</b><br>Explore dataset-defined stress categories. Outputs are uncalibrated scores, not a medical diagnosis or validated real-world risk estimate.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="margin-top:1.2rem;text-align:center;color:#c3d1f2;font-size:.8rem;line-height:1.7;">Data patterns<br>Model predictions<br>Feature explanations<br><span style="color:#8f8ae7;">♡</span></div>',
            unsafe_allow_html=True,
        )

    title_col, badge_col = st.columns([0.68, 0.32], gap="small")
    with title_col:
        st.markdown(
            '<div class="mm-brand-title">MindMetrics <span>AI</span></div>'
            '<div class="mm-brand-subtitle">Explainable Student Stress-Level Classification</div>',
            unsafe_allow_html=True,
        )
    with badge_col:
        st.markdown(
            '<div class="mm-brand-pill">🎓 &nbsp; Educational prototype<br>'
            '<span style="color:#7182a2;">Dataset labels · Model outputs · SHAP explanations</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="mm-hero"><div style="font-size:1.12rem;font-weight:850;color:#173b70;">Explore dataset-defined stress categories</div>'
        '<div style="margin-top:4px;">Inspect Logistic Regression outputs and post-hoc SHAP explanations for a selected input.</div>'
        '<div style="font-size:.8rem;margin-top:7px;color:#6b7fa4;">Educational demo only — not a medical or psychological diagnosis.</div></div>',
        unsafe_allow_html=True,
    )


def render_input_form(X_train: pd.DataFrame) -> tuple[bool, dict[str, int]]:
    """Render compact grouped input controls and return the submitted values."""
    input_values: dict[str, int] = {}
    with st.container(border=True):
        st.markdown('<div class="mm-panel-title">🎛️ Student input values</div>', unsafe_allow_html=True)
        st.caption(
            "Use integer codes and ranges from the source dataset; these are not a validated questionnaire. "
            "All 20 features enter every prediction. Collapsed groups still use the displayed defaults "
            "(rounded training-set medians) unless you change them."
        )
        with st.form("mindmetrics_input_form"):
            for group_index, (group_name, group_features) in enumerate(FEATURE_GROUPS.items()):
                with st.expander(f"{group_name} · {len(group_features)} features", expanded=(group_index == 0)):
                    columns = st.columns(2, gap="small")
                    for index, feature in enumerate(group_features):
                        minimum, maximum = EXPECTED_RANGES[feature]
                        allowed = list(range(int(minimum), int(maximum) + 1))
                        median_default = int(round(float(X_train[feature].median())))
                        label = FEATURE_LABELS[feature]
                        with columns[index % 2]:
                            if len(allowed) <= 3:
                                default_index = allowed.index(median_default) if median_default in allowed else 0
                                input_values[feature] = st.selectbox(
                                    label,
                                    options=allowed,
                                    index=default_index,
                                    format_func=lambda value: f"Code {value}",
                                    key=f"input_{feature}",
                                    help=f"Allowed dataset codes: {allowed}",
                                )
                            else:
                                input_values[feature] = st.slider(
                                    label,
                                    min_value=int(minimum),
                                    max_value=int(maximum),
                                    value=max(int(minimum), min(int(maximum), median_default)),
                                    step=1,
                                    key=f"input_{feature}",
                                    help=f"Dataset code range: {minimum} to {maximum}",
                                )
            submitted = st.form_submit_button(
                "✨ Predict dataset category",
                type="primary",
                width="stretch",
            )
    return submitted, input_values


def render_prediction_panel(assets: dict, input_df: pd.DataFrame) -> tuple[int, np.ndarray]:
    """Display prediction and compact uncalibrated model outputs."""
    pipeline = assets["pipeline"]
    classifier = pipeline.named_steps["model"]
    model_hash = assets["model_hash"]
    train_hash = assets["shap_metadata"]["train_indices_sha256"]
    X_train = assets["X_train"]
    scaler = pipeline.named_steps["scaler"]

    predicted_code = int(pipeline.predict(input_df)[0])
    predicted_label = STRESS_LABELS[predicted_code]
    model_outputs = pipeline.predict_proba(input_df)[0]
    class_codes = [int(code) for code in classifier.classes_]

    with st.container(border=True):
        st.markdown('<div class="mm-panel-title">🎯 Prediction output</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="padding:14px;border:1px solid #d8e7fb;border-radius:13px;background:linear-gradient(105deg,#eef8ff,#f4efff);">'
            f'<div style="color:#647b9d;font-size:.82rem;">Predicted dataset category</div>'
            f'<div style="font-size:1.8rem;font-weight:850;color:#203d70;">{predicted_label}</div>'
            f'<div style="font-size:.75rem;color:#687da0;">Uncalibrated model output</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="mm-mini-title">Model outputs (0–1; predict_proba)</div>', unsafe_allow_html=True)
        score_rows = []
        palette = CLASS_PALETTE
        for index, code in enumerate(class_codes):
            label = STRESS_LABELS[code]
            score_rows.append({
                "Category": label,
                "Model output": float(model_outputs[index]),
            })
        score_table = pd.DataFrame(score_rows)
        score_table["Category"] = pd.Categorical(
            score_table["Category"], categories=list(CLASS_NAMES), ordered=True
        )
        score_table = score_table.sort_values("Category")
        for _, row in score_table.iterrows():
            label = str(row["Category"])
            value = float(row["Model output"])
            st.markdown(
                f'<div style="display:grid;grid-template-columns:4.4rem 1fr 3.4rem;gap:.45rem;align-items:center;margin:.33rem 0;">'
                f'<span style="color:#435d88;font-size:.83rem;">{label}</span>'
                f'<div style="height:10px;background:#e7edf8;border-radius:99px;overflow:hidden;">'
                f'<div style="height:10px;width:{max(0,min(1,value))*100:.2f}%;background:{palette.get(label,"#557bd4")};border-radius:99px;"></div></div>'
                f'<span style="text-align:right;font-size:.82rem;font-weight:750;color:#243f70;">{value:.3f}</span></div>',
                unsafe_allow_html=True,
            )

        fig = Figure(figsize=(3.5, 1.95), constrained_layout=True)
        ax = fig.subplots()
        categories = [str(value) for value in score_table["Category"]]
        vals = score_table["Model output"].to_numpy(dtype=float)
        ax.bar(categories, vals, color=[palette.get(label, "#557bd4") for label in categories], width=.55)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Model output", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
        st.pyplot(fig, width="content")
        st.caption("Outputs are not validated real-world likelihoods or stress-risk percentages.")

    # A training-distance novelty check, based only on the training split.
    try:
        nearest_model, distance_threshold = get_ood_reference(
            model_hash, train_hash, pipeline, X_train
        )
        scaled_input = scaler.transform(input_df[FEATURE_COLUMNS])
        nearest_distance = float(
            nearest_model.kneighbors(scaled_input, n_neighbors=1, return_distance=True)[0][0, 0]
        )
        if nearest_distance > distance_threshold:
            st.warning("This input is unusually far from training examples; the model may be extrapolating.")
        else:
            st.caption("The input is within the training-distance threshold; this does not prove it is representative.")
        st.caption(
            f"Novelty check: nearest scaled-training distance {nearest_distance:.3f}; threshold {distance_threshold:.3f}. "
            "The threshold is the 95th percentile of training leave-one-out distances, so about 5% of those reference "
            "distances exceed it by design. This is a heuristic, not a model-confidence measure."
        )
    except Exception as exc:
        log_internal_error(exc)
        st.caption("Training-distance check unavailable; prediction is unchanged.")

    return predicted_code, model_outputs


def render_local_explanation(assets: dict, input_df: pd.DataFrame, predicted_code: int) -> None:
    """Show a compact SHAP contrast chart and a checked additivity equation."""
    pipeline = assets["pipeline"]
    X_train = assets["X_train"]
    classifier = pipeline.named_steps["model"]
    scaler = pipeline.named_steps["scaler"]
    class_codes = [int(code) for code in classifier.classes_]

    with st.container(border=True):
        st.markdown('<div class="mm-panel-title">💡 Why this category?</div>', unsafe_allow_html=True)
        st.caption("SHAP contribution to the predicted class versus the runner-up (raw decision-score scale).")
        try:
            explainer, scaled_background = build_cached_explainer(
                assets["model_hash"], assets["shap_metadata"]["train_indices_sha256"], pipeline, X_train
            )
            if float(np.abs(scaled_background.mean(axis=0)).max()) > 1e-7:
                raise ExplanationVerificationError("Training background centering check failed.")

            scaled_input = scaler.transform(input_df[FEATURE_COLUMNS])
            explanation = explainer(scaled_input)
            shap_values, base_values = normalise_local_shap(
                explanation, len(FEATURE_COLUMNS), len(class_codes)
            )
            decision_scores = np.asarray(classifier.decision_function(scaled_input))
            if decision_scores.shape != (1, len(class_codes)):
                raise RuntimeError("Unexpected raw decision-score shape.")

            reconstructed = shap_values.sum(axis=1) + base_values
            additivity_error = float(np.max(np.abs(reconstructed - decision_scores)))
            if additivity_error > 1e-5:
                raise ExplanationVerificationError(
                    f"SHAP additivity check failed; max error={additivity_error:.8g}."
                )

            predicted_index = class_codes.index(predicted_code)
            ranked_indices = np.argsort(decision_scores[0])[::-1]
            runner_up_index = next(int(index) for index in ranked_indices if int(index) != predicted_index)
            runner_up_code = class_codes[runner_up_index]
            contrast_values = shap_values[0, :, predicted_index] - shap_values[0, :, runner_up_index]
            contrast_base = float(base_values[0, predicted_index] - base_values[0, runner_up_index])
            score_gap = float(decision_scores[0, predicted_index] - decision_scores[0, runner_up_index])
            contribution_sum = float(contrast_values.sum())
            contrast_error = abs(contrast_base + contribution_sum - score_gap)

            if contrast_error > 1e-5:
                raise ExplanationVerificationError(
                    f"Predicted-vs-runner-up contrast check failed; error={contrast_error:.8g}."
                )

            table = pd.DataFrame({
                "Feature": [FEATURE_LABELS[feature] for feature in FEATURE_COLUMNS],
                "Dataset code": input_df.iloc[0][FEATURE_COLUMNS].to_numpy(),
                "SHAP contribution": contrast_values,
            })
            table["Absolute contribution"] = table["SHAP contribution"].abs()
            table = table.sort_values(["Absolute contribution", "Feature"], ascending=[False, True], kind="mergesort")
            top = table.head(10).sort_values("SHAP contribution")
            colors = [CONTRIBUTION_POSITIVE if value >= 0 else CONTRIBUTION_NEGATIVE for value in top["SHAP contribution"]]

            fig = Figure(figsize=(4.5, 3.0), constrained_layout=True)
            ax = fig.subplots()
            ax.barh(top["Feature"], top["SHAP contribution"], color=colors)
            ax.axvline(0, color="#7d8aa4", linewidth=.8)
            ax.set_xlabel("Decision-score gap contribution", fontsize=8)
            ax.set_title(f"{STRESS_LABELS[predicted_code]} vs {STRESS_LABELS[runner_up_code]}", fontsize=10)
            ax.tick_params(axis="both", labelsize=7)
            ax.grid(axis="x", alpha=.16)
            ax.set_axisbelow(True)
            st.pyplot(fig, width="content")

            st.markdown('<div class="mm-mini-title">Additivity check · all 20 features</div>', unsafe_allow_html=True)
            st.code(f"{contrast_base:+.5f} + {contribution_sum:+.5f} = {score_gap:+.5f}")
            shown_sum = float(table.head(10)["SHAP contribution"].sum())
            remaining_sum = float(contribution_sum - shown_sum)
            st.caption(
                f"Chart shows the 10 largest contributions. Top 10 sum: {shown_sum:+.5f}; "
                f"remaining 10 sum: {remaining_sum:+.5f}; all 20 sum: {contribution_sum:+.5f}."
            )
            st.caption(
                f"Class-wise error: {additivity_error:.2e}; contrast error: {contrast_error:.2e}. "
                "Blue raises the predicted class decision score relative to the runner-up; muted orange lowers it. "
                "SHAP values explain model behaviour, not causation."
            )
            with st.expander("View top feature contributions", expanded=False):
                st.dataframe(
                    table[["Feature", "Dataset code", "SHAP contribution"]].head(10).style.format({"SHAP contribution": "{:+.5f}"}),
                    hide_index=True,
                    width="stretch",
                    height=260,
                )
        except ExplanationVerificationError as exc:
            log_internal_error(exc)
            st.warning("The prediction was generated, but its SHAP explanation failed numerical verification. See outputs/app_errors.log.")
        except Exception as exc:
            log_internal_error(exc)
            st.warning("The prediction was generated, but SHAP could not be displayed. See outputs/app_errors.log.")




def render_entry_page() -> None:
    """Show a branded animated welcome screen before opening the dashboard."""
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at 50% 35%, #1d3765 0%, #101d3b 48%, #070d1d 100%);
        }
        [data-testid="stHeader"], [data-testid="stSidebar"], #MainMenu, footer {
            visibility: hidden;
        }
        .block-container {
            max-width: 1050px !important;
            padding-top: 7vh !important;
            padding-bottom: 2rem !important;
        }
        .mm-entry-kicker {
            text-align:center; color:#9db8e8; letter-spacing:.24em;
            text-transform:uppercase; font-size:.72rem; font-weight:700;
            animation:mmFade .9s ease both;
        }
        .mm-entry-title {
            text-align:center; color:#fff; font-size:clamp(2.5rem,6vw,4.7rem);
            line-height:1.04; font-weight:900; letter-spacing:-.055em;
            margin:.45rem 0 .65rem; animation:mmReveal 1.25s .25s ease both;
            text-shadow:0 0 30px rgba(70,153,255,.2);
        }
        .mm-entry-title span {
            background:linear-gradient(90deg,#39c9f2,#8c75ff);
            -webkit-background-clip:text; background-clip:text; color:transparent;
        }
        .mm-entry-subtitle {
            text-align:center; color:#c1d0eb; font-size:1.05rem;
            letter-spacing:.035em; animation:mmFade 1.2s .55s ease both;
        }
        .mm-entry-rule {
            width:110px; height:3px; border-radius:8px; margin:1.4rem auto;
            background:linear-gradient(90deg,#28c6ee,#8a62f5);
            box-shadow:0 0 20px rgba(68,164,255,.55);
            animation:mmRule 1.2s .6s ease both;
        }
        .mm-entry-card {
            max-width:760px; margin:2.2rem auto 0; padding:1.5rem 1.8rem;
            border:1px solid rgba(174,202,255,.2); border-radius:22px;
            background:linear-gradient(120deg,rgba(221,237,255,.10),rgba(176,158,255,.09));
            box-shadow:0 18px 55px rgba(0,0,0,.22);
            text-align:center; animation:mmFade 1.1s .8s ease both;
        }
        .mm-entry-card h2 { color:#fff !important; font-size:1.55rem; margin:.1rem 0 .55rem; }
        .mm-entry-card p { color:#c5d4ef !important; margin:.25rem 0; }
        .mm-entry-foot { color:#8fa5cb; font-size:.76rem; text-align:center; margin-top:1.25rem; }
        @keyframes mmFade { from {opacity:0} to {opacity:1} }
        @keyframes mmReveal {
            0% {opacity:0; transform:translateY(18px) scale(.96); filter:blur(8px)}
            100% {opacity:1; transform:translateY(0) scale(1); filter:blur(0)}
        }
        @keyframes mmRule { from {width:0;opacity:0} to {width:110px;opacity:1} }
        div.stButton > button {
            display:block; margin:1.1rem auto 0; min-width:210px; min-height:3rem;
            border:0; border-radius:12px; color:#fff;
            background:linear-gradient(100deg,#287fdf,#7257df);
            font-weight:800; box-shadow:0 8px 24px rgba(54,110,220,.32);
        }
        div.stButton > button:hover { color:#fff; border:0; transform:translateY(-2px); }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="mm-entry-kicker">An explainable artificial intelligence experience</div>', unsafe_allow_html=True)
    st.markdown('<div class="mm-entry-title">MindMetrics <span>AI</span></div>', unsafe_allow_html=True)

    left_logo_space, logo_col, right_logo_space = st.columns([1, 1, 1])
    with logo_col:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=138)
        else:
            st.markdown(
                '<div style="text-align:center;font-size:5rem;line-height:1.2;">🧠</div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="mm-entry-subtitle">Understand. Analyze. Discover.</div>'
        '<div class="mm-entry-rule"></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="mm-entry-card">'
        '<h2>Understand student stress through data.</h2>'
        '<p>Explore dataset-defined stress categories, machine-learning performance, '
        'student predictions and explainable AI insights.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.button("Enter MindMetrics AI  →", type="primary", use_container_width=False):
        st.session_state["mm_entered_dashboard"] = True
        st.rerun()

    st.markdown(
        '<div class="mm-entry-foot">EDUCATIONAL PROTOTYPE · NOT A MEDICAL OR PSYCHOLOGICAL DIAGNOSIS</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    if not st.session_state.get("mm_entered_dashboard", False):
        render_entry_page()
        st.stop()

    render_branding()
    st.markdown(
        '<div class="mm-section-note">Explore model performance, update dataset-coded inputs, and inspect the explanation for each prediction.</div>',
        unsafe_allow_html=True,
    )

    try:
        assets = load_verified_artifacts(cache_fingerprint())
    except Exception as exc:
        log_internal_error(exc)
        st.error(
            "MindMetrics AI could not verify its saved project files. Check outputs/app_errors.log for local diagnostic details."
        )
        st.stop()

    st.markdown('<div id="overview"></div>', unsafe_allow_html=True)
    show_top_kpis(assets)

    # Top dashboard row: performance and calibration side by side.
    performance_col, calibration_col = st.columns([0.9, 1.1], gap="medium")
    with performance_col:
        st.markdown('<div id="model-performance"></div>', unsafe_allow_html=True)
        show_performance_panel(assets)
    with calibration_col:
        st.markdown('<div id="calibration-diagnostics"></div>', unsafe_allow_html=True)
        show_calibration_panel(assets)

    st.markdown("<div style='height:.15rem'></div>", unsafe_allow_html=True)

    # Input, prediction, and explanation are shown in one compact row.
    input_col, prediction_col, explanation_col = st.columns([1.08, 0.86, 1.06], gap="small")
    with input_col:
        st.markdown('<div id="student-prediction"></div>', unsafe_allow_html=True)
        submitted, input_values = render_input_form(assets["X_train"])

    with prediction_col:
        if submitted:
            input_df = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
            defaults = {
                feature: int(round(float(assets["X_train"][feature].median())))
                for feature in FEATURE_COLUMNS
            }
            changed = [
                feature for feature in FEATURE_COLUMNS
                if int(input_values[feature]) != defaults[feature]
            ]
            if changed:
                st.info(
                    f"{len(changed)} of {len(FEATURE_COLUMNS)} inputs differ from training-median defaults: "
                    + ", ".join(FEATURE_LABELS[feature] for feature in changed[:6])
                    + (f", and {len(changed) - 6} more." if len(changed) > 6 else ".")
                )
            else:
                st.caption(
                    "No inputs differ from their rounded training-median defaults; all 20 features are still used."
                )
            predicted_code, _outputs = render_prediction_panel(assets, input_df)
        else:
            with st.container(border=True):
                st.markdown('<div class="mm-panel-title">🎯 Prediction output</div>', unsafe_allow_html=True)
                st.info("Set the student-related dataset values on the left, then choose **Predict dataset category**.")
                st.caption("The model will show its predicted dataset category and uncalibrated outputs here.")
            input_df = None
            predicted_code = None

    with explanation_col:
        st.markdown('<div id="prediction-explanation"></div>', unsafe_allow_html=True)
        if submitted and input_df is not None and predicted_code is not None:
            render_local_explanation(assets, input_df, predicted_code)
        else:
            with st.container(border=True):
                st.markdown('<div class="mm-panel-title">💡 Explainability (SHAP)</div>', unsafe_allow_html=True)
                st.info("After a prediction, the app will show which features raised or lowered the raw decision score versus the runner-up.")
                st.caption("SHAP values explain model behaviour, not feature causation.")

    # Global explanation stays compact and below the main interactive row.
    st.markdown('<div id="global-explanation"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="mm-panel-title">🌐 Global model explanation</div>', unsafe_allow_html=True)
        metadata = assets["shap_metadata"]
        st.caption(
            f"Verified global explanation: {len(assets['X_test'])} held-out test input rows; "
            f"background: the full {len(assets['X_train'])}-row training split. The local explanation uses the same "
            "training background. The SHAP metadata records that this post-hoc script did not use test data "
            "for metrics or selection."
        )
        st.caption(
            "An Independent SHAP masker does not preserve feature correlations. When features are correlated, attribution may be shared or shifted; values are not causal effects."
        )
        global_plot_col, global_table_col = st.columns([0.58, 0.42], gap="medium")
        with global_plot_col:
            st.image(str(GLOBAL_PLOT_PATH), width=560)
        with global_table_col:
            st.markdown('<div class="mm-mini-title">Top features · mean absolute SHAP</div>', unsafe_allow_html=True)
            st.dataframe(
                format_global_importance(assets["global_importance"]).head(10),
                hide_index=True,
                width="stretch",
                height=310,
            )

    st.markdown(
        '<div id="about" class="mm-footer-note" style="text-align:center;padding:.65rem 0 0 0;">MindMetrics AI · Educational demonstration only · Explore dataset-defined labels; outputs are uncalibrated model scores, not a medical or psychological diagnosis.</div>',
        unsafe_allow_html=True,
    )


try:
    main()
except Exception as exc:
    log_internal_error(exc)
    st.error(
        "MindMetrics AI encountered an unexpected problem. Technical details were written to "
        "outputs/app_errors.log."
    )
