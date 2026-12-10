"""Shared dataset validation and reproducible train/test split."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "StressLevelDataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
SPLIT_DIR = OUTPUT_DIR / "splits"

TRAIN_INDEX_PATH = SPLIT_DIR / "train_indices.csv"
TEST_INDEX_PATH = SPLIT_DIR / "test_indices.csv"
SPLIT_METADATA_PATH = SPLIT_DIR / "metadata.json"

# Shared configuration
TARGET = "stress_level"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
SCHEMA_VERSION = 2

DUPLICATE_POLICY = "remove_exact_duplicate_rows_before_split"
EXPECTED_CLASSES = (0, 1, 2)
STRESS_LABELS = {0: "Low", 1: "Medium", 2: "High"}

# Label and dataset context:
# https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2026.1886274/full

FEATURE_COLUMNS = [
    "anxiety_level",
    "self_esteem",
    "mental_health_history",
    "depression",
    "headache",
    "blood_pressure",
    "sleep_quality",
    "breathing_problem",
    "noise_level",
    "living_conditions",
    "safety",
    "basic_needs",
    "academic_performance",
    "study_load",
    "teacher_student_relationship",
    "future_career_concerns",
    "social_support",
    "peer_pressure",
    "extracurricular_activities",
    "bullying",
]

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
    TARGET: (0, 2),
}


def _file_hash(path):
    """SHA-256 fingerprint of the exact file contents."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _indices_hash(indices):
    """Fingerprint sorted row positions."""
    payload = json.dumps(
        sorted(int(i) for i in indices),
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _split_config(df):
    return {
        "schema_version": SCHEMA_VERSION,
        "source_sha256": _file_hash(DATA_PATH),
        "cleaned_row_count": int(len(df)),
        "target": TARGET,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified": True,
        "duplicate_policy": DUPLICATE_POLICY,
        "scikit_learn_version": sklearn.__version__,
    }


def _valid_indices(train_indices, test_indices, row_count):
    train_set = set(map(int, train_indices))
    test_set = set(map(int, test_indices))

    return (
        len(train_set) == len(train_indices)
        and len(test_set) == len(test_indices)
        and train_set.isdisjoint(test_set)
        and train_set | test_set == set(range(row_count))
    )


def _save_split(config, train_indices, test_indices):
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "row_position": train_indices
    }).to_csv(TRAIN_INDEX_PATH, index=False)

    pd.DataFrame({
        "row_position": test_indices
    }).to_csv(TEST_INDEX_PATH, index=False)

    metadata = {
        **config,
        "train_indices_sha256": _indices_hash(train_indices),
        "test_indices_sha256": _indices_hash(test_indices),
    }

    SPLIT_METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def load_data():
    """Validate the dataset and remove exact duplicate rows."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    raw_df = pd.read_csv(DATA_PATH)

    required_columns = FEATURE_COLUMNS + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in raw_df.columns
    ]

    unexpected_columns = [
        col for col in raw_df.columns
        if col not in required_columns
    ]

    if missing_columns or unexpected_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}; "
            f"unexpected columns: {unexpected_columns}"
        )

    df = raw_df[required_columns].copy()

    missing_values = df.isna().sum()
    if missing_values.any():
        raise ValueError(
            f"Missing values found: "
            f"{missing_values[missing_values > 0].to_dict()}"
        )

    non_numeric = [
        col for col in required_columns
        if not pd.api.types.is_numeric_dtype(df[col])
    ]

    if non_numeric:
        raise ValueError(
            f"Non-numeric columns found: {non_numeric}"
        )

    invalid_classes = set(df[TARGET].unique()) - set(EXPECTED_CLASSES)

    if invalid_classes:
        raise ValueError(
            f"Unexpected target labels: {sorted(invalid_classes)}"
        )

    range_issues = {}

    for col, (low, high) in EXPECTED_RANGES.items():
        invalid_count = int(
            ((df[col] < low) | (df[col] > high)).sum()
        )

        if invalid_count:
            range_issues[col] = {
                "count": invalid_count,
                "expected_range": [low, high],
            }

    if range_issues:
        raise ValueError(
            f"Out-of-range values found: {range_issues}"
        )

    # Same features with conflicting target labels require investigation.
    label_counts = (
        df.groupby(FEATURE_COLUMNS, dropna=False)[TARGET]
        .nunique()
    )

    conflicts = int((label_counts > 1).sum())

    if conflicts:
        raise ValueError(
            f"{conflicts} feature combinations have conflicting "
            "target labels. Investigate before modeling."
        )

    duplicate_count = int(df.duplicated().sum())

    print("Raw rows:", len(df))
    print("Exact duplicate rows:", duplicate_count)
    print("Duplicate policy:", DUPLICATE_POLICY)

    if duplicate_count:
        df = df.drop_duplicates().copy()

    df = df.reset_index(drop=True)

    print("Rows after validation:", len(df))
    print("Rows removed:", duplicate_count)

    if df.empty:
        raise ValueError("Dataset is empty.")

    class_counts = df[TARGET].value_counts()

    if set(class_counts.index) != set(EXPECTED_CLASSES):
        raise ValueError("One or more expected target classes are absent.")

    return df


def get_split_indices(df):
    """Reuse a verified saved split or create it once."""

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    config = _split_config(df)

    paths = [
        TRAIN_INDEX_PATH,
        TEST_INDEX_PATH,
        SPLIT_METADATA_PATH,
    ]

    existing = sum(path.exists() for path in paths)

    if existing not in (0, len(paths)):
        raise RuntimeError(
            "Split files are incomplete. Check outputs/splits."
        )

    if existing == len(paths):
        try:
            metadata = json.loads(
                SPLIT_METADATA_PATH.read_text(encoding="utf-8")
            )

            train_indices = (
                pd.read_csv(TRAIN_INDEX_PATH)["row_position"]
                .astype(int).tolist()
            )

            test_indices = (
                pd.read_csv(TEST_INDEX_PATH)["row_position"]
                .astype(int).tolist()
            )

        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                "Saved split files could not be read."
            ) from exc

        if not _valid_indices(
            train_indices, test_indices, len(df)
        ):
            raise RuntimeError(
                "Saved train/test indices failed integrity checks."
            )

        # Migrate older metadata by adding fingerprints.
        legacy = (
            "schema_version" not in metadata
            or "train_indices_sha256" not in metadata
            or "test_indices_sha256" not in metadata
        )

        if legacy:
            for key in config:
                if key == "schema_version":
                    continue

                if metadata.get(key) != config[key]:
                    raise RuntimeError(
                        "Old split metadata does not match the current "
                        "dataset/settings. Do not reuse this split."
                    )

            _save_split(config, train_indices, test_indices)
            print("Old split metadata updated with fingerprints.")
            return train_indices, test_indices

        saved_config = {
            key: metadata.get(key)
            for key in config
        }

        if saved_config != config:
            raise RuntimeError(
                "Dataset or split configuration changed. "
                "Stopped to protect the existing test set. "
                "Create a new split only intentionally."
            )

        if metadata["train_indices_sha256"] != _indices_hash(train_indices):
            raise RuntimeError("Training split fingerprint mismatch.")

        if metadata["test_indices_sha256"] != _indices_hash(test_indices):
            raise RuntimeError("Test split fingerprint mismatch.")

        print("Saved split reused; fingerprints verified.")
        return train_indices, test_indices

    # Create a split only if no split artifacts exist yet.
    if int(df[TARGET].value_counts().min()) < 2:
        raise ValueError(
            "Each class needs at least two records for stratified splitting."
        )

    positions = list(range(len(df)))

    train_indices, test_indices = train_test_split(
        positions,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET],
    )

    if not _valid_indices(
        train_indices, test_indices, len(df)
    ):
        raise RuntimeError("Generated split failed integrity checks.")

    _save_split(config, train_indices, test_indices)
    print("A new stratified train/test split was saved.")

    return train_indices, test_indices


def get_split(df):
    """Return X_train, X_test, y_train, y_test from the saved split."""

    train_indices, test_indices = get_split_indices(df)
    columns = FEATURE_COLUMNS + [TARGET]

    train_rows = df.iloc[train_indices][columns].copy()
    test_rows = df.iloc[test_indices][columns].copy()

    # Content-level check: identical complete rows must not cross the split.
    overlap = train_rows.merge(
        test_rows,
        on=columns,
        how="inner",
    ).shape[0]

    if overlap:
        raise RuntimeError(
            f"{overlap} identical full rows found across train and test."
        )

    X_train = train_rows[FEATURE_COLUMNS].copy()
    X_test = test_rows[FEATURE_COLUMNS].copy()
    y_train = train_rows[TARGET].copy()
    y_test = test_rows[TARGET].copy()

    return X_train, X_test, y_train, y_test


def get_split_metadata(df):
    """Return metadata after validating the saved split."""

    get_split_indices(df)

    return json.loads(
        SPLIT_METADATA_PATH.read_text(encoding="utf-8")
    )