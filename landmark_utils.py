"""Helpers for landmark-based CNN gesture classification."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

from utils import ensure_dir


DEFAULT_LANDMARK_MODEL_PATH = "artifacts/landmark_cnn.keras"
DEFAULT_LANDMARK_METADATA_PATH = "artifacts/landmark_metadata.json"
DEFAULT_HAND_LANDMARKER_TASK_PATH = "artifacts/hand_landmarker.task"


def _clean_header(header: str) -> str:
    return header.strip()


def load_landmark_csv(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load landmark features and labels from a CSV file."""
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"Landmark CSV not found: {csv_file.resolve()}")

    with csv_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, skipinitialspace=True)
        if reader.fieldnames is None:
            raise ValueError("CSV file is empty or missing a header row.")

        fieldnames = [_clean_header(name) for name in reader.fieldnames]
        label_column = "gesture_label"
        if label_column not in fieldnames:
            raise ValueError(
                f"Expected a '{label_column}' column in the CSV. Found columns: {fieldnames}"
            )

        feature_columns = [name for name in fieldnames if name != label_column]
        if len(feature_columns) % 3 != 0:
            raise ValueError(
                f"Expected landmark features in x/y/z triplets, but found {len(feature_columns)} feature columns."
            )

        features: list[list[float]] = []
        labels: list[str] = []

        for row in reader:
            cleaned_row = {_clean_header(key): value for key, value in row.items() if key is not None}
            try:
                features.append([float(cleaned_row[column]) for column in feature_columns])
            except KeyError as exc:
                raise ValueError(f"Missing expected feature column in row: {exc}") from exc
            labels.append(cleaned_row[label_column].strip())

    if not features:
        raise ValueError("The landmark CSV did not contain any samples.")

    feature_array = np.asarray(features, dtype=np.float32)
    label_array = np.asarray(labels)
    return feature_array, label_array, feature_columns


def preprocess_landmarks(flat_landmarks: np.ndarray) -> np.ndarray:
    """Center and scale landmarks for more stable training and inference."""
    landmarks = np.asarray(flat_landmarks, dtype=np.float32)
    if landmarks.ndim == 1:
        landmarks = np.expand_dims(landmarks, axis=0)

    sample_count, total_features = landmarks.shape
    if total_features % 3 != 0:
        raise ValueError(f"Expected features divisible by 3, got shape {landmarks.shape}")

    landmark_count = total_features // 3
    reshaped = landmarks.reshape(sample_count, landmark_count, 3)

    wrist = reshaped[:, :1, :]
    centered = reshaped - wrist

    max_abs = np.max(np.abs(centered), axis=(1, 2), keepdims=True)
    max_abs[max_abs < 1e-6] = 1.0
    normalized = centered / max_abs
    return normalized.astype(np.float32)


def encode_labels(labels: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Encode string labels to numeric class indices."""
    class_names = sorted(set(labels))
    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    encoded = np.asarray([class_to_index[label] for label in labels], dtype=np.int32)
    return encoded, class_names


def stratified_split(
    features: np.ndarray,
    labels: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays into stratified train/val/test sets without extra dependencies."""
    if val_ratio <= 0 or test_ratio <= 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be positive and sum to less than 1.")

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    unique_labels = np.unique(labels)
    for label in unique_labels:
        label_indices = np.where(labels == label)[0]
        rng.shuffle(label_indices)
        count = len(label_indices)

        test_count = max(1, int(round(count * test_ratio)))
        val_count = max(1, int(round(count * val_ratio)))
        if test_count + val_count >= count:
            test_count = max(1, int(np.floor(count * test_ratio)))
            val_count = max(1, int(np.floor(count * val_ratio)))
        if test_count + val_count >= count:
            val_count = 1
            test_count = 1

        test_split = label_indices[:test_count]
        val_split = label_indices[test_count:test_count + val_count]
        train_split = label_indices[test_count + val_count:]

        if len(train_split) == 0:
            raise ValueError(
                f"Class {label} does not have enough samples for train/val/test splitting. "
                "Add more examples per class."
            )

        train_indices.extend(train_split.tolist())
        val_indices.extend(val_split.tolist())
        test_indices.extend(test_split.tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    return (
        features[train_indices],
        labels[train_indices],
        features[val_indices],
        labels[val_indices],
        features[test_indices],
        labels[test_indices],
    )


def save_landmark_metadata(
    metadata_path: str | Path,
    class_names: Sequence[str],
    landmark_count: int,
    feature_columns: Sequence[str],
) -> None:
    """Save the class list and feature layout for inference."""
    payload = {
        "class_names": list(class_names),
        "landmark_count": landmark_count,
        "feature_columns": list(feature_columns),
    }
    metadata_file = Path(metadata_path)
    ensure_dir(metadata_file.parent)
    metadata_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_landmark_metadata(metadata_path: str | Path) -> dict:
    """Load saved metadata for the live demo."""
    return json.loads(Path(metadata_path).read_text(encoding="utf-8"))


def flatten_mediapipe_landmarks(hand_landmarks) -> np.ndarray:
    """Flatten MediaPipe hand landmarks into x/y/z feature order."""
    features: list[float] = []
    landmarks = getattr(hand_landmarks, "landmark", hand_landmarks)
    for landmark in landmarks:
        features.extend([landmark.x, landmark.y, landmark.z])
    return np.asarray(features, dtype=np.float32)
