"""Utility helpers for CNN image classification training and live demos."""

from __future__ import annotations

import json
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, List, Sequence, Tuple

import cv2
import numpy as np


DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)
DEFAULT_MODEL_PATH = "artifacts/best_model.keras"
DEFAULT_METADATA_PATH = "artifacts/model_metadata.json"


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_metadata(
    metadata_path: str | Path,
    class_names: Sequence[str],
    image_size: Tuple[int, int],
) -> None:
    """Persist class labels and input shape for the live demo."""
    payload = {
        "class_names": list(class_names),
        "image_size": list(image_size),
    }
    metadata_file = Path(metadata_path)
    ensure_dir(metadata_file.parent)
    metadata_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_metadata(metadata_path: str | Path) -> dict:
    """Load model metadata saved after training."""
    return json.loads(Path(metadata_path).read_text(encoding="utf-8"))


def list_available_cameras(max_index: int = 10, backend: int | None = None) -> List[int]:
    """Probe camera indexes and return the ones OpenCV can open."""
    available_indexes: List[int] = []
    for index in range(max_index + 1):
        cap = cv2.VideoCapture(index, backend if backend is not None else cv2.CAP_ANY)
        if cap.isOpened():
            success, _ = cap.read()
            if success:
                available_indexes.append(index)
        cap.release()
    return available_indexes


def open_camera(camera_index: int, width: int | None = None, height: int | None = None) -> cv2.VideoCapture:
    """Open a camera and optionally request a specific resolution."""
    capture = cv2.VideoCapture(camera_index, cv2.CAP_ANY)
    if width is not None:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height is not None:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return capture


def preprocess_frame(frame: np.ndarray, image_size: Tuple[int, int]) -> np.ndarray:
    """Resize and normalize a webcam frame for model inference."""
    resized = cv2.resize(frame, image_size)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype("float32") / 255.0
    return np.expand_dims(normalized, axis=0)


class PredictionSmoother:
    """Reduce prediction flicker by smoothing labels and confidence scores."""

    def __init__(self, window_size: int = 5) -> None:
        self.window_size = max(1, window_size)
        self.label_history: Deque[str] = deque(maxlen=self.window_size)
        self.conf_history: Deque[float] = deque(maxlen=self.window_size)

    def update(self, label: str, confidence: float) -> Tuple[str, float]:
        self.label_history.append(label)
        self.conf_history.append(confidence)

        most_common_label = Counter(self.label_history).most_common(1)[0][0]
        matching_confidences = [
            conf
            for saved_label, conf in zip(self.label_history, self.conf_history)
            if saved_label == most_common_label
        ]
        smoothed_confidence = float(np.mean(matching_confidences)) if matching_confidences else confidence
        return most_common_label, smoothed_confidence


class FPSCounter:
    """Track live FPS using a rolling time window."""

    def __init__(self, averaging_window: int = 30) -> None:
        self.timestamps: Deque[float] = deque(maxlen=max(2, averaging_window))

    def update(self) -> float:
        current_time = time.perf_counter()
        self.timestamps.append(current_time)
        if len(self.timestamps) < 2:
            return 0.0
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self.timestamps) - 1) / elapsed


def draw_prediction_overlay(
    frame: np.ndarray,
    label: str,
    confidence: float,
    fps: float,
    camera_index: int,
    inference_ms: float,
) -> np.ndarray:
    """Draw a readable prediction banner on the frame."""
    output = frame.copy()
    banner_height = 90
    cv2.rectangle(output, (0, 0), (output.shape[1], banner_height), (20, 20, 20), thickness=-1)

    cv2.putText(
        output,
        f"Prediction: {label}",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        f"Confidence: {confidence * 100:.1f}%",
        (16, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        output,
        f"FPS: {fps:.1f} | Inference: {inference_ms:.1f} ms | Camera: {camera_index}",
        (16, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return output
