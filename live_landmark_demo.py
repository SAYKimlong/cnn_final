"""Run a real-time hand gesture demo using MediaPipe Tasks and a trained Conv1D CNN."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Reduce TensorFlow startup chatter before importing it.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from landmark_utils import (
    DEFAULT_HAND_LANDMARKER_TASK_PATH,
    DEFAULT_LANDMARK_METADATA_PATH,
    DEFAULT_LANDMARK_MODEL_PATH,
    flatten_mediapipe_landmarks,
    load_landmark_metadata,
    preprocess_landmarks,
)
from utils import (
    FPSCounter,
    PredictionSmoother,
    draw_prediction_overlay,
    list_available_cameras,
    open_camera,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a live hand gesture classifier from webcam landmarks.")
    parser.add_argument("--model", type=str, default=DEFAULT_LANDMARK_MODEL_PATH, help="Path to the trained Keras model.")
    parser.add_argument(
        "--metadata",
        type=str,
        default=DEFAULT_LANDMARK_METADATA_PATH,
        help="Path to the metadata JSON file.",
    )
    parser.add_argument(
        "--hand-landmarker-task",
        type=str,
        default=DEFAULT_HAND_LANDMARKER_TASK_PATH,
        help="Path to the MediaPipe Hand Landmarker `.task` model bundle.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index to use. Camo usually appears as a separate index.")
    parser.add_argument("--width", type=int, default=1280, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=720, help="Requested capture height.")
    parser.add_argument("--smooth-window", type=int, default=5, help="Prediction smoothing window.")
    parser.add_argument("--min-detection-confidence", type=float, default=0.6, help="MediaPipe palm detection confidence.")
    parser.add_argument("--min-tracking-confidence", type=float, default=0.6, help="MediaPipe tracking confidence.")
    parser.add_argument("--max-cameras", type=int, default=10, help="Maximum camera index to probe.")
    parser.add_argument("--list-cameras", action="store_true", help="List detected camera indexes and exit.")
    parser.add_argument("--mirror", action="store_true", help="Flip the webcam preview horizontally for a selfie-style view.")
    return parser.parse_args()


def draw_no_hand_message(frame: np.ndarray, fps: float, camera_index: int) -> np.ndarray:
    """Overlay a helpful status message when no hand is detected."""
    return draw_prediction_overlay(
        frame=frame,
        label="No hand detected",
        confidence=0.0,
        fps=fps,
        camera_index=camera_index,
        inference_ms=0.0,
    )


def create_hand_landmarker(task_path: Path, args: argparse.Namespace) -> mp_vision.HandLandmarker:
    """Create a MediaPipe Tasks hand landmarker for video frames."""
    if not task_path.exists():
        raise FileNotFoundError(
            f"Hand landmarker task file not found: {task_path.resolve()}\n"
            "Download the official Hand Landmarker model bundle and save it there, for example:\n"
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        )

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=args.min_detection_confidence,
        min_hand_presence_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def main() -> None:
    args = parse_args()
    tf.get_logger().setLevel("ERROR")

    if args.list_cameras:
        indexes = list_available_cameras(max_index=args.max_cameras)
        if indexes:
            print(f"Available camera indexes: {indexes}")
        else:
            print("No camera indexes were detected by OpenCV.")
        return

    model_path = Path(args.model)
    metadata_path = Path(args.metadata)
    hand_task_path = Path(args.hand_landmarker_task)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path.resolve()}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path.resolve()}")

    metadata = load_landmark_metadata(metadata_path)
    class_names = metadata["class_names"]
    landmark_count = int(metadata["landmark_count"])

    print(f"Loading CNN model from: {model_path.resolve()}")
    model = tf.keras.models.load_model(model_path)
    print(f"Loading MediaPipe hand landmarker from: {hand_task_path.resolve()}")

    print(
        "\nCamo note: Camo Studio usually exposes your phone feed as a virtual webcam device. "
        "OpenCV can access it when you pick the correct camera index with --camera."
    )
    print(f"Opening camera index {args.camera}...")
    capture = open_camera(args.camera, width=args.width, height=args.height)
    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open camera index {args.camera}. Try --list-cameras to find the Camo or webcam index first."
        )

    smoother = PredictionSmoother(window_size=args.smooth_window)
    fps_counter = FPSCounter()

    with create_hand_landmarker(hand_task_path, args) as hand_landmarker:
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    print("Warning: failed to read a frame from the camera. Retrying...")
                    time.sleep(0.05)
                    continue

                if args.mirror:
                    frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int(time.perf_counter() * 1000)

                inference_start = time.perf_counter()
                result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                mediapipe_ms = (time.perf_counter() - inference_start) * 1000.0
                fps = fps_counter.update()

                if result.hand_landmarks:
                    hand_landmarks = result.hand_landmarks[0]
                    mp_vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        mp_vision.drawing_styles.get_default_hand_landmarks_style(),
                        mp_vision.drawing_styles.get_default_hand_connections_style(),
                    )

                    flat_landmarks = flatten_mediapipe_landmarks(hand_landmarks)
                    if len(flat_landmarks) != landmark_count * 3:
                        raise ValueError(
                            f"Expected {landmark_count} landmarks from metadata but received {len(flat_landmarks) // 3}."
                        )

                    input_tensor = preprocess_landmarks(flat_landmarks)[0:1]
                    cnn_start = time.perf_counter()
                    probabilities = model(input_tensor, training=False).numpy()[0]
                    cnn_ms = (time.perf_counter() - cnn_start) * 1000.0

                    class_index = int(np.argmax(probabilities))
                    label = class_names[class_index]
                    confidence = float(probabilities[class_index])
                    label, confidence = smoother.update(label, confidence)

                    output_frame = draw_prediction_overlay(
                        frame=frame,
                        label=label,
                        confidence=confidence,
                        fps=fps,
                        camera_index=args.camera,
                        inference_ms=mediapipe_ms + cnn_ms,
                    )
                else:
                    output_frame = draw_no_hand_message(frame, fps=fps, camera_index=args.camera)

                cv2.imshow("Live Landmark CNN Gesture Demo", output_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
