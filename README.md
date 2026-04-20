# Landmark CNN Gesture Recognition

This project is now focused only on the landmark-based gesture pipeline:

- `train_landmark_cnn.py` trains a `Conv1D` CNN from `dataset/gesture_landmarks.csv`
- `live_landmark_demo.py` runs real-time webcam inference with MediaPipe hand landmarks plus the trained CNN

## Project Structure

```text
cnn_codex/
  dataset/
    gesture_landmarks.csv
  artifacts/
    hand_landmarker.task
    landmark_cnn.keras
    landmark_metadata.json
  train_landmark_cnn.py
  live_landmark_demo.py
  landmark_utils.py
  utils.py
  requirements.txt
  README.md
```

## Install

Create or activate your environment, then install:

```bash
pip install -r requirements.txt
```

## Train

```bash
python train_landmark_cnn.py
```

Optional example:

```bash
python train_landmark_cnn.py --csv dataset/gesture_landmarks.csv --epochs 40 --batch-size 32 --learning-rate 0.001
```

This writes:

- `artifacts/landmark_cnn.keras`
- `artifacts/landmark_metadata.json`
- `artifacts/training_history.json`
- `artifacts/training_history.csv`
- `artifacts/learning_curves.png`

## Live Demo

List cameras:

```bash
python live_landmark_demo.py --list-cameras
```

Run the webcam demo:

```bash
python live_landmark_demo.py --camera 0 --mirror
```

If you use Camo or another virtual camera, try a different index such as `1` or `2`.

Press `q` to quit.
