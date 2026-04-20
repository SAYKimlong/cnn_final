"""Train a Conv1D CNN gesture classifier from landmark CSV data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from landmark_utils import (
    DEFAULT_LANDMARK_METADATA_PATH,
    DEFAULT_LANDMARK_MODEL_PATH,
    encode_labels,
    load_landmark_csv,
    preprocess_landmarks,
    save_landmark_metadata,
    stratified_split,
)
from utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Conv1D CNN gesture classifier from landmark CSV data.")
    parser.add_argument(
        "--csv",
        type=str,
        default="dataset/gesture_landmarks.csv",
        help="Path to the landmark CSV file.",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Maximum number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio.")
    parser.add_argument("--output-dir", type=str, default="artifacts", help="Directory to save model artifacts.")
    return parser.parse_args()


def build_landmark_cnn(input_shape: tuple[int, int], num_classes: int) -> keras.Model:
    """Create a lightweight 1D CNN over ordered hand landmarks."""
    inputs = keras.Input(shape=input_shape)

    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.15)(x)

    x = layers.Conv1D(128, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.20)(x)

    x = layers.Conv1D(256, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="landmark_gesture_cnn")


def make_dataset(features: np.ndarray, labels: np.ndarray, batch_size: int, training: bool) -> tf.data.Dataset:
    """Build an efficient tf.data pipeline."""
    dataset = tf.data.Dataset.from_tensor_slices((features, labels))
    if training:
        dataset = dataset.shuffle(buffer_size=len(features), reshuffle_each_iteration=True)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


def save_training_curves(history: keras.callbacks.History, output_dir: Path) -> tuple[Path, Path]:
    """Save training history as JSON and a learning-curves image."""
    history_payload = {key: [float(value) for value in values] for key, values in history.history.items()}
    history_path = output_dir / "training_history.json"
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    csv_path = output_dir / "training_history.csv"
    metric_names = list(history_payload.keys())
    epoch_count = len(history_payload.get("loss", []))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *metric_names])
        for epoch_index in range(epoch_count):
            row = [epoch_index + 1]
            row.extend(history_payload[name][epoch_index] for name in metric_names)
            writer.writerow(row)

    epochs = range(1, epoch_count + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, history_payload["accuracy"], marker="o", label="Train accuracy")
    axes[0].plot(epochs, history_payload["val_accuracy"], marker="o", label="Val accuracy")
    axes[0].set_title("Accuracy Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history_payload["loss"], marker="o", label="Train loss")
    axes[1].plot(epochs, history_payload["val_loss"], marker="o", label="Val loss")
    axes[1].set_title("Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    figure.tight_layout()
    plot_path = output_dir / "learning_curves.png"
    figure.savefig(plot_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    return history_path, plot_path


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(42)

    output_dir = ensure_dir(args.output_dir)
    model_path = output_dir / Path(DEFAULT_LANDMARK_MODEL_PATH).name
    metadata_path = output_dir / Path(DEFAULT_LANDMARK_METADATA_PATH).name

    print(f"Loading landmark CSV from: {Path(args.csv).resolve()}")
    features, labels, feature_columns = load_landmark_csv(args.csv)
    processed_features = preprocess_landmarks(features)
    encoded_labels, class_names = encode_labels(labels)
    landmark_count = processed_features.shape[1]

    print(f"Samples: {len(processed_features)}")
    print(f"Classes: {class_names}")
    print(f"Landmarks per sample: {landmark_count}")

    (
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    ) = stratified_split(
        processed_features,
        encoded_labels,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=42,
    )

    train_ds = make_dataset(x_train, y_train, args.batch_size, training=True)
    val_ds = make_dataset(x_val, y_val, args.batch_size, training=False)
    test_ds = make_dataset(x_test, y_test, args.batch_size, training=False)

    model = build_landmark_cnn(input_shape=(processed_features.shape[1], processed_features.shape[2]), num_classes=len(class_names))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("\nModel summary:")
    model.summary()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"\nLoading best checkpoint from: {model_path.resolve()}")
    best_model = keras.models.load_model(model_path)

    print("\nEvaluating validation split...")
    val_loss, val_accuracy = best_model.evaluate(val_ds, verbose=1)
    print(f"Validation loss: {val_loss:.4f} | Validation accuracy: {val_accuracy:.4f}")

    print("\nEvaluating test split...")
    test_loss, test_accuracy = best_model.evaluate(test_ds, verbose=1)
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_accuracy:.4f}")

    save_landmark_metadata(
        metadata_path=metadata_path,
        class_names=class_names,
        landmark_count=landmark_count,
        feature_columns=feature_columns,
    )
    history_path, plot_path = save_training_curves(history, output_dir)
    print(f"Saved model to: {model_path.resolve()}")
    print(f"Saved metadata to: {metadata_path.resolve()}")
    print(f"Saved training history to: {history_path.resolve()}")
    print(f"Saved learning curves to: {plot_path.resolve()}")
    print(f"Training finished after {len(history.history['loss'])} epoch(s).")


if __name__ == "__main__":
    main()
