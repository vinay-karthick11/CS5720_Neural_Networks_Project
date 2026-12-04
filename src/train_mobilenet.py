"""
EcoSort AI - MobileNetV2 Training

Stage 1: Transfer learning
Stage 2: Fine-tuning

Saves trained models, training history,
performance graphs and training metrics.
"""

import os
import time
import json
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.mobilenet_model import (
    build_mobilenet_model,
    prepare_fine_tuning
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
NUM_CLASSES = 12
RANDOM_SEED = 42

TRANSFER_EPOCHS = 10
FINE_TUNE_EPOCHS = 15

TRANSFER_LR = 0.001
FINE_TUNE_LR = 0.00001

CLASS_NAMES = [
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "white-glass"
]

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(RANDOM_SEED)


# --------------------------------------------------
# Locate existing dataset splits
# --------------------------------------------------

def find_dataset_splits():

    candidates = []

    for train_dir in DATA_DIR.rglob("train"):

        if not train_dir.is_dir():
            continue

        parent = train_dir.parent

        val_dir = parent / "val"
        test_dir = parent / "test"

        if val_dir.is_dir() and test_dir.is_dir():

            if all(
                (split / name).is_dir()
                for split in (train_dir, val_dir, test_dir)
                for name in CLASS_NAMES
            ):
                candidates.append(
                    (train_dir, val_dir, test_dir)
                )

    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely locate the existing "
            "train, val and test dataset folders."
        )

    return candidates[0]


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

def load_datasets():

    train_dir, val_dir, test_dir = find_dataset_splits()

    print("\nTraining directory:", train_dir)
    print("Validation directory:", val_dir)
    print("Held-out test directory:", test_dir)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=RANDOM_SEED
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )

    if len(train_ds.file_paths) != 12394:
        raise ValueError("Unexpected training dataset size.")

    if len(val_ds.file_paths) != 1551:
        raise ValueError("Unexpected validation dataset size.")

    print("\nWaste categories:")

    for index, name in enumerate(CLASS_NAMES):
        print(f"{index}: {name}")

    # Do not normalize here.
    # MobileNetV2 contains its own preprocessing layer.

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds


# --------------------------------------------------
# Training callbacks
# --------------------------------------------------

def create_callbacks(model_path, csv_path):

    return [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            mode="min",
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),

        tf.keras.callbacks.CSVLogger(
            str(csv_path)
        ),

        tf.keras.callbacks.TerminateOnNaN()
    ]


# --------------------------------------------------
# Generate training graphs
# --------------------------------------------------

def plot_training_history(history1, history2):

    train_acc = (
        history1.history["accuracy"]
        + history2.history["accuracy"]
    )

    val_acc = (
        history1.history["val_accuracy"]
        + history2.history["val_accuracy"]
    )

    train_loss = (
        history1.history["loss"]
        + history2.history["loss"]
    )

    val_loss = (
        history1.history["val_loss"]
        + history2.history["val_loss"]
    )

    epochs = range(1, len(train_acc) + 1)

    boundary = len(history1.history["accuracy"]) + 0.5

    # Accuracy graph
    plt.figure(figsize=(10, 6))

    plt.plot(epochs, train_acc, label="Training Accuracy")
    plt.plot(epochs, val_acc, label="Validation Accuracy")

    plt.axvline(
        boundary,
        color="gray",
        linestyle="--",
        label="Fine-tuning begins"
    )

    plt.title("EcoSort AI - MobileNetV2 Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "mobilenet_accuracy.png",
        dpi=300
    )

    plt.close()

    # Loss graph
    plt.figure(figsize=(10, 6))

    plt.plot(epochs, train_loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")

    plt.axvline(
        boundary,
        color="gray",
        linestyle="--",
        label="Fine-tuning begins"
    )

    plt.title("EcoSort AI - MobileNetV2 Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "mobilenet_loss.png",
        dpi=300
    )

    plt.close()

    # Save combined training history
    history_df = pd.DataFrame({
        "epoch": list(epochs),
        "stage": (
            ["transfer_learning"]
            * len(history1.history["accuracy"])
            + ["fine_tuning"]
            * len(history2.history["accuracy"])
        ),
        "accuracy": train_acc,
        "val_accuracy": val_acc,
        "loss": train_loss,
        "val_loss": val_loss
    })

    history_df.to_csv(
        RESULTS_DIR / "mobilenet_training_history.csv",
        index=False
    )


# --------------------------------------------------
# Main training function
# --------------------------------------------------

def main():

    print("=" * 60)
    print("EcoSort AI - MobileNetV2 Training")
    print("=" * 60)

    print("TensorFlow version:", tf.__version__)
    print(
        "Available GPUs:",
        tf.config.list_physical_devices("GPU")
    )

    train_ds, val_ds = load_datasets()

    model, base_model = build_mobilenet_model(
        input_shape=(224, 224, 3),
        num_classes=NUM_CLASSES,
        learning_rate=TRANSFER_LR
    )

    model.summary()

    start_time = time.time()

    # ----------------------------------------------
    # Stage 1: Transfer learning
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("STAGE 1: TRANSFER LEARNING")
    print("=" * 60)

    transfer_path = MODELS_DIR / "mobilenet_transfer_best.keras"

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=TRANSFER_EPOCHS,
        callbacks=create_callbacks(
            transfer_path,
            RESULTS_DIR / "mobilenet_transfer_log.csv"
        ),
        shuffle=False
    )

    # Load best transfer learning checkpoint
    model = tf.keras.models.load_model(transfer_path)

    transfer_loss, transfer_acc = model.evaluate(
        val_ds,
        verbose=0
    )

    print(
        f"\nTransfer learning validation accuracy: "
        f"{transfer_acc * 100:.2f}%"
    )

    # Locate MobileNetV2 inside loaded model
    base_model = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "mobilenetv2" in layer.name.lower()
    )

    # ----------------------------------------------
    # Stage 2: Fine-tuning
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("STAGE 2: FINE-TUNING")
    print("=" * 60)

    model = prepare_fine_tuning(
        model,
        base_model,
        unfreeze_layers=30,
        learning_rate=FINE_TUNE_LR
    )

    trainable_params = sum(
        int(np.prod(weight.shape))
        for weight in model.trainable_weights
    )

    print(
        "Trainable parameters after unfreezing:",
        trainable_params
    )

    fine_tune_path = (
        MODELS_DIR / "mobilenet_finetuned_best.keras"
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=create_callbacks(
            fine_tune_path,
            RESULTS_DIR / "mobilenet_finetune_log.csv"
        ),
        shuffle=False
    )

    # Load best fine-tuned model
    model = tf.keras.models.load_model(fine_tune_path)

    fine_loss, fine_acc = model.evaluate(
        val_ds,
        verbose=0
    )

    # ----------------------------------------------
    # Select best model using validation loss
    # ----------------------------------------------

    if fine_loss <= transfer_loss:

        selected_model = model
        selected_stage = "fine_tuning"
        selected_loss = fine_loss
        selected_acc = fine_acc

    else:

        selected_model = tf.keras.models.load_model(
            transfer_path
        )

        selected_stage = "transfer_learning"
        selected_loss = transfer_loss
        selected_acc = transfer_acc

    selected_model.save(
        MODELS_DIR / "mobilenet_best.keras"
    )

    training_minutes = (
        time.time() - start_time
    ) / 60

    # Generate graphs
    plot_training_history(history1, history2)

    best_val_accuracy = max(
        history1.history["val_accuracy"]
        + history2.history["val_accuracy"]
    )

    # Save summary metrics
    metrics = {
        "model": "MobileNetV2",
        "total_parameters": int(
            selected_model.count_params()
        ),
        "transfer_epochs": len(
            history1.history["accuracy"]
        ),
        "fine_tune_epochs": len(
            history2.history["accuracy"]
        ),
        "transfer_validation_accuracy": float(
            transfer_acc
        ),
        "transfer_validation_loss": float(
            transfer_loss
        ),
        "fine_tuned_validation_accuracy": float(
            fine_acc
        ),
        "fine_tuned_validation_loss": float(
            fine_loss
        ),
        "best_validation_accuracy": float(
            best_val_accuracy
        ),
        "selected_model_validation_accuracy": float(
            selected_acc
        ),
        "selected_model_validation_loss": float(
            selected_loss
        ),
        "selected_stage": selected_stage,
        "training_time_minutes": training_minutes,
        "class_names": CLASS_NAMES
    }

    with open(
        RESULTS_DIR / "mobilenet_training_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    # ----------------------------------------------
    # Final training summary
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("MobileNetV2 Training Completed")
    print("=" * 60)

    print(
        f"Transfer learning accuracy: "
        f"{transfer_acc * 100:.2f}%"
    )

    print(
        f"Fine-tuned validation accuracy: "
        f"{fine_acc * 100:.2f}%"
    )

    print(
        f"Best validation accuracy: "
        f"{best_val_accuracy * 100:.2f}%"
    )

    print(
        f"Selected model validation accuracy: "
        f"{selected_acc * 100:.2f}%"
    )

    print("Selected stage:", selected_stage)

    print(
        f"Training time: "
        f"{training_minutes:.2f} minutes"
    )

    print("\nModels saved in:", MODELS_DIR)
    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()