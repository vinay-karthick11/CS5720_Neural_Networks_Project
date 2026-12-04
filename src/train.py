import json
import time
from pathlib import Path

import tensorflow as tf
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.custom_cnn import build_custom_cnn


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Training hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 25
LEARNING_RATE = 0.001
RANDOM_SEED = 42


def load_datasets():
    """
    Load training and validation datasets.
    Testing data is reserved for final evaluation.
    """

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
        seed=RANDOM_SEED
    )

    class_names = train_ds.class_names

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        class_names=class_names,
        shuffle=False
    )

    if len(class_names) != 12:
        raise ValueError(
            f"Expected 12 classes, found {len(class_names)}"
        )

    # Save class labels for evaluation and deployment.
    with open(RESULTS_DIR / "class_names.json", "w") as file:
        json.dump(class_names, file, indent=4)

    print("\nWaste categories:")

    for index, name in enumerate(class_names):
        print(f"{index}: {name}")

    # Prefetch batches without caching the entire dataset.
    train_ds = train_ds.prefetch(1)
    val_ds = val_ds.prefetch(1)

    return train_ds, val_ds, class_names


def plot_training_history(history):
    """
    Generate training accuracy and loss graphs.
    """

    epochs = range(1, len(history.history["loss"]) + 1)

    # Accuracy graph
    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history.history["accuracy"],
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        history.history["val_accuracy"],
        label="Validation Accuracy"
    )

    plt.title("Custom CNN - Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "custom_cnn_accuracy.png",
        dpi=300
    )

    plt.close()

    # Loss graph
    plt.figure(figsize=(10, 6))

    plt.plot(
        epochs,
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("Custom CNN - Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "custom_cnn_loss.png",
        dpi=300
    )

    plt.close()


def main():

    tf.keras.utils.set_random_seed(RANDOM_SEED)

    print("=" * 60)
    print("EcoSort AI - Custom CNN Training")
    print("=" * 60)

    print("TensorFlow version:", tf.__version__)
    print(
        "Available GPUs:",
        tf.config.list_physical_devices("GPU")
    )

    # Load training and validation datasets.
    train_ds, val_ds, class_names = load_datasets()

    # Build the custom CNN.
    model = build_custom_cnn(
        input_shape=(224, 224, 3),
        num_classes=len(class_names)
    )

    # Configure the optimizer and loss function.
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Save the best model based on validation loss.
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            MODELS_DIR / "custom_cnn_best.keras"
        ),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    # Stop training when validation loss stops improving.
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    # Reduce learning rate when improvement slows.
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )

    # Save training metrics after every epoch.
    csv_logger = tf.keras.callbacks.CSVLogger(
        str(RESULTS_DIR / "custom_cnn_training_log.csv")
    )

    print("\nStarting Custom CNN training...\n")

    start_time = time.time()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[
            checkpoint,
            early_stopping,
            reduce_lr,
            csv_logger
        ],
        verbose=1
    )

    training_time = time.time() - start_time

    # Load and save the best checkpoint.
    best_model = tf.keras.models.load_model(
        str(MODELS_DIR / "custom_cnn_best.keras")
    )

    best_model.save(
        str(MODELS_DIR / "custom_cnn_final.keras")
    )

    # Save complete training history.
    history_df = pd.DataFrame(history.history)

    history_df.index += 1
    history_df.index.name = "epoch"

    history_df.to_csv(
        RESULTS_DIR / "custom_cnn_history.csv"
    )

    # Generate training graphs.
    plot_training_history(history)

    # Collect final training statistics.
    best_epoch = int(
        history_df["val_loss"].idxmin()
    )

    summary = {
        "model": "Custom CNN",
        "total_parameters": model.count_params(),
        "number_of_classes": len(class_names),
        "batch_size": BATCH_SIZE,
        "maximum_epochs": EPOCHS,
        "completed_epochs": len(history_df),
        "learning_rate": LEARNING_RATE,
        "best_epoch_by_validation_loss": best_epoch,
        "best_validation_accuracy": float(
            history_df["val_accuracy"].max()
        ),
        "selected_model_validation_accuracy": float(
            history_df.loc[best_epoch, "val_accuracy"]
        ),
        "minimum_validation_loss": float(
            history_df["val_loss"].min()
        ),
        "training_time_seconds": training_time,
        "training_time_minutes": training_time / 60
    }

    with open(
        RESULTS_DIR / "custom_cnn_summary.json",
        "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("Custom CNN Training Completed")
    print("=" * 60)

    print(
        "Completed epochs:",
        summary["completed_epochs"]
    )

    print(
        "Best validation accuracy:",
        f"{summary['best_validation_accuracy']:.2%}"
    )

    print(
        "Selected model validation accuracy:",
        f"{summary['selected_model_validation_accuracy']:.2%}"
    )

    print(
        "Training time:",
        f"{training_time / 60:.2f} minutes"
    )

    print("\nModel saved in:", MODELS_DIR)
    print("Training results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()