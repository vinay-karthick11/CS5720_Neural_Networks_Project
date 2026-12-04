"""
EcoSort AI - Independent Model Evaluation

Evaluates Custom CNN and fine-tuned MobileNetV2
using the same held-out test dataset.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# Project configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
RANDOM_SEED = 42
EXPECTED_TEST_IMAGES = 1551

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

MODEL_CONFIGS = {
    "Custom CNN": {
        "path": MODELS_DIR / "custom_cnn_best.keras",
        "prefix": "custom_cnn"
    },
    "MobileNetV2": {
        "path": MODELS_DIR / "mobilenet_best.keras",
        "prefix": "mobilenet"
    }
}

tf.keras.utils.set_random_seed(RANDOM_SEED)


# --------------------------------------------------
# Locate the test dataset
# --------------------------------------------------

def find_test_directory():

    candidates = []

    for path in (ROOT_DIR / "data").rglob("test"):

        if path.is_dir() and all(
            (path / name).is_dir()
            for name in CLASS_NAMES
        ):
            candidates.append(path)

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one test directory, found: {candidates}"
        )

    return candidates[0]


# --------------------------------------------------
# Load the independent test dataset
# --------------------------------------------------

def load_test_dataset():

    test_dir = find_test_directory()

    print("\nTest directory:", test_dir)

    dataset = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    file_paths = list(dataset.file_paths)

    if len(file_paths) != EXPECTED_TEST_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_TEST_IMAGES} test images, "
            f"found {len(file_paths)}."
        )

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset, file_paths


# --------------------------------------------------
# Generate confusion matrix
# --------------------------------------------------

def save_confusion_matrix(
    y_true, y_pred, model_name, prefix
):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=range(len(CLASS_NAMES))
    )

    plt.figure(figsize=(12, 10))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.title(f"{model_name} - Test Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{prefix}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        RESULTS_DIR / f"{prefix}_confusion_matrix.csv"
    )


# --------------------------------------------------
# Generate per-class performance graph
# --------------------------------------------------

def save_class_performance(report, model_name, prefix):

    class_df = pd.DataFrame(report).transpose()
    class_df = class_df.loc[CLASS_NAMES]

    ax = class_df[
        ["precision", "recall", "f1-score"]
    ].plot(
        kind="bar",
        figsize=(14, 7),
        color=["#3498db", "#2ecc71", "#e67e22"]
    )

    ax.set_title(f"{model_name} - Per-Class Performance")
    ax.set_xlabel("Waste Category")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)

    plt.xticks(rotation=45, ha="right")
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{prefix}_class_performance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# Evaluate an individual model
# --------------------------------------------------

def evaluate_model(
    model_name, model_path, prefix, dataset, file_paths
):

    print("\n" + "=" * 60)
    print(f"Evaluating {model_name}")
    print("=" * 60)

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # Warm-up before timing inference.
    sample_images, _ = next(iter(dataset))
    model(sample_images, training=False).numpy()

    true_labels = []
    predicted_probabilities = []
    inference_seconds = 0.0

    # Both models receive the same raw RGB images.
    # Preprocessing is expected inside each saved model.
    for images, labels in dataset:

        start_time = time.perf_counter()

        probabilities = model(
            images,
            training=False
        ).numpy()

        inference_seconds += (
            time.perf_counter() - start_time
        )

        true_labels.extend(labels.numpy())
        predicted_probabilities.extend(probabilities)

    y_true = np.asarray(true_labels)
    y_prob = np.asarray(predicted_probabilities)

    # Validate that model outputs are probabilities.
    if (
        not np.all(np.isfinite(y_prob))
        or np.any(y_prob < 0)
        or not np.allclose(
            y_prob.sum(axis=1), 1.0, atol=1e-4
        )
    ):
        raise ValueError(
            f"{model_name} did not produce valid "
            "softmax probabilities."
        )

    y_pred = np.argmax(y_prob, axis=1)

    # Calculate classification metrics.
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true, y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true, y_pred,
        average="weighted",
        zero_division=0
    )

    test_loss = float(
        tf.keras.losses.sparse_categorical_crossentropy(
            y_true,
            y_prob
        ).numpy().mean()
    )

    # Classification report.
    report = classification_report(
        y_true,
        y_pred,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        zero_division=0,
        digits=4
    )

    print("\nClassification Report:\n")
    print(report_text)

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / f"{prefix}_classification_report.csv"
    )

    with open(
        RESULTS_DIR / f"{prefix}_classification_report.txt",
        "w"
    ) as file:
        file.write(report_text)

    # Save individual image predictions.
    predictions_df = pd.DataFrame({
        "image_path": [
            str(Path(path).relative_to(ROOT_DIR))
            for path in file_paths
        ],
        "actual_class": [
            CLASS_NAMES[i] for i in y_true
        ],
        "predicted_class": [
            CLASS_NAMES[i] for i in y_pred
        ],
        "confidence": np.max(y_prob, axis=1),
        "correct": y_true == y_pred
    })

    predictions_df.to_csv(
        RESULTS_DIR / f"{prefix}_test_predictions.csv",
        index=False
    )

    # Generate evaluation visualizations.
    save_confusion_matrix(
        y_true, y_pred, model_name, prefix
    )

    save_class_performance(
        report, model_name, prefix
    )

    metrics = {
        "model": model_name,
        "test_images": int(len(y_true)),
        "test_accuracy": float(accuracy),
        "test_loss": test_loss,
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "total_parameters": int(model.count_params()),
        "model_size_mb": float(
            model_path.stat().st_size / (1024 ** 2)
        ),
        "inference_time_seconds": inference_seconds,
        "average_inference_ms": (
            inference_seconds / len(y_true) * 1000
        ),
        "correct_predictions": int(
            np.sum(y_true == y_pred)
        ),
        "incorrect_predictions": int(
            np.sum(y_true != y_pred)
        )
    }

    with open(
        RESULTS_DIR / f"{prefix}_test_metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1-Score: {macro_f1:.4f}")
    print(f"Weighted F1-Score: {weighted_f1:.4f}")
    print(
        f"Average Inference Time: "
        f"{metrics['average_inference_ms']:.2f} ms/image"
    )

    return metrics


# --------------------------------------------------
# Compare both models
# --------------------------------------------------

def compare_models(results):

    df = pd.DataFrame(results)

    df.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "model_comparison.json",
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    comparison = df.set_index("model")[
        [
            "test_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1"
        ]
    ].transpose() * 100

    comparison.index = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]

    ax = comparison.plot(
        kind="bar",
        figsize=(11, 7),
        color=["#3498db", "#2ecc71"],
        width=0.7
    )

    ax.set_title("EcoSort AI - Test Performance Comparison")
    ax.set_ylabel("Performance (%)")
    ax.set_ylim(0, 110)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=3,
            fontsize=9
        )

    plt.xticks(rotation=0)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "model_performance_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Inference time comparison.
    plt.figure(figsize=(8, 6))

    bars = plt.bar(
        df["model"],
        df["average_inference_ms"],
        color=["#3498db", "#2ecc71"]
    )

    plt.bar_label(bars, fmt="%.2f ms", padding=3)
    plt.title("Average Batched Inference Time per Image")
    plt.ylabel("Milliseconds per Image")
    plt.ylim(
        0, df["average_inference_ms"].max() * 1.2
    )
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "inference_time_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(
        df[
            [
                "model",
                "test_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1",
                "average_inference_ms"
            ]
        ].to_string(index=False)
    )

    improvement = (
        results[1]["test_accuracy"]
        - results[0]["test_accuracy"]
    ) * 100

    print(
        f"\nMobileNetV2 accuracy difference: "
        f"{improvement:+.2f} percentage points"
    )


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    print("=" * 60)
    print("EcoSort AI - Independent Test Evaluation")
    print("=" * 60)

    print("TensorFlow version:", tf.__version__)

    dataset, file_paths = load_test_dataset()

    results = []

    for model_name, config in MODEL_CONFIGS.items():

        metrics = evaluate_model(
            model_name,
            config["path"],
            config["prefix"],
            dataset,
            file_paths
        )

        results.append(metrics)

    compare_models(results)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()