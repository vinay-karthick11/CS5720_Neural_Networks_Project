"""
EcoSort AI - Robustness Testing

Evaluates Custom CNN and MobileNetV2 under
simulated challenging image conditions.

Conditions:
1. Original images
2. Low brightness
3. High brightness
4. Gaussian noise
5. Gaussian blur
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score

from src.evaluate import (
    RESULTS_DIR,
    MODEL_CONFIGS,
    CLASS_NAMES,
    load_test_dataset
)

RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)

CONDITIONS = [
    "Original",
    "Low Brightness",
    "High Brightness",
    "Gaussian Noise",
    "Gaussian Blur"
]


# --------------------------------------------------
# Gaussian blur
# --------------------------------------------------

def gaussian_blur(images, kernel_size=7, sigma=2.0):

    coordinates = tf.range(
        -(kernel_size // 2),
        kernel_size // 2 + 1,
        dtype=tf.float32
    )

    kernel_1d = tf.exp(
        -(coordinates ** 2) / (2.0 * sigma ** 2)
    )

    kernel_1d /= tf.reduce_sum(kernel_1d)

    kernel_2d = (
        kernel_1d[:, None] *
        kernel_1d[None, :]
    )

    kernel_2d = kernel_2d[:, :, None, None]

    kernel = tf.tile(
        kernel_2d,
        [1, 1, 3, 1]
    )

    padding = kernel_size // 2

    padded_images = tf.pad(
        images,
        [
            [0, 0],
            [padding, padding],
            [padding, padding],
            [0, 0]
        ],
        mode="REFLECT"
    )

    return tf.nn.depthwise_conv2d(
        padded_images,
        kernel,
        strides=[1, 1, 1, 1],
        padding="VALID"
    )


# --------------------------------------------------
# Apply image corruption
# --------------------------------------------------

def apply_condition(images, condition, batch_index=0):

    images = tf.cast(images, tf.float32)

    if condition == "Original":

        transformed = images

    elif condition == "Low Brightness":

        transformed = images * 0.5

    elif condition == "High Brightness":

        transformed = images * 1.5

    elif condition == "Gaussian Noise":

        noise = tf.random.stateless_normal(
            shape=tf.shape(images),
            seed=[RANDOM_SEED, batch_index],
            mean=0.0,
            stddev=25.0
        )

        transformed = images + noise

    elif condition == "Gaussian Blur":

        transformed = gaussian_blur(images)

    else:

        raise ValueError(
            f"Unknown condition: {condition}"
        )

    return tf.clip_by_value(
        transformed, 0.0, 255.0
    )


# --------------------------------------------------
# Save sample corrupted images
# --------------------------------------------------

def save_sample_images(dataset):

    images, labels = next(iter(dataset))

    sample_index = 0

    fig, axes = plt.subplots(
        1, len(CONDITIONS),
        figsize=(17, 4)
    )

    for ax, condition in zip(axes, CONDITIONS):

        transformed = apply_condition(
            images,
            condition,
            batch_index=0
        )

        image = transformed[sample_index].numpy()

        ax.imshow(
            image.astype(np.uint8)
        )

        ax.set_title(condition)
        ax.axis("off")

    class_name = CLASS_NAMES[
        int(labels[sample_index].numpy())
    ]

    fig.suptitle(
        f"Robustness Test Conditions - {class_name}",
        fontsize=15
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "robustness_sample_images.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# Evaluate a model under one condition
# --------------------------------------------------

def evaluate_condition(model, dataset, condition):

    y_true = []
    y_pred = []

    start_time = time.perf_counter()

    for batch_index, (images, labels) in enumerate(dataset):

        transformed_images = apply_condition(
            images,
            condition,
            batch_index
        )

        probabilities = model(
            transformed_images,
            training=False
        ).numpy()

        predictions = np.argmax(
            probabilities,
            axis=1
        )

        y_true.extend(labels.numpy())
        y_pred.extend(predictions)

    elapsed = time.perf_counter() - start_time

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = accuracy_score(
        y_true, y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=range(len(CLASS_NAMES)),
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    return {
        "condition": condition,
        "test_images": int(len(y_true)),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "correct_predictions": int(
            np.sum(y_true == y_pred)
        ),
        "incorrect_predictions": int(
            np.sum(y_true != y_pred)
        ),
        "evaluation_time_seconds": float(elapsed)
    }


# --------------------------------------------------
# Evaluate all conditions
# --------------------------------------------------

def evaluate_model(model_name, model_path, dataset):

    print("\n" + "=" * 60)
    print(f"Robustness Testing: {model_name}")
    print("=" * 60)

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    results = []
    baseline_accuracy = None

    for condition in CONDITIONS:

        print(f"\nTesting: {condition}")

        metrics = evaluate_condition(
            model,
            dataset,
            condition
        )

        if condition == "Original":

            baseline_accuracy = metrics["accuracy"]

        metrics["model"] = model_name

        metrics["accuracy_drop_pp"] = float(
            (baseline_accuracy - metrics["accuracy"])
            * 100
        )

        results.append(metrics)

        print(
            f"Accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Macro F1: "
            f"{metrics['macro_f1']:.4f}"
        )

        print(
            f"Accuracy drop: "
            f"{metrics['accuracy_drop_pp']:.2f} pp"
        )

    return results


# --------------------------------------------------
# Generate comparison charts
# --------------------------------------------------

def generate_charts(df):

    accuracy_table = df.pivot(
        index="condition",
        columns="model",
        values="accuracy"
    ).reindex(CONDITIONS) * 100

    ax = accuracy_table.plot(
        kind="bar",
        figsize=(13, 7),
        color=["#3498db", "#2ecc71"],
        width=0.75
    )

    ax.set_title(
        "EcoSort AI - Model Robustness Comparison"
    )

    ax.set_xlabel("Image Condition")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_ylim(0, 110)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=3,
            fontsize=9
        )

    plt.xticks(rotation=20, ha="right")
    plt.legend(title="Model")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "robustness_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Accuracy degradation comparison.

    corrupted = df[
        df["condition"] != "Original"
    ]

    degradation = corrupted.pivot(
        index="condition",
        columns="model",
        values="accuracy_drop_pp"
    ).reindex(CONDITIONS[1:])

    ax = degradation.plot(
        kind="bar",
        figsize=(12, 7),
        color=["#3498db", "#2ecc71"]
    )

    ax.set_title(
        "Accuracy Degradation Under Image Corruption"
    )

    ax.set_ylabel(
        "Accuracy Drop (Percentage Points)"
    )

    ax.set_xlabel("Image Condition")
    ax.axhline(0, color="black", linewidth=0.8)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3
        )

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "robustness_accuracy_drop.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Macro F1-score comparison.

    f1_table = df.pivot(
        index="condition",
        columns="model",
        values="macro_f1"
    ).reindex(CONDITIONS) * 100

    ax = f1_table.plot(
        kind="bar",
        figsize=(12, 7),
        color=["#3498db", "#2ecc71"]
    )

    ax.set_title(
        "Robustness - Macro F1-Score Comparison"
    )

    ax.set_ylabel("Macro F1-Score (%)")
    ax.set_ylim(0, 110)

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=3,
            fontsize=9
        )

    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "robustness_f1_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():

    print("=" * 60)
    print("EcoSort AI - Robustness Testing")
    print("=" * 60)

    dataset, _ = load_test_dataset()

    save_sample_images(dataset)

    all_results = []

    for model_name, config in MODEL_CONFIGS.items():

        results = evaluate_model(
            model_name,
            config["path"],
            dataset
        )

        all_results.extend(results)

    df = pd.DataFrame(all_results)

    df.to_csv(
        RESULTS_DIR / "robustness_results.csv",
        index=False
    )

    with open(
        RESULTS_DIR / "robustness_results.json",
        "w"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4
        )

    generate_charts(df)

    # Average performance across corrupted conditions.

    corrupted = df[
        df["condition"] != "Original"
    ]

    summary = corrupted.groupby("model").agg(
        mean_corrupted_accuracy=("accuracy", "mean"),
        mean_corrupted_macro_f1=("macro_f1", "mean"),
        mean_accuracy_drop_pp=("accuracy_drop_pp", "mean"),
        worst_case_accuracy=("accuracy", "min")
    )

    summary.to_csv(
        RESULTS_DIR / "robustness_summary.csv"
    )

    print("\n" + "=" * 60)
    print("FINAL ROBUSTNESS RESULTS")
    print("=" * 60)

    display_df = df[
        [
            "model",
            "condition",
            "accuracy",
            "macro_f1",
            "accuracy_drop_pp"
        ]
    ].copy()

    display_df["accuracy"] *= 100

    print(
        display_df.round(4).to_string(index=False)
    )

    print("\nROBUSTNESS SUMMARY")
    print(summary.round(4).to_string())

    print("\n" + "=" * 60)
    print("ROBUSTNESS TESTING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("Results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    main()