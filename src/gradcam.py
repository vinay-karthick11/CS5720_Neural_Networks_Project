"""
EcoSort AI - Explainable Artificial Intelligence

Grad-CAM visualization for:
1. Custom CNN
2. Fine-tuned MobileNetV2

Generates visual explanations for all 12 waste classes.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from src.evaluate import load_test_dataset


# ==================================================
# Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

GRADCAM_DIR = RESULTS_DIR / "gradcam"

GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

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

MODEL_PATHS = {
    "Custom CNN": MODELS_DIR / "custom_cnn_best.keras",
    "MobileNetV2": MODELS_DIR / "mobilenet_best.keras"
}

RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)


# ==================================================
# Custom CNN Grad-CAM model
# ==================================================

def build_custom_gradcam_model(model):

    last_conv_layer = model.get_layer("conv_256")

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[
            last_conv_layer.output,
            model.output
        ]
    )

    return grad_model


# ==================================================
# MobileNetV2 Grad-CAM model
# ==================================================

def build_mobilenet_gradcam_model(model):

    base_model = model.get_layer(
        "mobilenetv2_1.00_224"
    )

    feature_model = tf.keras.Model(
        inputs=base_model.inputs,
        outputs=[
            base_model.get_layer("Conv_1").output,
            base_model.output
        ]
    )

    inputs = tf.keras.Input(
        shape=(224, 224, 3)
    )

    x = model.get_layer(
        "mobilenet_augmentation"
    )(inputs, training=False)

    x = model.get_layer(
        "mobilenet_preprocessing"
    )(x)

    conv_outputs, x = feature_model(
        x,
        training=False
    )

    x = model.get_layer(
        "global_average_pooling"
    )(x)

    x = model.get_layer(
        "classifier_dense"
    )(x)

    x = model.get_layer(
        "classifier_dropout"
    )(x, training=False)

    predictions = model.get_layer(
        "predictions"
    )(x)

    grad_model = tf.keras.Model(
        inputs=inputs,
        outputs=[
            conv_outputs,
            predictions
        ]
    )

    return grad_model


# ==================================================
# Generate Grad-CAM heatmap
# ==================================================

def generate_heatmap(
    grad_model,
    image,
    class_index=None
):

    image = tf.convert_to_tensor(
        image,
        dtype=tf.float32
    )

    if len(image.shape) == 3:

        image = tf.expand_dims(
            image,
            axis=0
        )

    with tf.GradientTape() as tape:

        tape.watch(image)

        conv_outputs, predictions = grad_model(
            image,
            training=False
        )

        if class_index is None:

            class_index = int(
                tf.argmax(predictions[0]).numpy()
            )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:

        raise RuntimeError(
            "Grad-CAM gradients could not be calculated."
        )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    confidence = float(
        predictions[0, class_index].numpy()
    )

    return (
        heatmap.numpy(),
        class_index,
        confidence
    )


# ==================================================
# Overlay heatmap on original image
# ==================================================

def create_overlay(
    image,
    heatmap,
    alpha=0.40
):

    image = np.asarray(
        image,
        dtype=np.float32
    )

    image = np.clip(
        image / 255.0,
        0.0,
        1.0
    )

    heatmap = tf.image.resize(
        heatmap[..., None],
        (image.shape[0], image.shape[1])
    ).numpy().squeeze()

    heatmap = np.clip(
        heatmap,
        0.0,
        1.0
    )

    colormap = plt.get_cmap("jet")

    colored_heatmap = colormap(
        heatmap
    )[..., :3]

    overlay = (
        (1 - alpha) * image
        + alpha * colored_heatmap
    )

    overlay = np.clip(
        overlay,
        0.0,
        1.0
    )

    return overlay


# ==================================================
# Select one test image from each category
# ==================================================

def select_test_samples(dataset):

    samples = {}

    for images, labels in dataset:

        for image, label in zip(images, labels):

            class_index = int(label.numpy())

            if class_index not in samples:

                samples[class_index] = image.numpy()

            if len(samples) == len(CLASS_NAMES):

                return samples

    return samples


# ==================================================
# Verify Grad-CAM model predictions
# ==================================================

def verify_predictions(
    original_model,
    grad_model,
    image
):

    image_batch = tf.expand_dims(
        tf.convert_to_tensor(
            image,
            dtype=tf.float32
        ),
        axis=0
    )

    original_predictions = original_model(
        image_batch,
        training=False
    ).numpy()

    _, grad_predictions = grad_model(
        image_batch,
        training=False
    )

    np.testing.assert_allclose(
        original_predictions,
        grad_predictions.numpy(),
        rtol=1e-4,
        atol=1e-5
    )


# ==================================================
# Generate comparison for one image
# ==================================================

def save_class_comparison(
    image,
    true_class,
    grad_models
):

    true_name = CLASS_NAMES[true_class]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 9)
    )

    records = []

    for row, (model_name, grad_model) in enumerate(
        grad_models.items()
    ):

        heatmap, prediction, confidence = (
            generate_heatmap(
                grad_model,
                image
            )
        )

        predicted_name = CLASS_NAMES[prediction]

        correct = prediction == true_class

        overlay = create_overlay(
            image,
            heatmap
        )

        # Original image

        axes[row, 0].imshow(
            np.clip(image, 0, 255).astype(np.uint8)
        )

        axes[row, 0].set_title(
            f"{model_name}\n"
            f"Actual: {true_name}"
        )

        # Activation heatmap

        axes[row, 1].imshow(
            heatmap,
            cmap="jet",
            vmin=0,
            vmax=1
        )

        axes[row, 1].set_title(
            "Grad-CAM Heatmap"
        )

        # Overlay

        axes[row, 2].imshow(
            overlay
        )

        axes[row, 2].set_title(
            f"Predicted: {predicted_name}\n"
            f"Confidence: {confidence * 100:.2f}%",
            color="green" if correct else "red"
        )

        for ax in axes[row]:

            ax.axis("off")

        records.append({
            "model": model_name,
            "actual_class": true_name,
            "predicted_class": predicted_name,
            "confidence": confidence,
            "correct": bool(correct),
            "nonzero_heatmap": bool(
                np.max(heatmap) > 0
            )
        })

    fig.suptitle(
        f"EcoSort AI - Explainable Waste Classification\n"
        f"Category: {true_name}",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    output_path = (
        GRADCAM_DIR /
        f"gradcam_{true_name}.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return records


# ==================================================
# Generate overall Grad-CAM gallery
# ==================================================

def save_gradcam_gallery(
    samples,
    grad_model,
    model_name
):

    fig, axes = plt.subplots(
        4,
        3,
        figsize=(12, 16)
    )

    axes = axes.flatten()

    for ax in axes:

        ax.axis("off")

    for class_index, image in sorted(
        samples.items()
    ):

        heatmap, prediction, confidence = (
            generate_heatmap(
                grad_model,
                image
            )
        )

        overlay = create_overlay(
            image,
            heatmap
        )

        axes[class_index].imshow(
            overlay
        )

        axes[class_index].set_title(
            f"Actual: {CLASS_NAMES[class_index]}\n"
            f"Predicted: {CLASS_NAMES[prediction]}\n"
            f"Confidence: {confidence * 100:.1f}%",
            fontsize=10,
            color=(
                "green"
                if prediction == class_index
                else "red"
            )
        )

    fig.suptitle(
        f"EcoSort AI - {model_name}\n"
        "Grad-CAM Visualization Gallery",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    filename = (
        model_name.lower()
        .replace(" ", "_")
    )

    plt.savefig(
        GRADCAM_DIR /
        f"{filename}_gradcam_gallery.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# Main execution
# ==================================================

def main():

    print("=" * 60)
    print("EcoSort AI - Grad-CAM Explainable AI")
    print("=" * 60)

    dataset, _ = load_test_dataset()

    samples = select_test_samples(dataset)

    print(
        f"\nSelected {len(samples)} test images."
    )

    if len(samples) != len(CLASS_NAMES):

        raise RuntimeError(
            "Could not find samples for all waste classes."
        )

    grad_models = {}

    first_image = next(
        iter(samples.values())
    )

    for model_name, model_path in MODEL_PATHS.items():

        print(f"\nLoading {model_name}...")

        model = tf.keras.models.load_model(
            model_path,
            compile=False
        )

        if model_name == "Custom CNN":

            grad_model = (
                build_custom_gradcam_model(model)
            )

        else:

            grad_model = (
                build_mobilenet_gradcam_model(model)
            )

        verify_predictions(
            model,
            grad_model,
            first_image
        )

        grad_models[model_name] = grad_model

        print(
            f"{model_name}: "
            "Grad-CAM model verified successfully."
        )

    all_records = []

    print("\nGenerating class comparisons...\n")

    for class_index, image in sorted(
        samples.items()
    ):

        records = save_class_comparison(
            image,
            class_index,
            grad_models
        )

        all_records.extend(records)

        print(
            f"Completed: {CLASS_NAMES[class_index]}"
        )

        for record in records:

            print(
                f"  {record['model']}: "
                f"{record['predicted_class']} "
                f"({record['confidence'] * 100:.2f}%)"
            )

            if not record["nonzero_heatmap"]:

                print(
                    "  Warning: No positive Grad-CAM activation."
                )

    print("\nGenerating visualization galleries...")

    for model_name, grad_model in grad_models.items():

        save_gradcam_gallery(
            samples,
            grad_model,
            model_name
        )

    with open(
        GRADCAM_DIR / "gradcam_predictions.json",
        "w"
    ) as file:

        json.dump(
            all_records,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("GRAD-CAM COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(
        "Waste categories:",
        len(samples)
    )

    print(
        "Models explained:",
        len(grad_models)
    )

    print(
        "Total sample explanations:",
        len(all_records)
    )

    print(
        "Results saved in:",
        GRADCAM_DIR
    )


if __name__ == "__main__":
    main()