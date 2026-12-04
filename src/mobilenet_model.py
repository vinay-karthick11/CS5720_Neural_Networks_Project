"""
EcoSort AI - MobileNetV2 Model

Transfer learning and fine-tuning for
12-category intelligent waste classification.
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_mobilenet_model(
    input_shape=(224, 224, 3),
    num_classes=12,
    learning_rate=0.001
):
    """Build the pretrained MobileNetV2 classifier."""

    # Data augmentation applied during training only
    data_augmentation = models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ],
        name="mobilenet_augmentation"
    )

    # Load pretrained ImageNet feature extractor
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers for transfer learning
    base_model.trainable = False

    # Input layer
    inputs = layers.Input(
        shape=input_shape,
        name="input_image"
    )

    # Apply augmentation
    x = data_augmentation(inputs)

    # Normalize pixel values from [0, 255] to [-1, 1]
    x = layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1,
        name="mobilenet_preprocessing"
    )(x)

    # Extract pretrained features
    x = base_model(x, training=False)

    # Classification head
    x = layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = layers.Dense(
        128,
        activation="relu",
        name="classifier_dense"
    )(x)

    x = layers.Dropout(
        0.3,
        name="classifier_dropout"
    )(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions"
    )(x)

    # Create the complete model
    model = models.Model(
        inputs,
        outputs,
        name="EcoSort_MobileNetV2"
    )

    # Compile for initial transfer learning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model, base_model


def prepare_fine_tuning(
    model,
    base_model,
    unfreeze_layers=30,
    learning_rate=0.00001
):
    """Unfreeze the final pretrained layers."""

    base_model.trainable = True

    # Freeze all layers except the last 30
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False

    for layer in base_model.layers[-unfreeze_layers:]:
        # Keep Batch Normalization layers frozen
        layer.trainable = not isinstance(
            layer,
            layers.BatchNormalization
        )

    # Recompile using a smaller learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    print("=" * 60)
    print("EcoSort AI - MobileNetV2 Architecture")
    print("=" * 60)

    model, base_model = build_mobilenet_model()

    model.summary()

    print("\nTotal base model layers:",
          len(base_model.layers))

    print("Base model trainable:",
          base_model.trainable)

    print("\nMobileNetV2 model created successfully!")