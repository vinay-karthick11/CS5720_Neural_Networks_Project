import tensorflow as tf
from tensorflow.keras import layers, models


def build_custom_cnn(
    input_shape=(224, 224, 3),
    num_classes=12
):
    """
    Build a custom CNN for waste classification.
    """

    inputs = layers.Input(
        shape=input_shape,
        name="input_image"
    )

    # Data augmentation to improve generalization.
    augmentation = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1)
    ], name="data_augmentation")

    x = augmentation(inputs)

    # Normalize pixel values to the range [0, 1].
    x = layers.Rescaling(1.0 / 255)(x)

    # Four convolutional feature extraction blocks.
    for filters in [32, 64, 128, 256]:

        x = layers.Conv2D(
            filters,
            kernel_size=(3, 3),
            padding="same",
            use_bias=False,
            name=f"conv_{filters}"
        )(x)

        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2))(x)

    # Convert feature maps into a feature vector.
    x = layers.GlobalAveragePooling2D()(x)

    # Fully connected classification layer.
    x = layers.Dense(
        128,
        activation="relu"
    )(x)

    # Reduce overfitting.
    x = layers.Dropout(0.5)(x)

    # Multi-class classification output.
    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions"
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="EcoSort_Custom_CNN"
    )

    return model


if __name__ == "__main__":
    model = build_custom_cnn()
    model.summary()