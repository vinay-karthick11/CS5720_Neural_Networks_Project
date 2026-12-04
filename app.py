"""
EcoSort AI
Intelligent Waste Classification with Explainable AI

Interactive Streamlit application for comparing
Custom CNN and Fine-Tuned MobileNetV2.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image, ImageOps

from src.gradcam import (
    build_custom_gradcam_model,
    build_mobilenet_gradcam_model,
    generate_heatmap,
    create_overlay
)


# ==================================================
# Application configuration
# ==================================================

st.set_page_config(
    page_title="EcoSort AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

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
    "Custom CNN":
        MODELS_DIR / "custom_cnn_best.keras",

    "MobileNetV2":
        MODELS_DIR / "mobilenet_best.keras"
}

DISPOSAL_GUIDE = {
    "battery":
        "Take batteries to an appropriate battery "
        "collection or hazardous waste facility.",

    "biological":
        "Consider composting suitable organic waste "
        "where local facilities accept it.",

    "brown-glass":
        "Recycle through an approved glass "
        "collection program.",

    "cardboard":
        "Flatten clean, dry cardboard and place it "
        "in an accepted recycling container.",

    "clothes":
        "Donate reusable clothing or use a "
        "textile recycling collection program.",

    "green-glass":
        "Use an approved glass recycling facility.",

    "metal":
        "Recycle accepted metal items through "
        "local recycling or scrap metal programs.",

    "paper":
        "Recycle clean and dry paper according "
        "to local recycling guidelines.",

    "plastic":
        "Check the plastic type and local recycling "
        "rules before placing it in recycling.",

    "shoes":
        "Donate wearable shoes or use a suitable "
        "shoe recycling program.",

    "trash":
        "Use general waste disposal if the item "
        "cannot be reused or recycled.",

    "white-glass":
        "Use an approved clear glass "
        "recycling collection program."
}


# ==================================================
# Application styling
# ==================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1300px;
    }

    .hero {
        background: linear-gradient(
            120deg, #064e3b, #15803d
        );
        color: white;
        padding: 35px;
        border-radius: 18px;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 42px;
        margin-bottom: 10px;
    }

    .hero p {
        color: #dcfce7;
        font-size: 18px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid #94a3b844;
        border-radius: 12px;
        padding: 16px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# Load trained models
# ==================================================

@st.cache_resource
def load_model(model_name):

    model_path = MODEL_PATHS[model_name]

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model


@st.cache_resource
def load_gradcam_model(model_name):

    model = load_model(model_name)

    if model_name == "Custom CNN":

        return build_custom_gradcam_model(model)

    return build_mobilenet_gradcam_model(model)


# ==================================================
# Load experimental results
# ==================================================

@st.cache_data
def load_json(filename):

    path = RESULTS_DIR / filename

    if path.exists():

        with open(path, "r") as file:

            return json.load(file)

    return None


@st.cache_data
def load_csv(filename):

    path = RESULTS_DIR / filename

    if path.exists():

        return pd.read_csv(path)

    return None


# ==================================================
# Image preprocessing
# ==================================================

def preprocess_image(image):

    image = ImageOps.exif_transpose(image)

    image = image.convert("RGB")

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    resized = tf.image.resize(
        image_array,
        (224, 224)
    ).numpy()

    batch = np.expand_dims(
        resized,
        axis=0
    )

    # Both trained models already contain
    # their own preprocessing layers.
    # Do not divide pixel values by 255 here.

    return resized, batch


# ==================================================
# Image classification
# ==================================================

def classify_image(model_name, image_batch):

    model = load_model(model_name)

    start_time = time.perf_counter()

    probabilities = model(
        image_batch,
        training=False
    ).numpy()[0]

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000

    predicted_index = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[predicted_index]
    )

    top_indices = np.argsort(
        probabilities
    )[::-1][:5]

    top_predictions = pd.DataFrame({
        "Waste category": [
            CLASS_NAMES[index]
            for index in top_indices
        ],
        "Confidence (%)": [
            float(probabilities[index] * 100)
            for index in top_indices
        ]
    })

    return {
        "predicted_index": predicted_index,
        "predicted_class": CLASS_NAMES[
            predicted_index
        ],
        "confidence": confidence,
        "inference_ms": elapsed_ms,
        "top_predictions": top_predictions
    }


# ==================================================
# Display classification results
# ==================================================

def display_prediction(
    model_name,
    resized_image,
    image_batch,
    show_gradcam,
    alpha,
    confidence_threshold
):

    st.subheader(model_name)

    result = classify_image(
        model_name,
        image_batch
    )

    predicted_class = result[
        "predicted_class"
    ]

    confidence = result["confidence"]

    col1, col2 = st.columns(2)

    col1.metric(
        "Predicted category",
        predicted_class.replace(
            "-", " "
        ).title()
    )

    col2.metric(
        "Model confidence",
        f"{confidence * 100:.2f}%"
    )

    st.progress(
        float(np.clip(confidence, 0, 1))
    )

    if confidence < confidence_threshold:

        st.warning(
            "Low-confidence prediction. "
            "Try uploading a clearer image "
            "or verify the item manually."
        )

    st.caption(
        f"Single-image inference time: "
        f"{result['inference_ms']:.2f} ms"
    )

    st.markdown("#### Top five predictions")

    chart_data = result[
        "top_predictions"
    ].set_index("Waste category")

    st.bar_chart(
        chart_data,
        horizontal=True
    )

    st.dataframe(
        result["top_predictions"],
        hide_index=True,
        use_container_width=True
    )

    if show_gradcam:

        st.markdown("#### Explainable AI")

        grad_model = load_gradcam_model(
            model_name
        )

        heatmap, _, _ = generate_heatmap(
            grad_model,
            resized_image,
            class_index=result[
                "predicted_index"
            ]
        )

        overlay = create_overlay(
            resized_image,
            heatmap,
            alpha=alpha
        )

        image_col, heat_col = st.columns(2)

        image_col.image(
            np.clip(
                resized_image,
                0,
                255
            ).astype(np.uint8),
            caption="Model input",
            use_container_width=True
        )

        heat_col.image(
            np.clip(
                overlay * 255,
                0,
                255
            ).astype(np.uint8),
            caption="Grad-CAM overlay",
            use_container_width=True
        )

        if np.max(heatmap) <= 0:

            st.warning(
                "No positive Grad-CAM "
                "activation was detected."
            )

        st.caption(
            "Warmer colors represent stronger "
            "positive activation for the "
            "predicted class."
        )

    st.markdown("#### Disposal recommendation")

    st.info(
        DISPOSAL_GUIDE[predicted_class]
    )

    st.caption(
        "Verify the item manually and follow "
        "local waste disposal regulations."
    )


# ==================================================
# Display saved experimental images
# ==================================================

def show_result_image(filename, caption):

    path = RESULTS_DIR / filename

    if path.exists():

        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )

    else:

        st.warning(
            f"Result image not found: {filename}"
        )


# ==================================================
# Sidebar navigation
# ==================================================

with st.sidebar:

    st.title("♻️ EcoSort AI")

    st.caption(
        "Deep Learning • Sustainability • XAI"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Waste Classification",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### Project information")

    st.write("**Models:** Custom CNN & MobileNetV2")

    st.write("**Waste categories:** 12")

    st.write("**Dataset:** 15,496 cleaned images")

    st.write("**Explainability:** Grad-CAM")

    st.divider()

    st.caption(
        "University of Central Missouri"
    )

    st.caption(
        "CS5720 — Neural Network and Deep Learning"
    )


# ==================================================
# Home page
# ==================================================

if page == "Home":

    st.markdown(
        """
        <div class="hero">
            <h1>♻️ EcoSort AI</h1>
            <p>
            Intelligent Waste Classification
            Using Custom CNN and Fine-Tuned
            MobileNetV2 with Explainable AI
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write(
        "EcoSort AI is a deep learning research "
        "application designed to classify waste "
        "images, compare neural network models "
        "and visualize model decisions."
    )

    comparison = load_json(
        "model_comparison.json"
    )

    if comparison:

        metrics = {
            item["model"]: item
            for item in comparison
        }

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Waste categories",
            "12"
        )

        col2.metric(
            "Cleaned dataset",
            "15,496"
        )

        col3.metric(
            "Custom CNN accuracy",
            f"{metrics['Custom CNN']['test_accuracy'] * 100:.2f}%"
        )

        col4.metric(
            "MobileNetV2 accuracy",
            f"{metrics['MobileNetV2']['test_accuracy'] * 100:.2f}%"
        )

    st.divider()

    st.header("How EcoSort AI works")

    a, b, c, d = st.columns(4)

    with a:

        st.subheader("1. Upload")

        st.write(
            "Provide a waste image."
        )

    with b:

        st.subheader("2. Classify")

        st.write(
            "Predict its waste category "
            "using trained neural networks."
        )

    with c:

        st.subheader("3. Explain")

        st.write(
            "Visualize relevant image regions "
            "using Grad-CAM."
        )

    with d:

        st.subheader("4. Dispose")

        st.write(
            "View general recycling and "
            "disposal recommendations."
        )

    st.divider()

    st.header("Supported waste categories")

    category_columns = st.columns(4)

    for index, category in enumerate(
        CLASS_NAMES
    ):

        with category_columns[index % 4]:

            st.markdown(
                f"✓ {category.replace('-', ' ').title()}"
            )

    st.divider()

    st.header("Explainable AI example")

    show_result_image(
        "gradcam/gradcam_plastic.png",
        "Grad-CAM comparison from the test dataset"
    )


# ==================================================
# Waste classification page
# ==================================================

elif page == "Waste Classification":

    st.title("Waste Classification")

    st.write(
        "Upload a waste image and compare "
        "the predictions of both trained models."
    )

    settings_col1, settings_col2 = st.columns(2)

    with settings_col1:

        selected_model = st.selectbox(
            "Select classification model",
            [
                "Compare Both Models",
                "Custom CNN",
                "MobileNetV2"
            ]
        )

        show_gradcam = st.checkbox(
            "Enable Grad-CAM Explainable AI",
            value=True
        )

    with settings_col2:

        confidence_threshold = st.slider(
            "Low-confidence warning threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.60,
            step=0.05
        )

        alpha = st.slider(
            "Grad-CAM overlay intensity",
            min_value=0.0,
            max_value=1.0,
            value=0.40,
            step=0.05,
            disabled=not show_gradcam
        )

    uploaded_file = st.file_uploader(
        "Upload a waste image",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:

        try:

            image = Image.open(uploaded_file)

            image = ImageOps.exif_transpose(
                image
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded waste image",
                width=350
            )

            resized_image, image_batch = (
                preprocess_image(image)
            )

            if st.button(
                "Classify Waste",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing waste image..."
                ):

                    if selected_model == (
                        "Compare Both Models"
                    ):

                        left, right = st.columns(2)

                        with left:

                            display_prediction(
                                "Custom CNN",
                                resized_image,
                                image_batch,
                                show_gradcam,
                                alpha,
                                confidence_threshold
                            )

                        with right:

                            display_prediction(
                                "MobileNetV2",
                                resized_image,
                                image_batch,
                                show_gradcam,
                                alpha,
                                confidence_threshold
                            )

                    else:

                        display_prediction(
                            selected_model,
                            resized_image,
                            image_batch,
                            show_gradcam,
                            alpha,
                            confidence_threshold
                        )

                st.success(
                    "Image analysis completed."
                )

        except Exception as error:

            st.error(
                f"Image analysis failed: {error}"
            )

    else:

        st.info(
            "Upload an image to begin classification."
        )

    st.caption(
        "The models classify images into 12 known "
        "categories. They may produce incorrect or "
        "overconfident predictions for unfamiliar "
        "objects. Confidence is not a guarantee "
        "of correctness."
    )


# ==================================================
# Model performance page
# ==================================================

elif page == "Model Performance":

    st.title("Experimental Results")

    st.write(
        "Independent test evaluation and "
        "robustness analysis of both models."
    )

    comparison = load_json(
        "model_comparison.json"
    )

    if comparison:

        df = pd.DataFrame(comparison)

        accuracy_tab, confusion_tab, robustness_tab, xai_tab = (
            st.tabs([
                "Model Comparison",
                "Confusion Matrices",
                "Robustness Testing",
                "Explainable AI"
            ])
        )

        with accuracy_tab:

            st.subheader(
                "Independent test performance"
            )

            metrics_table = df[[
                "model",
                "test_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1"
            ]].copy()

            for column in metrics_table.columns:

                if column != "model":

                    metrics_table[column] = (
                        metrics_table[column] * 100
                    ).round(2)

            metrics_table.columns = [
                "Model",
                "Accuracy (%)",
                "Macro Precision (%)",
                "Macro Recall (%)",
                "Macro F1 (%)",
                "Weighted F1 (%)"
            ]

            st.dataframe(
                metrics_table,
                hide_index=True,
                use_container_width=True
            )

            st.bar_chart(
                metrics_table.set_index("Model")
            )

            st.subheader(
                "Computational efficiency"
            )

            efficiency = df[[
                "model",
                "total_parameters",
                "model_size_mb",
                "average_inference_ms",
                "correct_predictions",
                "incorrect_predictions"
            ]].copy()

            st.dataframe(
                efficiency.round(3),
                hide_index=True,
                use_container_width=True
            )

            show_result_image(
                "inference_time_comparison.png",
                "Measured inference performance"
            )

        with confusion_tab:

            left, right = st.columns(2)

            with left:

                st.subheader("Custom CNN")

                show_result_image(
                    "custom_cnn_confusion_matrix.png",
                    "Custom CNN confusion matrix"
                )

            with right:

                st.subheader("MobileNetV2")

                show_result_image(
                    "mobilenet_confusion_matrix.png",
                    "MobileNetV2 confusion matrix"
                )

        with robustness_tab:

            st.subheader(
                "Robustness under image corruption"
            )

            robustness = load_csv(
                "robustness_results.csv"
            )

            if robustness is not None:

                table = robustness.pivot(
                    index="condition",
                    columns="model",
                    values="accuracy"
                ) * 100

                table = table.reindex([
                    "Original",
                    "Low Brightness",
                    "High Brightness",
                    "Gaussian Noise",
                    "Gaussian Blur"
                ])

                st.dataframe(
                    table.round(2),
                    use_container_width=True
                )

                st.bar_chart(table)

            show_result_image(
                "robustness_sample_images.png",
                "Simulated image corruption conditions"
            )

            show_result_image(
                "robustness_comparison.png",
                "Robustness accuracy comparison"
            )

            show_result_image(
                "robustness_accuracy_drop.png",
                "Accuracy degradation"
            )

            show_result_image(
                "robustness_f1_comparison.png",
                "Robustness macro F1 comparison"
            )

        with xai_tab:

            st.subheader(
                "Grad-CAM visual explanations"
            )

            category = st.selectbox(
                "Select waste category",
                CLASS_NAMES
            )

            show_result_image(
                f"gradcam/gradcam_{category}.png",
                f"Grad-CAM comparison: {category}"
            )

            with st.expander(
                "View Custom CNN gallery"
            ):

                show_result_image(
                    "gradcam/custom_cnn_gradcam_gallery.png",
                    "Custom CNN visualization gallery"
                )

            with st.expander(
                "View MobileNetV2 gallery"
            ):

                show_result_image(
                    "gradcam/mobilenetv2_gradcam_gallery.png",
                    "MobileNetV2 visualization gallery"
                )

    else:

        st.warning(
            "Model comparison results are missing. "
            "Run python -m src.evaluate first."
        )


# ==================================================
# About project page
# ==================================================

elif page == "About Project":

    st.title("About EcoSort AI")

    st.header("Research objective")

    st.write(
        "To investigate the effectiveness of a "
        "custom convolutional neural network "
        "and a fine-tuned MobileNetV2 model "
        "for multiclass waste classification, "
        "including robustness and explainability."
    )

    st.header("Dataset preparation")

    st.table(
        pd.DataFrame({
            "Dataset split": [
                "Training",
                "Validation",
                "Testing",
                "Total"
            ],
            "Images": [
                12394,
                1551,
                1551,
                15496
            ]
        })
    )

    st.write(
        "Exact duplicate images were removed "
        "and cross-split duplicate checks "
        "were performed to reduce data leakage."
    )

    st.header("Model architectures")

    left, right = st.columns(2)

    with left:

        st.subheader("Custom CNN")

        st.write(
            "- Four convolutional blocks\n"
            "- Batch normalization\n"
            "- ReLU activation\n"
            "- Max pooling\n"
            "- Global average pooling\n"
            "- Dense classification layer\n"
            "- Dropout regularization\n"
            "- 424,300 parameters"
        )

    with right:

        st.subheader("MobileNetV2")

        st.write(
            "- ImageNet pretrained backbone\n"
            "- Transfer learning\n"
            "- Fine-tuning\n"
            "- Inverted residual blocks\n"
            "- Global average pooling\n"
            "- Custom classification head\n"
            "- 2,423,500 parameters"
        )

    st.header("Research methodology")

    st.write(
        "1. Dataset preparation and cleaning\n"
        "2. Exploratory data analysis\n"
        "3. Training, validation and test splitting\n"
        "4. Custom CNN development\n"
        "5. MobileNetV2 transfer learning\n"
        "6. Fine-tuning\n"
        "7. Independent test evaluation\n"
        "8. Robustness testing\n"
        "9. Grad-CAM visualization\n"
        "10. Interactive application development"
    )

    st.header("Research limitations")

    st.write(
        "- Classification is limited to 12 categories.\n"
        "- Exact duplicate removal does not rule "
        "out near-duplicate images.\n"
        "- Simulated corruptions do not represent "
        "all real-world conditions.\n"
        "- Model confidence is not necessarily "
        "calibrated.\n"
        "- Grad-CAM provides qualitative explanations.\n"
        "- Disposal recommendations depend on "
        "local regulations."
    )

    st.header("Technologies used")

    st.write(
        "Python, TensorFlow, Keras, NumPy, "
        "Pandas, Scikit-learn, Matplotlib, "
        "Pillow and Streamlit."
    )

    st.header("Academic information")

    st.write(
        "**University:** University of Central Missouri"
    )

    st.write(
        "**Course:** CS5720 — Neural Network "
        "and Deep Learning"
    )

    st.write(
        "**Semester:** Fall 2026"
    )


# ==================================================
# Footer
# ==================================================

st.divider()

st.caption(
    "EcoSort AI | Deep Learning for Sustainable "
    "Waste Management | Academic Research Project"
)