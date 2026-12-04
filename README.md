# ♻️ EcoSort AI

## Intelligent Waste Classification Using Custom CNN and Fine-Tuned MobileNetV2 with Explainable AI

**University:** University of Central Missouri  
**Course:** CS5720 – Neural Network and Deep Learning  
**Semester:** Fall 2026  
**Student Name:** Vinay karthick Velugula
**Student ID:** 700789258

---

## 1. Project Overview

EcoSort AI is an intelligent waste classification system developed using deep learning and Explainable Artificial Intelligence (XAI). The system automatically classifies waste images into 12 categories to support sustainable waste management and recycling practices.

This project investigates and compares two deep learning architectures:

- Custom Convolutional Neural Network (CNN) developed from scratch.
- Fine-tuned MobileNetV2 using ImageNet-pretrained weights and transfer learning.

The project incorporates dataset preprocessing, duplicate removal, model training, independent test evaluation, robustness analysis, Grad-CAM visual explanations, and an interactive Streamlit web application.

## 2. Research Objectives

- Develop a multiclass waste image classification system.
- Design and train a Custom CNN architecture.
- Implement transfer learning and fine-tuning using MobileNetV2.
- Compare classification accuracy and computational efficiency.
- Evaluate model robustness under challenging image conditions.
- Improve model interpretability using Grad-CAM.
- Develop an interactive application for real-time waste classification.

## 3. Dataset Description

The cleaned dataset contains 15,496 images distributed across 12 waste categories.

| Category ID | Waste Category |
|---|---|
| 0 | Battery |
| 1 | Biological |
| 2 | Brown Glass |
| 3 | Cardboard |
| 4 | Clothes |
| 5 | Green Glass |
| 6 | Metal |
| 7 | Paper |
| 8 | Plastic |
| 9 | Shoes |
| 10 | Trash |
| 11 | White Glass |

### Dataset Splitting

| Dataset | Number of Images | Percentage |
|---|---:|---:|
| Training | 12,394 | 80% |
| Validation | 1,551 | 10% |
| Testing | 1,551 | 10% |
| Total | 15,496 | 100% |

![Dataset Distribution](results/split_distribution.png)

### Data Preprocessing

The dataset preparation pipeline includes:

- Dataset downloading and organization.
- Image integrity verification.
- Exploratory data analysis.
- Training, validation, and testing splits.
- Exact duplicate detection and removal.
- Cross-split duplicate verification.
- Image resizing to 224 × 224 pixels.
- RGB image representation.
- Model-specific normalization.
- Training-time data augmentation.

Exact duplicate verification was performed to reduce data leakage between dataset splits.

## 4. System Architecture

The overall system follows this workflow:

1. Waste image collection.
2. Dataset cleaning and preprocessing.
3. Training, validation, and testing splits.
4. Custom CNN training.
5. MobileNetV2 transfer learning and fine-tuning.
6. Independent model evaluation.
7. Robustness testing.
8. Grad-CAM visual explanations.
9. Streamlit application development.

## 5. Deep Learning Models

### 5.1 Custom Convolutional Neural Network

The Custom CNN was developed from scratch to establish a baseline for waste classification.

Architecture components:

- Input layer: 224 × 224 × 3.
- Data augmentation.
- Pixel rescaling.
- Four convolutional blocks with 32, 64, 128, and 256 filters.
- Batch normalization.
- ReLU activation.
- Max pooling.
- Global average pooling.
- Fully connected layer with 128 neurons.
- Dropout regularization.
- Softmax output layer with 12 neurons.

**Total parameters:** 424,300.

![Custom CNN Accuracy](results/custom_cnn_accuracy.png)

![Custom CNN Loss](results/custom_cnn_loss.png)

### 5.2 Fine-Tuned MobileNetV2

MobileNetV2 is a lightweight deep learning architecture that uses inverted residual blocks and depthwise separable convolutions.

The model uses ImageNet-pretrained weights to leverage previously learned visual features.

Implementation includes:

- Input dimensions of 224 × 224 × 3.
- Training-time data augmentation.
- Pixel normalization to the range [-1, 1].
- ImageNet-pretrained MobileNetV2 backbone.
- Transfer learning.
- Fine-tuning of selected pretrained layers.
- Global average pooling.
- Custom dense classification layer.
- Dropout regularization.
- Softmax classification across 12 categories.

**Total parameters:** 2,423,500.

![MobileNetV2 Accuracy](results/mobilenet_accuracy.png)

![MobileNetV2 Loss](results/mobilenet_loss.png)

## 6. Experimental Results

Both models were evaluated using the same independent test dataset containing 1,551 images.

| Evaluation Metric | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Validation Accuracy | 72.15% | 95.23% |
| Test Accuracy | 72.34% | **95.62%** |
| Test Loss | 0.8939 | **0.1456** |
| Macro Precision | 72.09% | **93.92%** |
| Macro Recall | 66.04% | **93.49%** |
| Macro F1-Score | 67.61% | **93.67%** |
| Weighted F1-Score | 70.49% | **95.63%** |
| Correct Predictions | 1,122 | **1,483** |
| Incorrect Predictions | 429 | **68** |
| Total Parameters | **424,300** | 2,423,500 |
| Saved Model Size | **4.94 MiB** | 22.58 MiB |
| Average Batched Inference Time | **4.57 ms/image** | 10.32 ms/image |

MobileNetV2 achieved an improvement of 23.28 percentage points in test accuracy compared with the Custom CNN.

The Custom CNN provides a smaller model size and faster measured batched inference, while MobileNetV2 provides substantially higher classification performance.

![Model Performance Comparison](results/model_performance_comparison.png)

### Confusion Matrices

#### Custom CNN

![Custom CNN Confusion Matrix](results/custom_cnn_confusion_matrix.png)

#### MobileNetV2

![MobileNetV2 Confusion Matrix](results/mobilenet_confusion_matrix.png)

### Computational Efficiency

![Inference Time Comparison](results/inference_time_comparison.png)

Detailed numerical results are available in:

- [Model Comparison CSV](results/model_comparison.csv)
- [Custom CNN Classification Report](results/custom_cnn_classification_report.csv)
- [MobileNetV2 Classification Report](results/mobilenet_classification_report.csv)

## 7. Robustness Testing

Robustness experiments were conducted to investigate model performance under simulated challenging image conditions.

### Experimental Configuration

| Condition | Configuration |
|---|---|
| Original | Unmodified test images |
| Low Brightness | Brightness multiplied by 0.5 |
| High Brightness | Brightness multiplied by 1.5 |
| Gaussian Noise | Mean 0, standard deviation 25 |
| Gaussian Blur | 7 × 7 kernel, sigma 2 |
| Random Seed | 42 |

![Robustness Sample Images](results/robustness_sample_images.png)

### Robustness Results

| Image Condition | Custom CNN | MobileNetV2 |
|---|---:|---:|
| Original | 72.34% | **95.62%** |
| Low Brightness | 49.90% | **91.94%** |
| High Brightness | 52.03% | **91.42%** |
| Gaussian Noise | 35.46% | **77.56%** |
| Gaussian Blur | 61.51% | **88.39%** |
| Mean Corrupted Accuracy | 49.73% | **87.33%** |

![Robustness Comparison](results/robustness_comparison.png)

![Accuracy Degradation](results/robustness_accuracy_drop.png)

### Key Findings

- MobileNetV2 outperformed the Custom CNN under every tested condition.
- Gaussian noise was the most challenging corruption for both models.
- MobileNetV2 demonstrated substantially better average corrupted-image accuracy.
- Transfer learning and fine-tuning improved classification performance and robustness in the conducted experiments.

## 8. Explainable AI Using Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) was implemented to visualize image regions contributing positively to model predictions.

The explainability experiment includes:

- Original test images.
- Predicted waste categories.
- Prediction confidence.
- Class activation heatmaps.
- Heatmap overlays.
- Side-by-side model comparisons.

One test image from each of the 12 categories was selected, producing 24 model explanations.

### Plastic Waste Example

![Plastic Grad-CAM](results/gradcam/gradcam_plastic.png)

### Battery Waste Example

![Battery Grad-CAM](results/gradcam/gradcam_battery.png)

### Custom CNN Grad-CAM Gallery

![Custom CNN Grad-CAM Gallery](results/gradcam/custom_cnn_gradcam_gallery.png)

### MobileNetV2 Grad-CAM Gallery

![MobileNetV2 Grad-CAM Gallery](results/gradcam/mobilenetv2_gradcam_gallery.png)

Grad-CAM provides qualitative insights into model behavior, including potential reliance on irrelevant background features. It does not establish causal explanations or guarantee correct predictions.

## 9. Streamlit Web Application

EcoSort AI includes an interactive web application developed using Streamlit.

### Application Features

- Waste image uploading and preview.
- Classification across 12 waste categories.
- Custom CNN model selection.
- MobileNetV2 model selection.
- Side-by-side model comparison.
- Prediction confidence scores.
- Top-five prediction visualization.
- Low-confidence warnings.
- Interactive Grad-CAM overlays.
- General waste disposal recommendations.
- Model performance dashboard.
- Confusion matrix visualization.
- Robustness testing dashboard.

### Application Pages

1. Home.
2. Waste Classification.
3. Model Performance.
4. About Project.

## 10. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| TensorFlow 2.16.2 | Deep learning framework |
| Keras | Neural network development |
| NumPy | Numerical computation |
| Pandas | Data analysis |
| Scikit-learn | Evaluation metrics |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| OpenCV | Image processing |
| Pillow | Image handling |
| Streamlit | Interactive web application |
| KaggleHub | Dataset acquisition |
| Git and GitHub | Version control |
| Visual Studio Code | Development environment |

## 11. Project Directory Structure

```text
EcoSort_AI/
├── app.py
├── config.py
├── README.md
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   └── Local dataset files
├── models/
│   ├── custom_cnn_best.keras
│   └── mobilenet_best.keras
├── src/
│   ├── __init__.py
│   ├── download_dataset.py
│   ├── preprocessing.py
│   ├── check_duplicates.py
│   ├── remove_duplicates.py
│   ├── update_distribution.py
│   ├── custom_cnn.py
│   ├── train.py
│   ├── mobilenet_model.py
│   ├── train_mobilenet.py
│   ├── evaluate.py
│   ├── robustness_test.py
│   └── gradcam.py
└── results/
    ├── model_comparison.csv
    ├── model_comparison.json
    ├── model_performance_comparison.png
    ├── robustness_results.csv
    ├── robustness_summary.csv
    ├── robustness_comparison.png
    ├── custom_cnn_confusion_matrix.png
    ├── mobilenet_confusion_matrix.png
    └── gradcam/
```

The original dataset, duplicate backups, virtual environment, and intermediate model checkpoints are excluded from the published repository to reduce repository size.

## 12. Installation and Execution

### Prerequisites

- Python 3.11 recommended.
- Git.
- pip package manager.

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/EcoSort_AI.git
cd EcoSort_AI
```

### Create a Virtual Environment

```bash
python3.11 -m venv venv
```

Activate the environment on macOS or Linux:

```bash
source venv/bin/activate
```

On Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```bash
python -m pip check
```

### Launch the Application

```bash
python -m streamlit run app.py
```

Open the application in a web browser:

```text
http://localhost:8501
```

The application uses the saved trained models and experimental results. Retraining is not required to perform image classification.

## 13. Reproducing the Experiments

To reproduce the experiments, first obtain the dataset and prepare the required local directory structure.

### Dataset Preparation

```bash
python -m src.download_dataset
python -m src.preprocessing
python -m src.check_duplicates
python -m src.remove_duplicates
python -m src.check_duplicates
python -m src.update_distribution
```

### Train the Custom CNN

```bash
python -m src.train
```

### Train MobileNetV2

```bash
python -m src.train_mobilenet
```

### Independent Model Evaluation

```bash
python -m src.evaluate
```

### Robustness Testing

```bash
python -m src.robustness_test
```

### Explainable AI

```bash
python -m src.gradcam
```

The generated evaluation metrics, visualizations, and reports are stored in the results directory.

## 14. Research Contributions

The main contributions of this project include:

- A comparative study of a Custom CNN and a fine-tuned pretrained architecture.
- Multiclass waste classification across 12 categories.
- Exact duplicate detection and data leakage prevention.
- Independent test evaluation using multiple classification metrics.
- Controlled robustness experiments under four simulated corruption types.
- Explainable AI visualization for both deep learning models.
- An integrated interactive application combining prediction, explanation, and experimental analysis.

## 15. Limitations

- The models are limited to 12 predefined waste categories.
- Images containing multiple objects may be incorrectly classified.
- Background interference may affect classification performance.
- Model confidence scores are not necessarily calibrated.
- Exact duplicate removal does not eliminate all possible near-duplicate images.
- Simulated corruptions do not represent every real-world environmental condition.
- Grad-CAM provides qualitative rather than definitive causal explanations.
- Waste disposal recommendations must be verified against local regulations.

During application testing, a real-world plastic bottle photograph was incorrectly classified as clothing by both models. This highlights the importance of evaluating generalization beyond the original dataset.

## 16. Future Improvements

- Expand the dataset with independently collected real-world waste images.
- Implement object detection for images containing multiple waste items.
- Improve robustness through additional corruption-aware augmentation.
- Investigate model confidence calibration.
- Introduce unknown-category rejection.
- Explore lightweight architectures such as EfficientNet and MobileNetV3.
- Investigate additional explainability techniques.
- Develop mobile and edge-device deployment capabilities.

## 17. Conclusion

EcoSort AI demonstrates the effectiveness of deep learning for intelligent waste classification.

The fine-tuned MobileNetV2 achieved 95.62% independent test accuracy compared with 72.34% for the Custom CNN. It also demonstrated superior robustness under the tested image corruption conditions.

The Custom CNN remains useful as a computationally efficient baseline, while MobileNetV2 provides stronger overall classification performance.

The integration of Grad-CAM and Streamlit improves the accessibility and interpretability of the developed models.

This project provides a foundation for further research into intelligent recycling systems, sustainable waste management, and explainable deep learning applications.

## 18. References

1. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L. C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. IEEE/CVF Conference on Computer Vision and Pattern Recognition. https://arxiv.org/abs/1801.04381

2. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. IEEE International Conference on Computer Vision. https://arxiv.org/abs/1610.02391

3. Deng, J., et al. (2009). ImageNet: A Large-Scale Hierarchical Image Database. IEEE Conference on Computer Vision and Pattern Recognition.

4. TensorFlow Documentation: https://www.tensorflow.org/

5. Keras Documentation: https://keras.io/

6. Streamlit Documentation: https://docs.streamlit.io/

7. Dataset source: mostafaabla/garbage-classification.

---

Developed as an academic deep learning research project at the University of Central Missouri.