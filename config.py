
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Image configuration
IMAGE_SIZE = (128, 128)
CHANNELS = 3
NUM_CLASSES = 12

# Training hyperparameters
BATCH_SIZE = 32
EPOCHS = 10
FINE_TUNE_EPOCHS = 5

LEARNING_RATE = 0.001
FINE_TUNE_LEARNING_RATE = 0.00001

DROPOUT_RATE = 0.4
RANDOM_SEED = 42

# Dataset partitioning
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Waste categories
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

# Create required directories
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    RESULTS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)