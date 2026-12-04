import shutil
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

RANDOM_SEED = 42

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def collect_images():
    """Collect valid images and their class labels."""

    records = []
    corrupted = []

    for class_dir in sorted(RAW_DIR.iterdir()):

        if not class_dir.is_dir():
            continue

        for image_path in sorted(class_dir.rglob("*")):

            if image_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            try:
                with Image.open(image_path) as img:
                    img.verify()

                with Image.open(image_path) as img:
                    img.convert("RGB").load()

                records.append({
                    "filepath": str(image_path),
                    "label": class_dir.name
                })

            except Exception:
                corrupted.append(str(image_path))

    print(f"Valid images: {len(records)}")
    print(f"Corrupted images: {len(corrupted)}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {"filepath": corrupted}
    ).to_csv(
        RESULTS_DIR / "corrupted_images.csv",
        index=False
    )

    return pd.DataFrame(records)


def plot_class_distribution(df):
    """Visualize the number of images in each class."""

    counts = df["label"].value_counts().sort_index()

    plt.figure(figsize=(12, 6))

    counts.plot(
        kind="bar",
        color="steelblue",
        edgecolor="black"
    )

    plt.title("Waste Dataset Class Distribution")
    plt.xlabel("Waste Categories")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "class_distribution.png",
        dpi=300
    )

    plt.close()

    print("\nClass distribution:")
    print(counts)


def split_dataset(df):
    """Create stratified training, validation and test sets."""

    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df["label"]
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["label"]
    )

    return train_df, val_df, test_df


def save_split(df, split_name):
    """Copy images into their corresponding split folders."""

    split_dir = PROCESSED_DIR / split_name

    if split_dir.exists():
        shutil.rmtree(split_dir)

    split_dir.mkdir(parents=True, exist_ok=True)

    for index, row in df.iterrows():

        source = Path(row["filepath"])

        destination_dir = split_dir / row["label"]
        destination_dir.mkdir(parents=True, exist_ok=True)

        destination = destination_dir / (
            f"{index}_{source.name}"
        )

        shutil.copy2(source, destination)

    df.to_csv(
        RESULTS_DIR / f"{split_name}_dataset.csv",
        index=False
    )

    print(f"{split_name}: {len(df)} images")


def plot_split_distribution(train_df, val_df, test_df):
    """Compare class distributions across dataset splits."""

    distribution = pd.DataFrame({
        "Training": train_df["label"].value_counts(),
        "Validation": val_df["label"].value_counts(),
        "Testing": test_df["label"].value_counts()
    }).fillna(0).sort_index()

    distribution.to_csv(
        RESULTS_DIR / "split_distribution.csv"
    )

    distribution.plot(
        kind="bar",
        figsize=(14, 7),
        color=["steelblue", "seagreen", "orange"]
    )

    plt.title("Stratified Dataset Split Distribution")
    plt.xlabel("Waste Categories")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "split_distribution.png",
        dpi=300
    )

    plt.close()


def main():

    print("=" * 50)
    print("EcoSort AI - Data Preprocessing")
    print("=" * 50)

    df = collect_images()

    if df.empty:
        raise ValueError("No valid images found in data/raw")

    print(f"Total classes: {df['label'].nunique()}")

    plot_class_distribution(df)

    train_df, val_df, test_df = split_dataset(df)

    print("\nCreating dataset splits...")

    save_split(train_df, "train")
    save_split(val_df, "val")
    save_split(test_df, "test")

    plot_split_distribution(
        train_df,
        val_df,
        test_df
    )

    print("\nDataset preprocessing completed!")
    print(f"Training images: {len(train_df)}")
    print(f"Validation images: {len(val_df)}")
    print(f"Testing images: {len(test_df)}")
    print(f"Total images: {len(df)}")

    print(f"\nProcessed data: {PROCESSED_DIR}")
    print(f"Results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()