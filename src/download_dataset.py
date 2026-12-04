import kagglehub
import shutil
from pathlib import Path
from config import RAW_DATA_DIR, CLASS_NAMES


def download_dataset():
    """Download and organize the garbage classification dataset."""

    print("Downloading garbage classification dataset...")

    dataset_path = Path(
        kagglehub.dataset_download(
            "mostafaabla/garbage-classification"
        )
    )

    print(f"Downloaded location: {dataset_path}")

    # Locate the directory containing all waste categories.
    candidates = [dataset_path] + [
        p for p in dataset_path.rglob("*") if p.is_dir()
    ]

    source_dir = next(
        (
            p for p in candidates
            if all((p / name).is_dir() for name in CLASS_NAMES)
        ),
        None
    )

    if source_dir is None:
        raise FileNotFoundError(
            "Could not locate all 12 waste categories."
        )

    # Copy dataset into the project directory.
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    for class_name in CLASS_NAMES:
        shutil.copytree(
            source_dir / class_name,
            RAW_DATA_DIR / class_name,
            dirs_exist_ok=True
        )

    print("\nDataset downloaded successfully!")
    print("\nDataset distribution:")
    print("-" * 40)

    total_images = 0
    extensions = {".jpg", ".jpeg", ".png", ".webp"}

    for class_name in CLASS_NAMES:
        class_dir = RAW_DATA_DIR / class_name

        images = [
            p for p in class_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in extensions
        ]

        count = len(images)
        total_images += count

        print(f"{class_name:15s}: {count}")

    print("-" * 40)
    print(f"Total images: {total_images}")
    print(f"Total classes: {len(CLASS_NAMES)}")


if __name__ == "__main__":
    download_dataset()