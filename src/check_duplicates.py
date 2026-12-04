import hashlib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_image_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_hashes(split):
    hashes = set()
    count = 0

    for path in (DATA_DIR / split).rglob("*"):
        if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
            hashes.add(get_image_hash(path))
            count += 1

    if count == 0:
        raise ValueError(f"No images found in {split}")

    print(f"{split}: {count} images")
    print(f"{split}: {count - len(hashes)} exact duplicates")

    return hashes


def main():
    print("EcoSort AI - Data Leakage Verification")
    print("=" * 50)

    train = collect_hashes("train")
    val = collect_hashes("val")
    test = collect_hashes("test")

    train_val = train & val
    train_test = train & test
    val_test = val & test

    print("\nCross-split duplicate images:")
    print("Train and Validation:", len(train_val))
    print("Train and Test:", len(train_test))
    print("Validation and Test:", len(val_test))

    if not (train_val or train_test or val_test):
        print("\nPASS: No exact cross-split duplicates detected.")
    else:
        print("\nWARNING: Duplicate images detected across splits.")
        print("Remove cross-split duplicates before training.")


if __name__ == "__main__":
    main()