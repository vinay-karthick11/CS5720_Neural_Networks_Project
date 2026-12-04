import hashlib
import shutil
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
BACKUP_DIR = BASE_DIR / "data" / "duplicate_backup"
RESULTS_DIR = BASE_DIR / "results"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_image_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    print("EcoSort AI - Duplicate Removal")
    print("=" * 50)

    seen = {}
    removed = []

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve test and validation images first.
    splits = ["test", "val", "train"]

    # Verify all dataset directories exist.
    for split in splits:
        if not (DATA_DIR / split).is_dir():
            raise FileNotFoundError(DATA_DIR / split)

    for split in splits:
        count = 0

        for path in sorted((DATA_DIR / split).rglob("*")):
            if not path.is_file():
                continue

            if path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            image_hash = get_image_hash(path)

            if image_hash in seen:
                original = seen[image_hash]

                relative_path = path.relative_to(DATA_DIR)
                destination = BACKUP_DIR / relative_path

                destination.parent.mkdir(
                    parents=True, exist_ok=True
                )

                if destination.exists():
                    raise FileExistsError(destination)

                shutil.move(str(path), str(destination))

                removed.append([
                    split,
                    str(relative_path),
                    str(original.relative_to(DATA_DIR)),
                    str(destination.relative_to(BASE_DIR))
                ])

                count += 1

            else:
                seen[image_hash] = path

        print(f"{split}: {count} duplicates removed")

    # Save duplicate removal report.
    report_path = RESULTS_DIR / "duplicate_removal_report.csv"

    with open(report_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "split",
            "duplicate_image",
            "retained_image",
            "backup_location"
        ])

        writer.writerows(removed)

    print("\nTotal duplicates removed:", len(removed))
    print("Total unique images:", len(seen))
    print("Backup directory:", BACKUP_DIR)
    print("Report saved:", report_path)
    print("\nDuplicate removal completed successfully!")


if __name__ == "__main__":
    main()