from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

extensions = {".jpg", ".jpeg", ".png"}
records = []

for split in ["train", "val", "test"]:
    for folder in sorted((DATA_DIR / split).iterdir()):
        if folder.is_dir():
            count = sum(
                1 for p in folder.rglob("*")
                if p.is_file()
                and p.suffix.lower() in extensions
            )

            records.append({
                "Class": folder.name,
                "Split": split,
                "Count": count
            })

df = pd.DataFrame(records)

distribution = df.pivot(
    index="Class",
    columns="Split",
    values="Count"
).fillna(0).astype(int)

distribution = distribution[["train", "val", "test"]]

distribution.to_csv(
    RESULTS_DIR / "split_distribution.csv"
)

distribution.plot(
    kind="bar",
    figsize=(14, 7),
    color=["steelblue", "seagreen", "orange"]
)

plt.title("EcoSort AI - Cleaned Dataset Distribution")
plt.xlabel("Waste Category")
plt.ylabel("Number of Images")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "split_distribution.png",
    dpi=300
)

plt.close()

print(distribution)
print("\nTotal images per split:")
print(distribution.sum())
print("\nDataset distribution updated successfully.")