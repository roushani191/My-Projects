"""
Step 1: explore the raw dataset.
Outputs: results/class_distribution.png, results/sample_images.png
Run:  python src/explore_data.py
"""

import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import config


def main():
    random.seed(config.SEED)
    counts = {}
    for cls in config.CLASS_NAMES:
        folder = config.RAW_DIR / cls
        if not folder.is_dir():
            raise SystemExit(f"Missing folder: {folder}\nCheck RAW_DIR in src/config.py")
        counts[cls] = len([f for f in folder.iterdir() if f.suffix.lower() in config.IMG_EXTS])

    print("Images per class:", counts)
    print("Total:", sum(counts.values()))
    print(f"Imbalance ratio (largest/smallest): {max(counts.values()) / min(counts.values()):.1f}x")

    plt.figure(figsize=(7, 4))
    plt.bar(counts.keys(), counts.values(), color="#2e8b57")
    plt.xticks(rotation=45)
    plt.ylabel("Number of images")
    plt.title("Images per class")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "class_distribution.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(config.NUM_CLASSES, 4, figsize=(10, 2.2 * config.NUM_CLASSES))
    for i, cls in enumerate(config.CLASS_NAMES):
        files = [f for f in (config.RAW_DIR / cls).iterdir() if f.suffix.lower() in config.IMG_EXTS]
        for j, f in enumerate(random.sample(files, 4)):
            axes[i, j].imshow(Image.open(f))
            axes[i, j].axis("off")
            if j == 0:
                axes[i, j].set_title(cls, fontsize=9, loc="left")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "sample_images.png", dpi=150)
    plt.close()
    print("Saved charts to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
