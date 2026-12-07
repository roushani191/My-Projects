"""
Step 2: stratified 70/15/15 split, done per class with a fixed seed.
Input : data/raw/dataset-resized/<class>/*.jpg
Output: data/processed/{train,val,test}/<class>/*.jpg
        results/split_summary.csv
Run:  python src/split_data.py
"""

import random
import shutil

import pandas as pd

import config


def main():
    random.seed(config.SEED)

    # Start clean so re-running never mixes old and new splits
    if config.PROCESSED_DIR.exists():
        shutil.rmtree(config.PROCESSED_DIR)

    rows = []
    for cls in config.CLASS_NAMES:
        src = config.RAW_DIR / cls
        if not src.is_dir():
            raise SystemExit(f"Missing folder: {src}\nCheck RAW_DIR in src/config.py")

        files = sorted(f.name for f in src.iterdir() if f.suffix.lower() in config.IMG_EXTS)
        random.shuffle(files)

        n = len(files)
        n_train = int(n * config.SPLIT_RATIOS["train"])
        n_val = int(n * config.SPLIT_RATIOS["val"])
        parts = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }

        for split, split_files in parts.items():
            dest = config.PROCESSED_DIR / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for name in split_files:
                shutil.copy2(src / name, dest / name)
            rows.append({"class": cls, "split": split, "count": len(split_files)})

    summary = (pd.DataFrame(rows)
               .pivot(index="class", columns="split", values="count")[["train", "val", "test"]])
    summary["total"] = summary.sum(axis=1)
    summary.loc["TOTAL"] = summary.sum()
    summary.to_csv(config.RESULTS_DIR / "split_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
