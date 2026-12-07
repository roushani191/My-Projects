"""
Step 5: evaluate a trained model.

    python src/evaluate.py --model mobilenetv2                 # held-out test set
    python src/evaluate.py --model mobilenetv2 --data custom   # your own photos

Outputs (in results/):
    <model>_<data>_report.txt, <model>_<data>_confusion.png, <model>_<data>_metrics.json
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import config
from data_loader import load_eval_dataset

DATASETS = {
    "val": config.VAL_DIR,
    "test": config.TEST_DIR,
    "custom": config.CUSTOM_TEST_DIR,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=config.MODEL_NAMES)
    parser.add_argument("--data", default="test", choices=list(DATASETS))
    args = parser.parse_args()

    model_file = config.model_path(args.model)
    if not model_file.exists():
        raise SystemExit(f"{model_file} not found. Train it first: python src/train.py --model {args.model}")

    model = tf.keras.models.load_model(model_file)
    ds, y_true = load_eval_dataset(DATASETS[args.data])
    y_pred = np.argmax(model.predict(ds, verbose=0), axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=sorted(set(y_true)), zero_division=0)

    present = sorted(set(y_true))
    report = classification_report(
        y_true, y_pred, labels=present,
        target_names=[config.CLASS_NAMES[i] for i in present],
        digits=3, zero_division=0)

    print(f"\nModel: {args.model} | Data: {args.data} | Images: {len(y_true)}")
    print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}\n")
    print(report)

    tag = f"{args.model}_{args.data}"
    (config.RESULTS_DIR / f"{tag}_report.txt").write_text(report)
    (config.RESULTS_DIR / f"{tag}_metrics.json").write_text(
        json.dumps({"model": args.model, "data": args.data, "images": int(len(y_true)),
                    "accuracy": float(acc), "macro_f1": float(macro_f1)}, indent=2))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)))
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion matrix: {args.model} ({args.data})")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / f"{tag}_confusion.png", dpi=150)
    plt.close()
    print("Saved report, metrics and confusion matrix to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
