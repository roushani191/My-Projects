"""
Step 6: compare every trained model on the SAME test set.
Produces the comparison table for Chapter 6 of your report.

    python src/compare_models.py

Outputs: results/model_comparison.csv, results/model_comparison.png
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

import config
from data_loader import load_eval_dataset


def measure_inference_ms(model, images, n=30):
    """Average CPU time per single image (batch size 1), after a warm-up."""
    model(images[:1], training=False)
    start = time.perf_counter()
    for i in range(n):
        model(images[i:i + 1], training=False)
    return (time.perf_counter() - start) / n * 1000


def main():
    ds, y_true = load_eval_dataset(config.TEST_DIR)

    # a few raw images for timing
    sample = np.concatenate([imgs.numpy() for imgs, _ in ds.take(2)])

    rows = []
    for name in config.MODEL_NAMES:
        path = config.model_path(name)
        if not path.exists():
            print(f"Skipping {name} (not trained yet)")
            continue

        model = tf.keras.models.load_model(path)
        y_pred = np.argmax(model.predict(ds, verbose=0), axis=1)
        rows.append({
            "model": name,
            "test_accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "parameters_M": round(model.count_params() / 1e6, 2),
            "size_MB": round(path.stat().st_size / 1e6, 1),
            "inference_ms_per_image": round(measure_inference_ms(model, sample), 1),
        })
        print(rows[-1])

    if not rows:
        raise SystemExit("No trained models found. Run src/train.py first.")

    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS_DIR / "model_comparison.csv", index=False)
    print("\n", df.to_string(index=False))

    ax = df.set_index("model")[["test_accuracy", "macro_f1"]].plot(
        kind="bar", figsize=(8, 4.5), ylim=(0, 1), rot=0)
    ax.set_title("Model comparison on the test set")
    ax.set_ylabel("score")
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close()
    print("Saved results/model_comparison.csv and .png")


if __name__ == "__main__":
    main()
