"""
Step 3/4: train a model.

    python src/train.py --model baseline        # CNN from scratch (benchmark)
    python src/train.py --model mobilenetv2     # transfer learning (2 phases)
    python src/train.py --model resnet50v2
    python src/train.py --model efficientnetb0

Outputs: models/<name>.keras, results/<name>_history.csv, results/<name>_curves.png
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

import config
from data_loader import get_class_weights, get_train_dataset, load_eval_dataset
from model import build_model, unfreeze_top_layers


def get_callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])


def save_curves(history_df, name, fine_tune_start=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["accuracy", "loss"]):
        ax.plot(history_df[metric], label=f"train {metric}")
        ax.plot(history_df[f"val_{metric}"], label=f"val {metric}")
        if fine_tune_start is not None:
            ax.axvline(fine_tune_start - 1, color="gray", ls="--", label="fine-tuning starts")
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.legend()
    fig.suptitle(f"Training curves: {name}")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / f"{name}_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=config.MODEL_NAMES)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS_BASELINE, help="baseline only")
    parser.add_argument("--epochs-head", type=int, default=config.EPOCHS_HEAD)
    parser.add_argument("--epochs-fine", type=int, default=config.EPOCHS_FINE)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(config.SEED)

    train_ds = get_train_dataset()
    val_ds, _ = load_eval_dataset(config.VAL_DIR)
    class_weight = get_class_weights()

    model, base = build_model(args.model)
    model.summary()

    start = time.time()
    fine_tune_start = None

    if base is None:  # baseline CNN: single phase
        compile_model(model, config.LR_BASELINE)
        h = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                      class_weight=class_weight, callbacks=get_callbacks())
        history = pd.DataFrame(h.history)
    else:             # transfer learning: head first, then fine-tune
        print("\n=== Phase 1: training the new classification head ===")
        compile_model(model, config.LR_HEAD)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head,
                       class_weight=class_weight, callbacks=get_callbacks())

        print("\n=== Phase 2: fine-tuning the top layers of the base model ===")
        unfreeze_top_layers(base, config.FINE_TUNE_LAST_N)
        compile_model(model, config.LR_FINE)  # must re-compile after changing trainable
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_fine,
                       class_weight=class_weight, callbacks=get_callbacks())

        history = pd.concat([pd.DataFrame(h1.history), pd.DataFrame(h2.history)],
                            ignore_index=True)
        fine_tune_start = len(h1.history["loss"])

    minutes = (time.time() - start) / 60
    print(f"\nTraining time: {minutes:.1f} min")

    model.save(config.model_path(args.model))
    history.to_csv(config.RESULTS_DIR / f"{args.model}_history.csv", index=False)
    save_curves(history, args.model, fine_tune_start)
    print(f"Saved model to {config.model_path(args.model)}")
    print("Next: python src/evaluate.py --model", args.model)


if __name__ == "__main__":
    main()
