import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from src import config, data_loader, preprocessing, utils


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path) -> None:
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(cm, xticklabels=class_names, yticklabels=class_names, cmap="Blues", ax=ax, cbar=True)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.xticks(rotation=90, fontsize=6)
    plt.yticks(rotation=0, fontsize=6)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_misclassified(images: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, class_names: list, save_path, n: int = 16) -> None:
    wrong_idx = np.where(y_true != y_pred)[0]
    if len(wrong_idx) == 0:
        return
    rng = np.random.default_rng(config.SEED)
    chosen = rng.choice(wrong_idx, size=min(n, len(wrong_idx)), replace=False)

    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes = np.atleast_1d(axes).flatten()

    for ax, idx in zip(axes, chosen):
        ax.imshow(images[idx].squeeze(), cmap="gray")
        ax.set_title(f"T:{class_names[y_true[idx]]}\nP:{class_names[y_pred[idx]]}", fontsize=7)
        ax.axis("off")
    for ax in axes[len(chosen):]:
        ax.axis("off")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main(args: argparse.Namespace) -> None:
    _, _, test_ds, _ = data_loader.get_datasets()
    class_names = utils.load_class_names(config.CLASS_NAMES_PATH)
    test_ds_prepared = preprocessing.prepare(test_ds)

    model_path = config.BASELINE_MODEL_PATH if args.baseline else config.CNN_MODEL_PATH
    model = tf.keras.models.load_model(model_path)

    y_true, y_pred, images = [], [], []
    for batch_images, batch_labels in test_ds_prepared:
        preds = model.predict(batch_images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(batch_labels.numpy())
        images.extend(batch_images.numpy())

    y_true, y_pred = np.array(y_true), np.array(y_pred)

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = config.REPORTS_DIR / f"classification_report{'_baseline' if args.baseline else ''}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    suffix = "_baseline" if args.baseline else ""
    plot_confusion_matrix(cm, class_names, config.FIGURES_DIR / f"confusion_matrix{suffix}.png")
    plot_misclassified(np.array(images), y_true, y_pred, class_names, config.FIGURES_DIR / f"misclassified{suffix}.png")

    test_loss, test_acc = model.evaluate(test_ds_prepared, verbose=0)
    print(f"test_accuracy={test_acc:.4f}")
    print(f"test_loss={test_loss:.4f}")
    print(f"macro_f1={report['macro avg']['f1-score']:.4f}")
    print(f"weighted_f1={report['weighted avg']['f1-score']:.4f}")
    print(f"reports written to {config.REPORTS_DIR}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trained Devanagari character classifier")
    parser.add_argument("--baseline", action="store_true", help="Evaluate the dense baseline instead of the CNN")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
