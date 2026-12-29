import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.labels import LABEL_MAP


def class_counts(split_dir: Path) -> dict:
    return {d.name: len(list(d.glob("*"))) for d in sorted(split_dir.iterdir()) if d.is_dir()}


def plot_class_balance(counts: dict, save_path: Path) -> None:
    names = list(counts.keys())
    values = [counts[n] for n in names]
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.bar(range(len(names)), values)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_ylabel("image count")
    ax.set_title("Training images per class")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_sample_grid(split_dir: Path, save_path: Path, cols: int = 8) -> None:
    classes = sorted([d for d in split_dir.iterdir() if d.is_dir()])
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6))
    axes = np.atleast_1d(axes).flatten()

    for ax, class_dir in zip(axes, classes):
        sample_path = next(class_dir.glob("*"))
        img = Image.open(sample_path).convert("L")
        ax.imshow(img, cmap="gray")
        ax.set_title(LABEL_MAP.get(class_dir.name, {}).get("translit", class_dir.name), fontsize=8)
        ax.axis("off")
    for ax in axes[len(classes):]:
        ax.axis("off")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    if not config.TRAIN_DIR.exists():
        print(f"{config.TRAIN_DIR} not found. Download the dataset first (see README).")
        return

    counts = class_counts(config.TRAIN_DIR)
    print(f"{len(counts)} classes found")
    print(f"min/max images per class: {min(counts.values())} / {max(counts.values())}")

    plot_class_balance(counts, config.FIGURES_DIR / "class_balance.png")
    plot_sample_grid(config.TRAIN_DIR, config.FIGURES_DIR / "sample_grid.png")
    print(f"figures written to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
