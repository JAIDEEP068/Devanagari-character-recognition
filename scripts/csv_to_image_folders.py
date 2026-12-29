import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


def convert(csv_path: Path, out_dir: Path, label_column: str, img_size) -> None:
    df = pd.read_csv(csv_path)
    pixel_columns = [c for c in df.columns if c != label_column]
    expected = img_size[0] * img_size[1]
    if len(pixel_columns) != expected:
        raise ValueError(f"expected {expected} pixel columns, found {len(pixel_columns)}")

    for label, group in df.groupby(label_column):
        class_dir = out_dir / str(label)
        class_dir.mkdir(parents=True, exist_ok=True)
        pixels = group[pixel_columns].to_numpy(dtype="uint8")
        for i, row in enumerate(pixels):
            img = Image.fromarray(row.reshape(img_size), mode="L")
            img.save(class_dir / f"{label}_{i}.png")
        print(f"wrote {len(group)} images to {class_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a pixel-CSV dataset export into class-named image folders")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--label-column", default="character")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(args.csv_path, args.out_dir, args.label_column, config.IMG_SIZE)
