import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, preprocessing, utils
from src.labels import LABEL_MAP, display_label
from src.model import build_cnn, build_dense_baseline


def make_synthetic_dataset(num_samples: int, num_classes: int) -> tf.data.Dataset:
    rng = np.random.default_rng(config.SEED)
    images = rng.integers(0, 256, size=(num_samples, *config.IMG_SIZE, config.NUM_CHANNELS)).astype("float32")
    labels = rng.integers(0, num_classes, size=(num_samples,)).astype("int32")
    return tf.data.Dataset.from_tensor_slices((images, labels)).batch(8)


def check_labels() -> None:
    assert len(LABEL_MAP) == config.NUM_CLASSES
    assert display_label("character_1_ka") == "\u0915 (ka)"
    assert display_label("not_a_real_class") == "not_a_real_class"
    print("[ok] labels.py")


def check_model_shapes() -> None:
    for builder in (build_cnn, build_dense_baseline):
        model = builder(num_classes=config.NUM_CLASSES)
        dummy = np.zeros((2, *config.IMG_SIZE, config.NUM_CHANNELS), dtype="float32")
        out = model(dummy, training=False)
        assert out.shape == (2, config.NUM_CLASSES), out.shape
    print("[ok] model output shapes")


def check_training_loop() -> None:
    train_ds = make_synthetic_dataset(64, config.NUM_CLASSES)
    val_ds = make_synthetic_dataset(16, config.NUM_CLASSES)

    train_ds = preprocessing.prepare(train_ds, augment=True)
    val_ds = preprocessing.prepare(val_ds)

    model = build_cnn(num_classes=config.NUM_CLASSES)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(train_ds, validation_data=val_ds, epochs=1, verbose=0)

    assert "loss" in history.history and "val_loss" in history.history
    print("[ok] one-epoch training loop on synthetic data")


def check_history_and_plots(tmp_dir: Path) -> None:
    fake_history = {
        "accuracy": [0.5, 0.6],
        "val_accuracy": [0.4, 0.55],
        "loss": [1.2, 0.9],
        "val_loss": [1.3, 1.0],
    }
    utils.plot_training_history(fake_history, tmp_dir / "training_curves.png")
    assert (tmp_dir / "training_curves.png").exists()
    print("[ok] history plotting")


def check_class_name_roundtrip(tmp_dir: Path) -> None:
    names = ["character_1_ka", "character_2_kha", "digit_0"]
    path = tmp_dir / "class_names.json"
    utils.save_class_names(names, path)
    loaded = utils.load_class_names(path)
    assert loaded == names
    print("[ok] class name save/load roundtrip")


def main() -> None:
    utils.set_seed(config.SEED)
    tmp_dir = Path(__file__).resolve().parent / "_smoke_artifacts"
    tmp_dir.mkdir(exist_ok=True)

    check_labels()
    check_model_shapes()
    check_training_loop()
    check_history_and_plots(tmp_dir)
    check_class_name_roundtrip(tmp_dir)

    print("\nAll smoke tests passed. This validates pipeline mechanics only —")
    print("it uses random synthetic data and proves nothing about real accuracy.")


if __name__ == "__main__":
    main()
