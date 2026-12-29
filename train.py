import argparse

import tensorflow as tf

from src import config, data_loader, preprocessing, utils
from src.model import build_cnn, build_dense_baseline


def main(args: argparse.Namespace) -> None:
    utils.set_seed(config.SEED)

    train_ds, val_ds, test_ds, class_names = data_loader.get_datasets()
    utils.save_class_names(class_names, config.CLASS_NAMES_PATH)

    train_ds = preprocessing.prepare(train_ds, augment=not args.no_augment)
    val_ds = preprocessing.prepare(val_ds)

    if args.baseline:
        model = build_dense_baseline(num_classes=len(class_names))
        model_path = config.BASELINE_MODEL_PATH
        history_path = config.BASELINE_HISTORY_PATH
    else:
        model = build_cnn(num_classes=len(class_names))
        model_path = config.CNN_MODEL_PATH
        history_path = config.HISTORY_PATH

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(model_path), monitor="val_accuracy", save_best_only=True
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    utils.save_history(history.history, history_path)
    utils.plot_training_history(
        history.history,
        config.FIGURES_DIR / f"training_curves{'_baseline' if args.baseline else ''}.png",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Devanagari character classifier")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--baseline", action="store_true", help="Train the dense baseline instead of the CNN")
    parser.add_argument("--no-augment", action="store_true", help="Disable data augmentation")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
