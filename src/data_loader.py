import tensorflow as tf

from src import config


def get_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        validation_split=config.VALIDATION_SPLIT,
        subset="training",
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        validation_split=config.VALIDATION_SPLIT,
        subset="validation",
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        label_mode="int",
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        config.TEST_DIR,
        seed=config.SEED,
        image_size=config.IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )
    class_names = train_ds.class_names
    return train_ds, val_ds, test_ds, class_names
