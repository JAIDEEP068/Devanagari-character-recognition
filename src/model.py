import tensorflow as tf

from src import config


def build_cnn(num_classes: int = config.NUM_CLASSES) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(*config.IMG_SIZE, config.NUM_CHANNELS)),
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ], name="devanagari_cnn")


def build_dense_baseline(num_classes: int = config.NUM_CLASSES) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(*config.IMG_SIZE, config.NUM_CHANNELS)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ], name="devanagari_dense_baseline")
