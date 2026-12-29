import tensorflow as tf

normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

augmentation_layer = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.06),
    tf.keras.layers.RandomTranslation(0.06, 0.06),
    tf.keras.layers.RandomZoom(0.08),
])


def prepare(ds, augment: bool = False):
    ds = ds.map(
        lambda x, y: (normalization_layer(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).cache()
    if augment:
        ds = ds.shuffle(1000)
        ds = ds.map(
            lambda x, y: (augmentation_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)
