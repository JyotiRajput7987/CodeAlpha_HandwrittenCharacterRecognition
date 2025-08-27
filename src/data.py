from typing import Tuple, Literal
import tensorflow as tf
import tensorflow_datasets as tfds

DatasetName = Literal["mnist", "emnist_letters", "emnist_balanced"]

def _normalize(x):
    x = tf.cast(x, tf.float32) / 255.0
    return x

def _fix_emnist_orientation(img):
    # EMNIST in TFDS: rotated 90° anti-clockwise + mirrored horizontally.
    # Fix by rotating 90° clockwise and flipping left-right.
    img = tf.image.rot90(img, k=3)  # 90° clockwise
    img = tf.image.flip_left_right(img)
    return img

def _prepare_image(img, is_emnist=False):
    if tf.rank(img) == 2:
        img = tf.expand_dims(img, -1)
    if is_emnist:
        img = _fix_emnist_orientation(img)
    img = _normalize(img)
    return img

def load_dataset(name: DatasetName, batch_size: int = 128, shuffle: bool = True):
    if name == "mnist":
        (train_ds, test_ds), ds_info = tfds.load(
            "mnist", split=["train", "test"], as_supervised=True, with_info=True
        )
        num_classes = ds_info.features["label"].num_classes  # 10
        is_emnist = False
    elif name == "emnist_letters":
        # Labels are 1..26 in EMNIST Letters; shift to 0..25
        (train_ds, test_ds), ds_info = tfds.load(
            "emnist/letters", split=["train", "test"], as_supervised=True, with_info=True
        )
        num_classes = 26
        is_emnist = True

        def shift_label(img, label):
            return img, tf.cast(label, tf.int32) - 1
        train_ds = train_ds.map(shift_label, num_parallel_calls=tf.data.AUTOTUNE)
        test_ds = test_ds.map(shift_label, num_parallel_calls=tf.data.AUTOTUNE)

    elif name == "emnist_balanced":
        (train_ds, test_ds), ds_info = tfds.load(
            "emnist/balanced", split=["train", "test"], as_supervised=True, with_info=True
        )
        num_classes = ds_info.features["label"].num_classes  # 47
        is_emnist = True
    else:
        raise ValueError(f"Unknown dataset: {name}")

    def prep(img, label):
        return _prepare_image(img, is_emnist), tf.cast(label, tf.int32)

    if shuffle:
        train_ds = train_ds.shuffle(10_000)

    train_ds = train_ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE)                           .batch(batch_size)                           .prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE)                         .batch(batch_size)                         .prefetch(tf.data.AUTOTUNE)

    return train_ds, test_ds, num_classes
