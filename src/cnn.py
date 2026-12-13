"""A small 1D CNN on the beat window, with the RR features joined before the classifier."""
import keras
from keras import layers

from src.labels import CLASSES
from src.preprocess import RR_NAMES, WINDOW


def build_cnn() -> keras.Model:
    l2 = keras.regularizers.l2(1e-4)
    beat = keras.Input((WINDOW, 1), name="beat")
    rr = keras.Input((len(RR_NAMES),), name="rr")

    x = beat
    for filters, size in ((16, 7), (32, 5), (64, 5), (64, 3)):
        x = layers.Conv1D(filters, size, padding="same", use_bias=False, kernel_regularizer=l2)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(layers.Flatten()(x))
    x = layers.Concatenate()([x, rr])
    x = layers.Dense(64, activation="relu", kernel_regularizer=l2)(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(len(CLASSES), activation="softmax")(x)

    model = keras.Model([beat, rr], out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    return model
