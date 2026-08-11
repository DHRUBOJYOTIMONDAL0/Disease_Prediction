"""Train ANN and DNN models after the ML pipeline has been verified."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tensorflow as tf
from preprocessing.data_cleaning import clean_dataset
from preprocessing.data_preprocessing import prepare_training_data
from utils.model_utils import save_artifact

ROOT = Path(__file__).resolve().parents[2]


def build_model(input_size, classes, deep=False):
    layers = [tf.keras.layers.Input(shape=(input_size,)), tf.keras.layers.Dense(128, activation="relu"), tf.keras.layers.Dropout(.25)]
    if deep: layers += [tf.keras.layers.Dense(64, activation="relu"), tf.keras.layers.Dropout(.2), tf.keras.layers.Dense(32, activation="relu")]
    layers += [tf.keras.layers.Dense(classes, activation="softmax")]
    model = tf.keras.Sequential(layers)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    x, y, features, encoder = prepare_training_data(clean_dataset())
    for name, deep in (("ann", False), ("dnn", True)):
        model = build_model(len(features), len(encoder.classes_), deep)
        model.fit(x, y, validation_split=.2, epochs=30, batch_size=32, verbose=1)
        model.save(ROOT / "models" / f"{name}.keras")
    save_artifact({"features": features, "label_encoder": encoder}, ROOT / "models" / "dl_metadata.pkl")


if __name__ == "__main__": main()
