# train.py
"""
Train a lightweight CNN on log-mel spectrogram arrays.

Usage:
  python train.py --data_dir data/processed --models_dir models --epochs 40 --batch 32
"""

import os
import argparse
import numpy as np
from glob import glob
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
import json

def load_dataset(data_dir):
    X = []
    y = []
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    cls2idx = {c:i for i,c in enumerate(classes)}
    for c in classes:
        files = glob(os.path.join(data_dir, c, "*.npy"))
        for f in files:
            arr = np.load(f)
            X.append(arr)
            y.append(cls2idx[c])
    X = np.array(X)  # shape (N, n_mels, frames)
    y = np.array(y)
    return X, y, classes

def build_model(input_shape, num_classes):
    inp = layers.Input(shape=input_shape)  # (n_mels, frames)
    x = layers.Reshape(input_shape + (1,))(inp)  # add channel
    x = layers.Conv2D(16, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2,2))(x)
    x = layers.Conv2D(32, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2,2))(x)
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs=inp, outputs=out)
    return model

def main(args):
    X, y, classes = load_dataset(args.data_dir)
    print("Loaded", X.shape, y.shape, "classes:", classes)
    # normalize per-sample to 0..1
    X_min = X.min()
    X_max = X.max()
    X = (X - X_min) / (X_max - X_min + 1e-9)

    # make shapes consistent: ensure same frames (should already be)
    # train/val/test split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

    input_shape = X_train.shape[1:]  # (n_mels, frames)
    num_classes = len(classes)

    model = build_model(input_shape, num_classes)
    model.compile(optimizer=optimizers.Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    os.makedirs(args.models_dir, exist_ok=True)
    chk_path = os.path.join(args.models_dir, "best_model.h5")
    cb = [
        callbacks.ModelCheckpoint(chk_path, save_best_only=True, monitor='val_accuracy', mode='max'),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4),
        callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    ]

    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=args.epochs, batch_size=args.batch, callbacks=cb)

    # evaluate on test
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
    print("Test acc:", test_acc)

    # save final model (already saved best)
    with open(os.path.join(args.models_dir, "classes.json"), "w") as f:
        json.dump(classes, f)

    # save history
    with open(os.path.join("logs", "training_history.json"), "w") as f:
        json.dump(history.history, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--models_dir", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    os.makedirs("logs", exist_ok=True)
    main(args)

