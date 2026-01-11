import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import re
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers

# DATA_PATH = "training_data_notes_augmented_500_each.csv"
DATA_PATH = "training_data_en_balanced.csv"

OUT_DIR = "saved_model"
CLASSES_PATH = os.path.join(OUT_DIR, "classes.json")
VOCAB_PATH = os.path.join(OUT_DIR, "vocab.json")
CORE_TFLITE_PATH = os.path.join(OUT_DIR, "core_model.tflite")


MAX_TOKENS = 2000
SEQ_LEN = 16
EPOCHS = 25
BATCH_SIZE = 16
SEED = 42

DROP_OTHER = False    #
DO_OVERFIT_CHECK = True


def standardize_text(s: str) -> str:
    """
       Normalize input text the same way as on-device inference:
       - lowercase
       - replace punctuation with spaces
       - collapse repeated whitespace
       - trim leading/trailing spaces

       This must stay consistent across training, desktop testing, and mobile app code.
       """
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def train_and_export_core():


    """
   Train a small text classifier and export a mobile-friendly TFLite "core" model.

   Pipeline:
   1) Load dataset (text, category) from CSV.
   2) Standardize text so it matches mobile preprocessing.
   3) Create a stratified train/validation split.
   4) Train a Keras model with TextVectorization + Embedding + GRU + Softmax.
   5) Save classes.json and vocab.json for on-device tokenization and label mapping.
   6) Zero out the PAD embedding (token id 0) so padding does not bias predictions.
   7) Build a core model that takes integer token ids (no TextVectorization inside),
      then convert and save it as core_model.tflite.

   Outputs saved into OUT_DIR:
   - core_model.tflite  (tokens -> probabilities)
   - vocab.json         (token id mapping)
   - classes.json       (class order for softmax output)
   """

    df = pd.read_csv(DATA_PATH, encoding="utf-8").dropna(subset=["text", "category"])

    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip().str.lower()

    # standardize=None because we already standardized text in Python (must match mobile)
    df["text_std"] = df["text"].apply(standardize_text)

    # discard rows that have become empty after cleaning
    df = df[df["text_std"].str.len() > 0]

    if DROP_OTHER:
        df = df[df["category"] != "other"]

    texts = df["text_std"].values
    labels = df["category"].values

    classes = sorted(set(labels))
    class_to_id = {c: i for i, c in enumerate(classes)}
    y = np.array([class_to_id[l] for l in labels], dtype=np.int32)

    print("Classes:", classes)
    print("Total examples:", len(texts))
    print("Counts:", df["category"].value_counts().to_dict())

    # -------- stratified split 85/15 --------
    # """Create a stratified train/validation split so each class keeps approximately the same proportion in both sets."""
    rng = np.random.default_rng(SEED)
    train_idx, val_idx = [], []
    labels_np = np.array(labels)

    for c in classes:
        idx_c = np.where(labels_np == c)[0]
        rng.shuffle(idx_c)
        cut = int(0.85 * len(idx_c))
        train_idx.extend(idx_c[:cut])
        val_idx.extend(idx_c[cut:])

    train_idx = np.array(train_idx, dtype=np.int32)
    val_idx = np.array(val_idx, dtype=np.int32)

    x_train, y_train = texts[train_idx], y[train_idx]
    x_val, y_val = texts[val_idx], y[val_idx]

    # vectorizer
    vectorizer = layers.TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=SEQ_LEN,
        standardize=None  # we standardize text ourselves (must match mobile)
    )
    vectorizer.adapt(x_train)

    # sanity
    sample_vec = vectorizer(tf.constant(x_train[:50])).numpy()
    unk_rate = float((sample_vec == 1).mean())
    pad_rate = float((sample_vec == 0).mean())
    print(f"Vectorizer sanity -> UNK rate: {unk_rate:.3f}, PAD rate: {pad_rate:.3f}, max id: {int(sample_vec.max())}")

    # ---model---
    model = tf.keras.Sequential([
        vectorizer,
        layers.Embedding(input_dim=MAX_TOKENS, output_dim=32),
        layers.GRU(32, dropout=0.2),
        layers.Dense(len(classes), activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True
        )
    ]

    if DO_OVERFIT_CHECK:

        model.fit(
            x_train[:256], y_train[:256],
            validation_data=(x_val[:256], y_val[:256]),
            epochs=3,
            batch_size=BATCH_SIZE,
            verbose=1
        )

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    os.makedirs(OUT_DIR, exist_ok=True)

    # save classes + vocab
    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False)

    vocab = vectorizer.get_vocabulary()
    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)


    emb_layer = model.layers[1]
    emb_w = emb_layer.get_weights()
    if emb_w and len(emb_w) == 1:
        W = emb_w[0]
        W[0, :] = 0.0
        emb_layer.set_weights([W])


    inp = tf.keras.Input(shape=(SEQ_LEN,), dtype=tf.int32, name="tokens")
    x = layers.Embedding(input_dim=MAX_TOKENS, output_dim=32, name="emb")(inp)
    x = layers.GRU(32, dropout=0.2, unroll=True, name="gru")(x)
    out = layers.Dense(len(classes), activation="softmax", name="cls")(x)
    core = tf.keras.Model(inp, out)

    core.get_layer("emb").set_weights(model.layers[1].get_weights())
    core.get_layer("gru").set_weights(model.layers[2].get_weights())
    core.get_layer("cls").set_weights(model.layers[3].get_weights())

    converter = tf.lite.TFLiteConverter.from_keras_model(core)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(CORE_TFLITE_PATH, "wb") as f:
        f.write(tflite_model)

    print("\n✅ Saved:", CORE_TFLITE_PATH)
    print("✅ Saved:", VOCAB_PATH)
    print("✅ Saved:", CLASSES_PATH)
    print("Vocab size:", len(vocab))


if __name__ == "__main__":
    train_and_export_core()
