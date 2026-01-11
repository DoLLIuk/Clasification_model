import os
import json
import re
import numpy as np
import tensorflow as tf


os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

SEQ_LEN = 16

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "saved_model", "core_model.tflite")
VOCAB_PATH = os.path.join(BASE_DIR, "saved_model", "vocab.json")
CLASSES_PATH = os.path.join(BASE_DIR, "saved_model", "classes.json")


def standardize_like_keras(text: str) -> str:
    """
    Approximately the same as TextVectorization(standardize="lower_and_strip_punctuation"):
    - lowercase
    - replace punctuation with spaces
    - collapse repeated whitespace
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)  # убрать пунктуацию
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_vocab():
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)  # список, индекс = token id

    word_to_id = {w: i for i, w in enumerate(vocab)}
    pad_id = word_to_id.get("", 0)          # обычно "" это PAD
    unk_id = word_to_id.get("[UNK]", 1)     # обычно [UNK] это 1
    return word_to_id, pad_id, unk_id


def text_to_tokens(text: str, word_to_id, pad_id: int, unk_id: int, seq_len: int) -> np.ndarray:
    s = standardize_like_keras(text)
    words = s.split(" ") if s else []
    ids = [word_to_id.get(w, unk_id) for w in words][:seq_len]
    if len(ids) < seq_len:
        ids += [pad_id] * (seq_len - len(ids))
    return np.array([ids], dtype=np.int32)  # (1, seq_len)


def main():
    print("MODEL:", MODEL_PATH, "exists:", os.path.exists(MODEL_PATH))
    print("VOCAB:", VOCAB_PATH, "exists:", os.path.exists(VOCAB_PATH))
    print("CLASSES:", CLASSES_PATH, "exists:", os.path.exists(CLASSES_PATH))

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Не найден core_model.tflite")
    if not os.path.exists(VOCAB_PATH):
        raise FileNotFoundError("Не найден vocab.json")
    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError("Не найден classes.json")

    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)

    word_to_id, pad_id, unk_id = load_vocab()

    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_index = input_details["index"]
    out_index = output_details["index"]

    print("\n✅ Core TFLite loaded.")
    print("Input:", input_details["dtype"], input_details["shape"])
    print("Output:", output_details["dtype"], output_details["shape"])
    print("PAD id:", pad_id, "UNK id:", unk_id)

    while True:
        text = input("\nEnter text (--- to exit): ").strip()
        if text == "---":
            break

        # интерпретатор уже создан и allocate_tensors() уже вызван
        input_details = interpreter.get_input_details()
        expected_shape = input_details[0]["shape"]  # например [1, 16]
        seq_len = int(expected_shape[1])

        x = text_to_tokens(text, word_to_id, pad_id, unk_id, seq_len)

        interpreter.set_tensor(in_index, x)
        interpreter.invoke()
        probs = interpreter.get_tensor(out_index)[0]  # (num_classes,)

        best = int(np.argmax(probs))
        print(f"🔮 Predicted: {classes[best]} ({probs[best]*100:.2f}%)")

        for cls, p in sorted(zip(classes, probs * 100), key=lambda t: t[1], reverse=True):
            print(f"  {cls}: {p:.2f}%")


if __name__ == "__main__":
    main()
