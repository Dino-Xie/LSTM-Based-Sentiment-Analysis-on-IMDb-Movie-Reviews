import argparse
import re

import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def text_to_sequence(text: str, word_index: dict, max_features: int) -> list[int]:
    tokens = clean_text(text).split()

    # Follow the IMDb indexing convention used by keras.datasets.imdb.
    sequence = [1]  # <START>
    for token in tokens:
        idx = word_index.get(token)
        if idx is None:
            sequence.append(2)  # <UNK>
            continue

        idx = idx + 3
        if idx >= max_features:
            sequence.append(2)  # <UNK> if outside top vocabulary
        else:
            sequence.append(idx)

    return sequence


def predict_sentiment(
    model: tf.keras.Model,
    text: str,
    word_index: dict,
    max_features: int,
    max_len: int,
) -> tuple[str, float, float, float]:
    seq = text_to_sequence(text, word_index, max_features)
    x = pad_sequences([seq], maxlen=max_len)

    pos_prob = float(model.predict(x, verbose=0).ravel()[0])
    neg_prob = 1.0 - pos_prob
    label = "positive" if pos_prob >= 0.5 else "negative"
    confidence = pos_prob if label == "positive" else neg_prob
    return label, pos_prob, neg_prob, confidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run sentiment inference with the trained IMDb LSTM model."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="outputs/imdb_lstm.keras",
        help="Path to trained model file.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=20000,
        help="Top vocabulary size used during training.",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=200,
        help="Max sequence length used during training.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single review text to classify. If omitted, interactive mode starts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = tf.keras.models.load_model(args.model)
    word_index = imdb.get_word_index()

    if args.text:
        label, pos_prob, neg_prob, confidence = predict_sentiment(
            model=model,
            text=args.text,
            word_index=word_index,
            max_features=args.max_features,
            max_len=args.max_len,
        )
        print(f"label: {label}")
        print(f"positive_probability: {pos_prob:.4f}")
        print(f"negative_probability: {neg_prob:.4f}")
        print(f"confidence: {confidence:.4f}")
        return

    print("Interactive mode. Type a review in English.")
    print("Type 'quit' to exit.")

    while True:
        text = input("\nreview> ").strip()
        if not text:
            continue
        if text.lower() in {"quit", "exit"}:
            break

        label, pos_prob, neg_prob, confidence = predict_sentiment(
            model=model,
            text=text,
            word_index=word_index,
            max_features=args.max_features,
            max_len=args.max_len,
        )
        print(f"label: {label}")
        print(f"positive_probability: {pos_prob:.4f}")
        print(f"negative_probability: {neg_prob:.4f}")
        print(f"confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
