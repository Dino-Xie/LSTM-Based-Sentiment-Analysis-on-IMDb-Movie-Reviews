import json
import os
from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import imdb
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences


@dataclass
class Config:
    max_features: int = 20000
    max_len: int = 200
    embedding_dim: int = 128
    lstm_units: int = 64
    dropout: float = 0.3
    recurrent_dropout: float = 0.3
    batch_size: int = 64
    epochs: int = 10
    learning_rate: float = 1e-3
    validation_size: int = 10000
    random_seed: int = 42
    output_dir: str = "outputs"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_and_prepare_data(cfg: Config):
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=cfg.max_features)

    x_train = pad_sequences(x_train, maxlen=cfg.max_len)
    x_test = pad_sequences(x_test, maxlen=cfg.max_len)

    x_val = x_train[: cfg.validation_size]
    y_val = y_train[: cfg.validation_size]
    x_train_final = x_train[cfg.validation_size :]
    y_train_final = y_train[cfg.validation_size :]

    return (x_train_final, y_train_final), (x_val, y_val), (x_test, y_test)


def build_model(cfg: Config) -> tf.keras.Model:
    model = Sequential(
        [
            Embedding(cfg.max_features, cfg.embedding_dim),
            LSTM(
                cfg.lstm_units,
                dropout=cfg.dropout,
                recurrent_dropout=cfg.recurrent_dropout,
            ),
            Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history: tf.keras.callbacks.History, output_dir: str) -> None:
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="val")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_history.png"), dpi=160)
    plt.close()


def save_confusion_matrix_image(cm: np.ndarray, output_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["neg", "pos"])
    ax.set_yticklabels(["neg", "pos"])
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    cfg = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)
    set_seed(cfg.random_seed)

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_and_prepare_data(cfg)

    model = build_model(cfg)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    y_prob = model.predict(x_test, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(classification_report(y_test, y_pred, digits=4))
    print("Confusion matrix:")
    print(cm)

    metrics_payload = {
        "config": asdict(cfg),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }

    with open(os.path.join(cfg.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    model.save(os.path.join(cfg.output_dir, "imdb_lstm.keras"))
    plot_training_history(history, cfg.output_dir)
    save_confusion_matrix_image(cm, cfg.output_dir)

    print("Saved files:")
    print(f"- {cfg.output_dir}/imdb_lstm.keras")
    print(f"- {cfg.output_dir}/metrics.json")
    print(f"- {cfg.output_dir}/training_history.png")
    print(f"- {cfg.output_dir}/confusion_matrix.png")


if __name__ == "__main__":
    main()
