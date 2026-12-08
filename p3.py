# ================================================================
# Requirements (pip install):
#   tensorflow-cpu==2.15.1  "numpy<2"  pandas  matplotlib  scikit-learn
#
# Run:        python rnn_experiment.py
# Quick test: QUICK_RUN=1 python rnn_experiment.py
# Outputs:    ./results/  (PNG plots + CSV tables)
# ================================================================

# ================================================================
# DEEP LEARNING EXPERIMENT:
# SimpleRNN vs LSTM vs GRU
# Memory Task + Gradient Analysis + Sentiment Classification
# (GitHub Actions / headless version)
# ================================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend: no display on CI
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb
from sklearn.model_selection import train_test_split

# -------------------- OUTPUT HELPERS -----------------------------

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def save_fig(name):
    """Replacement for plt.show(): save to results/ and close."""
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150, bbox_inches="tight")
    plt.close()


# -------------------- 1. REPRODUCIBILITY -------------------------

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("Available devices:", tf.config.list_physical_devices())

# -------------------- 2. CONFIGURATION ---------------------------

# QUICK_RUN=1 shrinks everything so you can test the workflow in minutes.
QUICK = os.environ.get("QUICK_RUN", "0") == "1"
print("Quick mode:", QUICK)

EPOCHS_MEMORY = 2 if QUICK else 8
EPOCHS_SENTIMENT = 1 if QUICK else 5
BATCH_SIZE = 64

HIDDEN_UNITS = 64
MAX_LEN = 200
VOCAB_SIZE = 10000

SEQUENCE_LENGTHS = [20, 50] if QUICK else [20, 50, 100, 200]
MEMORY_SAMPLES = 1000 if QUICK else 4000
IMDB_SUBSET = 2000 if QUICK else None

# ================================================================
# PART A: SYNTHETIC MEMORY TASK
# ================================================================

print("\n" + "=" * 65)
print("PART A: SYNTHETIC MEMORY TASK")
print("=" * 65)


def generate_memory_data(samples, seq_len):
    X = np.random.randint(0, 2, size=(samples, seq_len, 1)).astype("float32")
    y = X[:, 0, 0].astype("float32")
    return X, y


def build_memory_model(model_type, seq_len, clipping=None):
    inputs = layers.Input(shape=(seq_len, 1))

    if model_type == "SimpleRNN":
        x = layers.SimpleRNN(HIDDEN_UNITS, activation="tanh")(inputs)
    elif model_type == "LSTM":
        x = layers.LSTM(HIDDEN_UNITS)(inputs)
    elif model_type == "GRU":
        x = layers.GRU(HIDDEN_UNITS)(inputs)

    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=clipping)
    model.compile(optimizer=optimizer, loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


memory_results = []

for seq_len in SEQUENCE_LENGTHS:
    print(f"\nSequence Length: {seq_len}")

    X, y = generate_memory_data(MEMORY_SAMPLES, seq_len)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    for model_type in ["SimpleRNN", "LSTM", "GRU"]:
        tf.keras.backend.clear_session()
        model = build_memory_model(model_type, seq_len, clipping=1.0)

        start = time.time()
        model.fit(X_train, y_train, validation_split=0.15,
                  epochs=EPOCHS_MEMORY, batch_size=BATCH_SIZE, verbose=0)
        training_time = time.time() - start

        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

        memory_results.append({
            "Sequence Length": seq_len,
            "Model": model_type,
            "Accuracy": accuracy,
            "Loss": loss,
            "Parameters": model.count_params(),
            "Training Time": training_time,
        })

        print(f"{model_type:12s} | Accuracy: {accuracy:.4f} | "
              f"Loss: {loss:.4f} | Time: {training_time:.2f}s")

memory_df = pd.DataFrame(memory_results)
print("\nMEMORY TASK RESULTS")
print(memory_df.round(4).to_string(index=False))

# ================================================================
# PART B: VANISHING AND EXPLODING GRADIENT ANALYSIS
# ================================================================

print("\n" + "=" * 65)
print("PART B: GRADIENT ANALYSIS")
print("=" * 65)


def calculate_gradient_norms(model_type):
    seq_len = 200
    inputs = layers.Input(shape=(seq_len, 1))

    if model_type == "SimpleRNN":
        x = layers.SimpleRNN(HIDDEN_UNITS)(inputs)
    elif model_type == "LSTM":
        x = layers.LSTM(HIDDEN_UNITS)(inputs)
    else:
        x = layers.GRU(HIDDEN_UNITS)(inputs)

    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)

    x_batch = tf.random.normal((32, seq_len, 1))
    y_batch = tf.cast(
        tf.random.uniform((32, 1), maxval=2, dtype=tf.int32), tf.float32
    )

    with tf.GradientTape() as tape:
        predictions = model(x_batch, training=True)
        loss = tf.reduce_mean(
            tf.keras.losses.binary_crossentropy(y_batch, predictions)
        )

    gradients = tape.gradient(loss, model.trainable_variables)
    gradients = [g for g in gradients if g is not None]

    raw_norm = tf.linalg.global_norm(gradients).numpy()
    clipped_gradients, _ = tf.clip_by_global_norm(gradients, clip_norm=1.0)
    clipped_norm = tf.linalg.global_norm(clipped_gradients).numpy()

    return raw_norm, clipped_norm


gradient_results = []
for model_type in ["SimpleRNN", "LSTM", "GRU"]:
    raw, clipped = calculate_gradient_norms(model_type)
    gradient_results.append({
        "Model": model_type,
        "Original Gradient Norm": raw,
        "Clipped Gradient Norm": clipped,
    })

gradient_df = pd.DataFrame(gradient_results)
print("\nGRADIENT NORMS")
print(gradient_df.round(6).to_string(index=False))


# Exploding-gradient demo with vs. without clipping.
# (In the original script this was defined but never called.)
def gradient_clipping_experiment(clip_value):
    model = build_memory_model("SimpleRNN", 200, clipping=clip_value)
    X, y = generate_memory_data(500 if QUICK else 2000, 200)
    losses = []
    for _ in range(2 if QUICK else 5):
        h = model.fit(X, y, epochs=1, batch_size=64, verbose=0)
        losses.append(h.history["loss"][0])
    return losses


clip_losses = {
    "No clipping": gradient_clipping_experiment(None),
    "clipnorm=1.0": gradient_clipping_experiment(1.0),
}

# ================================================================
# PART C: SENTIMENT CLASSIFICATION DATASET
# ================================================================

print("\n" + "=" * 65)
print("PART C: SENTIMENT CLASSIFICATION")
print("=" * 65)

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)

if IMDB_SUBSET:
    X_train, y_train = X_train[:IMDB_SUBSET], y_train[:IMDB_SUBSET]
    X_test, y_test = X_test[:IMDB_SUBSET], y_test[:IMDB_SUBSET]

X_train = pad_sequences(X_train, maxlen=MAX_LEN, padding="post",
                        truncating="post", value=0)
X_test = pad_sequences(X_test, maxlen=MAX_LEN, padding="post",
                       truncating="post", value=0)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# ================================================================
# PART D: BUILD DIFFERENT SENTIMENT MODELS
# ================================================================

RNN_LAYERS = {"SimpleRNN": layers.SimpleRNN, "LSTM": layers.LSTM,
              "GRU": layers.GRU}


def build_sentiment_model(model_type, architecture="single"):
    rnn = RNN_LAYERS[model_type]
    inputs = layers.Input(shape=(MAX_LEN,))
    x = layers.Embedding(input_dim=VOCAB_SIZE, output_dim=128,
                         mask_zero=True)(inputs)

    if architecture == "single":
        x = rnn(64)(x)
    elif architecture == "stacked":
        x = rnn(64, return_sequences=True)(x)
        x = rnn(32)(x)
    elif architecture == "bidirectional":
        x = layers.Bidirectional(rnn(64))(x)

    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ================================================================
# PART E: TRAIN AND COMPARE MODELS
# ================================================================

sentiment_results = []
sentiment_histories = {}

experiments = [
    (m, a)
    for a in ["single", "stacked", "bidirectional"]
    for m in ["SimpleRNN", "LSTM", "GRU"]
]

for model_type, architecture in experiments:
    print(f"\nTraining {model_type} - {architecture}")

    tf.keras.backend.clear_session()
    model = build_sentiment_model(model_type, architecture)

    start = time.time()
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=EPOCHS_SENTIMENT,
        batch_size=BATCH_SIZE,
        verbose=2,  # one line per epoch: far cleaner CI logs than progress bars
    )
    training_time = time.time() - start

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

    sentiment_histories[f"{model_type}_{architecture}"] = history.history
    sentiment_results.append({
        "Model": model_type,
        "Architecture": architecture,
        "Test Accuracy": test_accuracy,
        "Test Loss": test_loss,
        "Parameters": model.count_params(),
        "Training Time": training_time,
    })

    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Parameters: {model.count_params():,}")
    print(f"Training Time: {training_time:.2f}s")

# ================================================================
# PART F: RESULTS TABLE
# ================================================================

sentiment_df = pd.DataFrame(sentiment_results)

print("\n" + "=" * 65)
print("FINAL SENTIMENT CLASSIFICATION RESULTS")
print("=" * 65)
print(sentiment_df.sort_values("Test Accuracy", ascending=False)
      .round(4).to_string(index=False))

# ================================================================
# PART G: VISUALIZATIONS (saved to results/)
# ================================================================

# 1 & 2. Memory task accuracy / loss
for metric, fname in [("Accuracy", "memory_accuracy.png"),
                      ("Loss", "memory_loss.png")]:
    plt.figure(figsize=(10, 5))
    for model_type in ["SimpleRNN", "LSTM", "GRU"]:
        subset = memory_df[memory_df["Model"] == model_type]
        plt.plot(subset["Sequence Length"], subset[metric],
                 marker="o", label=model_type)
    plt.title(f"Memory Task: {metric} vs Sequence Length")
    plt.xlabel("Sequence Length")
    plt.ylabel(f"Test {metric}")
    plt.legend()
    plt.grid(True)
    save_fig(fname)

# 3. Gradient norms
gradient_df.set_index("Model").plot(kind="bar", figsize=(9, 5))
plt.title("Gradient Norm Before and After Clipping")
plt.ylabel("Global Gradient Norm")
plt.xticks(rotation=0)
plt.grid(axis="y")
save_fig("gradient_norms.png")

# 3b. Clipping experiment
plt.figure(figsize=(9, 5))
for label, losses in clip_losses.items():
    plt.plot(range(1, len(losses) + 1), losses, marker="o", label=label)
plt.title("SimpleRNN (seq 200): Loss With vs Without Clipping")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.legend()
plt.grid(True)
save_fig("clipping_experiment.png")

# 4-6. Sentiment bar charts
labels = sentiment_df["Model"] + "\n" + sentiment_df["Architecture"]
for col, title, ylabel, fname in [
    ("Test Accuracy", "Sentiment Classification Accuracy",
     "Test Accuracy", "sentiment_accuracy.png"),
    ("Parameters", "Number of Trainable Parameters",
     "Parameters", "parameters.png"),
    ("Training Time", "Training Time Comparison",
     "Time (seconds)", "training_time.png"),
]:
    plt.figure(figsize=(12, 5))
    plt.bar(labels, sentiment_df[col])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    save_fig(fname)

# 7. Validation accuracy curves
plt.figure(figsize=(13, 7))
for name, hist in sentiment_histories.items():
    plt.plot(hist["val_accuracy"], marker="o", label=name)
plt.title("Validation Accuracy During Training")
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.grid(True)
plt.tight_layout()
save_fig("validation_accuracy.png")

# ================================================================
# PART H: AUTOMATIC BEST MODEL IDENTIFICATION
# ================================================================

best_model = sentiment_df.loc[sentiment_df["Test Accuracy"].idxmax()]
fastest_model = sentiment_df.loc[sentiment_df["Training Time"].idxmin()]
smallest_model = sentiment_df.loc[sentiment_df["Parameters"].idxmin()]

print("\n" + "=" * 65)
print("EXPERIMENT CONCLUSIONS")
print("=" * 65)
print("\nBest Accuracy:", best_model["Model"], best_model["Architecture"],
      f"({best_model['Test Accuracy']:.4f})")
print("\nFastest Model:", fastest_model["Model"], fastest_model["Architecture"],
      f"({fastest_model['Training Time']:.2f} seconds)")
print("\nFewest Parameters:", smallest_model["Model"],
      smallest_model["Architecture"], f"({smallest_model['Parameters']:,})")

memory_df.to_csv(os.path.join(OUT_DIR, "memory_task_results.csv"), index=False)
gradient_df.to_csv(os.path.join(OUT_DIR, "gradient_results.csv"), index=False)
sentiment_df.to_csv(os.path.join(OUT_DIR, "sentiment_results.csv"), index=False)

print("\nAll experiments completed successfully!")
print(f"Results saved in ./{OUT_DIR}/")
