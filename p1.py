# ================================================================
# AG NEWS TEXT CLASSIFICATION
# 1. Mean Pooled Embedding Baseline
# 2. Multi-Kernel 1D CNN
# 3. Extended CNN: Character + Word Feature Fusion
# 4. Ablation Study
# ================================================================

# install datasets scikit-learn matplotlib seaborn

import re
import string
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from datasets import load_dataset
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

# -------------------- 1. CONFIGURATION --------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_WORDS = 100
MAX_CHARS = 300
MAX_VOCAB = 30000
BATCH_SIZE = 256
EMBED_DIM = 128
EPOCHS = 5
NUM_CLASSES = 4

print("Device:", DEVICE)

# -------------------- 2. LOAD AG NEWS DATASET --------------------

print("\nLoading AG News dataset...")

dataset = load_dataset("fancyzhx/ag_news")

train_split = dataset["train"].train_test_split(
    test_size=0.1,
    seed=SEED,
    stratify_by_column="label"
)

train_texts = train_split["train"]["text"]
train_labels = train_split["train"]["label"]

val_texts = train_split["test"]["text"]
val_labels = train_split["test"]["label"]

test_texts = dataset["test"]["text"]
test_labels = dataset["test"]["label"]

classes = ["World", "Sports", "Business", "Sci/Tech"]

print("Training samples:", len(train_texts))
print("Validation samples:", len(val_texts))
print("Testing samples:", len(test_texts))

# -------------------- 3. TEXT PREPROCESSING --------------------

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())

counter = Counter()

for text in train_texts:
    counter.update(tokenize(text))

vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, _ in counter.most_common(MAX_VOCAB - 2):
    vocab[word] = len(vocab)

print("Vocabulary size:", len(vocab))

# Character vocabulary
char_vocab = {
    ch: i + 2 for i, ch in enumerate(string.printable)
}

CHAR_PAD = 0
CHAR_UNK = 1

def encode_text(text):
    words = tokenize(text)

    word_ids = [
        vocab.get(word, 1) for word in words[:MAX_WORDS]
    ]

    word_ids += [0] * (MAX_WORDS - len(word_ids))

    chars = [
        char_vocab.get(ch, CHAR_UNK)
        for ch in text.lower()[:MAX_CHARS]
    ]

    chars += [CHAR_PAD] * (MAX_CHARS - len(chars))

    return word_ids, chars

def prepare_data(texts, labels):
    word_data = []
    char_data = []

    for text in texts:
        w, c = encode_text(text)
        word_data.append(w)
        char_data.append(c)

    return TensorDataset(
        torch.tensor(word_data, dtype=torch.long),
        torch.tensor(char_data, dtype=torch.uint8),
        torch.tensor(labels, dtype=torch.long)
    )

train_data = prepare_data(train_texts, train_labels)
val_data = prepare_data(val_texts, val_labels)
test_data = prepare_data(test_texts, test_labels)

train_loader = DataLoader(
    train_data, batch_size=BATCH_SIZE,
    shuffle=True, pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_data, batch_size=BATCH_SIZE,
    shuffle=False, pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_data, batch_size=BATCH_SIZE,
    shuffle=False, pin_memory=(DEVICE.type == "cuda")
)

# -------------------- 4. MODEL 1: MEAN POOLING BASELINE --------------------

class MeanPoolingModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            len(vocab), EMBED_DIM, padding_idx=0
        )

        self.classifier = nn.Sequential(
            nn.Linear(EMBED_DIM, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, words, chars=None):

        embedded = self.embedding(words)

        mask = (words != 0).unsqueeze(-1)

        pooled = (embedded * mask).sum(dim=1)

        pooled = pooled / mask.sum(dim=1).clamp(min=1)

        return self.classifier(pooled)


# -------------------- 5. MODEL 2: MULTI-KERNEL CNN --------------------

class MultiKernelCNN(nn.Module):

    def __init__(self, use_char=False):
        super().__init__()

        self.use_char = use_char

        self.embedding = nn.Embedding(
            len(vocab), EMBED_DIM, padding_idx=0
        )

        # Different kernel sizes capture different n-gram patterns
        self.word_convs = nn.ModuleList([
            nn.Conv1d(EMBED_DIM, 96, kernel_size=k, padding=k//2)
            for k in [3, 4, 5]
        ])

        self.relu = nn.ReLU()

        word_features = 96 * 3

        if self.use_char:

            self.char_embedding = nn.Embedding(
                len(char_vocab) + 2,
                32,
                padding_idx=0
            )

            self.char_convs = nn.ModuleList([
                nn.Conv1d(32, 64, kernel_size=k, padding=k//2)
                for k in [3, 5]
            ])

            char_features = 64 * 2
        else:
            char_features = 0

        self.classifier = nn.Sequential(
            nn.Linear(word_features + char_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, words, chars=None):

        # Word-level CNN
        x = self.embedding(words)
        x = x.transpose(1, 2)

        word_outputs = []

        for conv in self.word_convs:
            out = self.relu(conv(x))
            out = torch.max(out, dim=2)[0]
            word_outputs.append(out)

        word_features = torch.cat(word_outputs, dim=1)

        # Character-level CNN (extension)
        if self.use_char:

            chars = chars.long()

            c = self.char_embedding(chars)
            c = c.transpose(1, 2)

            char_outputs = []

            for conv in self.char_convs:
                out = self.relu(conv(c))
                out = torch.max(out, dim=2)[0]
                char_outputs.append(out)

            char_features = torch.cat(char_outputs, dim=1)

            # Feature fusion
            features = torch.cat(
                [word_features, char_features], dim=1
            )

        else:
            features = word_features

        return self.classifier(features)


# -------------------- 6. TRAINING FUNCTION --------------------

def train_model(model, name):

    print("\n" + "=" * 60)
    print("Training:", name)
    print("=" * 60)

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4
    )

    history = {"loss": [], "val_accuracy": []}

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for words, chars, labels in train_loader:

            words = words.to(DEVICE)
            chars = chars.to(DEVICE, dtype=torch.long)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(words, chars)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # Validation
        model.eval()
        predictions = []
        actual = []

        with torch.no_grad():

            for words, chars, labels in val_loader:

                words = words.to(DEVICE)
                chars = chars.to(DEVICE, dtype=torch.long)

                outputs = model(words, chars)

                preds = outputs.argmax(dim=1)

                predictions.extend(preds.cpu().numpy())
                actual.extend(labels.numpy())

        val_acc = accuracy_score(actual, predictions)

        history["loss"].append(avg_loss)
        history["val_accuracy"].append(val_acc)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Loss: {avg_loss:.4f} "
            f"Validation Accuracy: {val_acc:.4f}"
        )

    return model, history


# -------------------- 7. EVALUATION FUNCTION --------------------

def evaluate_model(model, name):

    model.eval()

    predictions = []
    actual = []

    with torch.no_grad():

        for words, chars, labels in test_loader:

            words = words.to(DEVICE)
            chars = chars.to(DEVICE, dtype=torch.long)

            outputs = model(words, chars)

            preds = outputs.argmax(dim=1)

            predictions.extend(preds.cpu().numpy())
            actual.extend(labels.numpy())

    acc = accuracy_score(actual, predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual,
        predictions,
        average="weighted",
        zero_division=0
    )

    print("\n", "=" * 60)
    print("RESULTS:", name)
    print("=" * 60)

    print(classification_report(
        actual,
        predictions,
        target_names=classes,
        zero_division=0
    ))

    cm = confusion_matrix(actual, predictions)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title(name + " - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    return {
        "Model": name,
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }


# -------------------- 8. TRAIN ALL THREE MODELS --------------------

results = []
histories = {}

# Model 1: Mean pooling baseline
baseline = MeanPoolingModel()

baseline, histories["Mean Pooling"] = train_model(
    baseline, "Mean Pooling Baseline"
)

results.append(
    evaluate_model(baseline, "Mean Pooling Baseline")
)

# Model 2: Multi-kernel CNN without character features
cnn = MultiKernelCNN(use_char=False)

cnn, histories["Multi-Kernel CNN"] = train_model(
    cnn, "Multi-Kernel CNN"
)

results.append(
    evaluate_model(cnn, "Multi-Kernel CNN")
)

# Model 3: Multi-kernel CNN with character-word fusion
extended_cnn = MultiKernelCNN(use_char=True)

extended_cnn, histories["Character-Word Fusion"] = train_model(
    extended_cnn, "Character-Word Fusion CNN"
)

results.append(
    evaluate_model(extended_cnn, "Character-Word Fusion CNN")
)

# -------------------- 9. COMPARISON TABLE --------------------

results_df = pd.DataFrame(results)

print("\n\nFINAL MODEL COMPARISON")
print("=" * 70)
print(results_df.round(4).to_string(index=False))

# -------------------- 10. ABLATION STUDY --------------------

print("\n\nABLATION STUDY")
print("=" * 70)

ablation_df = results_df[
    results_df["Model"].isin([
        "Multi-Kernel CNN",
        "Character-Word Fusion CNN"
    ])
].copy()

print(ablation_df.round(4).to_string(index=False))

cnn_acc = ablation_df.loc[
    ablation_df["Model"] == "Multi-Kernel CNN",
    "Accuracy"
].values[0]

extended_acc = ablation_df.loc[
    ablation_df["Model"] == "Character-Word Fusion CNN",
    "Accuracy"
].values[0]

print("\nContribution of Character Features:")
print(f"CNN Accuracy: {cnn_acc:.4f}")
print(f"Extended CNN Accuracy: {extended_acc:.4f}")
print(f"Accuracy Difference: {(extended_acc-cnn_acc)*100:.2f} percentage points")

# -------------------- 11. COMPARISON GRAPH --------------------

plt.figure(figsize=(10, 5))

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

results_df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(11, 5),
    ylim=(0, 1),
    colormap="viridis"
)

plt.title("AG News: Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Model")
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# -------------------- 12. TRAINING LOSS COMPARISON --------------------

plt.figure(figsize=(9, 5))

for name, history in histories.items():
    plt.plot(
        range(1, EPOCHS + 1),
        history["loss"],
        marker="o",
        label=name
    )

plt.title("Training Loss Comparison")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("\nEXPERIMENT COMPLETED SUCCESSFULLY!")
