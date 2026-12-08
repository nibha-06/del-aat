# ================================================================
# TRANSFORMER ARCHITECTURE AND STUDENT-DESIGNED APPLICATIONS
# Text Classification: 20 Newsgroups
# Transformer vs CNN Baseline
# Codespaces-ready single-file version
#
# Install dependencies:
#   python -m pip install numpy matplotlib seaborn torch scikit-learn pandas
#
# Run:
#   python p2.py
#   python p2.py --epochs 3 --max-train 6000 --max-test 2000
# ================================================================

import argparse
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots instead of requiring a desktop display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_20newsgroups
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare a Transformer classifier with a CNN on 20 Newsgroups."
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-train", type=int, default=6000)
    parser.add_argument("--max-test", type=int, default=2000)
    parser.add_argument("--max-vocab", type=int, default=15000)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--num-workers", type=int, default=0,
        help="DataLoader workers; 0 is the safest choice in Codespaces."
    )
    return parser.parse_args()


ARGS = parse_args()
if min(ARGS.epochs, ARGS.max_train, ARGS.max_test, ARGS.max_vocab,
       ARGS.max_len, ARGS.batch_size) < 1:
    raise SystemExit("Epochs, sample counts, vocabulary, sequence length and batch size must be positive.")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_VOCAB = ARGS.max_vocab
MAX_LEN = ARGS.max_len
BATCH_SIZE = ARGS.batch_size
EMBED_DIM = 128
NUM_HEADS = 4
FF_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.2
EPOCHS = ARGS.epochs
MAX_TRAIN = ARGS.max_train
MAX_TEST = ARGS.max_test
PAD_IDX = 0
UNK_IDX = 1
OUTPUT_DIR = Path(ARGS.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)
if DEVICE.type == "cpu":
    print("Note: Running on CPU. Training may take longer than on a GPU.")


# -------------------- DATASET --------------------

print("\nDownloading/loading 20 Newsgroups dataset...")
print("The first run may take a few minutes while scikit-learn downloads the dataset.")

try:
    train_raw = fetch_20newsgroups(
        subset="train",
        remove=("headers", "footers", "quotes"),
        data_home="data"
    )
    test_raw = fetch_20newsgroups(
        subset="test",
        remove=("headers", "footers", "quotes"),
        data_home="data"
    )
except Exception as exc:
    raise RuntimeError(
        "Could not download/load 20 Newsgroups. Check that Codespaces has "
        "internet access, then run the script again."
    ) from exc

rng = np.random.default_rng(SEED)
train_ids = rng.choice(len(train_raw.data), min(MAX_TRAIN, len(train_raw.data)), replace=False)
test_ids = rng.choice(len(test_raw.data), min(MAX_TEST, len(test_raw.data)), replace=False)

train_texts = [train_raw.data[i] for i in train_ids]
train_labels = train_raw.target[train_ids]
test_texts = [test_raw.data[i] for i in test_ids]
test_labels = test_raw.target[test_ids]

NUM_CLASSES = len(train_raw.target_names)
CLASS_NAMES = train_raw.target_names


# -------------------- TOKENIZATION --------------------

def tokenize(text):
    tokens = re.findall(r"[a-zA-Z]+(?:'[a-z]+)?|\d+", text.lower())
    return tokens[:MAX_LEN] or ["unknown"]


print("Tokenizing text...")
tokenized_train = [tokenize(x) for x in train_texts]
tokenized_test = [tokenize(x) for x in test_texts]

counter = Counter(token for sentence in tokenized_train for token in sentence)
vocab = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
for word, _count in counter.most_common(MAX_VOCAB - 2):
    vocab[word] = len(vocab)

id_to_token = {v: k for k, v in vocab.items()}


def encode(tokens):
    return torch.tensor([vocab.get(token, UNK_IDX) for token in tokens], dtype=torch.long)


X_train = [encode(x) for x in tokenized_train]
X_test = [encode(x) for x in tokenized_test]


# -------------------- PYTORCH DATASET --------------------

class TextDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = torch.tensor(np.asarray(y), dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


def collate_fn(batch):
    sequences, labels = zip(*batch)
    padded = pad_sequence(sequences, batch_first=True, padding_value=PAD_IDX)
    return padded, torch.stack(labels)


train_dataset = TextDataset(X_train, train_labels)
test_dataset = TextDataset(X_test, test_labels)

train_generator = torch.Generator()
train_generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    pin_memory=(DEVICE.type == "cuda"),
    num_workers=ARGS.num_workers,
    generator=train_generator
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
    pin_memory=(DEVICE.type == "cuda"),
    num_workers=ARGS.num_workers
)


# ================================================================
# 1. SCALED DOT-PRODUCT ATTENTION
# ================================================================

def scaled_dot_product_attention(Q, K, V, key_padding_mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    if key_padding_mask is not None:
        mask = key_padding_mask[:, None, None, :]
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

    attention_weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(attention_weights, V)
    return output, attention_weights


# ================================================================
# 2. MULTI-HEAD SELF ATTENTION
# ================================================================

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask=None):
        batch_size, seq_len, embed_dim = x.shape

        def split_heads(tensor):
            return tensor.view(
                batch_size, seq_len, self.num_heads, self.head_dim
            ).transpose(1, 2)

        Q = split_heads(self.q_proj(x))
        K = split_heads(self.k_proj(x))
        V = split_heads(self.v_proj(x))

        output, attention = scaled_dot_product_attention(Q, K, V, padding_mask)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        return self.out_proj(self.dropout(output)), attention


# ================================================================
# 3. SINUSOIDAL POSITIONAL ENCODING
# ================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        if x.size(1) > self.pe.size(1):
            raise ValueError("Input sequence is longer than positional encoding capacity.")
        return x + self.pe[:, :x.size(1), :]


# ================================================================
# 4. TRANSFORMER ENCODER BLOCK
# ================================================================

class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, padding_mask):
        attn_output, attention_weights = self.attention(x, padding_mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x, attention_weights


# ================================================================
# 5. STUDENT-DESIGNED EXTENSION: ATTENTION POOLING
# ================================================================

class AttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1)
        )

    def forward(self, x, padding_mask):
        scores = self.score(x).squeeze(-1)
        scores = scores.masked_fill(padding_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)
        return pooled, weights


# ================================================================
# 6. COMPLETE TRANSFORMER CLASSIFIER
# ================================================================

class TransformerClassifier(nn.Module):
    def __init__(
        self, vocab_size, num_classes, embed_dim=128, num_heads=4,
        ff_dim=256, num_layers=2, dropout=0.2
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.position = PositionalEncoding(embed_dim, MAX_LEN)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.attention_pooling = AttentionPooling(embed_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, return_attention=False):
        padding_mask = (x == PAD_IDX)
        x = self.dropout(self.position(self.embedding(x)))
        last_attention = None

        for layer in self.layers:
            x, last_attention = layer(x, padding_mask)

        pooled, pooling_weights = self.attention_pooling(x, padding_mask)
        logits = self.classifier(pooled)

        if return_attention:
            return logits, last_attention, pooling_weights
        return logits, None


# ================================================================
# 7. CNN BASELINE
# ================================================================

class CNNClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.conv1 = nn.Conv1d(embed_dim, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, 128, kernel_size=5, padding=2)
        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, return_attention=False):
        mask = (x == PAD_IDX)
        embedded = self.embedding(x).transpose(1, 2)
        c1 = F.relu(self.conv1(embedded))
        c2 = F.relu(self.conv2(embedded))
        c1 = c1.masked_fill(mask.unsqueeze(1), torch.finfo(c1.dtype).min)
        c2 = c2.masked_fill(mask.unsqueeze(1), torch.finfo(c2.dtype).min)
        p1 = torch.max(c1, dim=2).values
        p2 = torch.max(c2, dim=2).values
        logits = self.fc(torch.cat([p1, p2], dim=1))
        return logits, None


# ================================================================
# 8. MODEL TRAINING AND EVALUATION
# ================================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate(model):
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE, non_blocking=(DEVICE.type == "cuda"))
            yb = yb.to(DEVICE, non_blocking=(DEVICE.type == "cuda"))
            logits, _ = model(xb)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(yb.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return accuracy, macro_f1


def train_model(model, model_name):
    print("\nTraining:", model_name)
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = time.time()

    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for xb, yb in train_loader:
            xb = xb.to(DEVICE, non_blocking=(DEVICE.type == "cuda"))
            yb = yb.to(DEVICE, non_blocking=(DEVICE.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += yb.size(0)

        train_acc = correct / total
        avg_loss = total_loss / max(1, len(train_loader))
        test_acc, test_f1 = evaluate(model)
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | Loss: {avg_loss:.4f} | "
            f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f} | "
            f"Macro F1: {test_f1:.4f}"
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
        gpu_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        gpu_memory = 0.0

    training_time = time.time() - start
    accuracy, macro_f1 = evaluate(model)
    results = {
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Parameters": count_parameters(model),
        "Training Time (s)": training_time,
        "GPU Memory (MB)": gpu_memory
    }
    print("\nResults:", results)
    return model, results


# ================================================================
# 9. TRAIN TRANSFORMER AND CNN
# ================================================================

def main():
    print("\nDataset summary")
    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))
    print("Vocabulary size:", len(vocab))
    print("Number of classes:", NUM_CLASSES)

    transformer = TransformerClassifier(
        vocab_size=len(vocab),
        num_classes=NUM_CLASSES,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )
    cnn = CNNClassifier(len(vocab), NUM_CLASSES, embed_dim=EMBED_DIM)

    transformer, transformer_results = train_model(
        transformer, "Transformer + Attention Pooling"
    )
    cnn, cnn_results = train_model(cnn, "CNN Baseline")

    # ============================================================
    # 10. PERFORMANCE COMPARISON
    # ============================================================

    results_df = pd.DataFrame([transformer_results, cnn_results])
    print("\n================ FINAL COMPARISON ================")
    print(results_df.to_string(index=False))
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # ============================================================
    # 11. VISUALIZE PERFORMANCE
    # ============================================================

    metrics = ["Accuracy", "Macro F1", "Training Time (s)", "GPU Memory (MB)"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric in zip(axes.flatten(), metrics):
        ax.bar(results_df["Model"], results_df[metric])
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "performance_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(results_df["Model"], results_df["Parameters"] / 1e6)
    ax.set_ylabel("Parameters (Millions)")
    ax.set_title("Model Parameter Comparison")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "parameter_comparison.png", dpi=150)
    plt.close(fig)

    # ============================================================
    # 12. VISUALIZE TRANSFORMER ATTENTION PATTERNS
    # ============================================================

    transformer.eval()
    sample_x, sample_y = next(iter(test_loader))
    sample_x = sample_x[:1].to(DEVICE)

    with torch.no_grad():
        logits, attention, pooling_weights = transformer(
            sample_x, return_attention=True
        )

    attention_map = attention[0].mean(dim=0).cpu().numpy()
    token_ids = sample_x[0].cpu().tolist()
    valid_length = sum(token != PAD_IDX for token in token_ids)
    tokens = [id_to_token.get(token, "<UNK>") for token in token_ids[:valid_length]]
    display_len = min(25, valid_length)

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        attention_map[:display_len, :display_len],
        xticklabels=tokens[:display_len],
        yticklabels=tokens[:display_len],
        cmap="viridis",
        ax=ax
    )
    ax.set_title("Transformer Multi-Head Attention (Head Average)")
    ax.set_xlabel("Key Tokens")
    ax.set_ylabel("Query Tokens")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "transformer_attention.png", dpi=150)
    plt.close(fig)

    # ============================================================
    # 13. VISUALIZE STUDENT-DESIGNED ATTENTION POOLING
    # ============================================================

    pool_weights = pooling_weights[0, :valid_length].cpu().numpy()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(tokens, pool_weights)
    ax.set_title("Student Extension: Attention Pooling Weights")
    ax.set_xlabel("Tokens")
    ax.set_ylabel("Pooling Weight")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "attention_pooling.png", dpi=150)
    plt.close(fig)

    # ============================================================
    # 14. DISPLAY PREDICTIONS
    # ============================================================

    predicted_class = logits.argmax(dim=1).item()
    actual_class = sample_y[0].item()
    print("\n================ SAMPLE PREDICTION ================")
    print("Actual Class:", CLASS_NAMES[actual_class])
    print("Predicted Class:", CLASS_NAMES[predicted_class])
    print("Prediction:", "CORRECT" if predicted_class == actual_class else "INCORRECT")

    # ============================================================
    # 15. FINAL SUMMARY
    # ============================================================

    print("\n================ PROJECT SUMMARY ================")
    print("Dataset: 20 Newsgroups")
    print("Number of classes:", NUM_CLASSES)
    print("Vocabulary size:", len(vocab))
    print("Training samples:", len(train_dataset))
    print("Testing samples:", len(test_dataset))
    print("\nTransformer components implemented:")
    print("1. Scaled Dot-Product Attention")
    print("2. Multi-Head Self Attention")
    print("3. Sinusoidal Positional Encoding")
    print("4. Transformer Encoder Block")
    print("5. Padding Masks")
    print("6. Residual Connections and Layer Normalization")
    print("7. Feed Forward Network")
    print("\nStudent-designed extension: Learnable Attention Pooling")
    print("Baseline: Convolutional Neural Network")
    print("Evaluation: Accuracy, Macro F1, Parameter Count, Training Time, GPU Memory")
    print(f"\nPlots and comparison CSV saved in: {OUTPUT_DIR.resolve()}")
    print("\nPROJECT COMPLETED!")


if __name__ == "__main__":
    main()
