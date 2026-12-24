
import os
import time
import torch

from src.dataset import load_dataset, get_batch
from src.model import GPTLanguageModel


# -------------------------
# Configuration
# -------------------------

BATCH_SIZE = 32
BLOCK_SIZE = 64

MAX_ITERS = 3000
EVAL_INTERVAL = 300
LEARNING_RATE = 0.001

N_EMBD = 128
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.1

DATA_PATH = "dataset/training.txt"
MODEL_PATH = "models/my_first_gpt.pth"


# -------------------------
# Select training device
# -------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Training device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# -------------------------
# Load dataset
# -------------------------

text, tokenizer, train_data, val_data = load_dataset(DATA_PATH)

vocab_size = tokenizer.vocab_size

print("Dataset characters:", len(text))
print("Vocabulary size:", vocab_size)
print("Training size:", len(train_data))
print("Validation size:", len(val_data))


# -------------------------
# Initialize model
# -------------------------

model = GPTLanguageModel(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    n_embd=N_EMBD,
    n_head=N_HEAD,
    n_layer=N_LAYER,
    dropout=DROPOUT
).to(device)

parameters = sum(
    p.numel() for p in model.parameters()
)

print("Model parameters:", parameters)


# -------------------------
# Optimizer
# -------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# -------------------------
# Evaluate model
# -------------------------

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split, dataset in [
        ("train", train_data),
        ("val", val_data)
    ]:

        losses = []

        for _ in range(20):

            x, y = get_batch(
                dataset, BATCH_SIZE, BLOCK_SIZE, device
            )

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


# -------------------------
# Training loop
# -------------------------

os.makedirs("models", exist_ok=True)

start_time = time.time()

for step in range(MAX_ITERS):

    if step % EVAL_INTERVAL == 0:

        losses = estimate_loss()

        print(
            f"Step {step}: "
            f"Train Loss = {losses['train']:.4f}, "
            f"Validation Loss = {losses['val']:.4f}"
        )

    x, y = get_batch(
        train_data, BATCH_SIZE, BLOCK_SIZE, device
    )

    # Forward propagation
    logits, loss = model(x, y)

    # Clear previous gradients
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation
    loss.backward()

    # Update model weights
    optimizer.step()


# -------------------------
# Save trained model
# -------------------------

checkpoint = {
    "model_state_dict": model.state_dict(),
    "chars": tokenizer.chars,
    "config": {
        "vocab_size": vocab_size,
        "block_size": BLOCK_SIZE,
        "n_embd": N_EMBD,
        "n_head": N_HEAD,
        "n_layer": N_LAYER,
        "dropout": DROPOUT
    }
}

torch.save(checkpoint, MODEL_PATH)

print("\nTraining completed!")
print("Training time:", round(time.time() - start_time, 2), "seconds")
print("Model saved:", MODEL_PATH)
