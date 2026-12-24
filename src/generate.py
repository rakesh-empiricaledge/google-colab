
import torch

from src.model import GPTLanguageModel


MODEL_PATH = "models/my_first_gpt.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"


# Load saved checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

# Restore tokenizer vocabulary
chars = checkpoint["chars"]

char_to_id = {
    char: index
    for index, char in enumerate(chars)
}

id_to_char = {
    index: char
    for index, char in enumerate(chars)
}


def encode(text):
    unknown = [c for c in text if c not in char_to_id]

    if unknown:
        raise ValueError(
            f"Characters not in vocabulary: {unknown}"
        )

    return [char_to_id[c] for c in text]


def decode(ids):
    return "".join(id_to_char[i] for i in ids)


# Restore model configuration
config = checkpoint["config"]

model = GPTLanguageModel(
    vocab_size=config["vocab_size"],
    block_size=config["block_size"],
    n_embd=config["n_embd"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    dropout=config["dropout"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Trained model loaded successfully!")


# Generate text
prompt = "Artificial intelligence"

input_ids = torch.tensor(
    [encode(prompt)],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    input_ids,
    max_new_tokens=300
)

result = decode(generated[0].tolist())

print("\nGenerated text:\n")
print(result)
