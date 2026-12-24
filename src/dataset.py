
import torch
from src.tokenizer import Tokenizer


def load_dataset(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    if not text:
        raise ValueError("Training dataset is empty.")

    tokenizer = Tokenizer(text)

    data = torch.tensor(
        tokenizer.encode(text),
        dtype=torch.long
    )

    split_index = int(0.9 * len(data))

    train_data = data[:split_index]
    val_data = data[split_index:]

    return text, tokenizer, train_data, val_data


def get_batch(dataset, batch_size, block_size, device):

    if len(dataset) <= block_size:
        raise ValueError("Dataset is too small for block_size.")

    indexes = torch.randint(
        len(dataset) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        dataset[i:i + block_size]
        for i in indexes
    ])

    y = torch.stack([
        dataset[i + 1:i + block_size + 1]
        for i in indexes
    ])

    return x.to(device), y.to(device)
