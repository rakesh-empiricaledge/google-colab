
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Prevent attention from seeing future characters
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        # Calculate attention scores
        weights = q @ k.transpose(-2, -1)

        weights = weights * (k.shape[-1] ** -0.5)

        # Apply causal mask
        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        v = self.value(x)

        return weights @ v


class MultiHeadAttention(nn.Module):

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()

        head_size = n_embd // n_head

        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout)
            for _ in range(n_head)
        ])

        self.projection = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        output = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        output = self.projection(output)

        return self.dropout(output)


class FeedForward(nn.Module):

    def __init__(self, n_embd, dropout):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()

        self.attention = MultiHeadAttention(
            n_embd, n_head, block_size, dropout
        )

        self.feed_forward = FeedForward(n_embd, dropout)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        # Residual connection
        x = x + self.attention(self.ln1(x))

        # Feed-forward with residual connection
        x = x + self.feed_forward(self.ln2(x))

        return x


class GPTLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        block_size=64,
        n_embd=128,
        n_head=4,
        n_layer=4,
        dropout=0.1
    ):
        super().__init__()

        self.block_size = block_size

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size, n_embd
        )

        # Position embeddings
        self.position_embedding = nn.Embedding(
            block_size, n_embd
        )

        # Transformer layers
        self.blocks = nn.Sequential(*[
            TransformerBlock(
                n_embd, n_head, block_size, dropout
            )
            for _ in range(n_layer)
        ])

        self.final_norm = nn.LayerNorm(n_embd)

        # Predict next character
        self.language_head = nn.Linear(n_embd, vocab_size)

    def forward(self, index, targets=None):

        B, T = index.shape

        token_embeddings = self.token_embedding(index)

        positions = torch.arange(
            T, device=index.device
        )

        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.language_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.reshape(B * T, C)
            targets = targets.reshape(B * T)

            loss = F.cross_entropy(logits, targets)

            logits = logits.reshape(B, T, C)

        return logits, loss

    @torch.no_grad()
    def generate(self, index, max_new_tokens):

        for _ in range(max_new_tokens):

            # Keep only the most recent context
            index_conditioned = index[:, -self.block_size:]

            logits, _ = self(index_conditioned)

            # Last position predicts next character
            logits = logits[:, -1, :]

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            index = torch.cat(
                (index, next_token),
                dim=1
            )

        return index
