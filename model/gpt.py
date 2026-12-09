
import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Causal Self-Attention
class CausalSelfAttention(nn.Module):

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()

        assert n_embd % n_head == 0

        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.query = nn.Linear(n_embd, n_embd)
        self.key = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)

        self.proj = nn.Linear(n_embd, n_embd)

        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        attention = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        attention = attention.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)

        output = attention @ v

        output = output.transpose(1, 2).contiguous().view(B, T, C)

        return self.dropout(self.proj(output))


# 2. Feed Forward Network
class FeedForward(nn.Module):

    def __init__(self, n_embd, dropout):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.network(x)


# 3. Transformer Block
class TransformerBlock(nn.Module):

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)
        self.attention = CausalSelfAttention(
            n_embd, n_head, block_size, dropout
        )

        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, dropout)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))

        return x


# 4. Advanced GPT Model
class AdvancedGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        block_size,
        n_embd,
        n_head,
        n_layer,
        dropout
    ):

        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, n_embd)

        self.position_embedding = nn.Embedding(block_size, n_embd)

        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[
            TransformerBlock(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer)
        ])

        self.final_ln = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, x, targets=None):

        B, T = x.shape

        if T > self.block_size:
            raise ValueError("Input exceeds block_size")

        positions = torch.arange(T, device=x.device)

        token_emb = self.token_embedding(x)
        position_emb = self.position_embedding(positions)

        x = self.dropout(token_emb + position_emb)

        x = self.blocks(x)

        x = self.final_ln(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss
