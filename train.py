
import os
import torch
import torch.nn as nn
from tokenizers import Tokenizer

from model.gpt import AdvancedGPT


# 1. Configuration
config = {
    "vocab_size": None,
    "block_size": 64,
    "n_embd": 128,
    "n_head": 4,
    "n_layer": 4,
    "dropout": 0.1
}

batch_size = 4
grad_accum_steps = 4

max_iters = 300
eval_interval = 50
learning_rate = 3e-4
eval_iters = 20

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)


# 2. Load tokenizer
tokenizer = Tokenizer.from_file("tokenizer/tokenizer.json")

config["vocab_size"] = tokenizer.get_vocab_size()

print("Vocabulary size:", config["vocab_size"])


# 3. Load dataset
with open("dataset/corpus.txt", "r", encoding="utf-8") as f:
    text = f.read()

print("Dataset loaded successfully!")


# 4. Convert text into token IDs
encoded = tokenizer.encode(text).ids

data = torch.tensor(encoded, dtype=torch.long)

print("Total tokens:", len(data))


# 5. Split into training and validation data
split_index = int(0.9 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))


# 6. Create batch function
def get_batch(split):

    dataset = train_data if split == "train" else val_data

    ix = torch.randint(
        len(dataset) - config["block_size"] - 1,
        (batch_size,)
    )

    x = torch.stack([
        dataset[i:i + config["block_size"]]
        for i in ix
    ])

    y = torch.stack([
        dataset[i + 1:i + config["block_size"] + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


# 7. Initialize model
model = AdvancedGPT(
    vocab_size=config["vocab_size"],
    block_size=config["block_size"],
    n_embd=config["n_embd"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    dropout=config["dropout"]
).to(device)

print("GPT model initialized!")

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)


# 8. Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# 9. Estimate training and validation loss
@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            x, y = get_batch(split)

            logits, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# 10. Training loop
for iteration in range(max_iters):

    # Evaluate model
    if iteration % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Iteration {iteration}: "
            f"Train Loss {losses['train']:.4f}, "
            f"Val Loss {losses['val']:.4f}"
        )

    optimizer.zero_grad(set_to_none=True)

    # Gradient accumulation
    for micro_step in range(grad_accum_steps):

        x, y = get_batch("train")

        logits, loss = model(x, y)

        loss = loss / grad_accum_steps

        loss.backward()

    # Update model weights
    optimizer.step()


# 11. Save trained model
os.makedirs("checkpoints", exist_ok=True)

checkpoint = {
    "model_state": model.state_dict(),
    "config": config
}

torch.save(
    checkpoint,
    "checkpoints/advanced_gpt.pth"
)

print("\nTraining completed successfully!")
print("Model saved at checkpoints/advanced_gpt.pth")
