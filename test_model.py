
import torch

from model import AdvancedGPT

model = AdvancedGPT(
    vocab_size=8000,
    block_size=128,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.1
)

# Fake token IDs for architecture testing
x = torch.randint(0, 8000, (2, 32))
y = torch.randint(0, 8000, (2, 32))

logits, loss = model(x, y)

print("Input shape:", x.shape)
print("Output shape:", logits.shape)
print("Training loss:", loss.item())

loss.backward()

print("Backward propagation successful!")