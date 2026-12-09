
import torch
from tokenizers import Tokenizer
from model.gpt import AdvancedGPT


# 1. Select device
device = "cuda" if torch.cuda.is_available() else "cpu"


# 2. Load tokenizer
tokenizer = Tokenizer.from_file(
    "tokenizer/tokenizer.json"
)


# 3. Load trained checkpoint
checkpoint = torch.load(
    "checkpoints/advanced_gpt.pth",
    map_location=device,
    weights_only=True
)

config = checkpoint["config"]


# 4. Initialize GPT model
model = AdvancedGPT(
    vocab_size=config["vocab_size"],
    block_size=config["block_size"],
    n_embd=config["n_embd"],
    n_head=config["n_head"],
    n_layer=config["n_layer"],
    dropout=config["dropout"]
).to(device)


# 5. Load trained weights
model.load_state_dict(checkpoint["model_state"])

model.eval()

print("GPT model loaded successfully!")


# 6. Text generation function
@torch.no_grad()
def generate_text(prompt, max_new_tokens=50):

    # Convert prompt into token IDs
    encoded = tokenizer.encode(prompt).ids

    if not encoded:
        raise ValueError("Please enter a valid prompt.")

    input_ids = torch.tensor(
        [encoded],
        dtype=torch.long,
        device=device
    )

    # Generate next tokens
    for _ in range(max_new_tokens):

        # Keep only the latest context
        context = input_ids[:, -config["block_size"]:]

        logits, loss = model(context)

        # Get next token probabilities
        logits = logits[:, -1, :]

        probabilities = torch.softmax(logits, dim=-1)

        # Sample next token
        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        input_ids = torch.cat(
            (input_ids, next_token),
            dim=1
        )

    # Decode generated tokens
    output = tokenizer.decode(
        input_ids[0].tolist()
    )

    return output


# 7. Test GPT model
print("\n===== GPT TEXT GENERATOR =====")

prompt = input("Enter your prompt: ")

output = generate_text(
    prompt,
    max_new_tokens=50
)

print("\nGenerated Text:")
print(output)
