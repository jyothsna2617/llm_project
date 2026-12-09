
import os

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

os.makedirs("tokenizer", exist_ok=True)

tokenizer = Tokenizer(
    BPE(unk_token="[UNK]")
)

tokenizer.pre_tokenizer = ByteLevel()
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size=8000,
    min_frequency=2,
    initial_alphabet=ByteLevel.alphabet(),
    special_tokens=[
        "[PAD]",
        "[UNK]",
        "[BOS]",
        "[EOS]"
    ]
)

tokenizer.train(
    ["dataset/corpus.txt"],
    trainer
)

tokenizer.save("tokenizer/tokenizer.json")

test_text = "Artificial intelligence is changing the world."

encoded = tokenizer.encode(test_text)

print("Original:", test_text)
print("Tokens:", encoded.tokens)
print("IDs:", encoded.ids)
print("Decoded:", tokenizer.decode(encoded.ids))
print("Vocabulary:", tokenizer.get_vocab_size())