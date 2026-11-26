import os
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

VOCAB_SIZE = 4096
SPECIAL_TOKENS = ["<|endoftext|>", "<|user|>", "<|assistant|>"]
OUT_DIR = "data"
os.makedirs(OUT_DIR, exist_ok=True)

ds = load_dataset("roneneldan/TinyStories")  # splits: "train" (~2.1M stories), "validation"

# --- 1. Train the BPE tokenizer -------------------------------------------
# Reuse an existing tokenizer if one is present (keeps token IDs identical across
# Pods, so old checkpoints stay compatible); otherwise train a new one.
if os.path.exists(f"{OUT_DIR}/tokenizer.json"):
    tok = Tokenizer.from_file(f"{OUT_DIR}/tokenizer.json")
    print("using existing data/tokenizer.json")
else:
    # Byte-level: the base alphabet is the 256 byte values, so any string is encodable.
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # splits on spaces/punct first; merges never cross words
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,  # get IDs 0, 1, 2
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # 200k stories is plenty to learn merge statistics for such a narrow corpus.
    N_TRAIN_TOK = 200_000
    def batches(n, bs=1000):
        subset = ds["train"].select(range(n))
        for i in range(0, n, bs):
            yield subset[i : i + bs]["text"]

    tok.train_from_iterator(batches(N_TRAIN_TOK), trainer=trainer, length=N_TRAIN_TOK)
    tok.save(f"{OUT_DIR}/tokenizer.json")

# --- 2. Sanity checks ------------------------------------------------------
sample = "Once upon a time, there was a little dog named Max who loved the park."
enc = tok.encode(sample)
print(enc.tokens)                       # inspect the splits
print(f"{len(sample)} chars -> {len(enc.ids)} tokens")
assert tok.decode(enc.ids) == sample    # encoding must be lossless

# --- 3. Encode the full dataset into flat uint16 files ---------------------
eot = tok.token_to_id("<|endoftext|>")

def encode_split(split):
    path = f"{OUT_DIR}/{split}.bin"
    total = 0
    with open(path, "wb") as f:
        for batch in ds[split].iter(batch_size=10_000):
            ids = []
            for e in tok.encode_batch(batch["text"]):   # Rust, multithreaded
                ids.extend(e.ids)
                ids.append(eot)                          # story boundary
            np.array(ids, dtype=np.uint16).tofile(f)
            total += len(ids)
    print(f"{split}: {total:,} tokens -> {path}")

encode_split("train")
encode_split("validation")
open(f"{OUT_DIR}/PREPARED", "w").close()   # marker: data is complete (a half-written train.bin has no marker)
