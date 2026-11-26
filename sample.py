# Stage 5 preview: generate a story from the trained checkpoint.
# Usage: python sample.py "Once upon a time, there was a little cat"
# Pick a checkpoint: CKPT=ckpt_10k.pt python sample.py "..."
import os
import sys
import torch
from tokenizers import Tokenizer
from model import GPT, GPTConfig

device = "cuda" if torch.cuda.is_available() else "cpu"
TEMPERATURE = 0.8   # <1 = safer, more predictable text; >1 = more random
TOP_K = 50          # only sample from the 50 most likely next tokens
MAX_NEW = 400       # stop after this many new tokens (or at <|endoftext|>)

ckpt = torch.load(os.environ.get("CKPT", "ckpt.pt"), map_location=device)
cfg = GPTConfig(**ckpt["cfg"])
model = GPT(cfg).to(device).eval()
model.load_state_dict(ckpt["model"])
print(f"loaded checkpoint from iter {ckpt['iter']} (val loss {ckpt['val_loss']:.3f})\n")

tok = Tokenizer.from_file("data/tokenizer.json")
eot = tok.token_to_id("<|endoftext|>")

prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon a time"
idx = torch.tensor([tok.encode(prompt).ids], device=device)

with torch.no_grad():
    for _ in range(MAX_NEW):
        logits, _ = model(idx[:, -cfg.block_size:])     # feed at most the last 512 tokens
        logits = logits[:, -1, :] / TEMPERATURE          # only the last position's guess matters
        top = torch.topk(logits, TOP_K).values
        logits[logits < top[:, [-1]]] = float("-inf")    # drop everything outside the top k
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)    # sample one token
        if nxt.item() == eot:
            break
        idx = torch.cat([idx, nxt], dim=1)               # append and repeat

print(tok.decode(idx[0].tolist()))
