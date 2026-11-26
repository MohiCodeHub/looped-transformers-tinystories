# Stage 6: supervised fine-tuning (SFT) on TinyStories-Instruct.
# Usage: RUN=runs/s7 python sft.py      (fine-tunes runs/s7/ckpt_step40000.pt -> runs/s7/sft.pt)
#
# Same model, same loss, same loop as pretraining. Differences:
#   - start from the pretrained checkpoint, not random weights
#   - one example = one conversation: <|user|> request <|assistant|> story <|endoftext|>
#   - only the story tokens count towards the loss (prompt targets are set to -100)
#   - lower learning rate, far fewer steps
import math
import os
import random
import time
import numpy as np
import torch
from model import GPT, GPTConfig
from tokenizers import Tokenizer

RUN = os.environ.get("RUN", "runs/s7")
BASE_CKPT = os.environ.get("BASE_CKPT", os.path.join(RUN, "ckpt_step40000.pt"))
OUT_PATH = os.path.join(RUN, "sft.pt")
DATA_DIR = "data"
SEQ_LEN = 512
BATCH_SIZE = 64
MAX_ITERS = int(os.environ.get("SFT_ITERS", 2000))
WARMUP_ITERS = 100
LR, MIN_LR = 1e-4, 1e-5
EVAL_INTERVAL, EVAL_ITERS = 250, 20
N_EXAMPLES = 150_000     # instruct examples to prepare (2000 steps x 64 = 128k used)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# 1. Turn a TinyStories-Instruct entry into a natural-language request.
# ---------------------------------------------------------------------------
FEATURE_PHRASES = {
    "Dialogue": "includes dialogue",
    "BadEnding": "has a bad ending",
    "MoralValue": "teaches a lesson",
    "Twist": "has a plot twist",
    "Foreshadowing": "uses foreshadowing",
    "Conflict": "has a conflict",
}

def quote_list(items):
    items = [f'"{w}"' for w in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]

def make_prompt(fields):
    """fields: dict with optional keys Features, Words, Summary, Random sentence."""
    parts = ["Write a short story"]
    feats = [FEATURE_PHRASES[f.strip()] for f in fields.get("Features", "").split(",")
             if f.strip() in FEATURE_PHRASES]
    words = [w.strip() for w in fields.get("Words", "").split(",") if w.strip()]
    clauses = []
    if words:
        clauses.append(f"uses the words {quote_list(words)}")
    clauses += feats
    if clauses:
        parts.append(" that " + (clauses[0] if len(clauses) == 1
                                 else ", ".join(clauses[:-1]) + " and " + clauses[-1]))
    prompt = "".join(parts) + "."
    if fields.get("Summary"):
        prompt += f" It should be about this: {fields['Summary']}"
    if fields.get("Random sentence"):
        prompt += f' Include the sentence: "{fields["Random sentence"]}"'
    return prompt

def iter_instruct_examples(split):
    """TinyStories-Instruct is stored one line per row; entries end with <|endoftext|>."""
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStoriesInstruct", split=split, streaming=True)
    fields, story_lines, in_story = {}, [], False
    for row in ds:
        line = row["text"]
        if line.strip() == "<|endoftext|>":
            story = "\n".join(story_lines).strip()
            if story and fields:
                yield fields, story
            fields, story_lines, in_story = {}, [], False
        elif in_story:
            story_lines.append(line)
        elif line.startswith("Story:"):
            in_story = True
            rest = line[len("Story:"):].strip()
            if rest:
                story_lines.append(rest)
        elif ":" in line:
            key, val = line.split(":", 1)
            fields[key.strip()] = val.strip()

# ---------------------------------------------------------------------------
# 2. Tokenize into fixed-length rows + the index where the answer starts.
# ---------------------------------------------------------------------------
def build_cache(tok, split, n, path):
    user_id = tok.token_to_id("<|user|>")
    asst_id = tok.token_to_id("<|assistant|>")
    eot_id = tok.token_to_id("<|endoftext|>")
    rows, starts, lengths = [], [], []
    for fields, story in iter_instruct_examples(split):
        prompt_ids = [user_id] + tok.encode(make_prompt(fields)).ids + [asst_id]
        ids = prompt_ids + tok.encode(story).ids + [eot_id]
        if len(ids) > SEQ_LEN + 1:          # skip the rare overlong example
            continue
        row = np.zeros(SEQ_LEN + 1, dtype=np.uint16)
        row[: len(ids)] = ids
        rows.append(row)
        starts.append(len(prompt_ids))      # first answer token
        lengths.append(len(ids))
        if len(rows) >= n:
            break
    tmp = path + ".tmp.npz"   # write then rename, so an interrupted write never looks complete
    np.savez(tmp, rows=np.stack(rows), starts=np.array(starts), lengths=np.array(lengths))
    os.replace(tmp, path)
    print(f"cached {len(rows):,} {split} examples -> {path}")

def load_cache(tok, split, n):
    path = os.path.join(DATA_DIR, f"sft_{split}.npz")
    if not os.path.exists(path):
        build_cache(tok, split, n, path)
    d = np.load(path)
    return d["rows"], d["starts"], d["lengths"]

def get_batch(rows, starts, lengths):
    ix = np.random.randint(0, len(rows), BATCH_SIZE)
    seq = torch.from_numpy(rows[ix].astype(np.int64))      # (B, 513)
    x, y = seq[:, :-1].clone(), seq[:, 1:].clone()           # usual shift by one
    pos = torch.arange(SEQ_LEN).unsqueeze(0)                 # target y[:, j] is token j+1
    start = torch.from_numpy(starts[ix]).unsqueeze(1)
    length = torch.from_numpy(lengths[ix]).unsqueeze(1)
    # Only targets inside the answer count: token index j+1 in [start, length).
    keep = (pos + 1 >= start) & (pos + 1 < length)
    y[~keep] = -100                                          # cross_entropy ignores -100
    return x.to(device), y.to(device)

# ---------------------------------------------------------------------------
# 3. Fine-tune.
# ---------------------------------------------------------------------------
def get_lr(it):
    if it < WARMUP_ITERS:
        return LR * (it + 1) / WARMUP_ITERS
    progress = (it - WARMUP_ITERS) / max(1, MAX_ITERS - WARMUP_ITERS)
    return MIN_LR + 0.5 * (1 + math.cos(math.pi * progress)) * (LR - MIN_LR)

@torch.no_grad()
def eval_loss(model, data):
    model.eval()
    losses = []
    for _ in range(EVAL_ITERS):
        x, y = get_batch(*data)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)

def main():
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    tok = Tokenizer.from_file(os.path.join(DATA_DIR, "tokenizer.json"))
    train_data = load_cache(tok, "train", N_EXAMPLES)
    val_data = load_cache(tok, "validation", 5_000)

    ckpt = torch.load(BASE_CKPT, map_location=device)
    cfg = GPTConfig(**ckpt["cfg"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"fine-tuning {BASE_CKPT} ({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.0)
    log = open(os.path.join(RUN, "sft_log.csv"), "w")
    log.write("iter,val_loss\n")
    t0 = time.time()
    for it in range(MAX_ITERS + 1):
        if it % EVAL_INTERVAL == 0:
            v = eval_loss(model, val_data)
            print(f"[sft eval] iter {it} | val (answer tokens only) {v:.3f}", flush=True)
            log.write(f"{it},{v:.4f}\n"); log.flush()
        if it == MAX_ITERS:
            break
        for g in optimizer.param_groups:
            g["lr"] = get_lr(it)
        x, y = get_batch(*train_data)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "iter": MAX_ITERS,
                "val_loss": v, "base": BASE_CKPT}, OUT_PATH + ".tmp")
    os.replace(OUT_PATH + ".tmp", OUT_PATH)
    print(f"saved {OUT_PATH} in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
