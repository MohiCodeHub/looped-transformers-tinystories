# Experiment 2, part 1: generate stories for a blind creativity comparison.
# Three models (control, from-scratch 4 loops, converted 4 loops) continue the same 50 story
# openings, taken from validation stories, with identical sampling settings and seeds.
# Writes the stories with labels (for us) and a shuffled, unlabeled version (for the grader).
import json, os, random, re, sys
import numpy as np
import torch
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from model import GPT, GPTConfig

MODELS = {"cont_k1": "ckpt_step14830.pt", "scratch_k4": "ckpt_step54830.pt", "conv_k4": "ckpt_step14830.pt"}
N_PROMPTS, MAX_NEW, TEMP, TOP_K = 50, 300, 0.8, 50
OUT = os.path.join(ROOT, "results", "eval")
os.makedirs(OUT, exist_ok=True)
device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = Tokenizer.from_file(os.path.join(ROOT, "results", "data", "tokenizer.json"))
EOT = tok.token_to_id("<|endoftext|>")

# Openings: the first sentence of 50 evenly spaced validation stories (never trained on).
texts = pq.read_table(hf_hub_download("roneneldan/TinyStories",
        "data/validation-00000-of-00001-869c898b519ad725.parquet", repo_type="dataset")).column("text").to_pylist()
prompts = []
for i in np.linspace(0, len(texts) - 1, 400).astype(int):
    first = re.split(r"(?<=[.!?])\s", texts[i].strip(), maxsplit=1)[0]
    if 6 <= len(first.split()) <= 25 and first not in prompts:
        prompts.append(first)
    if len(prompts) == N_PROMPTS:
        break

@torch.no_grad()
def generate(model, prompt, seed):
    torch.manual_seed(seed)
    idx = torch.tensor([tok.encode(prompt).ids], device=device)
    for _ in range(MAX_NEW):
        logits, _ = model(idx[:, -512:])
        logits = logits[0, -1].float() / TEMP
        v, _ = torch.topk(logits, TOP_K)
        logits[logits < v[-1]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1).cpu(), 1).to(device)
        if nxt.item() == EOT:
            break
        idx = torch.cat([idx, nxt.view(1, 1)], dim=1)
    return tok.decode(idx[0].tolist())

stories = []
for name, ck_file in MODELS.items():
    ck = torch.load(os.path.join(ROOT, "results", "runs", name, ck_file), map_location="cpu")
    model = GPT(GPTConfig(**ck["cfg"])); model.load_state_dict(ck["model"]); model.to(device).eval()
    for p_i, prompt in enumerate(prompts):
        stories.append({"prompt_id": p_i, "model": name, "prompt": prompt,
                        "story": generate(model, prompt, seed=1000 + p_i)})
    print(f"generated {len(prompts)} stories from {name}")

with open(os.path.join(OUT, "creativity_stories.jsonl"), "w") as f:
    for s in stories:
        f.write(json.dumps(s) + "\n")

# Blind file: per prompt, the three stories in a random order labeled A/B/C; key kept separately.
rng = random.Random(7)
key, lines = {}, ["# Story set for grading\n"]
for p_i, prompt in enumerate(prompts):
    group = [s for s in stories if s["prompt_id"] == p_i]
    rng.shuffle(group)
    key[p_i] = {"ABC"[j]: s["model"] for j, s in enumerate(group)}
    lines.append(f"\n## Prompt {p_i}\nOpening: \"{prompt}\"\n")
    for j, s in enumerate(group):
        lines.append(f"\n### Story {p_i}{'ABC'[j]}\n{s['story'].strip()}\n")
open(os.path.join(OUT, "creativity_blind.md"), "w").write("".join(lines))
json.dump(key, open(os.path.join(OUT, "creativity_key.json"), "w"), indent=1)
print("saved creativity_stories.jsonl, creativity_blind.md, creativity_key.json")
