# Generate the eval stories for every checkpoint, then write blinded files for grading.
# Usage: python gen_eval.py
#   pretrained checkpoints continue the 10 story openings
#   instruct (SFT) checkpoints answer the 10 instructions
# Output: eval/stories.jsonl (everything, incl. which checkpoint)
#         eval/blind_pretrained.md, eval/blind_instruct.md (shuffled, checkpoint names hidden)
import glob
import json
import os
import random
import re
import torch
from model import GPT, GPTConfig
from tokenizers import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
TEMPERATURE, TOP_K, MAX_NEW = 0.8, 50, 400
OUT_DIR = "eval"

tok = Tokenizer.from_file("data/tokenizer.json")
EOT, USER, ASST = (tok.token_to_id(t) for t in ["<|endoftext|>", "<|user|>", "<|assistant|>"])
prompts = json.load(open("eval_prompts.json"))

def load(path):
    ckpt = torch.load(path, map_location=device)
    model = GPT(GPTConfig(**ckpt["cfg"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    return model

@torch.no_grad()
def generate(model, ids, seed):
    torch.manual_seed(seed)
    idx = torch.tensor([ids], device=device)
    start = idx.shape[1]
    for _ in range(MAX_NEW):
        logits, _ = model(idx[:, -model.cfg.block_size:])
        logits = logits[:, -1, :] / TEMPERATURE
        top = torch.topk(logits, TOP_K).values
        logits[logits < top[:, [-1]]] = float("-inf")
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
        if nxt.item() == EOT:
            break
        idx = torch.cat([idx, nxt], dim=1)
    return idx[0, start:].tolist()

def words_hit(story, words):
    return sum(bool(re.search(rf"\b{re.escape(w)}", story, re.IGNORECASE)) for w in words)

def checkpoints():
    specs = []
    for p in sorted(glob.glob("runs/s7/ckpt_step*0000.pt")):           # iteration curve
        specs.append(("pretrained", p))
    for run in ["s16", "s28", "s40"]:                                    # size curve
        p = f"runs/{run}/ckpt_step40000.pt"
        if os.path.exists(p):
            specs.append(("pretrained", p))
    for p in sorted(glob.glob("runs/*/sft.pt")):                         # instruct models
        specs.append(("instruct", p))
    return specs

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    records = []
    for mode, path in checkpoints():
        model = load(path)
        for item in prompts:
            if mode == "pretrained":
                prompt = item["opening"]
                ids = tok.encode(prompt).ids
                story = prompt + tok.decode(generate(model, ids, seed=item["id"]))
            else:
                prompt = item["instruction"]
                ids = [USER] + tok.encode(prompt).ids + [ASST]
                story = tok.decode(generate(model, ids, seed=item["id"])).strip()
            records.append({"mode": mode, "ckpt": path, "item": item["id"], "prompt": prompt,
                            "story": story, "words_hit": words_hit(story, item["words"])})
        print(f"done {path}", flush=True)

    random.seed(1234)
    for i, rid in enumerate(random.sample(range(len(records)), len(records))):
        records[rid]["blind_id"] = f"S{i + 1:03d}"
    with open(os.path.join(OUT_DIR, "stories.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    for mode in ["pretrained", "instruct"]:
        rs = sorted([r for r in records if r["mode"] == mode], key=lambda r: r["blind_id"])
        with open(os.path.join(OUT_DIR, f"blind_{mode}.md"), "w") as f:
            for r in rs:
                label = "Opening" if mode == "pretrained" else "Instruction"
                f.write(f"## {r['blind_id']}\n**{label}:** {r['prompt']}\n\n{r['story']}\n\n")
    print(f"wrote {len(records)} stories to {OUT_DIR}/")

if __name__ == "__main__":
    main()
