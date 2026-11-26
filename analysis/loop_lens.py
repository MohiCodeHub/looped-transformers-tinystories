# Experiment 1: what does each loop contribute?  ("logit lens" on a looped transformer)
#
# Normally the model reads out a prediction only once: after the last block of the last loop,
# via the final LayerNorm + unembedding. Here we apply that same readout after EVERY block of
# EVERY loop, while passing the untouched residual stream on to the next block. Averaged over
# 131k validation tokens, this shows how the prediction improves (or not) as depth increases.
#
# We also keep looping past the number of loops each model was trained with (up to 8), to see
# whether extra loops at test time help, do nothing, or break the model.
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from model import GPT, GPTConfig

RUNS = {  # name: final checkpoint (weights after the last update)
    "cont_k1":    "ckpt_step14830.pt",
    "conv_k2":    "ckpt_step14830.pt",
    "conv_k4":    "ckpt_step14830.pt",
    "scratch_k2": "ckpt_step54830.pt",
    "scratch_k4": "ckpt_step54830.pt",
}
MAX_LOOPS = 8
N_WINDOWS, T, BATCH = 256, 512, 8
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Fixed, evenly spaced validation windows: every model sees exactly the same tokens.
data = np.memmap(os.path.join(ROOT, "results", "data", "validation.bin"), dtype=np.uint16, mode="r")
starts = np.linspace(0, len(data) - T - 2, N_WINDOWS).astype(np.int64)
X = torch.from_numpy(np.stack([data[s:s + T] for s in starts]).astype(np.int64))
Y = torch.from_numpy(np.stack([data[s + 1:s + 1 + T] for s in starts]).astype(np.int64))

def load(run):
    ck = torch.load(os.path.join(ROOT, "results", "runs", run, RUNS[run]), map_location="cpu")
    model = GPT(GPTConfig(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["cfg"]["n_loop"] if "n_loop" in ck["cfg"] else 1

def readout(model, h):
    return F.log_softmax(model.lm_head(model.ln_f(h)).float(), dim=-1)    # (B, T, vocab)

@torch.no_grad()
def analyse(run):
    model, k = load(run)
    L = len(model.blocks)
    block_loss = np.zeros(MAX_LOOPS * L)          # summed loss after each block
    loop_kl = np.zeros(MAX_LOOPS)                 # KL(trained-final || loop i), summed
    loop_agree = np.zeros(MAX_LOOPS)              # top-1 agreement with trained-final
    loop_update = np.zeros(MAX_LOOPS)             # ||change in stream|| / ||stream|| per loop
    n_tok = 0
    for b in range(0, N_WINDOWS, BATCH):
        x, y = X[b:b + BATCH].to(device), Y[b:b + BATCH].to(device)
        h = model.tok_emb(x) + model.pos_emb(torch.arange(T, device=device))
        loop_ends = []
        for i in range(MAX_LOOPS):
            h_in = h
            for j, block in enumerate(model.blocks):
                h = block(h)
                lp = readout(model, h)
                block_loss[i * L + j] += F.nll_loss(lp.view(-1, lp.size(-1)), y.view(-1), reduction="sum").item()
                if j == L - 1:
                    loop_ends.append(lp)
            loop_update[i] += ((h - h_in).norm(dim=-1) / h_in.norm(dim=-1)).sum().item()
        final = loop_ends[k - 1]                  # what the model actually outputs
        for i, lp in enumerate(loop_ends):
            loop_kl[i] += (final.exp() * (final - lp)).sum(-1).sum().item()
            loop_agree[i] += (lp.argmax(-1) == final.argmax(-1)).sum().item()
        n_tok += y.numel()
    per_block = (block_loss / n_tok).tolist()
    return {
        "trained_loops": k, "n_layer": L, "tokens": n_tok,
        "block_loss": per_block,
        "loop_loss": per_block[L - 1::L],
        "loop_kl_to_final": (loop_kl / n_tok).tolist(),
        "loop_top1_agree": (loop_agree / n_tok).tolist(),
        "loop_update_ratio": (loop_update / n_tok).tolist(),
    }

if __name__ == "__main__":
    out = {}
    for run in RUNS:
        out[run] = r = analyse(run)
        print(f"{run} (trained {r['trained_loops']} loops)")
        for i in range(MAX_LOOPS):
            tag = " <- trained output" if i + 1 == r["trained_loops"] else ""
            print(f"  loop {i + 1}: loss {r['loop_loss'][i]:.3f} | KL to final {r['loop_kl_to_final'][i]:.3f} | "
                  f"top-1 agrees {100 * r['loop_top1_agree'][i]:.1f}% | update {r['loop_update_ratio'][i]:.2f}{tag}")
    json.dump(out, open(os.path.join(HERE, "loop_lens.json"), "w"), indent=1)
    print("saved loop_lens.json")
