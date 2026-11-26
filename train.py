import math
import os
import time
import numpy as np
import torch
from model import GPT, GPTConfig

# --- config ---------------------------------------------------------------
# Model size and output folder can be overridden with environment variables,
# e.g.  D_MODEL=512 N_LAYER=12 N_HEAD=8 LR=5e-4 OUT_DIR=runs/s40 python train.py
DATA_DIR = "data"
OUT_DIR = os.environ.get("OUT_DIR", ".")       # where checkpoints and log.csv go
D_MODEL = int(os.environ.get("D_MODEL", 256))
N_LAYER = int(os.environ.get("N_LAYER", 8))
N_HEAD = int(os.environ.get("N_HEAD", 8))
N_LOOP = int(os.environ.get("N_LOOP", 1))   # looped transformer: passes through the block stack
BLOCK_SIZE = 512
BATCH_SIZE = 64
GRAD_ACCUM = 1          # out of memory? use BATCH_SIZE=32, GRAD_ACCUM=2 (same effective batch)
MAX_ITERS = int(os.environ.get("MAX_ITERS", 40_000))  # 40k steps x 32k tokens ~ 1.3B tokens
SNAPSHOT_INTERVAL = int(os.environ.get("SNAPSHOT_INTERVAL", 10_000))  # save ckpt_step{N}.pt every N steps
WARMUP_ITERS = int(os.environ.get("WARMUP_ITERS", 200))
LR = float(os.environ.get("LR", 1e-3))   # bigger models usually need a smaller peak LR
MIN_LR = float(os.environ.get("MIN_LR", LR / 10))
# Continued pretraining / loop conversion: start from an existing checkpoint's weights
# (fresh optimizer state). Looping adds no parameters, so a 1-loop checkpoint loads into
# an n-loop model unchanged.
INIT_CKPT = os.environ.get("INIT_CKPT", "")
OUT_PATH = os.path.join(OUT_DIR, "ckpt.pt")
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
EVAL_INTERVAL = int(os.environ.get("EVAL_INTERVAL", 500))
EVAL_ITERS = 50
COMPILE = True          # set False if torch.compile errors (common on Windows)
device = "cuda"

torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# --- Stage 2: data loader ---------------------------------------------------
def get_batch(split):
    data = np.memmap(f"{DATA_DIR}/{split}.bin", dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - BLOCK_SIZE - 1, (BATCH_SIZE,))
    x = torch.stack([torch.from_numpy(data[i : i + BLOCK_SIZE].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + BLOCK_SIZE].astype(np.int64)) for i in ix])
    x = x.pin_memory().to(device, non_blocking=True)
    y = y.pin_memory().to(device, non_blocking=True)
    return x, y

# --- learning-rate schedule: linear warmup, then cosine decay ---------------
def get_lr(it):
    if it < WARMUP_ITERS:
        return LR * (it + 1) / WARMUP_ITERS
    progress = (it - WARMUP_ITERS) / (MAX_ITERS - WARMUP_ITERS)   # 0 -> 1
    return MIN_LR + 0.5 * (1 + math.cos(math.pi * progress)) * (LR - MIN_LR)

# --- average loss over several batches, no weight updates -------------------
@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ["train", "validation"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = get_batch(split)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

RESUME_INTERVAL = 2_000   # save model + optimizer state this often, to survive Pod stops

TOKENS_PER_STEP = BATCH_SIZE * GRAD_ACCUM * BLOCK_SIZE

def flops_per_token(cfg):
    """Training FLOPs per token (forward + backward = 3x forward), two estimates:
    6N   : Kaplan's C = 6ND with N = non-embedding params; a k-loop model applies them k times.
    attn : 6N plus the attention-score term Kaplan drops (6 * n_layer * n_ctx * d_model per token)."""
    loops = cfg.get("n_loop", 1)
    d, L = cfg["d_model"], cfg["n_layer"]
    n_nonemb = L * (12 * d * d + 13 * d) + 2 * d
    six_n = 6 * n_nonemb * loops
    return six_n, six_n + 6 * L * loops * BLOCK_SIZE * d

def safe_save(obj, path):
    # Write to a temp file, then rename: a Pod stopping mid-save can't leave a corrupt file.
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = GPTConfig(block_size=BLOCK_SIZE, d_model=D_MODEL, n_layer=N_LAYER, n_head=N_HEAD, n_loop=N_LOOP)
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: d_model={D_MODEL} n_layer={N_LAYER} n_head={N_HEAD} n_loop={N_LOOP} | {n_params / 1e6:.2f}M params | lr {LR}")
    # Compute already spent on the starting weights (0 for a from-scratch run).
    prior_tokens, prior_6n, prior_attn = 0, 0.0, 0.0
    if INIT_CKPT:
        init = torch.load(INIT_CKPT, map_location=device)
        model.load_state_dict(init["model"])       # strict: same parameter names and shapes
        prior_tokens = init["iter"] * TOKENS_PER_STEP
        f6, fa = flops_per_token(init["cfg"])
        prior_6n, prior_attn = f6 * prior_tokens, fa * prior_tokens
        print(f"init from {INIT_CKPT} (iter {init['iter']}, n_loop {init['cfg'].get('n_loop', 1)}) "
              f"-> converting to n_loop={N_LOOP}; prior {prior_tokens / 1e9:.3f}B tokens, {prior_6n:.3e} FLOPs (6N)")
    f6_tok, fa_tok = flops_per_token(cfg.__dict__)
    raw_model = model                       # un-compiled handle, for saving clean weights
    if COMPILE:
        model = torch.compile(model)

    # Weight decay on matrices only, not on biases / LayerNorm parameters.
    decay = [p for p in raw_model.parameters() if p.dim() >= 2]
    no_decay = [p for p in raw_model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.95), fused=True)

    # Resume: if the Pod stopped mid-run, pick up from the last resume point
    # (model + optimizer state + step), instead of starting over.
    resume_path = os.path.join(OUT_DIR, "resume.pt")
    start_it, best_val, elapsed = 0, float("inf"), 0.0
    if os.path.exists(resume_path):
        state = torch.load(resume_path, map_location=device)
        raw_model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_it, best_val = state["iter"], state["best_val"]
        elapsed = state.get("elapsed", 0.0)
        print(f"resuming from iter {start_it}")
    log_path = os.path.join(OUT_DIR, "log.csv")
    log = open(log_path, "a" if start_it > 0 else "w")
    if start_it == 0:
        # tokens/flops_* = this run only; cum_* = including the starting checkpoint's training.
        log.write("iter,train_loss,val_loss,lr,tokens,flops_6n,flops_attn,"
                  "cum_tokens,cum_flops_6n,cum_flops_attn,wall_s\n")
    t0 = time.time()
    t_start = time.time() - elapsed            # wall clock keeps counting across resumes

    for it in range(start_it, MAX_ITERS + 1):     # last pass only evaluates the final weights
        lr = get_lr(it)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Periodically: measure validation loss, log it, save if best so far.
        if it % EVAL_INTERVAL == 0 or it == MAX_ITERS:
            losses = estimate_loss(model)
            print(f"[eval] iter {it} | train {losses['train']:.3f} | val {losses['validation']:.3f}")
            tok = it * TOKENS_PER_STEP             # tokens consumed before this eval
            log.write(f"{it},{losses['train']:.4f},{losses['validation']:.4f},{lr:.3e},{tok},"
                      f"{f6_tok * tok:.4e},{fa_tok * tok:.4e},{prior_tokens + tok},"
                      f"{prior_6n + f6_tok * tok:.4e},{prior_attn + fa_tok * tok:.4e},"
                      f"{time.time() - t_start:.0f}\n")
            log.flush()
            if losses["validation"] < best_val:
                best_val = losses["validation"]
                safe_save({"model": raw_model.state_dict(), "cfg": cfg.__dict__,
                           "iter": it, "val_loss": best_val}, OUT_PATH)

        if it == MAX_ITERS:
            break

        # The core loop: batch -> forward -> loss -> backward -> update.
        for _ in range(GRAD_ACCUM):
            x, y = get_batch("train")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / GRAD_ACCUM).backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), GRAD_CLIP)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Snapshot: the model after (it + 1) updates, regardless of validation loss.
        if (it + 1) % SNAPSHOT_INTERVAL == 0 or it + 1 == MAX_ITERS:
            safe_save({"model": raw_model.state_dict(), "cfg": cfg.__dict__,
                       "iter": it + 1, "val_loss": best_val}, os.path.join(OUT_DIR, f"ckpt_step{it + 1}.pt"))

        # Resume point every RESUME_INTERVAL steps.
        if (it + 1) % RESUME_INTERVAL == 0:
            safe_save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                       "iter": it + 1, "best_val": best_val,
                       "elapsed": time.time() - t_start}, resume_path)

        if it % 100 == 0 and it > 0:
            dt = time.time() - t0
            t0 = time.time()
            tok_s = 100 * BATCH_SIZE * GRAD_ACCUM * BLOCK_SIZE / dt
            print(f"iter {it} | loss {loss.item():.3f} | lr {lr:.2e} | {tok_s / 1e3:.0f}k tok/s", flush=True)

    log.close()
    open(os.path.join(OUT_DIR, "DONE"), "w").close()   # marker: this run is complete

if __name__ == "__main__":
    main()
