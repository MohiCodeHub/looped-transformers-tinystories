# Per-run parameter counts and, for every validation point, tokens processed and compute.
#   N  = non-embedding parameters (Kaplan et al. exclude token + position embeddings)
#   D  = tokens processed = steps x batch tokens (64 x 512)
#   C  = 6 N D  FLOPs  (Kaplan's C ~ 6NBS; B x S = D), also in PF-days (1 PF-day = 8.64e19 FLOPs)
import csv, os

RUNS = {"s7": (256, 8), "s16": (384, 8), "s28": (512, 8), "s40": (512, 12)}  # (d_model, n_layer)
VOCAB, CTX, TOKENS_PER_STEP = 4096, 512, 64 * 512
PF_DAY = 8.64e19
HERE = os.path.dirname(os.path.abspath(__file__))

def params(d, L):
    per_layer = 12 * d * d + 13 * d          # qkv + proj + MLP weights/biases + 2 LayerNorms
    non_emb = L * per_layer + 2 * d          # + final LayerNorm
    emb = VOCAB * d + CTX * d                # token (tied with output) + position embeddings
    return non_emb, non_emb + emb

def load(run):
    rows = {}
    for r in csv.DictReader(open(os.path.join(HERE, "..", "results", "runs", run, "log.csv"))):
        rows[int(r["iter"])] = float(r["val_loss"])   # dedupe: resumed runs may repeat an iter
    d, L = RUNS[run]
    N, total = params(d, L)
    out = []
    for step in sorted(rows):
        D = step * TOKENS_PER_STEP
        out.append({"step": step, "D": D, "C": 6 * N * D, "val": rows[step]})
    return N, total, out

if __name__ == "__main__":
    for run in RUNS:
        N, total, pts = load(run)
        last = pts[-1]
        print(f"{run}: total {total/1e6:.2f}M | non-emb N {N/1e6:.2f}M ({N/total:.0%}) | "
              f"final val {last['val']:.4f} | D {last['D']/1e9:.2f}B tok | C {last['C']:.2e} FLOPs = {last['C']/PF_DAY:.2e} PF-days")
