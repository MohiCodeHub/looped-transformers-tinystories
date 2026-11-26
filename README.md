# TinyStories from scratch

Small GPT language models (7.5M–40M parameters) pretrained from scratch on
[TinyStories](https://arxiv.org/abs/2305.07759), used to study scaling and looped transformers.
Everything here (tokenizer, model, training loop, analysis) is written from scratch in plain PyTorch.

**Weights:** every checkpoint is attached to the [v1.0 release](../../releases/tag/v1.0), one tar per run.

## Experiments

### 1. Dense scaling sweep
Four model sizes, identical data, batch (32,768 tokens) and 40k-step cosine schedule (1.31B tokens, 2.70 epochs).

| Run | d_model × layers | Params (non-embedding) | Final val loss |
|---|---|---|---|
| `s7`  | 256 × 8  | 7.5M (6.3M)   | 1.415 |
| `s16` | 384 × 8  | 15.9M (14.2M) | 1.300 |
| `s28` | 512 × 8  | 27.6M (25.2M) | 1.246 |
| `s40` | 512 × 12 | 40.2M (37.8M) | 1.214 |

Kaplan-style plots: [loss vs tokens](analysis/loss_vs_tokens.png), [loss vs compute](analysis/loss_vs_compute.png).

### 2. Looped transformers at constant parameters
The 7.5M model's 8 blocks are run k times with shared weights (`n_loop` in `model.py`): same parameters, k× compute per token.
All runs end at the same 1.80B tokens (3.70 epochs).

| Run | How | Final val loss |
|---|---|---|
| `cont_k1`    | s7 + 1 more epoch, no looping (control) | 1.387 |
| `conv_k2`    | s7 converted to 2 loops + 1 epoch        | 1.388 |
| `conv_k4`    | s7 converted to 4 loops + 1 epoch        | 1.390 |
| `scratch_k2` | 2 loops from random init                 | 1.385 |
| `scratch_k4` | 4 loops from random init                 | 1.372 |

Follow-ups: a per-loop logit-lens readout ([plot](analysis/loop_lens.png), `analysis/loop_lens.py`) and a
blind creativity comparison of 150 generated stories (`analysis/creativity_*.py`, data in `results/eval/`).

## Repository layout

| Path | Contents |
|---|---|
| `prepare.py` | Downloads TinyStories, trains the 4096-token byte-level BPE tokenizer, writes `data/*.bin` |
| `model.py` | The GPT (pre-LayerNorm, weight-tied, optional looping) |
| `train.py` | Pretraining loop: resumable, logs loss / tokens / FLOPs / wall-clock to `log.csv` |
| `sft.py`, `gen_eval.py`, `eval_prompts.json` | Instruction tuning on TinyStories-Instruct and eval generation (not yet run) |
| `pipeline.sh` | Dense sweep: data prep + the four sizes |
| `loops.sh`, `bench.sh` | Looped-transformer runs and the concurrency benchmark |
| `sample.py`, `plot_loss.py` | Generate a story from a checkpoint; plot training curves |
| `sync_from_pod.py` | Mirrors results from a RunPod Pod to a local machine |
| `analysis/` | Scaling plots, logit lens, creativity evaluation (scripts, figures, JSON) |
| `results/runs/<run>/log.csv` | Per-run training logs |
| `results/data/` | The tokenizer and the encoded validation set |
| `results/*.log` | Raw console logs from the Pod |

## Reproducing

```bash
pip install torch numpy datasets tokenizers matplotlib
python prepare.py                      # ~15 min; reuses data/tokenizer.json if present
OUT_DIR=runs/s7 python train.py        # 7.5M model, ~15 min on an RTX PRO 6000
bash loops.sh scratch_k2 conv_k2       # looped runs (conversion runs need runs/s7/ckpt_step40000.pt)
CKPT=runs/s7/ckpt.pt python sample.py "Once upon a time"
```

Model size and schedule are set with environment variables (`D_MODEL`, `N_LAYER`, `N_HEAD`, `N_LOOP`,
`LR`, `MAX_ITERS`, `INIT_CKPT`, ...). See the top of `train.py`.

To use released weights, untar a run into `results/runs/<run>/`. Each `.pt` file is a dict with
`model` (state dict), `cfg` (pass to `GPTConfig(**cfg)`), `iter` and `val_loss`.
