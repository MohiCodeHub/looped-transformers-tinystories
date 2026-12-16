# Looped Transformers on TinyStories

An experiment comparing 7.5M-parameter looped transformers trained from scratch or converted from a pretrained dense model, with dense baselines on [TinyStories](https://arxiv.org/abs/2305.07759). The focus is validation loss per unit of training compute and how predictions change across repeated applications of the same transformer blocks.

**Article:** [Looped Transformers are NOT all you need](https://mohammedtalab.com/writing/looped-transformers-are-not-all-you-need), including interactive plots derived from this repository's training logs and logit-lens readouts.

**Checkpoints:** [v1.0 release](../../releases/tag/v1.0), one archive per run. The model, training loop and analysis are implemented in PyTorch; data preparation trains a byte-level BPE tokenizer using Hugging Face Tokenizers.

## Experiment

The looped model applies the same eight transformer blocks two or four times, sharing weights across loops. It keeps 7.5M unique parameters while increasing computation per token. A continued-training dense model controls for the effect of additional training.

| Run | Training approach | Final validation loss |
|---|---|---|
| `cont_k1` | Dense `s7` + one epoch, without loops (control) | 1.387 |
| `conv_k2` | Pretrained `s7` converted to two loops + one epoch | 1.388 |
| `conv_k4` | Pretrained `s7` converted to four loops + one epoch | 1.390 |
| `scratch_k2` | Two loops trained from random initialization | 1.385 |
| `scratch_k4` | Four loops trained from random initialization | 1.372 |

All five runs finish at approximately 1.80B cumulative training tokens (3.70 epochs), including the original dense pretraining for continued and converted models. Loss is measured in nats/token. The shared batch is 64 sequences of 512 tokens, or 32,768 tokens per step. See `loops.sh` for learning rates, warmup and schedules.

In these runs, training with loops from scratch slightly improves final validation loss over the continued dense control, but does not improve validation loss per unit of training compute over the dense baselines. These are small-model experiments on one dataset, not a general conclusion about looped transformers or reasoning performance.

## Dense comparison baselines

The dense runs provide the starting weights and the compute-efficiency comparison for the looped experiment. Each was trained for 40,000 steps (approximately 1.31B tokens, 2.70 epochs).

| Run | Width × layers | Total params (non-embedding) | Final validation loss |
|---|---|---|---|
| `s7` | 256 × 8 | 7.5M (6.3M) | 1.415 |
| `s16` | 384 × 8 | 15.9M (14.2M) | 1.300 |
| `s28` | 512 × 8 | 27.6M (25.2M) | 1.246 |
| `s40` | 512 × 12 | 40.2M (37.8M) | 1.214 |

The article plots `s7`, `s16` and `s40`; `s28` remains available in the raw results. Baseline [token](analysis/loss_vs_tokens.png) and [compute](analysis/loss_vs_compute.png) curves are retained as supporting data.

## Logit lens

[Logit-lens readouts](analysis/loop_lens.json) apply the model's final LayerNorm and unembedding after every block, averaged over 131,072 validation tokens. The analysis evaluates up to eight loops, including loops beyond each model's trained depth. The [figure](analysis/loop_lens.png) and the article distinguish the trained computation from this extrapolation.

## Data and compute accounting

- Training logs: `results/runs/<run>/log.csv`. If a resumed run repeats an iteration, keep its last row.
- Dense logs: tokens = `iter × 32,768`; estimated training FLOPs = `6 × non-embedding parameters × tokens`.
- Looped/continued logs: use `cum_tokens` and `cum_flops_6n` so comparisons include training since random initialization, including pretraining before conversion. Loop count is already reflected in the logged compute.
- One epoch = 485,915,503 tokens; one PF-day = 8.64e19 FLOPs.
- Converted models have a large loss spike at step 0. The article's focused view omits that point; the full-history view and raw logs retain it. The early continuation bump also reflects learning-rate re-warming.

## Repository layout

| Path | Contents |
|---|---|
| `prepare.py` | Downloads TinyStories, trains the 4096-token BPE tokenizer and writes `data/*.bin` |
| `model.py` | Pre-LayerNorm GPT with weight tying and optional repeated block applications |
| `train.py` | Resumable pretraining; loss, token and compute logging |
| `loops.sh` | From-scratch, converted and continued-training control runs |
| `pipeline.sh` | Data preparation and dense comparison baselines |
| `analysis/loop_lens.py`, `analysis/plot_loop_lens.py` | Per-block readouts and visualization |
| `analysis/scaling_data.py`, `analysis/plot_scaling.py` | Load dense baseline logs and plot their token/compute curves |
| `sample.py`, `plot_loss.py` | Sample a story or inspect training loss |
| `bench.sh`, `sync_from_pod.py` | Training concurrency measurements and RunPod result synchronization |
| `results/runs/`, `results/data/`, `results/*.log` | Training logs, tokenizer/validation data and console logs |
| `sft.py` | Optional instruction-tuning utility; not part of the reported experiment |

## Reproducing

Training uses a CUDA-enabled PyTorch installation. On the RunPod PyTorch image, use its existing PyTorch build, then install the remaining dependencies:

```bash
pip install -r requirements.txt
python prepare.py

# Starting dense model (required before conversion/continuation).
OUT_DIR=runs/s7 python train.py

# Continued dense control, conversion and training from scratch.
bash loops.sh cont_k1 conv_k2 conv_k4 scratch_k2 scratch_k4

# All dense comparison baselines; skips runs already marked DONE.
bash pipeline.sh

# Optional qualitative sample, not a scored benchmark.
CKPT=runs/s7/ckpt.pt python sample.py "Once upon a time"
```

`loops.sh` expects `runs/s7/ckpt_step40000.pt` for conversion and continuation. Model size and schedule can be set through environment variables such as `D_MODEL`, `N_LAYER`, `N_HEAD`, `N_LOOP`, `LR`, `MAX_ITERS` and `INIT_CKPT`; see `train.py`.

To reproduce the logit lens, extract the release archives under `results/runs/` so that checkpoints match the paths in `analysis/loop_lens.py`, then run:

```bash
python analysis/loop_lens.py
python analysis/plot_loop_lens.py
```

Each checkpoint contains `model` (state dict), `cfg` (for `GPTConfig(**cfg)`), `iter` and `val_loss`. The precomputed logs and logit-lens JSON are sufficient to inspect the reported results without retraining.
