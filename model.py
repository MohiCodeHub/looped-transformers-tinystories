import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 512    # max context length
    n_layer: int = 8         # transformer blocks ("layers" in the paper)
    n_head: int = 8
    d_model: int = 256       # residual stream width ("hidden dimension")
    dropout: float = 0.0     # we see each token ~once, so no overfitting to fight
    n_loop: int = 1          # looped transformer: run the whole block stack this many times
                             # (same weights each pass) -> effective depth n_layer * n_loop

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)  # W_Q, W_K, W_V for all heads, one matmul
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)     # W_O: merges heads back into the stream
        self.dropout = cfg.dropout
        self.save_attn = False      # Stage 8: set True to record attention patterns
        self.attn_weights = None
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size)).bool()  # lower triangle = allowed
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): each head gets its own 32-dim slice
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.save_attn:
            # Slow, explicit path so we can inspect the pattern.
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, nh, T, T)
            scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))  # causal mask
            att = F.softmax(scores, dim=-1)
            self.attn_weights = att.detach().cpu()
            y = att @ v
        else:
            # Same maths in one fused, much faster kernel.
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0)

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # concatenate heads back to C
        return self.proj(y)

class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.act = nn.GELU()        # Stage 8 hooks this module to read neuron activations
        self.down = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.down(self.act(self.up(x))))

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # tokens share information, write into residual stream
        x = x + self.mlp(self.ln2(x))    # each token processes, writes into residual stream
        return x

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight   # weight tying: unembedding = embedding
        self.apply(self._init_weights)

    def _init_weights(self, m):
        # Small random weights so early activations and logits start near zero.
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (B,T,C) + (T,C) broadcasts
        for _ in range(self.cfg.n_loop):      # n_loop > 1: reuse the same blocks again
            for block in self.blocks:
                x = block(x)
        logits = self.lm_head(self.ln_f(x))                    # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Flatten so every position in every window is one classification problem.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

if __name__ == "__main__":
    cfg = GPTConfig()
    model = GPT(cfg)
    n_params = sum(p.numel() for p in model.parameters())  # tied weights counted once
    print(f"{n_params / 1e6:.2f}M parameters")
    idx = torch.randint(cfg.vocab_size, (2, 16))
    logits, loss = model(idx, idx)
    print(logits.shape)                                     # torch.Size([2, 16, 4096])
    print(f"initial loss {loss.item():.3f}, ln(vocab) = {math.log(cfg.vocab_size):.3f}")
