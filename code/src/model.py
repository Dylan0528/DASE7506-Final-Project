"""A minimal decoder-only Transformer, written from scratch."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 24
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.0

    @property
    def approx_params(self) -> int:
        # embeddings + per-layer attention & MLP (4 d^2 attn, 8 d^2 mlp)
        return self.vocab_size * self.n_embd + self.n_layer * 12 * self.n_embd ** 2


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, layer_cache=None, n_past=0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if layer_cache is not None and layer_cache.get("k") is not None:
            k = torch.cat([layer_cache["k"], k], dim=2)
            v = torch.cat([layer_cache["v"], v], dim=2)
        if layer_cache is not None:
            layer_cache["k"], layer_cache["v"] = k, v
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(n_past == 0 and T > 1))
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, layer_cache=None, n_past=0):
        x = x + self.attn(self.ln1(x), layer_cache, n_past)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, cache=None, n_past: int = 0):
        B, T = idx.shape
        pos = torch.arange(n_past, n_past + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if cache is None else cache[i], n_past)
        logits = self.head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    def new_cache(self):
        """One independent KV cache per layer."""
        return [{"k": None, "v": None} for _ in self.blocks]

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None):
        """Batched incremental decoding; returns the full sequence tensor."""
        max_new_tokens = max(0, min(max_new_tokens, self.cfg.block_size - idx.size(1)))
        if max_new_tokens == 0:
            return idx
        cache = self.new_cache()
        logits, _ = self.forward(idx, cache=cache, n_past=0)
        n_past = idx.size(1)
        out = idx
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            step_logits = logits[:, -1, :]
            if temperature <= 0:
                nxt = step_logits.argmax(dim=-1, keepdim=True)
            else:
                step_logits = step_logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(step_logits, min(top_k, step_logits.size(-1)))
                    step_logits[step_logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(step_logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            nxt = torch.where(finished[:, None], torch.full_like(nxt, eos_id if eos_id is not None else 0), nxt)
            out = torch.cat([out, nxt], dim=1)
            if eos_id is not None:
                finished |= nxt.squeeze(1) == eos_id
                if finished.all():
                    break
            logits, _ = self.forward(nxt, cache=cache, n_past=n_past)
            n_past += 1
        return out
