"""Batched sampling and decoding strategies for inference-time scaling."""

from __future__ import annotations

import random
from typing import Dict, List, Sequence

import torch

from tasks import (EOS_ID, PAD_ID, certify, decode, encode, parse_answer,
                   parse_final, parse_steps)


@torch.no_grad()
def sample_many(model, prompts: Sequence[str], n_samples: int, temperature: float = 1.0,
                max_new_tokens: int = 120, device: str = "cuda", batch_size: int = 128,
                top_k: int | None = None) -> List[List[str]]:
    """Return ``n_samples`` independent continuations for each prompt.

    Prompts are grouped by exact token length before batching.  Right-padding
    would put ``<pad>`` at the position we decode from, which silently makes a
    shorter prompt continue from padding instead of from its last real token, so
    padding is avoided altogether.
    """
    model.eval()
    by_len: Dict[int, List[int]] = {}
    for i, p in enumerate(prompts):
        by_len.setdefault(len(encode(p)), []).append(i)

    out: List[List[str]] = [None] * len(prompts)  # type: ignore[list-item]
    for L, idxs in by_len.items():
        for i in range(0, len(idxs), batch_size):
            sub = idxs[i: i + batch_size]
            x = torch.tensor([encode(prompts[j]) for j in sub], dtype=torch.long)
            x = x.to(device).repeat_interleave(n_samples, dim=0)
            seq = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature,
                                 top_k=top_k, eos_id=EOS_ID)
            texts = [decode(seq[k, L:].tolist()) for k in range(seq.size(0))]
            for j, pos in enumerate(sub):
                out[pos] = texts[j * n_samples: (j + 1) * n_samples]
    return out


def majority_vote(samples: List[str], fmt: str = "cot") -> int | None:
    """Self-consistency: most frequent parsed final answer, ties broken by order."""
    counts: Dict[int, int] = {}
    first: Dict[int, int] = {}
    for k, s in enumerate(samples):
        a = parse_answer(s, fmt)
        if a is None:
            continue
        counts[a] = counts.get(a, 0) + 1
        first.setdefault(a, k)
    if not counts:
        return None
    return max(counts, key=lambda a: (counts[a], -first[a]))


def _flip(rng: random.Random, correct: bool, gamma: float) -> bool:
    """A verifier with error rate ``gamma`` flips its verdict with that probability."""
    if gamma <= 0:
        return correct
    return (not correct) if rng.random() < gamma else correct


def outcome_scores(task, samples: List[str], gamma: float, rng: random.Random) -> List[float]:
    """Binary (noisy) outcome-verifier score per sample."""
    return [1.0 if _flip(rng, certify(task, s), gamma) else 0.0 for s in samples]


def process_scores(task, samples: List[str], gamma: float, rng: random.Random) -> List[float]:
    """Graded process-verifier score: fraction of steps whose checker passes."""
    scores = []
    for s in samples:
        steps = parse_steps(s)
        if not steps:
            scores.append(-1.0)
            continue
        ok = 0
        for a, op, b, c in steps:
            good = (a + b if op == "+" else a - b) == c
            ok += _flip(rng, good, gamma)
        # length penalty keeps truncated / over-long chains from scoring high
        scores.append(ok / max(task.depth, len(steps)))
    return scores


def best_of_n(scores: List[float], samples: List[str]) -> int | None:
    """Pick the highest-scoring sample (ties -> earliest), map it to an answer."""
    if not samples:
        return None
    best = max(range(len(samples)), key=lambda k: (scores[k], -k))
    return parse_final(samples[best])


def pick_answer(parsed: List[int | None], scores: List[float]) -> int | None:
    """Argmax over scores, but only among samples that yielded a parseable answer."""
    cand = [(scores[k], -k, a) for k, a in enumerate(parsed) if a is not None]
    if not cand:
        return None
    return max(cand)[2]
