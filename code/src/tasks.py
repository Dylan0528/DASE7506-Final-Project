"""Synthetic multi-step arithmetic benchmark with an exact depth knob.

A task of depth ``d`` is a chain

    a0 op1 a1 op2 a2 ... opd ad      op in {+,-},   ai ~ U[lo, hi]

The gold chain-of-thought (CoT) solution exposes every intermediate result::

    37+48=85
    85-19=66
    66+56=122
    #### 122

Everything is generated from a seed, so the whole benchmark is reproducible
without any download.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

CHARS = "0123456789+-=\n :QA#"
PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
VOCAB = [PAD, BOS, EOS] + list(CHARS)
STOI = {c: i for i, c in enumerate(VOCAB)}
ITOS = {i: c for i, c in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
PAD_ID, BOS_ID, EOS_ID = STOI[PAD], STOI[BOS], STOI[EOS]

ANS_MARK = "####"


def encode(text: str) -> List[int]:
    return [STOI[c] for c in text]


def decode(ids: List[int]) -> str:
    out = []
    for i in ids:
        t = ITOS[int(i)]
        if t in (PAD, BOS, EOS):
            continue
        out.append(t)
    return "".join(out)


@dataclass
class Task:
    depth: int
    operands: Tuple[int, ...]
    ops: Tuple[str, ...]
    steps: Tuple[Tuple[int, str, int, int], ...]  # (lhs, op, rhs, result)

    @property
    def answer(self) -> int:
        return self.steps[-1][3]

    def problem(self) -> str:
        s = str(self.operands[0])
        for op, nxt in zip(self.ops, self.operands[1:]):
            s += f"{op}{nxt}"
        return s

    def cot(self) -> str:
        lines = [f"{a}{op}{b}={c}" for a, op, b, c in self.steps]
        return "\n".join(lines) + f"\n{ANS_MARK} {self.answer}"

    def prompt(self) -> str:
        return f"Q: {self.problem()}\nA: "


def make_task(rng: random.Random, depth: int, lo: int = 10, hi: int = 99) -> Task:
    ops = tuple(rng.choice("+-") for _ in range(depth))
    operands = tuple(rng.randint(lo, hi) for _ in range(depth + 1))
    steps = []
    acc = operands[0]
    for op, rhs in zip(ops, operands[1:]):
        res = acc + rhs if op == "+" else acc - rhs
        steps.append((acc, op, rhs, res))
        acc = res
    return Task(depth, operands, ops, tuple(steps))


# --------------------------------------------------------------------------- #
# Parsing / verification
# --------------------------------------------------------------------------- #

def normalize(text: str) -> str:
    """Keep only the first complete answer line, dropping any post-answer drift."""
    if ANS_MARK not in text:
        return text
    head, tail = text.split(ANS_MARK, 1)
    line = tail.split("\n", 1)[0]
    return head + ANS_MARK + line


def parse_final(text: str):
    """Extract the integer that follows the first '####' marker, else None."""
    text = normalize(text)
    if ANS_MARK in text:
        tail = text.rsplit(ANS_MARK, 1)[1]
        buf, seen = [], False
        for ch in tail.strip():
            if ch.isdigit() or (ch == "-" and not buf):
                buf.append(ch)
                seen = True
            elif seen:
                break
        if buf and buf != ["-"]:
            return int("".join(buf))
    return None


def parse_steps(text: str):
    """Parse every 'a op b = c' line of a generated solution."""
    out = []
    for ln in normalize(text).split("\n"):
        ln = ln.strip()
        if "=" not in ln or ANS_MARK in ln:
            continue
        lhs, rhs = ln.split("=", 1)
        lhs = lhs.strip()
        idx = -1
        for j, ch in enumerate(lhs):
            if ch in "+-" and j > 0:
                idx = j
                break
        if idx < 0:
            continue
        try:
            a, b, c = int(lhs[:idx]), int(lhs[idx + 1:].strip()), int(rhs.strip())
        except ValueError:
            continue
        out.append((a, lhs[idx], b, c))
    return out


def certify(task: Task, text: str) -> bool:
    """Noise-free verifier: is this reasoning chain a valid derivation?

    A chain is valid iff it contains exactly ``task.depth`` steps that follow
    the problem's operands/operators and each step's arithmetic is correct, and
    the declared final answer equals the last intermediate result.  Because the
    chain is deterministic, validity is equivalent to answer correctness.
    """
    steps = parse_steps(text)
    if len(steps) != task.depth:
        return False
    for i, (a, op, b, c) in enumerate(steps):
        lhs_ok = a == task.operands[0] if i == 0 else a == steps[i - 1][3]
        if not lhs_ok or op != task.ops[i] or b != task.operands[i + 1]:
            return False
        if (a + b if op == "+" else a - b) != c:
            return False
    pred = parse_final(text)
    return pred is not None and pred == steps[-1][3] == task.answer


def parse_direct(text: str):
    """First integer appearing in a direct-answer completion, else None."""
    buf, seen = [], False
    for ch in text:
        if ch.isdigit() or (ch == "-" and not buf):
            buf.append(ch)
            seen = True
        elif seen:
            break
    if buf and buf != ["-"]:
        return int("".join(buf))
    return None


def parse_answer(text: str, fmt: str = "cot"):
    """Format-aware answer extraction."""
    return parse_final(text) if fmt == "cot" else parse_direct(text)


def is_correct(task: Task, text: str, fmt: str = "cot") -> bool:
    """Answer-level correctness (the metric reported in every table)."""
    return parse_answer(text, fmt) == task.answer
