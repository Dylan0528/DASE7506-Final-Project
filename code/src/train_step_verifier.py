"""Train a step-level (process) verifier and score whole derivations with it.

The outcome verifier of ``train_verifier.py`` has to read a whole derivation and
emit one verdict; on this task that is a multi-step computation in itself, and a
small model trained on a few thousand policy samples memorises problems instead
of learning to check them.  A step-level verifier is asked a much smaller
question -- is ``a op b = c`` correct? -- for which the same policy samples yield
an order of magnitude more supervision, and whose answer does not depend on the
problem identity.

A derivation is accepted iff every step is judged correct and the declared
answer equals the last intermediate result.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

import torch

from model import GPT, GPTConfig
from tasks import (EOS_ID, PAD_ID, VOCAB_SIZE, decode, encode, parse_final,
                   parse_steps)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def step_text(task, a, op, b, c):
    return f"Q: {task.problem()}\nA: {a}{op}{b}={c}\n# "


def rows_to_steps(rows):
    """One training example per (problem, step) with its arithmetic verdict."""
    out = []
    for d, t, sol, _ in rows:
        for (a, op, b, c) in parse_steps(sol):
            good = (a + b if op == "+" else a - b) == c
            out.append((d, t, a, op, b, c, "1" if good else "0"))
    return out


def make_batch(rows, idx):
    ps = [encode(step_text(rows[i][1], *rows[i][2:6])) for i in idx]
    ys = [encode(rows[i][6] + "\n") + [EOS_ID] for i in idx]
    L = max(len(p) + len(y) for p, y in zip(ps, ys))
    x = torch.full((len(ps), L - 1), PAD_ID, dtype=torch.long)
    lab = torch.full((len(ps), L - 1), -100, dtype=torch.long)
    for k, (p, y) in enumerate(zip(ps, ys)):
        seq = p + y
        x[k, : len(seq) - 1] = torch.tensor(seq[:-1])
        lab[k, len(p) - 1: len(seq) - 1] = torch.tensor(seq[len(p):])
    return x, lab


@torch.no_grad()
def step_logits(model, rows, batch_size=128):
    """P(verdict = '1') for each row, batched by identical prompt length."""
    model.eval()
    tok1 = encode("1")[0]
    out = [0.0] * len(rows)
    by_len = {}
    for i, r in enumerate(rows):
        by_len.setdefault(len(step_text(r[1], *r[2:6])), []).append(i)
    for L, idxs in by_len.items():
        for i in range(0, len(idxs), batch_size):
            sub = idxs[i: i + batch_size]
            x = torch.tensor([encode(step_text(rows[j][1], *rows[j][2:6])) for j in sub])
            logits, _ = model(x.to(DEVICE))
            p = torch.softmax(logits[:, -1, :].float(), dim=-1)[:, tok1]
            for k, j in enumerate(sub):
                out[j] = float(p[k])
    return out


def chain_verdicts(model, sols, tasks, thr=0.5):
    """Aggregate step scores into one accept/reject per derivation."""
    rows, spans = [], []
    for t, s in zip(tasks, sols):
        steps = parse_steps(s)
        start = len(rows)
        for (a, op, b, c) in steps:
            rows.append((t.depth, t, a, op, b, c, "0"))
        spans.append((start, len(rows)))
    probs = step_logits(model, rows) if rows else []
    out = []
    for (start, end), t, s in zip(spans, tasks, sols):
        if end == start:
            out.append(False)
            continue
        last_c = rows[end - 1][5]
        ok = min(probs[start:end]) > thr and parse_final(s) == last_c
        out.append(ok)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_rows", default="checkpoints/vdata_train_1600_8.pt")
    ap.add_argument("--test_rows", default="checkpoints/vdata_test_200_8.pt")
    ap.add_argument("--out", default="checkpoints/step_verifier.pt")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--n_layer", type=int, default=3)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train_pol = torch.load(args.train_rows, weights_only=False)
    test_pol = torch.load(args.test_rows, weights_only=False)
    train = rows_to_steps(train_pol)
    print(f"policy solutions: train {len(train_pol)} -> step examples {len(train)}; "
          f"test {len(test_pol)}", flush=True)

    block = max(len(step_text(r[1], *r[2:6])) + 3 for r in train) + 2
    cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=min(160, max(block, 64)),
                    n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    m = GPT(cfg).to(DEVICE)
    print(f"step verifier params {m.num_params():,} block {cfg.block_size}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed)
    for step in range(args.steps):
        idx = [rng.randrange(len(train)) for _ in range(args.batch_size)]
        x, y = make_batch(train, idx)
        _, loss = m(x.to(DEVICE), y.to(DEVICE))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        for gp in opt.param_groups:
            gp["lr"] = args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / args.steps)))
        opt.step()
        if step % 250 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)

    # ---- step-level accuracy on the held-out policy solutions
    step_test = rows_to_steps(test_pol)
    probs = step_logits(m, step_test)
    pos = [p for p, r in zip(probs, step_test) if r[6] == "1"]
    neg = [p for p, r in zip(probs, step_test) if r[6] == "0"]
    acc = (sum(p > 0.5 for p in pos) / max(1, len(pos)) +
           sum(p <= 0.5 for p in neg) / max(1, len(neg))) / 2
    print(f"step-level balanced acc {acc:.3f}  (pos {len(pos)}, neg {len(neg)})", flush=True)

    # ---- chain-level verdict accuracy, class-balanced per depth
    by_depth = {}
    for d, t, s, lab in test_pol:
        by_depth.setdefault(d, []).append((t, s, lab))
    per = {}
    for d, items in sorted(by_depth.items()):
        p_ = [(t, s) for t, s, lab in items if lab == "1"]
        n_ = [(t, s) for t, s, lab in items if lab == "0"]
        k = min(len(p_), len(n_), 120)
        if k == 0:
            continue
        rng2 = random.Random(d)
        pick = rng2.sample(p_, k) + rng2.sample(n_, k)
        truths = [1] * k + [0] * k
        preds = chain_verdicts(m, [s for _, s in pick], [t for t, _ in pick])
        agree = sum(int(p) == y for p, y in zip(preds, truths))
        per[d] = {"acc": agree / len(pick), "n": len(pick),
                  "n_pos": len(p_), "n_neg": len(n_)}
        print(f"  depth {d}: chain-verdict balanced acc {per[d]['acc']:.3f} "
              f"(n={len(pick)}, pos rate {len(p_) / len(items):.2f})", flush=True)

    torch.save({"model": m.state_dict(), "cfg": cfg.__dict__}, args.out)
    meta = {"acc": {str(k): v for k, v in per.items()}, "step_acc": acc,
            "args": vars(args)}
    with open(args.out.replace(".pt", ".json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
