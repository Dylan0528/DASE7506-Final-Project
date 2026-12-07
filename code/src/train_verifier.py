"""Train a learned outcome verifier (ORM) for the CoT solutions.

The verifier is a small GPT that reads ``Q: <problem>\\nA: <solution>\\n#`` and
emits a single token: 1 if the derivation is valid, 0 otherwise. It is trained on
solutions sampled from the policy itself, so the accuracy we measure is the
accuracy the verifier will have on the distribution it is asked to judge -- which
is exactly the quantity the noise sweep calls gamma.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random

import torch

from infer import sample_many
from model import GPT, GPTConfig
from tasks import EOS_ID, PAD_ID, VOCAB_SIZE, certify, decode, encode, make_task


def build_verifier_data(policy, device, n_problems, n_samples, seed, depths,
                        lo=10, hi=999, batch=16, max_new_tokens=192, cache=None):
    """Sample the policy in batches and label each solution with the exact checker."""
    if cache and os.path.exists(cache):
        rows = torch.load(cache, weights_only=False)
        print(f"  cached {len(rows)} rows from {cache}", flush=True)
        return rows
    rng = random.Random(seed)
    problems = [make_task(rng, rng.choice(list(depths)), lo, hi) for _ in range(n_problems)]
    rows = []
    for i in range(0, len(problems), batch):
        chunk = problems[i: i + batch]
        gens = sample_many(policy, [t.prompt() for t in chunk], n_samples,
                           temperature=0.5, max_new_tokens=max_new_tokens,
                           device=device, batch_size=batch)
        for t, gs in zip(chunk, gens):
            for g in gs:
                rows.append((t.depth, t, g, "1" if certify(t, g) else "0"))
        if (i // batch) % 10 == 0:
            print(f"  data {i + len(chunk)}/{len(problems)}", flush=True)
    if cache:
        torch.save(rows, cache)
    return rows


def synth_rows(n, rng, depths, lo=10, hi=999):
    """Programmatically generated (derivation, verdict) pairs.

    Sampling the policy is the expensive part of building verifier data, so we
    augment it with chains we can produce for free: the gold chain (valid) and
    four families of corruption (a perturbed intermediate result, a perturbed
    final answer, a truncated chain, a perturbed operand).  Every label comes
    from the exact checker, so the augmentation cannot inject label noise.
    """
    rows = []
    for _ in range(n):
        d = rng.choice(list(depths))
        t = make_task(rng, d, lo, hi)
        sol = t.cot()
        if rng.random() < 0.5:
            rows.append((d, t, sol, "1"))
            continue
        lines = sol.split("\n")
        body, final = lines[:-1], lines[-1]
        mode = rng.choice(["step", "final", "trunc", "operand"])
        delta = rng.choice([-9, -7, -5, -3, -2, -1, 1, 2, 3, 5, 7, 9])
        if mode == "step" and body:
            k = rng.randrange(len(body))
            lhs, rhs = body[k].split("=")
            body[k] = f"{lhs}={int(rhs) + delta}"
        elif mode == "final":
            body = body
            final = f"#### {t.answer + delta}"
        elif mode == "trunc" and len(body) > 1:
            body = body[:-1]
        elif mode == "operand" and body:
            k = rng.randrange(len(body))
            lhs, rhs = body[k].split("=")
            digits = list(lhs)
            j = rng.choice([i for i, ch in enumerate(digits) if ch.isdigit()])
            digits[j] = rng.choice("0123456789")
            body[k] = f"{''.join(digits)}={rhs}"
        sol = "\n".join(body + [final])
        rows.append((d, t, sol, "1" if certify(t, sol) else "0"))
    return rows


def prompt_of(row):
    _, t, sol, _ = row
    return f"Q: {t.problem()}\nA: {sol.strip()}\n# "


def to_ids(row):
    return encode(prompt_of(row)), encode(row[3] + "\n") + [EOS_ID]


def make_batch(rows, idx):
    ps, ys = [], []
    for i in idx:
        p, y = to_ids(rows[i])
        ps.append(p)
        ys.append(y)
    L = max(len(p) + len(y) for p, y in zip(ps, ys))
    x = torch.full((len(ps), L - 1), PAD_ID, dtype=torch.long)
    lab = torch.full((len(ps), L - 1), -100, dtype=torch.long)
    for k, (p, y) in enumerate(zip(ps, ys)):
        seq = p + y
        x[k, : len(seq) - 1] = torch.tensor(seq[:-1])
        lab[k, len(p) - 1: len(seq) - 1] = torch.tensor(seq[len(p):])
    return x, lab


@torch.no_grad()
def verdict(model, rows, device, batch_size=64):
    """Return the 1/0 verdict per row (prompts bucketed by exact length)."""
    model.eval()
    out = [0] * len(rows)
    by_len = {}
    for i, r in enumerate(rows):
        by_len.setdefault(len(prompt_of(r)), []).append(i)
    for L, idxs in by_len.items():
        for i in range(0, len(idxs), batch_size):
            sub = idxs[i: i + batch_size]
            x = torch.tensor([encode(prompt_of(rows[j])) for j in sub], dtype=torch.long)
            seq = model.generate(x.to(device), max_new_tokens=1, temperature=0.0)
            for k, j in enumerate(sub):
                txt = decode(seq[k, L:].tolist()).strip()
                out[j] = 1 if txt.startswith("1") else 0
    return out


def balanced_eval(vm, rows, pdepth, device, cap=200, seed=0):
    """Class-balanced accuracy per depth, so that 1-acc is a like-for-like gamma."""
    out = {}
    for d in pdepth:
        sub = [r for r in rows if r[0] == d]
        pos = [r for r in sub if r[3] == "1"]
        neg = [r for r in sub if r[3] == "0"]
        rng = random.Random(seed * 31 + d)
        n = min(len(pos), len(neg), cap)
        if n == 0:
            continue
        pick = rng.sample(pos, n) + rng.sample(neg, n)
        v = verdict(vm, pick, device)
        correct = sum(1 for r, p in zip(pick, v) if str(p) == r[3])
        # raw (non-balanced) accuracy, for reference
        raw = verdict(vm, sub[:600], device)
        raw_acc = sum(1 for r, p in zip(sub[:600], raw) if str(p) == r[3]) / max(1, len(sub[:600]))
        out[d] = {"acc": correct / len(pick), "n": len(pick), "n_pos": len(pos),
                  "n_neg": len(neg), "raw_acc": raw_acc, "pos_rate": len(pos) / len(sub)}
        print(f"  depth {d}: balanced acc {out[d]['acc']:.3f}  raw acc {raw_acc:.3f} "
              f"(n={len(pick)}, pos rate {out[d]['pos_rate']:.2f})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=800)
    ap.add_argument("--n_test", type=int, default=150)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--aug", type=int, default=0,
                    help="number of free programmatic (chain, verdict) rows to add")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    ck = torch.load(args.policy, map_location=device, weights_only=False)
    policy = GPT(GPTConfig(**ck["cfg"])).to(device)
    policy.load_state_dict(ck["model"])
    policy.eval()
    lo, hi = ck.get("op_lo", 10), ck.get("op_hi", 999)
    pdepth = ck.get("depths", [2, 3, 4, 5, 6, 7, 8])

    print("building train data...", flush=True)
    train_rows = build_verifier_data(policy, device, args.n_train, args.n_samples,
                                     11, pdepth, lo, hi,
                                     cache=os.path.join(os.path.dirname(args.out),
                                                        f"vdata_train_{args.n_train}_{args.n_samples}.pt"))
    print("building test data...", flush=True)
    test_rows = build_verifier_data(policy, device, args.n_test, args.n_samples,
                                    12, pdepth, lo, hi,
                                    cache=os.path.join(os.path.dirname(args.out),
                                                       f"vdata_test_{args.n_test}_{args.n_samples}.pt"))
    if args.aug > 0:
        extra = synth_rows(args.aug, random.Random(args.seed + 21), pdepth, lo, hi)
        print(f"augmenting with {len(extra)} programmatic rows "
              f"(pos rate {sum(r[3] == '1' for r in extra) / len(extra):.3f})", flush=True)

    # hold out 15% of the *policy* rows for checkpoint selection; the programmatic
    # rows only ever join the fitting set, so model selection stays on policy data
    rng_split = random.Random(args.seed + 7)
    shuffled = list(range(len(train_rows)))
    rng_split.shuffle(shuffled)
    # at least 200 held-out rows, but never so many that the fitting set empties
    # (a shrunk --n_train for a quick run would otherwise end up with 0 fit rows)
    n_val = min(max(200, len(train_rows) // 7), max(1, len(train_rows) - 1))
    val_idx = set(shuffled[:n_val])
    fit_rows = [r for i, r in enumerate(train_rows) if i not in val_idx]
    val_rows = [train_rows[i] for i in sorted(val_idx)]
    if args.aug > 0:
        fit_rows = fit_rows + extra
    print(f"fit {len(fit_rows)}  val {len(val_rows)}", flush=True)
    frac_pos = sum(r[3] == "1" for r in train_rows) / len(train_rows)
    print(f"train rows {len(fit_rows)}  test rows {len(test_rows)}  "
          f"policy positive rate {frac_pos:.3f}", flush=True)

    block = max(len(prompt_of(r)) + 3 for r in train_rows + test_rows) + 2
    cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=min(256, max(block, 96)),
                    n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                    dropout=args.dropout)
    vm = GPT(cfg).to(device)
    print("verifier params", vm.num_params(), "block", cfg.block_size, flush=True)
    opt = torch.optim.AdamW(vm.parameters(), lr=args.lr, weight_decay=args.wd)
    rng = random.Random(args.seed)
    best_val = (0.0, None)

    for step in range(args.steps):
        idx = [rng.randrange(len(fit_rows)) for _ in range(args.batch_size)]
        x, y = make_batch(fit_rows, idx)
        _, loss = vm(x.to(device), y.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vm.parameters(), 1.0)
        for gp in opt.param_groups:                      # cosine decay to 10% of peak
            gp["lr"] = args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * step / args.steps)))
        opt.step()
        if step % 200 == 0:
            print(f"step {step} loss {loss.item():.4f}  lr {opt.param_groups[0]['lr']:.2e}",
                  flush=True)
        if step and step % 1000 == 0:
            va = balanced_eval(vm, val_rows, pdepth, device, cap=60)
            macc = sum(v["acc"] for v in va.values()) / max(1, len(va))
            print(f"  VAL step {step}: balanced acc {macc:.3f}", flush=True)
            if macc > best_val[0]:
                best_val = (macc, {k: v.detach().clone() for k, v in vm.state_dict().items()})
    if best_val[1] is not None:
        vm.load_state_dict(best_val[1])
        print(f"restored best val balanced acc {best_val[0]:.3f}", flush=True)

    acc = balanced_eval(vm, test_rows, pdepth, device)
    torch.save({"model": vm.state_dict(), "cfg": cfg.__dict__,
                "policy": os.path.basename(args.policy)}, args.out)
    with open(args.out.replace(".pt", ".json"), "w") as f:
        json.dump({"acc": {str(k): v for k, v in acc.items()},
                   "val_bal_acc": best_val[0],
                   "positive_rate": frac_pos, "args": vars(args)}, f, indent=1)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
