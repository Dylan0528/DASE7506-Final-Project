"""Train a tiny GPT from scratch on the synthetic multi-step arithmetic task."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import List, Tuple

import torch

from infer import sample_many
from model import GPT, GPTConfig
from tasks import (BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, certify, decode, encode,
                   is_correct, make_task, parse_final)


def build_items(fmt: str, n: int, seed: int, depths=(1, 2, 3, 4, 5, 6)):
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        d = rng.choice(list(depths))
        t = make_task(rng, d)
        target = t.cot() if fmt == "cot" else str(t.answer)
        items.append((t.prompt(), target + "\n", t))
    return items


class BatchStream:
    """Infinite stream of freshly sampled batches (synthetic data never runs out)."""

    def __init__(self, fmt: str, batch_size: int, block_size: int, seed: int,
                 depths=(1, 2, 3, 4, 5, 6), lo: int = 10, hi: int = 99):
        self.fmt, self.bs, self.block, self.depths = fmt, batch_size, block_size, list(depths)
        self.lo, self.hi = lo, hi
        self.rng = random.Random(seed)
        self.pool: List[Tuple[List[int], List[int]]] = []

    def _fill(self):
        for _ in range(self.bs * 2):
            d = self.rng.choice(self.depths)
            t = make_task(self.rng, d, self.lo, self.hi)
            prompt = encode(t.prompt())
            target = encode((t.cot() if self.fmt == "cot" else str(t.answer)) + "\n") + [EOS_ID]
            self.pool.append((prompt, target))

    def next(self):
        if len(self.pool) < self.bs:
            self._fill()
        chunk, self.pool = self.pool[: self.bs], self.pool[self.bs:]
        maxlen = min(max(len(p) + len(t) for p, t in chunk), self.block)
        x = torch.full((len(chunk), maxlen - 1), PAD_ID, dtype=torch.long)
        y = torch.full((len(chunk), maxlen - 1), -100, dtype=torch.long)
        for i, (p, t) in enumerate(chunk):
            seq = (p + t)[:maxlen]
            x[i, : len(seq) - 1] = torch.tensor(seq[:-1])
            # next-token shift: position j predicts seq[j+1]; prompt is masked
            y[i, len(p) - 1: len(seq) - 1] = torch.tensor(seq[len(p):])
        return x, y


@torch.no_grad()
def evaluate(model, fmt: str, n_per_depth: int, seed: int, device, depths, lo, hi,
             batch_size=128):
    """Greedy accuracy per depth on freshly sampled problems (length-bucketed)."""
    model.eval()
    rng = random.Random(seed)
    out = {}
    for d in depths:
        tasks = [make_task(rng, d, lo, hi) for _ in range(n_per_depth)]
        gens = sample_many(model, [t.prompt() for t in tasks], 1, temperature=0.0,
                           max_new_tokens=192, device=device, batch_size=batch_size)
        correct = sum(is_correct(t, g[0], fmt) for t, g in zip(tasks, gens))
        out[d] = correct / len(tasks)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=["cot", "direct"], default="cot")
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--block_size", type=int, default=160)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--depths", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--op_lo", type=int, default=10)
    ap.add_argument("--op_hi", type=int, default=99)
    args = ap.parse_args()
    depths = [int(d) for d in args.depths.split(",")]

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cfg = GPTConfig(vocab_size=VOCAB_SIZE, block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(cfg).to(device)
    print(f"params={model.num_params():,}  cfg={cfg}", flush=True)

    stream = BatchStream(args.fmt, args.batch_size, args.block_size, seed=args.seed + 1,
                         depths=depths, lo=args.op_lo, hi=args.op_hi)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + torch.cos(torch.tensor(3.14159 * prog)).item()))

    log = {"args": vars(args), "params": model.num_params(), "loss": [], "val": []}
    t0 = time.time()
    model.train()
    for step in range(args.steps):
        x, y = stream.next()
        x, y = x.to(device), y.to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            log["loss"].append([step, loss.item()])
            print(f"step {step:6d} loss {loss.item():.4f} lr {lr_at(step):.2e} "
                  f"{(time.time()-t0)/60:.1f}min", flush=True)
        if (step + 1) % args.eval_every == 0:
            acc = evaluate(model, args.fmt, 60, seed=999, device=device,
                           depths=depths, lo=args.op_lo, hi=args.op_hi)
            log["val"].append([step + 1, acc])
            print("  val@", step + 1, {k: round(v, 3) for k, v in acc.items()}, flush=True)
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "fmt": args.fmt,
                        "tag": args.tag, "params": model.num_params(), "step": step + 1,
                        "depths": depths, "op_lo": args.op_lo, "op_hi": args.op_hi},
                       args.out)

    acc = evaluate(model, args.fmt, 200, seed=1234, device=device,
                   depths=depths, lo=args.op_lo, hi=args.op_hi)
    log["final_eval"] = acc
    print("FINAL", {k: round(v, 3) for k, v in acc.items()}, flush=True)

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "fmt": args.fmt,
                "tag": args.tag, "params": model.num_params(),
                "depths": depths, "op_lo": args.op_lo, "op_hi": args.op_hi}, args.out)
    with open(args.out.replace(".pt", ".json"), "w") as f:
        json.dump(log, f, indent=1)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
