"""Main experiment: compute-matched comparison of inference-time scaling rules.

For every (model, depth) we draw ``n_max`` samples per problem and then evaluate
every selection rule on *prefixes of the same pool*, so a rule that uses ``N``
samples is compared with the others at exactly the same sampling budget.

The per-sample features (parsed answer, exact-chain validity, per-step validity)
are computed once and reused for every (N, gamma) cell; corrupting the verifier
then only flips pre-sampled booleans, which keeps the gamma sweep cheap.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from infer import sample_many
from model import GPT, GPTConfig
from tasks import (EOS_ID, certify, is_correct, make_task, parse_answer,
                   parse_steps)


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["cfg"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def acc(flags):
    return sum(flags) / max(1, len(flags))


def flip(rng, value, gamma):
    """Corrupt a boolean verdict with probability ``gamma``."""
    if gamma <= 0 or rng.random() >= gamma:
        return value
    return not value


def argmax_answer(answers, scores):
    """Highest score among parseable samples; ties -> earliest sample."""
    best, best_s = None, -math.inf
    for a, s in zip(answers, scores):
        if a is None:
            continue
        if s > best_s:
            best, best_s = a, s
    return best


def majority(answers):
    counts, first = {}, {}
    for k, a in enumerate(answers):
        if a is None:
            continue
        counts[a] = counts.get(a, 0) + 1
        first.setdefault(a, k)
    if not counts:
        return None
    return max(counts, key=lambda a: (counts[a], -first[a]))


def sample_features(task, samples, fmt):
    """Pre-compute everything the selection rules need, once per sample."""
    answers = [parse_answer(s, fmt) for s in samples]
    if fmt != "cot":
        return {"answers": answers, "valid": [a == task.answer for a in answers],
                "steps": [], "depth": 0}
    valid, steps = [], []
    for s in samples:
        st = parse_steps(s)
        ok = [(a + b if op == "+" else a - b) == c for a, op, b, c in st]
        steps.append(ok)
        valid.append(certify(task, s))
    return {"answers": answers, "valid": valid, "steps": steps, "depth": task.depth}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_tasks", type=int, default=200)
    ap.add_argument("--n_max", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--depths", type=str, default="")
    ap.add_argument("--gammas", type=str, default="0,0.05,0.1,0.15,0.2,0.3,0.5")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=192)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.ckpt, device)
    fmt = ckpt.get("fmt", "cot")
    lo, hi = ckpt.get("op_lo", 10), ckpt.get("op_hi", 99)
    depths = ([int(d) for d in args.depths.split(",")] if args.depths
              else ckpt.get("depths", [1, 2, 3, 4, 5, 6]))
    gammas = [float(g) for g in args.gammas.split(",")]
    Ns = [n for n in (1, 2, 4, 8, 16, 32) if n <= args.n_max]

    res = {"ckpt": os.path.basename(args.ckpt), "tag": ckpt.get("tag", ""), "fmt": fmt,
           "params": ckpt["params"], "n_tasks": args.n_tasks, "n_max": args.n_max,
           "temperature": args.temperature, "top_k": args.top_k, "gammas": gammas,
           "op_lo": lo, "op_hi": hi, "depths": {}}

    for depth in depths:
        t0 = time.time()
        rng = random.Random(args.seed * 1000 + depth)
        tasks = [make_task(rng, depth, lo, hi) for _ in range(args.n_tasks)]
        prompts = [t.prompt() for t in tasks]

        # Policy sampling draws from the *global* torch RNG (model.generate ->
        # torch.multinomial), unlike task generation and the gamma flips which
        # use local Random instances. Seed it per depth, so a cell is
        # reproducible and does not depend on which other depths ran first.
        torch.manual_seed(args.seed * 1000 + depth)

        samples = sample_many(model, prompts, args.n_max, temperature=args.temperature,
                              max_new_tokens=args.max_new_tokens, device=device,
                              batch_size=args.batch_size, top_k=args.top_k)
        greedy = [g[0] for g in sample_many(model, prompts, 1, temperature=0.0,
                                            max_new_tokens=args.max_new_tokens,
                                            device=device, batch_size=args.batch_size)]

        feats = [sample_features(t, ss, fmt) for t, ss in zip(tasks, samples)]
        gans = [parse_answer(s, fmt) for s in greedy]

        block = {
            "greedy": acc([a == t.answer for a, t in zip(gans, tasks)]),
            "greedy_valid": acc([certify(t, s) for t, s in zip(tasks, greedy)]) if fmt == "cot" else None,
            "mean_sample_acc": acc([a == t.answer for t, f in zip(tasks, feats) for a in f["answers"]]),
            "mean_len": sum(len(s) for ss in samples for s in ss) / (len(tasks) * args.n_max),
            "greedy_mae": sum(abs(a - t.answer) if a is not None else 1e6
                              for a, t in zip(gans, tasks)) / len(tasks),
            "coverage": {}, "sc": {}, "bon_out": {str(g): {} for g in gammas},
            "bon_proc": {str(g): {} for g in gammas},
        }
        # diagnostic: is a correct final answer accompanied by a valid chain?
        n_cor = n_val = n_both = 0
        for t, f in zip(tasks, feats):
            for a, v in zip(f["answers"], f["valid"]):
                c = a == t.answer
                n_cor += c
                n_val += v
                n_both += (c and v)
        tot = len(tasks) * args.n_max
        block["sample_correct"] = n_cor / tot
        block["sample_valid"] = n_val / tot
        block["p_valid_given_correct"] = (n_both / n_cor) if n_cor else 0.0

        for N in Ns:
            block["coverage"][str(N)] = acc([
                any(a == t.answer for a in f["answers"][:N]) for t, f in zip(tasks, feats)])
            block["sc"][str(N)] = acc([
                majority(f["answers"][:N]) == t.answer for t, f in zip(tasks, feats)])

            for g in gammas:
                vrng = random.Random((args.seed * 7919 + depth * 131 + N) * 17 + int(g * 1000))
                o_ok = p_ok = 0
                for t, f in zip(tasks, feats):
                    ans, val, steps = f["answers"][:N], f["valid"][:N], f["steps"][:N]
                    so = [1.0 if flip(vrng, v, g) else 0.0 for v in val]
                    sp = []
                    for ok in steps:
                        good = sum(flip(vrng, o, g) for o in ok)
                        sp.append(good / max(f["depth"], len(ok)) if ok else -1.0)
                    o_ok += argmax_answer(ans, so) == t.answer
                    p_ok += argmax_answer(ans, sp) == t.answer
                block["bon_out"][str(g)][str(N)] = o_ok / len(tasks)
                block["bon_proc"][str(g)][str(N)] = p_ok / len(tasks)

        res["depths"][str(depth)] = block
        msg = (f"[{res['tag']}] d={depth} greedy={block['greedy']:.3f} "
               f"sc@{Ns[-1]}={block['sc'][str(Ns[-1])]:.3f} "
               f"cov@{Ns[-1]}={block['coverage'][str(Ns[-1])]:.3f}")
        if fmt == "cot":
            msg += (f" bon_out@{Ns[-1]}(g=0)={block['bon_out']['0.0'][str(Ns[-1])]:.3f}"
                    f" p(valid|correct)={block['p_valid_given_correct']:.2f}")
        print(msg + f" [{time.time()-t0:.0f}s]", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
