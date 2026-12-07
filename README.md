# How Good Must a Verifier Be?

**Precision is not the bottleneck in Best-of-N reranking**

DASE 7506 *Advanced Machine Learning Methods* — final project, The University of Hong Kong.

---

## The question

Sampling `N` chain-of-thought solutions and picking one is the cheapest form of
inference-time scaling, but the two standard selection rules need different things:

* **Self-consistency** needs the correct answer to be the *modal* one.
* **Best-of-N** needs a verifier whose error rate `γ` is below a break-even level `γ*`.

This project measures `γ*` — the verifier error rate at which best-of-N matches
self-consistency — across chain depth `d ∈ {2..8}`, sampling budget `N`, and model size, and
asks which of the two requirements actually binds in practice.

## The answer, in one paragraph

Coverage binds, not precision. Over 21 (model, depth) cells evaluated at matched sampling
budget, self-consistency is statistically indistinguishable from greedy decoding (within 8
points everywhere, and inside the ±3.5-point standard error of a 200-problem cell in 17 of
them), while a verifier only needs an error rate below a median `γ* ≈ 0.35` to beat it — 0.35
pooled over the N ∈ {4, 8, 16} grids, IQR 0.29–0.41, n = 59 of 63 cells (the remaining four
never cross below `γ = 0.5`). That bar is easy — a noisy boolean verifier clears it in most
cells. What is *not* easy is that best-of-N can only rerank derivations that are actually
certifiable: for the 0.36M model at depth 8, only 45 % of correct answers come with a valid
chain of steps, so even with 16 samples and a perfect checker best-of-N recovers just 8 of the
33 points that greedy-to-pass@16 offers. Learned verifiers confirm the same story from the
other side: an outcome reward model scores 0.83 on held-out samples of its training problems
but 0.56 on fresh ones (memorisation, `γ ≈ 0.44`, above break-even at 5 of 7 depths), and a
step-level model reaches `γ` 0.23–0.47, below `γ*` at 5 of 7 depths.

## Repository layout

| path | contents |
|---|---|
| `code/` | all experiments — model, training, evaluation, verifiers, figures; see [`code/README.md`](code/README.md) for the full walkthrough |
| `code/src/` | the implementation: synthetic task + exact checker, Transformer, training, sampling, both verifier trainers |
| `code/results/` | per-cell JSON behind every table and figure of the report |
| `code/checkpoints/` | trained weights (1.4–9 MB each) and the cached sampler output, committed so results can be re-derived without retraining |
| `code/figures/`, `code/logs/` | the five figures and the training/eval logs of the reported run |

## Reproducing

Everything is synthetic, seeded, and runs on one 6 GB laptop GPU in about an hour end to
end. No downloads, no pretrained weights, no dataset to obtain.

```bash
python -m pip install -r code/requirements.txt
bash code/run_train.sh     # ~35 min, or skip: checkpoints are committed
bash code/run_eval.sh      # ~4 min -> code/results/eval_*.json
python code/src/analyze.py # prints gamma* and the report tables
python code/src/plots.py   # regenerates the five figures
```

Re-running these commands returns the committed JSON and figures unchanged: task generation,
the γ flip stream and policy sampling are all seeded (see section 7 of `code/README.md`).

If you only want to verify the headline numbers, skip both training steps: `analyze.py` reads
`code/results/*.json`, which are committed, and prints `γ*` per cell together with the median
and interquartile range. Dependencies, exact versions, the environment setup and a one-minute
single-cell sanity check are in [`code/README.md`](code/README.md).

## Scope

Models are ≤ 2.3 M parameters trained from scratch on synthetic multi-step arithmetic, and
the injected verifier noise is independent and symmetric. The `γ*` values here should be read
as a statement about the *structure* of the comparison, not as predictions for frontier LLMs
with correlated, overconfident reward models. Limitations are discussed in the accompanying
report.
