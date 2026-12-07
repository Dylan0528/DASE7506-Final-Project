# How Good Must a Verifier Be? Precision Is Not the Bottleneck in Best-of-N Reranking

Code for the DASE 7506 final project: a **compute-matched** comparison of inference-time
scaling rules for chain-of-thought (CoT) reasoning in small Transformers trained from
scratch on synthetic multi-step arithmetic.

Everything is synthetic, seeded, and runs on a single 6 GB laptop GPU (CPU works too, ~10x
slower). No downloads, no pretrained weights, no API keys, no dataset to obtain.

---

## 1. Research question

Given the same sampling budget of `N` solutions per problem, which aggregation rule wins:
**self-consistency** (majority vote over final answers) or **best-of-N** (a verifier picks
the best sample)?

* Self-consistency needs the correct answer to be the **modal** one.
* Best-of-N needs a verifier whose **error rate `γ`** is below a break-even level `γ*`.

We measure `γ*` — the verifier error rate at which best-of-N accuracy equals
self-consistency accuracy — as a function of chain depth `d ∈ {2..8}`, budget `N`, and model
size, and we ask which of the two requirements actually binds. The answer is that coverage
(the fraction of correct samples whose derivation is *certifiable*) binds, not verifier
precision.

## 2. What is in the box

| path | role |
|---|---|
| `src/tasks.py` | synthetic chain-arithmetic benchmark, char tokenizer, **exact step verifier** |
| `src/model.py` | decoder-only Transformer, from scratch (KV-cache batched decoding) |
| `src/train.py` | policy training (CoT or direct-answer target) |
| `src/infer.py` | batched sampling, majority vote, noisy outcome/process verifiers |
| `src/eval_main.py` | **main experiment** → `results/eval_<tag>.json` |
| `src/train_verifier.py` | learned **outcome** verifier (ORM) on policy samples |
| `src/train_step_verifier.py` | learned **step-level** verifier (PRM) + chain aggregation |
| `src/analyze.py` | break-even `γ*`, the tables printed in the report |
| `src/plots.py` | the five figures used in the report |
| `run_train.sh` | trains all four policies sequentially (~35 min total) |
| `run_eval.sh` | evaluates every checkpoint (~4 min total) |
| `checkpoints/` | trained weights + metadata (`*.pt`, `*.json`) — committed |
| `results/` | per-cell JSON with every (N, γ) number in the report — committed |
| `figures/` | PNGs used in the report — committed |
| `logs/` | training/eval logs of the reported run |

Models (`checkpoints/*.pt`) are small (1.4–9 MB) and are committed so that the reported
numbers can be re-derived without retraining.

## 3. Environment

Python 3.12, one CUDA GPU recommended (CPU also works).

```bash
python -m pip install -r requirements.txt
```

Exact versions used for the reported numbers:

| package | version |
|---|---|
| python | 3.12.2 |
| torch | 2.7.1+cu126 |
| numpy | 2.3.3 |
| matplotlib | 3.10.7 |

GPU used: NVIDIA RTX 3060 Laptop, 6 GB. No other dependency is needed — the tokenizer,
the model, the sampler and the verifier are all implemented in this repository.

The two shell scripts call whichever `python` is first on `PATH`; install the requirements
into that interpreter, or point them elsewhere with `PY=/path/to/python bash run_eval.sh`.

## 4. Reproduce the main results

All commands are run **from this `code/` directory**. Total wall-clock on the reference GPU
is about an hour (35 min of training, 4 min of evaluation, the rest for the two verifiers and
the figures).

```bash
# (0) optional: only if you want to retrain from scratch. Pre-trained
#     checkpoints are committed, so you can skip this and go to step 1.
bash run_train.sh                     # ~35 min: cot_s, cot_m, cot_l, direct_m
                                      # override the budget with STEPS=2000 bash run_train.sh

# (1) main experiment: 200 problems x depth x 16 samples per model, T=0.5
bash run_eval.sh                      # ~4 min -> results/eval_{cot_s,cot_m,cot_l,direct_m}.json
                                      # N=200 MAXN=16 BS=16 are the reported settings

# (2) two learned verifiers on the same supervision (samples from cot_m).
#     Both reuse the cached, checker-labelled samples (checkpoints/vdata_*.pt),
#     so this step does not resample the policy.
python src/train_verifier.py --policy checkpoints/cot_m.pt \
    --out checkpoints/verifier_m2.pt \
    --n_train 1600 --n_test 200 --n_samples 8 --steps 5000 \
    --n_layer 3 --n_head 4 --n_embd 128 --lr 1e-3 --dropout 0.1 --wd 0.1   # outcome

python src/train_step_verifier.py --steps 9000 \
    --n_layer 4 --n_head 4 --n_embd 128 --lr 1.5e-3 \
    --out checkpoints/step_verifier2.pt                                     # step-level

# (3) tables (prints gamma* and the report tables to stdout) and figures
python src/analyze.py
python src/plots.py                   # writes figures/fig1..fig5*.png
```

The Gamma sweep and every selector are evaluated on **prefixes of the same sample pool**, so
the comparison at budget `N` is exact rather than approximate: `eval_main.py` samples
`n_max = 16` continuations per problem once, caches the per-sample features (parsed answer,
exact-chain validity, per-step validity), and then evaluates greedy / SC / best-of-outcome /
best-of-process for every `N ≤ 16` and every `γ` on those cached booleans. The γ sweep is
therefore free; only the sampling step is expensive.

### Single-cell sanity check (~1 min)

```bash
python src/eval_main.py --ckpt checkpoints/cot_m.pt --out /tmp/one.json \
    --n_tasks 50 --n_max 8 --depths 5 --batch_size 16
```

Should print a line like `[cot_m] d=5 greedy=0.xx sc@8=0.xx ...`. Accuracy is at the
answer level: a sample counts as correct iff its `#### <answer>` field equals the gold value.

## 5. What to look at

* `results/eval_*.json` — per depth: `greedy`, `mean_sample_acc`, `coverage[N]`,
  `sc[N]`, `bon_out[γ][N]`, `bon_proc[γ][N]`, `p_valid_given_correct`,
  `greedy_mae`. This single file contains every number in Tables II–III and Figs. 1–4.
* `python src/analyze.py` — prints `γ*` per (model, depth, N, verifier type), the median
  and interquartile range over cells, and the coverage/validity table.
* `figures/fig1_depth.png` — greedy vs SC vs coverage vs exact-verifier BoN, against depth.
* `figures/fig2_vs_N.png` — accuracy vs sampling budget `N` at `γ = 0`.
* `figures/fig3_vs_gamma.png` — the break-even curves: BoN accuracy as a function of `γ`,
  with the self-consistency level drawn as a horizontal reference.
* `figures/fig4_gap.png` — `P(valid chain | correct answer)` and the headroom a perfect
  verifier cannot reach.
* `figures/fig5_heatmap.png` — `γ*` surface over (depth, model).
* `checkpoints/verifier_m2.json` — outcome verifier: class-balanced accuracy per depth,
  `val_bal_acc` (held-out samples of the training problems) and `acc` (fresh problems).
  The gap between the two is the memorisation effect discussed in the report.
* `checkpoints/step_verifier2.json` — step-level verifier: `step_acc` (per-line balanced
  accuracy) and `acc` (whole-derivation balanced accuracy after chaining).

Headline numbers of the reported run: greedy accuracy of the 0.36M model rises from ~0.10 at
depth 8 to ~0.48 at depth 2; the 2.27M model is at ~0.88–0.97; median `γ*` over all cells is
≈0.38; `P(valid chain | correct answer)` for the small model at depth 8 is ≈0.45.

## 6. Design notes that matter for reproduction

* **Tasks.** A depth-`d` problem is `d` operations over `d+1` operands drawn from
  `U{10..999}`, combined with `+`/`-` and evaluated strictly left to right. The CoT target
  writes one `a op b = c` line per step and ends with `#### c`. Prompts and targets are cut
  from a 24-symbol character vocabulary; sequences are ≤192 tokens.
* **`certify` is exact.** It re-walks the *problem's own* operands and operators, so a chain
  is valid iff every visible step is arithmetically correct, the step count matches the
  depth, and the declared answer equals the last step. This is the noise-free verifier that
  `γ = 0` corresponds to. `γ` is then applied by flipping each verdict independently with
  probability `γ`, which makes `γ` literally the verifier's error rate.
* **Compute matching.** SC, BoN-outcome and BoN-process consume the same `N` samples of the
  same pool; the only difference is the selection rule, so any accuracy difference is
  attributable to selection.
* **Padding.** All batched generation right-pads and decodes from the true prompt length
  (`sample_many` splits the batch into length buckets), so no sample is ever continued from
  a pad token.
* **Labels.** Targets are next-token shifted and the prompt tokens are masked with `-100`;
  loss is computed on the completion only.

## 7. Determinism

Every source of randomness is seeded, and `results/` was produced by exactly the commands in
section 4, so re-running them returns the committed JSON and figures unchanged.

* **Task generation** and the **γ flip stream** use local `random.Random` instances derived from
  `--seed` (`seed * 1000 + depth` and `(seed, depth, N, γ)` respectively), so a cell does not
  depend on which other cells ran before it.
* **Training** (`train.py`, `train_verifier.py`, `train_step_verifier.py`) calls
  `torch.manual_seed(args.seed)` at the top of `main()`.
* **Policy sampling** is the one step that draws from the *global* torch RNG
  (`model.generate` → `torch.multinomial`). `eval_main.py` seeds it per depth immediately
  before sampling for the same reason as above. Greedy decoding is argmax and therefore
  deterministic by construction; it is bit-identical across runs.
* The **learned verifiers** read the committed sample cache (`checkpoints/vdata_*.pt`) rather
  than resampling the policy, so their supervision is fixed.

Two caveats worth knowing:

1. Sampling is seeded, not variance-free. On 200 problems the standard error of an accuracy
   estimate is ≈3.5 points, so two independent seeds give γ* medians that differ by a few
   hundredths — we quote medians over cells for that reason. Changing `--seed` changes the
   numbers by about that much; keeping it fixed makes them repeatable.
2. On different hardware, floating-point reductions may differ in the last bits, which can
   occasionally flip a `torch.multinomial` draw. That is outside our control; the resulting
   differences stay below the standard error above.

## 8. Limitations (also in the report)

Models are ≤2.3M parameters and the task is synthetic; `γ*` values should not be read as
predictions for frontier LLMs. Noise is independent and symmetric, whereas real reward
models are correlated and overconfident. Training is single-seed with 200 evaluation
problems per cell (±3.5 points), so we report medians over cells rather than fitting a
curve. The learned verifier is trained in-distribution on the policy's own samples.
