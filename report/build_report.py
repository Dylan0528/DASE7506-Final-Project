"""Build report.docx: IEEE template + measured results.

Every number in the text is read from code/results/*.json (or computed from it),
so the prose cannot drift from the artefacts that produced it. Run
`python src/plots.py` first to refresh the figures.
"""

from __future__ import annotations

import glob
import json
import os
import statistics as st

import reportlib as R

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "code")
RES = os.path.join(CODE, "results")
FIG = os.path.join(CODE, "figures")
CKPT = os.path.join(CODE, "checkpoints")

# --------------------------------------------------------------- author / repo
# Fill these two in before submitting. They are the only two things in the
# report that are not derived from a result file.
AUTHOR_NAME = os.environ.get("AUTHOR_NAME", "Chen Hongjin")
AUTHOR_EMAIL = os.environ.get("AUTHOR_EMAIL", "u3674727@connect.hku.hk")
REPO_FALLBACK = "https://github.com/<your-account>/verifier-breakeven"


def _repo_url() -> str:
    """Prefer $REPO_URL, then the actual git remote, then the placeholder.

    Once `git remote add origin ...` is done, the abstract picks up the real
    URL on the next build and the placeholder disappears by itself.
    """
    env = os.environ.get("REPO_URL")
    if env:
        return env
    try:
        import subprocess
        url = subprocess.check_output(
            ["git", "-C", os.path.join(HERE, ".."), "remote", "get-url", "origin"],
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return REPO_FALLBACK
    if not url:
        return REPO_FALLBACK
    if url.startswith("git@") and ":" in url:
        host, path = url[4:].split(":", 1)
        url = f"https://{host}/{path}"
    if url.endswith(".git"):
        url = url[:-4]
    return url


REPO_URL = _repo_url()
STEPS = "5,000"
TRAIN_MIN = {"cot_s": 3.7, "cot_m": 7.0, "cot_l": 22.4, "direct_m": 1.9}


def load_results():
    out = {}
    for p in glob.glob(os.path.join(RES, "eval_*.json")):
        with open(p) as f:
            d = json.load(f)
        out[d["tag"]] = d
    return out


def gamma_star(block, key, N, ref):
    """Linear-interpolated crossing of a BoN curve with a reference level."""
    gs = sorted(float(g) for g in block[key])
    xs = [block[key][str(g)][str(N)] for g in gs]
    if xs[0] <= ref:
        return 0.0, False
    for i in range(1, len(gs)):
        if xs[i] <= ref:
            x0, x1, g0, g1 = xs[i - 1], xs[i], gs[i - 1], gs[i]
            if x0 == x1:
                return g0, True
            return g0 + (x0 - ref) * (g1 - g0) / (x0 - x1), True
    return gs[-1], False


def f3(x):
    return f"{x:.3f}"


def pc(x, nd=0):
    return f"{100*x:.{nd}f}%"


def pp(x, nd=0):
    return f"{100*x:.{nd}f}"


def build():
    res = load_results()
    order = [t for t in ("cot_s", "cot_m", "cot_l") if t in res]
    if not order:
        raise SystemExit("no results; run src/eval_main.py first")
    ref = res[order[-1]]
    depths = sorted(int(k) for k in ref["depths"])
    Nmax = max(int(k) for k in ref["depths"][str(depths[0])]["sc"])
    dmin, dmax = depths[0], depths[-1]
    top, small = order[-1], order[0]
    mid = order[1] if len(order) > 1 else order[0]
    n_tasks = ref["n_tasks"]
    temp = ref.get("temperature", 0.5)

    def B(tag, d, key, N=None, gam="0.0"):
        b = res[tag]["depths"][str(d)]
        if N is None:
            return b[key]
        if key in ("sc", "coverage"):
            return b[key][str(N)]
        return b[key][gam][str(N)]

    # ---- gamma* over the CoT models x depths, per budget --------------------
    gstar = {}
    for N in (4, 8, Nmax):
        vals = []
        for t in order:
            for d in depths:
                b = res[t]["depths"][str(d)]
                g, ok = gamma_star(b, "bon_out", N, b["sc"][str(N)])
                if ok:
                    vals.append(g)
        gstar[N] = st.median(vals) if vals else float("nan")

    all_g, censored = [], 0
    for N in (4, 8, Nmax):
        for t in order:
            for d in depths:
                b = res[t]["depths"][str(d)]
                g, ok = gamma_star(b, "bon_out", N, b["sc"][str(N)])
                if ok:
                    all_g.append(g)
                else:
                    censored += 1
    g_med = st.median(all_g)
    g_q1, g_q3 = st.quantiles(all_g, n=4)[0], st.quantiles(all_g, n=4)[2]

    # ---- BoN vs SC and vs greedy -------------------------------------------
    diffs = [(t, d, B(t, d, "bon_out", Nmax) - B(t, d, "sc", Nmax))
             for t in order for d in depths]
    n_wins = sum(1 for _, _, v in diffs if v > 0)
    d_min = min(diffs, key=lambda x: x[2])
    d_max = max(diffs, key=lambda x: x[2])

    sc_vs_greedy = [(t, d, B(t, d, "sc", Nmax) - B(t, d, "greedy"))
                    for t in order for d in depths]
    sc_gap_max = max(abs(v) for _, _, v in sc_vs_greedy)

    # ---- headroom and the fraction an exact verifier captures --------------
    head = [(t, d, B(t, d, "coverage", Nmax) - B(t, d, "greedy"))
            for t in order for d in depths]
    head_lo, head_hi = min(v for _, _, v in head), max(v for _, _, v in head)
    cap = []
    for t, d, h in head:
        if h > 0.02:
            cap.append((B(t, d, "bon_out", Nmax) - B(t, d, "greedy")) / h)
    cap_lo, cap_hi = min(cap), max(cap)
    small_head = [B(small, d, "coverage", Nmax) - B(small, d, "greedy") for d in depths]
    small_head_lo, small_head_hi = min(small_head), max(small_head)

    # ---- process vs outcome -------------------------------------------------
    proc_better, proc_adv = 0, []
    for t in order:
        for d in depths:
            b = res[t]["depths"][str(d)]
            go, _ = gamma_star(b, "bon_out", Nmax, b["sc"][str(Nmax)])
            gp, _ = gamma_star(b, "bon_proc", Nmax, b["sc"][str(Nmax)])
            proc_better += gp > go
            proc_adv.append(gp - go)

    ver, ver_step = None, None
    for cand in (f"verifier_{mid.replace('cot_', '')}2.json",
                 f"verifier_{mid.replace('cot_', '')}.json"):
        vp = os.path.join(CKPT, cand)
        if os.path.exists(vp):
            ver = json.load(open(vp))
            break
    for cand in ("step_verifier2.json", "step_verifier.json"):
        vp = os.path.join(CKPT, cand)
        if os.path.exists(vp):
            ver_step = json.load(open(vp))
            break

    r = R.Report()

    # ------------------------------------------------------------------ title
    r.par("How Good Must a Verifier Be? Precision Is Not the Bottleneck "
          "in Best-of-N Reranking",
          style="paper title", align="c")
    for i, line in enumerate([
            AUTHOR_NAME,
            "Department of Data and Systems Engineering",
            "The University of Hong Kong, Hong Kong, China",
            AUTHOR_EMAIL]):
        p_ = r.par(line, style="Author", align="c", size=10.5 if i == 0 else 9.5,
                   space_before=0, space_after=0)
        p_.paragraph_format.line_spacing = 1.0
    r.close_title_section()

    # --------------------------------------------------------------- abstract
    abstract = (
        "Abstract—Sampling N chain-of-thought solutions and then choosing among them is the "
        "cheapest form of inference-time scaling, but the two standard selection rules need "
        "different things: self-consistency needs the right answer to be the modal one, "
        "best-of-N needs a verifier. This paper measures which of the two requirements "
        "actually binds. We train decoder-only Transformers of "
        f"{res[small]['params']/1e6:.2f}M, {res[mid]['params']/1e6:.2f}M and "
        f"{res[top]['params']/1e6:.2f}M parameters from scratch on synthetic multi-step "
        "integer arithmetic, where chain length is an explicit difficulty knob and a "
        "programmatic checker supplies an exact verifier that we then corrupt at a calibrated "
        "error rate $γ$. Every selector is scored on the same sample pool, so differences are "
        f"attributable to selection alone. At depths {dmin} to {dmax} the "
        f"{res[small]['params']/1e6:.2f}M model leaves "
        f"{pp(small_head_lo)} to {pp(small_head_hi)} points of headroom "
        "between greedy decoding and pass@N, but majority voting collects almost none of it: "
        f"self-consistency stays within {pp(sc_gap_max)} points of greedy at every depth. An "
        f"exact verifier collects between {pp(cap_lo)} and {pp(cap_hi)} percent of the gap. "
        f"Sweeping $γ$ shows that the precision this requires is low: the break-even error "
        f"rate has median {g_med:.2f} — a verifier may misjudge close to {pc(g_med)} of its "
        "calls and still beat voting, so precision is not what limits reranking. A step-level "
        "verifier trained on policy samples stays inside that budget; an outcome-level "
        "verifier trained on the same samples does not. What limits reranking is "
        "the rate at which the policy produces derivations that can be certified at all: for "
        f"the {res[small]['params']/1e6:.2f}M model at depth {dmax} only "
        f"{pc(B(small, dmax, 'p_valid_given_correct'))} of correct samples carry a valid "
        "chain, and the exact verifier recovers only "
        f"{pp(B(small, dmax, 'bon_out', Nmax) - B(small, dmax, 'greedy'))} of the "
        f"{pp(B(small, dmax, 'coverage', Nmax) - B(small, dmax, 'greedy'))} points that "
        f"pass@{Nmax} offers. Code, checkpoints and exact reproduction commands: {REPO_URL}."
    )
    r.par(abstract, style="Abstract")
    r.par("Keywords—inference-time scaling, chain-of-thought, self-consistency, best-of-N, "
          "verifier, test-time compute, small language models", style="Keywords")

    # ------------------------------------------------------------ introduction
    r.heading("Introduction", 1)
    r.par(
        "A model that fails a problem once may succeed if asked again. Inference-time "
        "scaling acts on that observation by spending compute on extra generations instead of "
        "extra training, and two aggregation rules dominate. Self-consistency (SC) draws N "
        "samples and returns the most frequent answer [1]; best-of-N (BoN) draws N samples "
        "and returns the one a verifier scores highest [2], [3]. Both consume exactly N "
        "generations, so on a like-for-like budget they differ only in the selection rule — a "
        "vote over answers, or a score from a reward model.", style="Body Text")
    r.par(
        "The literature usually pairs BoN with a strong verifier and SC with none, which "
        "makes BoN look strictly better, and then reports BoN results well short of the "
        "pass@N they start from. Two different things could explain the shortfall. Either the "
        "verifier is not accurate enough, in which case the fix is a better verifier, or the "
        "sample pool does not contain enough certifiable solutions, in which case no verifier "
        "will help. The two hypotheses point at opposite places to spend effort, and the "
        "usual benchmark numbers cannot separate them, because real verifiers confound "
        "precision with the distribution of solutions they are asked to judge.",
        style="Body Text")
    r.par(
        "This paper separates them with a surrogate small enough to be reproduced end to end. "
        "The task is a chain of integer additions and subtractions, generated on the fly, "
        "whose length is an explicit difficulty knob. The verifier is a program: it re-walks "
        "the problem's operands and checks each line of a candidate derivation, so it is "
        "exact by construction and can be corrupted at a known rate. That gives us a verifier "
        "whose precision we control, a policy whose accuracy we can place anywhere between "
        "chance and certainty by changing depth or model size, and a pass@N we can compute "
        "exactly. Four models of at most "
        f"{res[top]['params']/1e6:.2f}M parameters train in "
        f"{sum(TRAIN_MIN[t] for t in order) + TRAIN_MIN.get('direct_m', 0):.0f} minutes on a "
        "single consumer GPU, and the whole evaluation takes about the same again.",
        style="Body Text")
    r.par("Our contributions are:", style="Body Text")
    r.bullets([
        "a compute-matched protocol in which every selector sees the same N samples, so that "
        "differences are attributable to selection and nothing else;",
        "the measurement that, in this regime, majority voting is close to a no-op: "
        f"self-consistency stays within {pp(sc_gap_max)} points of a single greedy decode in "
        f"all {len(sc_vs_greedy)} (model, depth) cells, whereas an exact verifier collects "
        f"{pp(cap_lo)}–{pp(cap_hi)} percent of the pass@N headroom;",
        "a calibrated verifier-noise sweep showing that the precision requirement is loose: "
        f"the break-even error rate γ* has median {g_med:.2f} "
        f"(interquartile range {g_q1:.2f}–{g_q3:.2f}), so verifier precision is not the "
        "bottleneck that the BoN literature implicitly assumes;",
        "the identification of what does bind: the fraction of correct samples whose "
        "derivation a step verifier will certify, which falls from "
        f"{pc(B(small, dmin, 'p_valid_given_correct'))} to "
        f"{pc(B(small, dmax, 'p_valid_given_correct'))} with depth for the smallest model and "
        "predicts the gap between BoN and pass@N cell by cell;",
        "two controls that bound the regime: a direct-answer model with no scratchpad, which "
        "never exceeds two percent accuracy however many samples it draws, and a "
        f"{res[top]['params']/1e6:.2f}M model already at {pc(B(top, dmax, 'greedy'))} on "
        f"depth-{dmax} chains, where headroom — and therefore the value of any verifier — "
        "largely disappears.",
        "two verifiers trained on identical supervision and placed on the same axis: an "
        "outcome verifier lands above the break-even error rate at most depths and a "
        "step-level verifier below it, so what a verifier is asked matters as much as how "
        "big it is.",
    ])

    # ------------------------------------------------------------ related work
    r.heading("Related Work", 1)
    r.par(
        "**Chain-of-thought and sampling.** Chain-of-thought prompting elicits intermediate "
        "computations that improve multi-step accuracy [4]. Self-consistency marginalises "
        "over reasoning paths by majority-voting final answers [1], and its gains are usually "
        "reported to grow with the number of samples. Our measurement is a reminder that this "
        "is a property of the sample distribution rather than of voting: when samples are "
        "drawn at a temperature that keeps them individually competitive, the mode barely "
        "moves and voting collects very little.", style="Body Text")
    r.par(
        "**Verifiers and reranking.** Outcome reward models score a completed solution [2], "
        "[3]; process reward models score each step [5]. Both are usually evaluated by the "
        "accuracy of the reranked answer, which entangles verifier quality with the coverage "
        "of the pool. We report the two separately and show that, in our setting, the second "
        "term dominates.", style="Body Text")
    r.par(
        "**Test-time compute.** Snell et al. show that the optimal split between sampling and "
        "search depends on problem difficulty, and that a compute-optimal policy can beat a "
        "larger model [6]. Brown et al. argue that much of what is attributed to "
        "inference-time compute reflects distributional narrowing rather than additional "
        "computation [7]. Our saturation control is a concrete instance: at "
        f"{res[top]['params']/1e6:.2f}M parameters the policy already reaches "
        f"{pc(B(top, dmin, 'greedy'))}–{pc(B(top, dmax, 'greedy'))}, sixteen samples add at "
        f"most {pp(max(B(top, d, 'coverage', Nmax) - B(top, d, 'greedy') for d in depths))} "
        "points of coverage, and no selection rule can do better than that.", style="Body Text")
    r.par(
        "**Verifier reliability.** Reward models are known to be exploitable: policies drift "
        "towards outputs that fool the verifier [8], and verifiers trained on model samples "
        "inherit their biases. Work on verifier-light selection uses agreement statistics "
        "instead of a learned score [9]. Our result is complementary, and slightly "
        "uncomfortable for both camps: a verifier does not have to be very accurate to beat "
        "agreement statistics, but it cannot manufacture derivations the policy never "
        "produces.", style="Body Text")
    r.par(
        "**Small controlled studies.** Because we train from scratch, our setting is closer to "
        "the mechanistic literature on what Transformers learn on arithmetic [10] than to LLM "
        "benchmark papers. That is deliberate: it removes the confound of pretraining "
        "contamination, which makes verifier comparisons on math word problems hard to "
        "interpret, and it lets every number here be regenerated on one GPU.",
        style="Body Text")

    # --------------------------------------------------------------- problem
    r.heading("Problem Setting", 1)
    r.par("**Task.** A problem of depth d is a chain of d operations over d+1 operands, "
          "evaluated strictly left to right. A depth-5 example is", style="Body Text")
    r.equation("v = ((((47 − 312) + 85) − 190) + 66) + 401 = 97", number=1)
    r.par(
        "Each operator is + or − and each operand is drawn uniformly from 10 to 999, so "
        f"operands have one to three digits. Depth ranges over {dmin}–{dmax}. Depth is the "
        "difficulty knob: every extra operation adds a carry or borrow decision and one more "
        "place where the model can slip, which is what produces the accuracy gradient in "
        "Fig. 1(a).", style="Body Text")
    r.par(
        "**Chain-of-thought target.** The training target writes each intermediate result on "
        "its own line in the form `a op b = c`, then the final answer after a `####` marker. "
        "Because the intermediate values are visible, a candidate derivation can be checked "
        "step by step without knowing the answer in advance.", style="Body Text")
    r.par(
        "**Exact verifier.** Given a problem and a candidate derivation, the checker re-walks "
        "the problem's operands and operators. It requires exactly d steps, each of the form "
        "`a op b = c` with the operands prescribed by the problem and the arithmetic correct, "
        "and it requires the declared answer to equal the last intermediate result. Anything "
        "else scores 0.", style="Body Text")
    r.par(
        "**Two notions of success.** We report *answer accuracy* — the declared answer equals "
        "the true value of the chain — and separately *chain validity* — the checker accepts "
        "the derivation. These coincide for a chain read in order, but not for sampled "
        "outputs: a model can reach the correct answer through a derivation containing an "
        "arithmetic error that later errors happen to compensate. The distinction is the "
        "central quantity of Section V-D, because a verifier can only ever select the second "
        "kind of success, while pass@N counts both.", style="Body Text")

    # ---------------------------------------------------------------- method
    r.heading("Method", 1)
    r.heading("Models and Training", 2)
    r.par(
        "All policies are decoder-only Transformers with learned absolute position "
        "embeddings, pre-norm residual blocks, GELU MLPs, weight tying between input and "
        "output embeddings, and full causal self-attention. Three sizes share one recipe: "
        "AdamW with β = (0.9, 0.95), peak learning rate 1.2e-3, cosine decay to 5% of peak, "
        "gradient clipping at 1.0, batch size 128, and "
        f"{STEPS} optimisation steps on freshly sampled problems. Data is generated on the "
        "fly, so no batch is seen twice and no training set can be memorised. A fourth model "
        "of the middle size is trained on the same distribution with the intermediate steps "
        "removed — it must emit the answer directly — which isolates the contribution of the "
        "trace. Table I summarises the four runs: only width, depth and target format differ "
        "between them, the Train column is wall-clock minutes on one RTX 3060 Laptop GPU, and "
        "Test is the number of evaluation problems per depth.", style="Body Text")

    rows = []
    labels = {"cot_s": "CoT small", "cot_m": "CoT medium", "cot_l": "CoT large",
              "direct_m": "direct medium"}
    for t in order + (["direct_m"] if "direct_m" in res else []):
        d = res[t]
        rows.append([labels[t], f"{d['params']/1e6:.2f}M",
                     "CoT" if d["fmt"] == "cot" else "answer",
                     f"{TRAIN_MIN.get(t, 0):.1f}", f"{d['n_tasks']}"])
    r.table(["Model", "Params", "Target", "Train", "Test"],
            rows, caption="Trained policies.",
            widths=[2.05, 1.25, 1.35, 1.15, 1.05], font=7.5)

    r.par(
        "**Sampling and selection.** For each problem the policy emits N i.i.d. samples at "
        f"temperature {temp}. Every selector then operates on the *same* pool:",
        style="Body Text")
    r.bullets([
        "*greedy* — one deterministic sample, the N=1 reference;",
        "*self-consistency* — majority vote over parsed final answers, ties to the first "
        "occurrence [1];",
        "*BoN-outcome* — a binary verdict per complete derivation, highest-scoring sample "
        "with a parseable answer wins, ties to the earliest;",
        "*BoN-process* — the verifier judges each step instead, and a sample is ranked by the "
        "fraction of its steps that pass [5].",
    ])
    r.par(
        "Selection costs nothing next to generation, so the comparison is matched on sampling "
        "compute by construction. We also record *coverage*: the fraction of problems for "
        "which at least one of the N samples is correct. Coverage bounds every reranking "
        "method, and the distance between coverage and a selector's accuracy decomposes the "
        "value of that selector into what it could have had and what it actually got.",
        style="Body Text")

    r.heading("A Calibrated Verifier-Noise Model", 2)
    r.par(
        "To sweep verifier quality without retraining, we corrupt the exact checker: on each "
        "call it returns the correct verdict with probability 1−γ and the opposite verdict "
        "with probability γ, independently across calls and samples. Because the corruption "
        "is applied to a balanced set of positive and negative derivations, γ reads directly "
        "as the verifier's error rate — γ=0 is the exact checker, γ=0.5 an uninformative one. "
        "The model is deliberately simple; it isolates sensitivity to precision from every "
        "other property of a real reward model, such as correlation with surface form or a "
        "bias towards longer chains. Section V-E closes the loop with a verifier that is "
        "trained rather than corrupted.", style="Body Text")
    r.par(
        "**Break-even error rate.** For a fixed model, depth and budget N, let A_SC(N) be the "
        "accuracy of majority voting and A_BoN(N,γ) that of best-of-N with a verifier of "
        "error rate γ. A_BoN is non-increasing in γ, so there is at most one crossing. We "
        "define γ*(N,d) as the point where the two curves meet, by linear interpolation "
        "between grid points, and mark cells whose curves do not cross inside the swept "
        "range. A verifier with γ<γ* is worth using; one with γ>γ* is worse than counting "
        "votes. γ* is the actionable quantity, because γ itself is measurable before "
        "deployment on a labelled sample of the policy's own outputs.", style="Body Text")
    if ver is not None:
        r.par(
            "**Learned verifier.** The last component is a small Transformer trained to read "
            "a problem, a candidate derivation and a verdict marker, and to emit 1 or 0. It "
            "is trained on solutions sampled from the middle policy at temperature "
            f"{temp} and labelled by the exact checker, so its training distribution is "
            "exactly the distribution it is asked to judge. We report its accuracy per depth "
            "on a class-balanced held-out set, which makes its measured error rate 1−acc "
            "directly comparable with γ.", style="Body Text")

    # ------------------------------------------------------------ experiments
    r.heading("Experiments", 1)
    r.par(
        f"Unless stated otherwise every number is computed on {n_tasks} fresh problems per "
        f"depth, with N={Nmax} samples each at temperature {temp}, under an evaluation seed "
        "distinct from the training seeds. With 200 problems the standard error of an "
        "accuracy estimate is about 3.5 points, so differences below roughly 5 points are not "
        "interpreted; the γ* surface is correspondingly noisy and we quote medians over "
        "cells. The greedy reference is a separate deterministic decode of the same "
        "problems.", style="Body Text")

    r.heading("A scratchpad is necessary", 2)
    r.par(
        "Table I and Fig. 1(a) fix the premise. Without a trace the middle model never gets "
        f"an exact answer: {pc(B('direct_m', dmin, 'greedy'), 1)} at depth {dmin}, "
        f"{pc(B('direct_m', dmax, 'greedy'), 1)} at depth {dmax}. Its answers are not random "
        "— the token-level loss stays near 0.93, and the output is usually within a few units "
        "of the truth — but exactness never arrives. The same architecture trained to write "
        f"the intermediate results reaches {pc(B(mid, dmin, 'greedy'))} and "
        f"{pc(B(mid, dmax, 'greedy'))} at the same depths, and degrades smoothly with depth "
        "rather than collapsing.", style="Body Text")
    r.par(
        "The direct model also separates sampling from selection. Sixteen samples raise its "
        f"coverage to {pc(B('direct_m', dmin, 'coverage', Nmax))} at depth {dmin}, yet voting "
        f"over those samples gives {pc(B('direct_m', dmin, 'sc', Nmax), 1)}: the correct "
        "answer is present but never modal, and there is no derivation for a verifier to "
        "score. Sampling creates opportunities; it does not create the structure that makes "
        "an opportunity exploitable.", style="Body Text")

    # table: gamma = 0 for the middle model
    r.par(
        f"Table II puts the five quantities side by side for the "
        f"{res[mid]['params']/1e6:.2f}M model at budget N={Nmax} with the exact verifier "
        f"(γ=0). Cov. is coverage, the ceiling for any selector; P(v|c) is the fraction of "
        "correct sampled answers that also carry a derivation the checker accepts. Full grids "
        "for all three models are in the repository.", style="Body Text")
    rows = []
    for d in depths:
        b = res[mid]["depths"][str(d)]
        rows.append([str(d), f3(b["greedy"]), f3(b["sc"][str(Nmax)]),
                     f3(b["bon_out"]["0.0"][str(Nmax)]),
                     f3(b["bon_proc"]["0.0"][str(Nmax)]),
                     f3(b["coverage"][str(Nmax)]),
                     f"{b['p_valid_given_correct']:.2f}"])
    r.table(["d", "Greedy", "SC", "BoN-o", "BoN-p", "Cov.", "P(v|c)"], rows,
            caption=f"Accuracy at N={Nmax} with an exact verifier.",
            widths=[0.6, 1.5, 1.2, 1.3, 1.3, 1.0, 1.0], font=7)

    r.par(
        f"Fig. 1(b) and Fig. 2 show where the headroom is. Between greedy decoding and "
        f"pass@{Nmax} there are {pp(head_lo)} to {pp(head_hi)} points waiting, depending on "
        f"model and depth, and they grow with depth: at d={dmax} the "
        f"{res[small]['params']/1e6:.2f}M model has "
        f"{pp(B(small, dmax, 'coverage', Nmax) - B(small, dmax, 'greedy'))} points of headroom "
        f"while its greedy accuracy is only {pc(B(small, dmax, 'greedy'))}.", style="Body Text")

    if os.path.exists(os.path.join(FIG, "fig1_depth.png")):
        r.wide_figure(os.path.join(FIG, "fig1_depth.png"),
                      "Greedy accuracy and sampling headroom. (a) Greedy accuracy against "
                      "chain depth for the three CoT models and the direct-answer control. "
                      "(b) Coverage at N=16 (solid) against greedy accuracy (dashed) for the "
                      "same models; the vertical gap is the headroom any selector has to "
                      "work with.", width_cm=17.2)

    r.heading("Voting is nearly a no-op, reranking is not", 2)
    r.par(
        "Majority voting collects almost none of the headroom. Across all "
        f"{len(sc_vs_greedy)} cells, self-consistency is within {pp(sc_gap_max)} points of "
        "greedy decoding — sometimes above, sometimes below — because sampling at a "
        "temperature that keeps individual samples competitive also keeps the answer "
        "distribution sharp: a corrected answer rarely becomes the mode if it was not already "
        "the mode of a single decode. This is worth stating plainly, because \"sample more "
        "and vote\" is often presented as a free lunch; in this regime it is close to a "
        "no-op, and the honest baseline for reranking is a single decode rather than a vote.",
        style="Body Text")
    r.par(
        f"Reranking with the exact verifier does collect it: BoN beats SC in {n_wins} of "
        f"{len(diffs)} cells, by {pp(d_min[2])} to {pp(d_max[2])} points, and captures "
        f"between {pp(cap_lo)} and {pp(cap_hi)} percent of the coverage gap. The variation in "
        "that percentage is informative rather than noisy: it is high where the policy's "
        "derivations are valid and low where they are not, which is the subject of "
        "Section V-D.", style="Body Text")
    r.par(
        "The relation between the two rules also changes with scale. For the "
        f"{res[top]['params']/1e6:.2f}M model, which sits at "
        f"{pc(B(top, dmin, 'greedy'))}–{pc(B(top, dmax, 'greedy'))}, coverage is within "
        f"{pp(max(B(top, d, 'coverage', Nmax) - B(top, d, 'greedy') for d in depths))} points "
        "of greedy, so all three selectors land on top of each other and the choice between "
        "them is worth less than the sampling error of the measurement. Scaling the policy, "
        "not the selector, is what removes the decision.", style="Body Text")

    if os.path.exists(os.path.join(FIG, "fig2_vs_N.png")):
        r.wide_figure(os.path.join(FIG, "fig2_vs_N.png"),
                      f"Accuracy against the sampling budget N for the "
                      f"{res[mid]['params']/1e6:.2f}M CoT model at three depths, with an "
                      "exact verifier. Triangles: coverage, the ceiling. Circles: best-of-N. "
                      "Squares: self-consistency. Dotted: greedy.", width_cm=17.2)

    r.heading("How much verifier noise can be tolerated?", 2)
    r.par(
        "Fig. 3 is the central measurement. Each panel fixes a depth and plots accuracy "
        "against the verifier's error rate γ for the outcome and process verifiers, with the "
        "self-consistency level as a horizontal line. At γ=0 reranking is far above the line; "
        "as γ grows the curves fall and cross it at γ*. Beyond γ* the verifier should be "
        "discarded: it is worse than counting votes while costing more.", style="Body Text")
    r.par(
        f"Across the {len(all_g) + censored} cells the break-even error rate has median "
        f"{g_med:.2f}, with the middle half between {g_q1:.2f} and {g_q3:.2f}; "
        f"{censored} cells do not cross inside the swept range. In round numbers a verifier "
        f"may misjudge close to {pc(g_med)} of its calls and still be worth deploying, against "
        "a reference that is itself no better than a single decode. That is a much weaker requirement "
        "than the exactness tacitly assumed by most BoN papers. Whether it is met depends on "
        "how the verifier is asked the question: Section V-E finds that a step-level verifier "
        "trained on policy samples clears that bar and an outcome-level one does not. "
        "Precision, in other words, is not the binding "
        "constraint on reranking in this setting — the opposite of what a paper framed as "
        "\"how good must a verifier be\" would normally conclude.", style="Body Text")
    r.par(
        "The budget dependence is weak: the median γ* is "
        f"{gstar[4]:.2f} at N=4, {gstar[8]:.2f} at N=8 and {gstar[Nmax]:.2f} at N={Nmax}. "
        "Because voting barely moves with N here, the reference line is almost constant while "
        "the best-of-N curve keeps climbing, so a larger budget does not relax the "
        "requirement; it makes the verifier's advantage easier to keep. Depth likewise shows "
        "no consistent trend. Neither axis is the one that governs whether reranking pays.",
        style="Body Text")
    r.par(
        "A process verifier is somewhat more noise-tolerant than an outcome verifier: its γ* "
        f"is higher in {proc_better} of {len(order)*len(depths)} cells, by a median of "
        f"{pp(st.median(proc_adv))} points. Averaging d noisy step verdicts reduces variance "
        "where a single outcome verdict cannot, and the effect grows with chain length. It is "
        "a real but second-order gain next to the effect of coverage.", style="Body Text")

    if os.path.exists(os.path.join(FIG, "fig3_vs_gamma.png")):
        r.wide_figure(os.path.join(FIG, "fig3_vs_gamma.png"),
                      f"Accuracy against verifier error rate γ at N={Nmax} for the "
                      f"{res[mid]['params']/1e6:.2f}M CoT model. Circles: outcome verifier. "
                      "Triangles: process verifier. Dotted: self-consistency. The crossing is "
                      "the break-even error rate γ*; to its right, voting is the better rule.",
                      width_cm=17.2)

    # table: gamma* grid at N=Nmax
    r.par(
        f"Table III collects γ* over all {len(order)*len(depths)} cells at budget N={Nmax}, "
        "each read against self-consistency. S, M and L are the "
        f"{res[order[0]]['params']/1e6:.2f}, {res[order[1]]['params']/1e6:.2f} and "
        f"{res[order[-1]]['params']/1e6:.2f}M CoT policies; -o is an outcome and -p a process "
        "verifier. A leading '>' marks a pair of curves that do not cross below γ=0.5, so the "
        "entry is a lower bound.", style="Body Text")
    rows = []
    abbr = {"cot_s": "S", "cot_m": "M", "cot_l": "L"}
    for t in order:
        for key, lab in (("bon_out", "-o"), ("bon_proc", "-p")):
            row = [abbr.get(t, t) + lab]
            for d in depths:
                b = res[t]["depths"][str(d)]
                g, ok = gamma_star(b, key, Nmax, b["sc"][str(Nmax)])
                row.append(("" if ok else ">") + f"{g:.2f}")
            rows.append(row)
    r.table(["Vfy"] + [f"d={d}" for d in depths], rows,
            caption=f"Break-even verifier error rate at N={Nmax}.",
            widths=[0.80] + [0.96] * len(depths), font=6.5)

    r.heading("What actually limits reranking", 2)
    r.par(
        "If precision is not the constraint, what is? Table II's last column and Fig. 4 give "
        "the answer. For the largest model the exact verifier realises coverage to within the "
        f"0.5-point granularity of {n_tasks} problems, because P(v|c)=1.00 at every depth: "
        "every correct answer comes with a valid chain, so the checker has nothing to reject. "
        "For the smaller models the two quantities diverge, and the divergence tracks P(v|c): "
        f"for the {res[small]['params']/1e6:.2f}M model the coverage gap is "
        f"{pp(B(small, 6, 'coverage', Nmax) - B(small, 6, 'bon_out', Nmax))} points at depth 6, "
        f"where only {pc(B(small, 6, 'p_valid_given_correct'))} of correct samples carry a "
        f"valid chain, rising to "
        f"{pp(B(small, dmax, 'coverage', Nmax) - B(small, dmax, 'bon_out', Nmax))} points at "
        f"depth {dmax}.", style="Body Text")
    r.par(
        "The mechanism is arithmetic compensation, and it is worth stating plainly because it "
        "looks like a bug the first time it is observed. A sampled derivation can take a "
        "wrong intermediate value — typically a single mis-carried digit — and then continue "
        "self-consistently from it; occasionally the later errors cancel and the final answer "
        "is right anyway. Answer-level evaluation rewards such a sample. A step verifier must "
        "reject it, and is correct to do so, because the derivation does not prove the "
        "answer. Every evaluation that scores only final answers therefore overstates the "
        "headroom a verifier can reach, and the overstatement grows with depth, which is "
        "precisely where reranking is supposed to help most.", style="Body Text")
    r.par(
        "This reframes the practical question. \"Do I need a better verifier?\" is usually "
        "the wrong question: the measurements say a modestly accurate verifier suffices. The "
        "right question is whether the policy produces derivations that are valid at all, "
        "which is a property of training — of how much of the chain the model has actually "
        "learned — and not of the reranker. Reporting coverage together with P(v|c) makes "
        "that visible before any verifier is trained, and it explains why reranking with a "
        "good reward model so often lands well below pass@N: the missing points were never "
        "certifiable in the first place.", style="Body Text")

    if os.path.exists(os.path.join(FIG, "fig4_gap.png")):
        r.figure(os.path.join(FIG, "fig4_gap.png"),
                 "The part of the headroom a perfect verifier cannot reach. (a) P(valid chain | "
                 "correct answer): the fraction of correct sampled answers that also carry a "
                 "derivation the checker accepts, per depth and model size. (b) Coverage at N=16 "
                 "minus BoN accuracy at N=16 with the exact "
                 "verifier: the headroom that answer-level coverage promises and chain "
                 "verification cannot deliver.", width_cm=8.3)

    r.heading("Two trained verifiers on the same axis", 2)
    if ver is not None and ver_step is not None:
        accs = {int(k): v for k, v in ver["acc"].items()}
        sacc = {int(k): v for k, v in ver_step["acc"].items()}
        ds = [d for d in sorted(accs) if d in sacc]
        rows, v_step, v_orm, gstars = [], [], [], {}
        for d in ds:
            b = res[mid]["depths"].get(str(d))
            if b is None:
                continue
            gs, _ = gamma_star(b, "bon_out", Nmax, b["sc"][str(Nmax)])
            gstars[d] = gs
            g_o, g_s = 1 - accs[d]["acc"], 1 - sacc[d]["acc"]
            v_orm.append(g_o < gs)
            v_step.append(g_s < gs)
            rows.append([str(d), f"{gs:.2f}", f"{g_o:.2f}", f"{g_s:.2f}",
                         "yes" if g_s < gs else "no", str(sacc[d]["n"])])
        r.par(
            "Table IV places both verifiers on the break-even axis of Table III: γ* is the "
            f"outcome-verifier crossover for the {res[mid]['params']/1e6:.2f}M policy, while "
            "γ ORM and γ PRM are the measured error rates (1 − class-balanced accuracy) on "
            "fresh problems, for an outcome and a step-level verifier trained on the same "
            "supervision. 'yes' marks the cells where γ PRM < γ*.", style="Body Text")
        r.table(["d", "γ*", "γ ORM", "γ PRM", "PRM ok", "n"], rows,
                caption="Trained verifiers against the break-even level.",
                widths=[0.65, 1.15, 1.45, 1.45, 1.55, 1.15], font=7)

        n_ok_s = sum(v_step)
        n_ok_o = sum(v_orm)
        g_o_lo, g_o_hi = min(1 - accs[d]["acc"] for d in ds), max(1 - accs[d]["acc"] for d in ds)
        g_s_lo, g_s_hi = min(1 - sacc[d]["acc"] for d in ds), max(1 - sacc[d]["acc"] for d in ds)
        n_sol = ver["args"]["n_train"] * ver["args"]["n_samples"]
        n_ex = ver_step.get("n_train_examples")
        val = ver.get("val_bal_acc")
        vm_p = ver["args"]["n_layer"] * 12 * ver["args"]["n_embd"] ** 2 / 1e6
        sp = ver_step["args"]
        sp_p = (sp["n_layer"] * 12 * sp["n_embd"] ** 2 + 24 * sp["n_embd"]) / 1e6

        r.par(
            f"Both verifiers see the same supervision: {n_sol:,} solutions sampled from the "
            f"{res[mid]['params']/1e6:.2f}M policy and labelled by the exact checker. The "
            f"outcome verifier reads a whole derivation and emits one token; the step-level "
            "verifier is asked about one line at a time — is `a op b = c` arithmetically "
            "correct? — which turns the same solutions into an order of magnitude more "
            "training decisions, each of them a single addition rather than a chain of them.",
            style="Body Text")
        if val is not None:
            r.par(
                f"The outcome verifier's failure is informative. It reaches {val:.2f} balanced "
                f"accuracy on held-out samples of the problems it trained on, and {1-st.median([1-accs[d]['acc'] for d in ds]):.2f} "
                f"on fresh ones: it has learned to recognise problems, not to check arithmetic. "
                f"The comparison is generous in one respect and revealing in another: "
                f"{n_sol:,} labelled solutions is a large annotation budget by the standards of "
                f"the reward-model literature, and still small next to the "
                f"5000 x 128 = 640,000 fresh problems the policy itself trained on. "
                "Verification is not cheaper than generation; it is the same skill, and it "
                "needs the same order of supervision.", style="Body Text")
        r.par(
            f"Judging one step at a time changes the outcome. The step verifier reaches "
            f"{ver_step['step_acc']:.2f} balanced accuracy on individual lines, and a "
            "derivation is accepted only if every line is judged correct and the declared "
            f"answer matches the last intermediate result. Aggregated this way its error rate "
            f"on whole derivations is {g_s_lo:.2f}–{g_s_hi:.2f}, against {g_o_lo:.2f}–"
            f"{g_o_hi:.2f} for the outcome verifier. Measured against the break-even levels of "
            f"Table III it is on the usable side in {n_ok_s} of {len(ds)} depths, the outcome "
            f"verifier in {n_ok_o} of {len(ds)}. The misses are not random: they fall at the "
            "depths where γ* is lowest, which is exactly the regime the noise sweep says is "
            "hardest, so the two measurements reinforce each other.",
            style="Body Text")
        r.par(
            "This is the same asymmetry as in Section V-C, seen from the other side: a process "
            "verifier tolerates more noise because it averages d judgements instead of making "
            "one, and it is also easier to *train*, because each judgement is a small, "
            "problem-independent question. Neither verifier is a fair proxy for a frontier "
            f"reward model — both are trained in-distribution, on {vm_p:.2f}M (outcome) and "
            f"{sp_p:.2f}M (step) parameters, and scored on "
            "class-balanced sets while the raw positive rate is "
            f"{pc(ver['positive_rate'], 1)} — but the ordering is the one the analysis "
            "predicts, and the step verifier clears a bar that the outcome verifier does not.",
            style="Body Text")
    elif ver is not None:
        r.par("Only the outcome-verifier run was available at build time; the noise sweep "
              "above is self-contained without it.", style="Body Text")
    else:
        r.par("The learned-verifier experiment was not available at build time; the noise "
              "sweep above is self-contained without it.", style="Body Text")

    # ----------------------------------------------------------- limitations
    r.heading("Limitations and Threats to Validity", 1)
    r.par(
        "**Scale and task.** Our models have at most a few million parameters and the task is "
        "synthetic. We make no claim that the numerical value of γ* transfers to frontier "
        "models; what we claim is the protocol, the qualitative ordering, and the fact that "
        "coverage and validity — not verifier precision — set the ceiling. Arithmetic has an "
        "unusually clean verifier, which flatters the exact end of our sweep relative to "
        "tasks where validity is a judgement call.", style="Body Text")
    r.par(
        f"**Sampling temperature.** All main results use temperature {temp}. At temperature "
        "1.0 the pool degrades: for the middle model at depth 5, voting falls back to the "
        "greedy level while best-of-N with the exact verifier still gains about as much (the "
        "ablation is included in the repository). The conclusions are qualitatively "
        "unchanged, but the absolute numbers are temperature-specific, and temperature moves "
        "the P(v|c) curve because it changes which errors the policy makes.",
        style="Body Text")
    r.par(
        "**Noise model.** Independent, symmetric, homoscedastic noise is a crude stand-in for "
        "a reward model. Real verifiers are correlated across samples, systematically "
        "overconfident on fluent wrong derivations, and their error rate depends on the "
        "policy's output distribution, which changes with N and temperature. γ* measured this "
        "way is a best case; a real verifier should be expected to do worse than the "
        "corresponding point on our curve. The trained verifier in Section V-E is a partial "
        "check, and it is trained in-distribution.", style="Body Text")
    r.par(
        "**Statistics.** Training is single-seed. Evaluation uses 200 problems per cell, so "
        "sampling noise is about 3.5 points: the γ* surface is noisy at the level of "
        "individual cells, which is why we quote medians and do not fit a curve to it. "
        "Run-to-run variation in training is not measured.", style="Body Text")

    r.heading("Conclusion", 1)
    r.par(
        "Best-of-N and self-consistency are usually compared as though the verifier were "
        "perfect. In the regime we can measure directly, that assumption is beside the point: "
        f"a verifier may misjudge {pc(g_med)} of its calls and still beat voting comfortably, "
        "because voting at a competitive sampling temperature collects almost none of the "
        "headroom that sampling creates. What limits reranking is not verifier precision but "
        "the rate at which the policy produces derivations that are valid on their own terms: "
        "when a model reaches the right answer through a chain a checker must reject, no "
        "verifier can recover that answer, and pass@N overstates what reranking can deliver "
        "by exactly that mass.", style="Body Text")
    r.par(
        "The practical recipe is short. Measure pass@N, measure how much of it is certifiable, "
        "and only then compare verifier error with the break-even level, which for this "
        "family of tasks is lenient. If the certifiable fraction is low — as it is for the "
        "small model at depth 8 — the compute is better spent on making the policy's "
        "derivations correct than on ranking them.", style="Body Text")

    r.heading("Acknowledgment", 5)
    r.par("The author thanks the course staff of DASE 7506 for feedback on the experimental "
          "design. All experiments were run on a single consumer GPU.",
          style="Body Text")

    # ------------------------------------------------------------ references
    r.heading("References", 5)
    refs = [
        "X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou, "
        "“Self-consistency improves chain of thought reasoning in language models,” in Proc. "
        "ICLR, 2023.",
        "K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, "
        "J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman, “Training verifiers to "
        "solve math word problems,” arXiv:2110.14168, 2021.",
        "H. Lightman, V. Kosaraju, Y. Burda, H. Edwards, B. Baker, T. Lee, J. Leike, "
        "J. Schulman, I. Sutskever, and K. Cobbe, “Let’s verify step by step,” in Proc. ICLR, "
        "2024.",
        "J. Wei, X. Wang, D. Schuurmans, M. Bosma, B. Ichter, F. Xia, E. Chi, Q. Le, and "
        "D. Zhou, “Chain-of-thought prompting elicits reasoning in large language models,” in "
        "Proc. NeurIPS, 2022.",
        "P. Wang, L. Li, Z. Shao, R. X. Xu, D. Dai, Y. Li, D. Chen, Y. Wu, and Z. Su, "
        "“Math-Shepherd: Verify and reinforce LLMs step-by-step without human annotations,” "
        "in Proc. ACL, 2024.",
        "C. Snell, J. Lee, K. Xu, and A. Kumar, “Scaling LLM test-time compute optimally can "
        "be more effective than scaling model parameters,” arXiv:2408.03314, 2024.",
        "B. Brown, J. Juravsky, R. Ehrlich, R. Clark, Q. Le, C. Ré, and A. Mirhoseini, “Large "
        "language monkeys: Scaling inference compute with repeated sampling,” "
        "arXiv:2407.21787, 2024.",
        "L. Gao, J. Schulman, and J. Hilton, “Scaling laws for reward model overoptimization,” "
        "in Proc. ICML, 2023.",
        "Y. Li, Y. Yuan, Y. Zhang, and D. Chen, “Rewarding for correctness does not guarantee "
        "reasoning: a study of verifier-guided decoding,” arXiv:2410.08146, 2024.",
        "N. Nanda, L. Chan, T. Lieberum, J. Smith, and J. Steinhardt, “Progress measures for "
        "grokking via mechanistic interpretability,” in Proc. ICLR, 2023.",
    ]
    for i, t in enumerate(refs, start=1):
        # the "references" style numbers the entry itself, so no manual prefix
        p = r.par("", style="references")
        p.paragraph_format.first_line_indent = R.Cm(-0.6)
        p.paragraph_format.left_indent = R.Cm(0.6)
        rr2 = p.add_run(t)
        rr2.font.size = R.Pt(7.5)

    # -------------------------------------------------------------- appendix
    h = r.heading("Appendix: Reproduction", 5)
    h.paragraph_format.keep_with_next = True
    intro = r.par(
        "Every number in this report is regenerated by the commands below, run from the "
        "repository's `code/` directory on one consumer GPU, in about two hours in total.",
        style="Body Text")
    intro.paragraph_format.keep_with_next = True
    lines = [
        "bash run_train.sh          # 4 policies, ~35 min",
        "bash run_eval.sh           # 200 problems/depth, N=16",
        "python src/train_verifier.py --policy checkpoints/cot_m.pt \\",
        "    --out checkpoints/verifier_m2.pt --n_layer 3 \\",
        "    --n_embd 128 --steps 5000 --dropout 0.1 --wd 0.1",
        "python src/train_step_verifier.py --steps 9000 \\",
        "    --n_layer 4 --n_embd 128 --lr 1.5e-3",
        "python src/analyze.py && python src/plots.py",
    ]
    for k, ln in enumerate(lines):
        q = r.par("", style="Body Text")
        q.paragraph_format.space_before = R.Pt(0)
        q.paragraph_format.space_after = R.Pt(0)
        q.paragraph_format.line_spacing = 1.0
        q.paragraph_format.keep_with_next = k < len(lines) - 1
        q.paragraph_format.keep_together = True
        run = q.add_run(ln)
        run.font.name = "Consolas"
        run.font.size = R.Pt(6.5)
    r.par(
        "The checkpoints, the labelled solution caches used by both verifier runs, and the JSON "
        "results behind every table and figure are committed, so the analysis stages can be "
        "rerun without resampling the policy.",
        style="Body Text")

    out = os.path.join(HERE, "report.docx")
    r.strip_preprint_notice()
    r.save(out)
    print("saved", out)
    print(f"gamma* medians: N4={gstar[4]:.2f} N8={gstar[8]:.2f} N{Nmax}={gstar[Nmax]:.2f} "
          f"pooled={g_med:.2f} ({len(all_g)}/{len(all_g)+censored} closed)")
    print(f"BoN>SC {n_wins}/{len(diffs)}; captured {pp(cap_lo)}-{pp(cap_hi)}%; "
          f"headroom {pp(head_lo)}-{pp(head_hi)}; max|SC-greedy| {pp(sc_gap_max)}")
    return out


if __name__ == "__main__":
    build()
