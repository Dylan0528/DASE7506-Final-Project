"""Figures from results/*.json (pure matplotlib, no LaTeX needed)."""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 400, "savefig.dpi": 400, "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 7.5,
    "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6.4,
    "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "axes.linewidth": 0.6,
    "lines.linewidth": 1.1, "lines.markersize": 3.2, "legend.handlelength": 1.7,
    "legend.borderpad": 0.3, "legend.labelspacing": 0.25,
})

C_BLUE = "#1f5fa8"
C_ORANGE = "#d98218"
C_RED = "#b2311f"
C_GREY = "#555555"
C_GREEN = "#2e7d4f"


def top_N(res, tag):
    """Largest sampling budget present for a tag (16 for the reported runs).

    Read from the data so the figures still render after a cheaper re-run
    with a smaller MAXN.
    """
    blk = res[tag]["depths"]
    d0 = sorted(blk, key=int)[0]
    return str(max(int(k) for k in blk[d0]["coverage"]))



def load(paths):
    out = {}
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        out[d["tag"]] = d
    return out


def depths_of(res):
    d0 = next(iter(res.values()))
    return sorted(int(k) for k in d0["depths"])


def fig_depth(res, out):
    depths = depths_of(res)
    tags = [t for t in ("cot_s", "cot_m", "cot_l") if t in res]
    cols = dict(zip(tags, (C_BLUE, C_ORANGE, C_RED)))
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.25))

    ax = axes[0]
    if "direct_m" in res:
        ys = [res["direct_m"]["depths"][str(d)]["greedy"] for d in depths]
        ax.plot(depths, ys, "s:", color=C_GREY,
                label=f"direct answer ({res['direct_m']['params']/1e6:.1f}M)")
    for t in tags:
        ys = [res[t]["depths"][str(d)]["greedy"] for d in depths]
        ax.plot(depths, ys, "o-", color=cols[t],
                label=f"CoT, {res[t]['params']/1e6:.2f}M")
    ax.set_xlabel("chain depth $d$")
    ax.set_ylabel("greedy accuracy")
    ax.set_ylim(-0.03, 1.0)
    ax.set_title("(a) a scratchpad is necessary", loc="left")
    ax.grid(alpha=0.22, lw=0.4)
    ax.legend(frameon=False, loc="lower left")

    ax = axes[1]
    for t in tags:
        blk = res[t]["depths"]
        N = top_N(res, t)
        ys = [blk[str(d)]["coverage"][N] for d in depths]
        gs = [blk[str(d)]["greedy"] for d in depths]
        ax.plot(depths, ys, "^-", color=cols[t], label=f"coverage@{N}, {res[t]['params']/1e6:.2f}M")
        ax.plot(depths, gs, "o--", color=cols[t], alpha=0.55)
    ax.set_xlabel("chain depth $d$")
    ax.set_ylabel("accuracy")
    ax.set_ylim(-0.03, 1.0)
    ax.set_title(f"(b) sampling headroom (solid: N={top_N(res, tags[0])}, dashed: greedy)",
                 loc="left")
    ax.grid(alpha=0.22, lw=0.4)
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.4, borderaxespad=0.25,
              frameon=True, facecolor="white", edgecolor="0.8", framealpha=0.9)
    fig.tight_layout(pad=0.35)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_vs_N(res, out, tag="cot_m", ds=(2, 5, 8)):
    depths = [d for d in ds if str(d) in res.get(tag, {}).get("depths", {})]
    if not depths:
        return
    fig, axes = plt.subplots(1, len(depths), figsize=(6.7, 2.05), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, depths):
        blk = res[tag]["depths"][str(d)]
        Ns = sorted(int(k) for k in blk["sc"])
        ax.plot(Ns, [blk["coverage"][str(n)] for n in Ns], "^-", color=C_GREEN, label="coverage")
        ax.plot(Ns, [blk["bon_out"]["0.0"][str(n)] for n in Ns], "o-", color=C_BLUE,
                label="best-of-$N$ (exact verifier)")
        ax.plot(Ns, [blk["sc"][str(n)] for n in Ns], "s--", color=C_ORANGE, label="self-consistency")
        ax.axhline(blk["greedy"], color=C_GREY, ls=":", lw=0.9, label="greedy")
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns)
        ax.set_xticklabels(Ns)
        ax.set_xlabel("samples $N$")
        ax.set_title(f"$d$={d}", loc="left")
        ax.grid(alpha=0.22, lw=0.4)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.35)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_vs_gamma(res, out, tag="cot_m", ds=(2, 5, 8), N=None):
    depths = [d for d in ds if str(d) in res.get(tag, {}).get("depths", {})]
    if not depths:
        return
    N = str(N) if N is not None else top_N(res, tag)
    fig, axes = plt.subplots(1, len(depths), figsize=(6.7, 2.1), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, depths):
        blk = res[tag]["depths"][str(d)]
        gs = sorted(float(g) for g in blk["bon_out"])
        ax.plot(gs, [blk["bon_out"][str(g)][N] for g in gs], "o-", color=C_BLUE,
                label="outcome verifier")
        ax.plot(gs, [blk["bon_proc"][str(g)][N] for g in gs], "^--", color=C_RED,
                label="process verifier")
        ax.axhline(blk["sc"][N], color=C_ORANGE, ls=":", lw=1.0, label="self-consistency")
        ax.set_xlabel(r"verifier error rate $\gamma$")
        ax.set_title(f"$d$={d}, $N$={N}", loc="left")
        ax.grid(alpha=0.22, lw=0.4)
    axes[0].set_ylabel("accuracy")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(pad=0.35)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_gap(res, out):
    """Coverage - BoN(0): what a perfect step verifier cannot reach."""
    tags = [t for t in ("cot_s", "cot_m", "cot_l") if t in res]
    depths = depths_of(res)
    cols = dict(zip(tags, (C_BLUE, C_ORANGE, C_RED)))
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.5), sharex=True)
    ax = axes[0]
    for t in tags:
        blk = res[t]["depths"]
        ys = [blk[str(d)]["p_valid_given_correct"] for d in depths]
        ax.plot(depths, ys, "o-", color=cols[t], label=f"{res[t]['params']/1e6:.2f}M")
    ax.set_ylabel("$P(\\mathrm{valid}\\mid\\mathrm{correct})$")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("(a) correct answers with invalid chains", loc="left")
    ax.grid(alpha=0.22, lw=0.4)
    ax.legend(frameon=False, loc="lower left", ncol=3)

    ax = axes[1]
    for t in tags:
        blk = res[t]["depths"]
        N = top_N(res, t)
        ys = [blk[str(d)]["coverage"][N] - blk[str(d)]["bon_out"]["0.0"][N] for d in depths]
        ax.plot(depths, ys, "s-", color=cols[t], label=f"{res[t]['params']/1e6:.2f}M")
    ax.set_xlabel("chain depth $d$")
    ax.set_ylabel(f"coverage@{top_N(res, tags[0])} $-$ BoN@{top_N(res, tags[0])}")
    ax.set_title("(b) headroom a perfect verifier cannot reach", loc="left")
    ax.grid(alpha=0.22, lw=0.4)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_heatmap(res, out, tag="cot_m"):
    if tag not in res:
        tag = sorted(res)[0]
    ds = [d for d in (2, 4, 6, 8) if str(d) in res[tag]["depths"]]
    fig, axes = plt.subplots(1, len(ds), figsize=(6.8, 1.75))
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, ds):
        blk = res[tag]["depths"][str(d)]
        gs = sorted(float(g) for g in blk["bon_out"])
        Ns = sorted(int(n) for n in blk["bon_out"][str(gs[0])])
        M = np.array([[blk["bon_out"][str(g)][str(n)] - blk["sc"][str(n)] for g in gs] for n in Ns])
        vmax = max(0.05, np.abs(M).max())
        im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=[min(gs), max(gs), -0.5, len(Ns) - 0.5], origin="lower")
        ax.set_title(f"$d$={d}", loc="left")
        ax.set_xlabel(r"$\gamma$")
        ax.set_yticks(range(len(Ns)))
        ax.set_yticklabels(Ns)
        ax.tick_params(labelsize=6)
    axes[0].set_ylabel("samples $N$")
    cb = fig.colorbar(im, ax=list(axes), fraction=0.02, pad=0.012)
    cb.set_label("BoN $-$ SC", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(here, "..", "results"))
    ap.add_argument("--figures", default=os.path.join(here, "..", "figures"))
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    res = load(glob.glob(os.path.join(args.results, "eval_*.json")))
    if not res:
        raise SystemExit("no eval_*.json found")
    print("tags:", sorted(res))
    f = args.figures
    fig_depth(res, os.path.join(f, "fig1_depth.png"))
    fig_vs_N(res, os.path.join(f, "fig2_vs_N.png"))
    fig_vs_gamma(res, os.path.join(f, "fig3_vs_gamma.png"))
    fig_gap(res, os.path.join(f, "fig4_gap.png"))
    fig_heatmap(res, os.path.join(f, "fig5_heatmap.png"))
    print("wrote figures to", f)


if __name__ == "__main__":
    main()
