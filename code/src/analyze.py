"""Derive the paper's headline numbers from results/*.json."""

from __future__ import annotations

import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def load():
    out = {}
    for p in sorted(glob.glob(os.path.join(RES, "eval_*.json"))):
        with open(p) as f:
            d = json.load(f)
        out[d["tag"]] = d
    return out


def gamma_star(block, key, N, ref):
    gs = sorted(float(g) for g in block[key])
    xs = [block[key][str(g)][str(N)] for g in gs]
    if xs[0] <= ref:
        return 0.0, False, "below"
    for i in range(1, len(gs)):
        if xs[i] <= ref:
            x0, x1, g0, g1 = xs[i - 1], xs[i], gs[i - 1], gs[i]
            if x0 == x1:
                return g0, True, "cross"
            return g0 + (x0 - ref) * (g1 - g0) / (x0 - x1), True, "cross"
    return gs[-1], False, "above"


def budgets(d):
    """Sampling budgets present in a result file, largest first.

    Read from the data rather than hard-coded, so the script also works on a
    quick re-run with a smaller MAXN.
    """
    first = d["depths"][sorted(d["depths"], key=int)[0]]
    return sorted((int(k) for k in first["sc"]), reverse=True)


def main():
    res = load()
    tags = [t for t in ("cot_s", "cot_m", "cot_l") if t in res]
    for t in tags + (["direct_m"] if "direct_m" in res else []):
        d = res[t]
        N = str(max(budgets(d)))
        print(f"\n=== {t}  params={d['params']:,}  fmt={d['fmt']}  N={N} ===")
        hdr = (f"{'d':>2} {'greedy':>6} {'SC'+N:>6} {'BoNout':>6} {'BoNproc':>7} "
               f"{'cov':>5} {'samp':>5} {'valid':>5} {'p(v|c)':>6}")
        print(hdr)
        for k in sorted(d["depths"], key=int):
            b = d["depths"][k]
            bo = b["bon_out"]["0.0"][N]
            bp = b["bon_proc"]["0.0"][N] if b["bon_proc"]["0.0"] else float("nan")
            print(f"{k:>2} {b['greedy']:6.3f} {b['sc'][N]:6.3f} {bo:6.3f} {bp:7.3f} "
                  f"{b['coverage'][N]:5.3f} {b['sample_correct']:5.3f} {b['sample_valid']:5.3f} "
                  f"{b['p_valid_given_correct']:6.2f}")

    grid = budgets(res[tags[0]])[:3]
    print("\n=== gamma* (outcome verifier vs SC), "
          + " / ".join(f"N={n}" for n in grid) + " ===")
    for t in tags:
        print(f"-- {t}")
        for N in grid:
            row = []
            for k in sorted(res[t]["depths"], key=int):
                b = res[t]["depths"][k]
                g, ok, where = gamma_star(b, "bon_out", N, b["sc"][str(N)])
                row.append(f"d{k}:{g:.2f}{'' if ok else ('>' if where == 'above' else '<')}")
            print(f"   N={N:<2} " + "  ".join(row))

    top = str(max(budgets(res[tags[0]])))
    print(f"\n=== gamma* (process verifier vs SC), N={top} ===")
    for t in tags:
        row = []
        for k in sorted(res[t]["depths"], key=int):
            b = res[t]["depths"][k]
            g, ok, where = gamma_star(b, "bon_proc", int(top), b["sc"][top])
            row.append(f"d{k}:{g:.2f}{'' if ok else ('>' if where == 'above' else '<')}")
        print(f"   {t}  " + "  ".join(row))

    print(f"\n=== headroom (BoN(0) - greedy) and (cov - BoN(0)), N={top} ===")
    for t in tags:
        b = res[t]["depths"]
        h = [f"d{k}:{b[k]['bon_out']['0.0'][top] - b[k]['greedy']:+.3f}" for k in sorted(b, key=int)]
        g = [f"d{k}:{b[k]['coverage'][top] - b[k]['bon_out']['0.0'][top]:+.3f}" for k in sorted(b, key=int)]
        print(f"   {t} headroom " + " ".join(h))
        print(f"   {t} gap      " + " ".join(g))


if __name__ == "__main__":
    main()
