"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Arms: fp (dense CNN) and absmean (the same CNN with absmean-ternary inner layers, STE on latent weights); identical architecture, hence identical parameter count; 20 seeds each.
Split CIFAR-10, 5 tasks, task-incremental, plain fine-tuning. R[i][j] = test accuracy (%) on task j after training task i.
Learning accuracy LA = mean_j R[j][j]; final accuracy ACC = mean_j R[4][j]; forgetting F = mean_{j<4} (R[j][j] - R[4][j]).
Confirmatory (Holm over 2): C1  F(fp) - F(absmean) > +3.0 pp (the ternary network forgets at least 3 pp less; one-sided Welch-Satterthwaite, H0: difference <= 3.0);
C2  LA(absmean) - LA(fp) > -2.0 pp (the ternary network learns each new task at most 2 pp worse; non-inferiority, one-sided, H0: difference <= -2.0). H1 = C1 and C2 both shown.
Exploratory (uncorrected): ACC and forgetting per task, final accuracy difference, divergences."""
import json, math
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SP = yaml.safe_load(open(ROOT / "configs" / "search_space.yaml", encoding="utf-8"))
ARMS = SP["arms"]
F_CUT, LA_MARGIN = 3.0, -2.0


def load(arm):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))]


def vec(arm, field):
    return np.array([r[field] for r in load(arm)], dtype=float)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def diff(a, b):
    est = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = stats.t.ppf(0.975, df)
    return {"est": float(est), "se": se, "df": float(df), "ci95": [float(est - t * se), float(est + t * se)]}


def p_greater(c, shift):
    return float(stats.t.sf((c["est"] - shift) / c["se"], c["df"]))


def fmt(c):
    return f"{c['est']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]"


def main():
    out = {"cells": {}, "confirmatory": {}, "exploratory": {}}
    L = ["Split CIFAR-10 (5 tasks, task-incremental, plain fine-tuning), test accuracy (%), 20 seeds per arm, mean +- std", "",
         "| Arm | Learning acc. LA | Final acc. ACC | Forgetting F | s / run | Diverged | Tuning best val / median val |", "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        cfg = yaml.safe_load(open(ROOT / "configs" / f"best_{a}.yaml", encoding="utf-8"))
        v = lambda f: vec(a, f)
        out["cells"][a] = {f: [float(v(f).mean()), float(v(f).std(ddof=1))] for f in ("learning_acc", "final_acc", "forgetting", "train_seconds")}
        out["cells"][a]["diverged"] = int(vec(a, "diverged").sum())
        m = lambda f: f"{v(f).mean():.2f} +- {v(f).std(ddof=1):.2f}"
        L.append(f"| {a} | {m('learning_acc')} | {m('final_acc')} | {m('forgetting')} | {v('train_seconds').mean():.0f} | {int(vec(a, 'diverged').sum())} | {cfg['val_acc']:.2f} / {cfg['median_val_acc']:.2f} |")
    c1 = diff(vec("fp", "forgetting"), vec("absmean", "forgetting"))
    c2 = diff(vec("absmean", "learning_acc"), vec("fp", "learning_acc"))
    ps = np.array([p_greater(c1, F_CUT), p_greater(c2, LA_MARGIN)]); adj = holm(ps)
    out["confirmatory"] = {"C1": {**c1, "p": float(ps[0]), "p_holm": float(adj[0]), "shown": bool(adj[0] < 0.05)},
                           "C2": {**c2, "p": float(ps[1]), "p_holm": float(adj[1]), "shown": bool(adj[1] < 0.05)}}
    h1 = bool(all(adj < 0.05)); out["h1"] = h1
    L += ["", "Confirmatory contrasts (Holm over 2)", "", "| Contrast | Estimate [95% CI] (pp) | p (one-sided) | p (Holm) | Shown? |", "|---|---|---|---|---|",
          f"| C1: F(fp) - F(absmean), need > +{F_CUT} | {fmt(c1)} | {ps[0]:.4g} | {adj[0]:.4g} | {'yes' if adj[0] < 0.05 else 'no'} |",
          f"| C2: LA(absmean) - LA(fp), need > {LA_MARGIN} | {fmt(c2)} | {ps[1]:.4g} | {adj[1]:.4g} | {'yes' if adj[1] < 0.05 else 'no'} |",
          "", "H1 (C1 and C2 both shown): " + ("**supported**" if h1 else "**not supported**"), "", "Exploratory (uncorrected, 95% CI, pp)", "", "| Quantity | fp - absmean |", "|---|---|"]
    ex = {"final_acc (absmean - fp)": diff(vec("absmean", "final_acc"), vec("fp", "final_acc")), "forgetting (fp - absmean)": c1, "learning_acc (absmean - fp)": c2}
    for k, c in ex.items():
        out["exploratory"][k] = c
        L.append(f"| {k} | {fmt(c)} |")
    L += ["", "Mean accuracy matrix R[i][j] after training task i (rows) on task j (columns), percent", ""]
    for a in ARMS:
        R = np.mean([r["R"] for r in load(a)], axis=0)
        out["cells"][a]["R"] = R.tolist()
        L += [f"{a}:", "", "| after task | t1 | t2 | t3 | t4 | t5 |", "|---|---|---|---|---|---|"]
        for i in range(5):
            L.append(f"| {i + 1} | " + " | ".join("" if np.isnan(R[i][j]) else f"{R[i][j]:.1f}" for j in range(5)) + " |")
        L.append("")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
