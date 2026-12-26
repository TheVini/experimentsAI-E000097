"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Per seed s and size n the penalty is P(n, s) = test accuracy of the dense CNN - test accuracy of the ternary CNN (pp), both trained on the SAME random subset of n images
(the data draw depends on (seed, n) only). Seeds are independent across sizes (new subsets).
Primary: Delta = mean P(50000) - mean P(5000) (pp), Welch-Satterthwaite 95% CI on the two samples of 10 per-seed penalties.
  difference  : the 95% CI excludes (-1, +1), i.e. the lower limit of |Delta| is at least 1.0 pp;
  equivalent  : the 90% CI lies inside (-1, +1) (TOST, alpha 0.05, margin 1.0 pp);
  otherwise inconclusive. H1 is supported only in the first case.
Secondary (same family of one claim, reported with its interval): OLS slope of P on log2(n / 5000) over the 30 per-seed penalties (3 sizes x 10 seeds), times log2(10), as a second
estimate of the change over the 10-fold range, with the middle size as a check of linearity (P(15000) minus the straight line between the extremes).
Exploratory (uncorrected): accuracy of each arm at each size, the penalty at each size with its interval, training accuracy and the gap between training and test accuracy."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SIZES = [5000, 15000, 50000]
MARGIN = 1.0


def load(arm, n, key="acc"):
    out = {}
    for p in sorted((RES / "final").glob(f"{arm}_n{n}_seed*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d["seed"]] = d.get(key)
    return out


def welch(a, b, conf):
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff = b.mean() - a.mean(); t = stats.t.ppf(0.5 + conf / 2, df)
    return diff, se, df, diff - t * se, diff + t * se


def main():
    pen, acc, tra, div = {}, {}, {}, {}
    for n in SIZES:
        dn, tn = load("mlp_adamw", n), load("tern_adamw", n)
        seeds = sorted(set(dn) & set(tn))
        pen[n] = np.array([dn[s] - tn[s] for s in seeds])
        acc[n] = {"mlp_adamw": np.array([dn[s] for s in seeds]), "tern_adamw": np.array([tn[s] for s in seeds])}
        tra[n] = {a: np.array([x if x is not None else np.nan for x in load(a, n, "train_acc").values()]) for a in ("mlp_adamw", "tern_adamw")}
        div[n] = {a: sum(1 for v in load(a, n, "diverged").values() if v) for a in ("mlp_adamw", "tern_adamw")}
    out = {"sizes": SIZES, "margin_pp": MARGIN}
    lines = ["| Training images | dense test acc % | ternary test acc % | penalty (dense - ternary) pp [95% CI] | seeds | diverged (dense, ternary) |", "|---|---|---|---|---|---|"]
    for n in SIZES:
        p = pen[n]; ci = stats.t.interval(0.95, len(p) - 1, loc=p.mean(), scale=stats.sem(p)) if len(p) > 1 else (float("nan"),) * 2
        lines.append(f"| {n} | {acc[n]['mlp_adamw'].mean():.2f} | {acc[n]['tern_adamw'].mean():.2f} | {p.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {len(p)} | {div[n]['mlp_adamw']}, {div[n]['tern_adamw']} |")
        out[str(n)] = {"dense": float(acc[n]["mlp_adamw"].mean()), "ternary": float(acc[n]["tern_adamw"].mean()), "penalty": float(p.mean()), "penalty_ci95": [float(ci[0]), float(ci[1])], "seeds": len(p)}
    lo, hi = SIZES[0], SIZES[-1]
    diff, se, df, l95, u95 = welch(pen[lo], pen[hi], 0.95)
    _, _, _, l90, u90 = welch(pen[lo], pen[hi], 0.90)
    p_val = 2 * stats.t.sf(abs(diff / se), df)
    if min(abs(l95), abs(u95)) >= MARGIN and (l95 > 0) == (u95 > 0):
        verdict = "difference (|change| >= 1.0 pp, 95% CI excludes the margin)"
    elif l90 > -MARGIN and u90 < MARGIN:
        verdict = "equivalent within +-1.0 pp (TOST)"
    else:
        verdict = "inconclusive"
    lines += ["", f"**Primary:** change of the penalty from {lo} to {hi} images: Delta = {diff:+.2f} pp (Welch, 95% CI [{l95:+.2f}, {u95:+.2f}], 90% CI [{l90:+.2f}, {u90:+.2f}], df {df:.1f}, p = {p_val:.4g}); verdict by the pre-registered rule: **{verdict}**.",
              "H1 (|change| >= 1 pp, two-sided): " + ("**supported**" if verdict.startswith("difference") else "**not supported**") + "."]
    out["primary"] = {"delta_pp": float(diff), "ci95": [float(l95), float(u95)], "ci90": [float(l90), float(u90)], "df": float(df), "p": float(p_val), "verdict": verdict}
    x = np.concatenate([np.full(len(pen[n]), math.log2(n / SIZES[0])) for n in SIZES]); y = np.concatenate([pen[n] for n in SIZES])
    r = stats.linregress(x, y); tcrit = stats.t.ppf(0.975, len(x) - 2); span = math.log2(SIZES[-1] / SIZES[0])
    mid = SIZES[1]; line = pen[lo].mean() + (pen[hi].mean() - pen[lo].mean()) * math.log2(mid / lo) / span
    lines += ["", f"Secondary: OLS slope of the per-seed penalty on log2(n/5000) = {r.slope:+.3f} pp per doubling (95% CI [{r.slope - tcrit * r.stderr:+.3f}, {r.slope + tcrit * r.stderr:+.3f}]), i.e. {r.slope * span:+.2f} pp over the 10-fold range (CI [{(r.slope - tcrit * r.stderr) * span:+.2f}, {(r.slope + tcrit * r.stderr) * span:+.2f}]); linearity check: P({mid}) minus the line between the extremes = {pen[mid].mean() - line:+.2f} pp.",
              "", "Exploratory (uncorrected): training accuracy on the (unaugmented) training subset and the generalization gap (train - test, pp)", "", "| Training images | arm | train acc % | test acc % | gap pp |", "|---|---|---|---|---|"]
    out["secondary"] = {"slope_per_doubling": float(r.slope), "slope_ci95": [float(r.slope - tcrit * r.stderr), float(r.slope + tcrit * r.stderr)], "change_over_range": float(r.slope * span), "mid_minus_line": float(pen[mid].mean() - line)}
    for n in SIZES:
        for a in ("mlp_adamw", "tern_adamw"):
            t_, a_ = np.nanmean(tra[n][a]), acc[n][a].mean()
            lines.append(f"| {n} | {a} | {t_:.2f} | {a_:.2f} | {t_ - a_:+.2f} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
