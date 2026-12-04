"""Confirmatory analysis (protocol section 8). Written and frozen before the confirmatory run.
    python analyze.py      -> results_tests.csv, results_conditions.csv, results_meta.json in OUT
Unit of analysis: the network. 1 line = 0.1 log10 unit of threshold optotype size.
"""
import os, sys, json, glob
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from conditions import SETS, OUT, BLUR_LEVELS, S_OF, bname

ALPHA, MARGIN = 0.05, 0.2
rng = np.random.default_rng(20261203)


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUT, "treat", "*.json"))):
        r = json.load(open(f)); d0, d1, d2 = r["day0"], r["day120"], r["day240"]
        rows.append(dict(set=r["set"], seed=r["seed"], branch=r["branch"],
                         A0=d0["A"]["thr"], F0=d0["F"]["thr"], A120=d1["A"]["thr"], F120=d1["F"]["thr"], A240=d2["A"]["thr"], F240=d2["F"]["thr"],
                         censored=int(d0["A"]["censored"] or d0["F"]["censored"] or d2["A"]["censored"] or d2["F"]["censored"])))
    df = pd.DataFrame(rows)
    df["gain"] = (df.A0 - df.A240) * 10            # amblyopic-eye gain, lines
    df["gain120"] = (df.A0 - df.A120) * 10
    df["dF"] = (df.F240 - df.F0) * 10              # fellow-eye change, lines (positive = worse)
    df["deficit0"] = (df.A0 - df.F0) * 10
    df["resid"] = (df.A240 - df.F240) * 10
    return df


def ci(d, level=0.95):
    d = np.asarray(d, float); n = len(d); se = d.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return d.mean() - h, d.mean() + h


def one_sided(d, null, direction):
    d = np.asarray(d, float)
    return float(stats.ttest_1samp(d, null, alternative=direction).pvalue)


def tost(d, margin):
    d = np.asarray(d, float)
    return max(one_sided(d, -margin, "greater"), one_sided(d, margin, "less"))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


TESTS = []


def add(tid, family, label, kind, d=None, null=0.0, margin=MARGIN, p=None, est=None, lo=None, hi=None, n=None, note=""):
    """kind: 'greater' / 'less' (difference from `null` in that direction) or 'equiv' (within +-margin)."""
    if d is not None:
        d = np.asarray(d, float); d = d[~np.isnan(d)]; n = len(d); est = d.mean(); lo, hi = ci(d)
        p = tost(d, margin) if kind == "equiv" else one_sided(d, null, kind)
        lo90, hi90 = ci(d, 0.90)
        wil = float(stats.wilcoxon(d - null).pvalue) if (kind != "equiv" and np.any(d != null)) else np.nan
        sd = d.std(ddof=1)
    else:
        lo90, hi90, wil, sd = lo, hi, np.nan, np.nan
    TESTS.append(dict(id=tid, family=family, label=label, kind=kind, null=null, margin=margin if kind == "equiv" else np.nan, n=n,
                      estimate=est, sd=sd, ci95_lo=lo, ci95_hi=hi, ci90_lo=lo90, ci90_hi=hi90, p=p, wilcoxon_p_two_sided=wil, note=note))


def verdicts(t):
    t["p_holm"] = np.nan
    for fam, idx in t.groupby("family").groups.items():
        t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].values)
    out = []
    for _, r in t.iterrows():
        if np.isnan(r.p):
            out.append("not testable")
        elif r.p_holm < ALPHA:
            out.append("supported")
        elif r.kind == "equiv" and (r.ci90_lo > r.margin or r.ci90_hi < -r.margin):
            out.append("contradicted")
        elif r.kind == "greater" and r.ci95_hi < r.null:
            out.append("contradicted")
        elif r.kind == "less" and r.ci95_lo > r.null:
            out.append("contradicted")
        else:
            out.append("inconclusive")
    t["verdict"] = out
    return t


def main():
    df = load()
    inc = json.load(open(os.path.join(OUT, "included.json")))
    W = {s: {v: df[df.set == s].pivot(index="seed", columns="branch", values=v) for v in ("gain", "dF", "deficit0", "resid", "A0", "F0")} for s in SETS}
    g, f = W["main"]["gain"], W["main"]["dF"]

    # ---- Part 1: does the model reproduce amblyopia and its treatment?
    add("1.1", "part1", "Deficit after blurred rearing > 1.0 line", "greater", W["main"]["deficit0"]["G"], null=1.0)
    rear_all = {s: pd.DataFrame([dict(seed=seed, **{e: json.load(open(os.path.join(OUT, "rear", f"{s}_{seed}.json")))["day0"][e]["thr"] for e in ("A", "F")})
                                 for seed in SETS[s]["seeds"]]) for s in SETS}
    for s in SETS:
        rear_all[s]["diff"] = (rear_all[s].A - rear_all[s].F) * 10
    # every reared normal network, before the inclusion rule, so that the rule cannot produce the symmetry
    add("1.2", "part1", "Normal rearing, all reared networks (no exclusion): interocular difference within +-0.5 line", "equiv",
        rear_all["normal"]["diff"], margin=0.5)
    add("1.3", "part1", "Glasses only gain > untreated gain", "greater", g["G"] - g["U"])
    add("1.4", "part1", "Residual deficit after glasses only > 0.5 line", "greater", W["main"]["resid"]["G"], null=0.5)
    order = ["G", "P1", "P2", "P4", "P6", "P12"]
    pt = stats.page_trend_test(g[order].values)
    add("1.5", "part1", "Gain increases with daily hours covered (Page trend, 0-1-2-4-6-12 h)", "greater", p=float(pt.pvalue),
        est=float(g["P12"].mean() - g["G"].mean()), lo=np.nan, hi=np.nan, n=len(g), note=f"Page L = {pt.statistic:.0f}; estimate = P12 - G")
    a = (g["P6"] - g["G"]).values; b = (W["normal"]["gain"]["P6"] - W["normal"]["gain"]["G"]).values
    w = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    add("1.6", "part1", "Extra gain from covering (P6 - G) is larger in amblyopic than in normal networks (Welch)", "greater",
        p=float(w.pvalue), est=float(a.mean() - b.mean()), lo=np.nan, hi=np.nan, n=len(a) + len(b), note=f"amblyopic {a.mean():.2f}, normal {b.mean():.2f}")
    add("1.7", "part1", "Fellow-eye change, P6 vs G, within +-0.2 line", "equiv", f["P6"] - f["G"])
    a = W["sev25"]["gain"]["P6"].values; b = W["sev10"]["gain"]["P6"].values
    w = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    add("1.8", "part1", "Gain with P6 is larger after 2.5-px than after 1.0-px rearing blur (Welch)", "greater",
        p=float(w.pvalue), est=float(a.mean() - b.mean()), lo=np.nan, hi=np.nan, n=len(a) + len(b), note=f"2.5 px {a.mean():.2f}, 1.0 px {b.mean():.2f}")

    # ---- Part 2: dose
    conds = list(S_OF); s = np.array([S_OF[c] for c in conds])
    slopes = np.array([np.polyfit(s, row.values, 1)[0] for _, row in g[conds].iterrows()])
    add("2.1", "part2", "Per-network slope of gain on solo-viewing fraction > 0", "greater", slopes)
    add("2.3", "part2", "Covering 2 h (no spontaneous solo viewing) vs glasses with matched solo fraction 1/6: within +-0.2", "equiv", g["P2q0"] - g["Gq017"])
    add("2.4", "part2", "Covering 4 h (no spontaneous solo viewing) vs glasses with matched solo fraction 1/3: within +-0.2", "equiv", g["P4q0"] - g["Gq033"])
    add("2.5", "part2", "Six 1-h sessions vs one 6-h block: within +-0.2", "equiv", g["P6split"] - g["P6"])
    add("2.6", "part2", "Fellow eye sees noise vs covered, 6 h: within +-0.2", "equiv", g["N6"] - g["P6"])
    means = g[conds].mean().values
    r2 = float(np.corrcoef(s, means)[0, 1] ** 2); fit = np.polyfit(s, means, 1)
    boot = []
    for _ in range(5000):
        m = g[conds].values[rng.integers(0, len(g), len(g))].mean(0); boot.append(np.corrcoef(s, m)[0, 1] ** 2)
    r2_lo = float(np.percentile(boot, 2.5))

    # ---- Part 3: mode and cost
    probe = {}
    for seed in g.index:
        r = json.load(open(os.path.join(OUT, "rear", f"main_{seed}.json")))
        probe[seed] = {sg: (r["probe"][str(sg)]["thr"] - r["day0"]["A"]["thr"]) * 10 for sg in BLUR_LEVELS}
    hand = pd.DataFrame(probe).T.mean()                     # mean handicap of the blurred fellow eye, lines (>0: worse than amblyopic eye)
    strong = [sg for sg in BLUR_LEVELS if hand[sg] >= 2.0]; weak = [sg for sg in BLUR_LEVELS if hand[sg] <= 0.0]
    add("3.1", "part3", "Strong fellow blur (handicap >= 2 lines), 6 h, pooled vs covered: within +-0.2", "equiv",
        (g[[bname(sg, 6) for sg in strong]].mean(1) - g["P6"]) if strong else None, p=np.nan if not strong else None, note=f"levels {strong}")
    add("3.2", "part3", "Weak fellow blur (handicap <= 0), 6 h, pooled < covered", "less",
        (g[[bname(sg, 6) for sg in weak]].mean(1) - g["P6"]) if weak else None, p=np.nan if not weak else None, note=f"levels {weak}")
    add("3.3", "part3", "Unrelated optotype to fellow eye > covered, 6 h", "greater", g["X6"] - g["P6"])
    add("3.4", "part3", "Fellow blur 2.5 px all day vs covered all day, gain: within +-0.2", "equiv", g[bname(2.5, 12)] - g["P12"])
    add("3.5", "part3", "Fellow-eye cost of all-day blur exceeds covering by > 0.5 line", "greater", f[bname(2.5, 12)] - f["P12"], null=0.5)
    add("3.6", "part3", "Fellow-eye change, 6 h blur 2.5 px vs covered: within +-0.2", "equiv", f[bname(2.5, 6)] - f["P6"])

    t = verdicts(pd.DataFrame(TESTS))
    t.to_csv(os.path.join(OUT, "results_tests.csv"), index=False)

    cond = df.groupby(["set", "branch"]).agg(n=("gain", "size"), deficit0=("deficit0", "mean"), gain=("gain", "mean"), gain_sd=("gain", "std"),
                                             gain120=("gain120", "mean"), resid=("resid", "mean"), fellow_change=("dF", "mean"), fellow_sd=("dF", "std"),
                                             fellow_max=("dF", "max"), fellow_loss_gt1=("dF", lambda x: int((x > 1).sum())), censored=("censored", "sum")).reset_index()
    cond.to_csv(os.path.join(OUT, "results_conditions.csv"), index=False)

    rep = []
    for fpath in glob.glob(os.path.join(OUT, "rear", "*.json")):
        r = json.load(open(fpath))
        for e in ("A", "F"):
            v = [x[e] for x in r["repeats"]]
            if max(v) < 1.45:
                rep.append(np.std(v, ddof=1) * 10)
    meta = dict(reference_threshold=inc["reference"], inclusion_limit=inc["limit"],
                excluded={k: v["excluded"] for k, v in inc["sets"].items()}, included_n={k: len(v["included"]) for k, v in inc["sets"].items()},
                analysed_n={k: int(W[k]["gain"].shape[0]) for k in SETS},
                rearing_all_seeds={k: dict(n=int(len(v)), failed_rule=int(len(inc["sets"][k]["excluded"])), diff_mean=round(float(v["diff"].mean()), 2),
                                           diff_sd=round(float(v["diff"].std()), 2), diff_min=round(float(v["diff"].min()), 2),
                                           diff_max=round(float(v["diff"].max()), 2)) for k, v in rear_all.items()},
                repeatability_sd_lines=dict(median=float(np.median(rep)), p90=float(np.percentile(rep, 90)), n=len(rep)),
                handicap_lines={str(k): round(float(v), 2) for k, v in hand.items()}, strong_levels=strong, weak_levels=weak,
                dose_linear_fit=dict(intercept=float(fit[1]), slope=float(fit[0]), r2=r2, r2_boot_lo95=r2_lo,
                                     criterion_met=bool(r2 >= 0.90 and r2_lo >= 0.80)),
                dose_condition_means={c: round(float(m), 3) for c, m in zip(conds, means)})
    json.dump(meta, open(os.path.join(OUT, "results_meta.json"), "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(t[["id", "label", "n", "estimate", "ci95_lo", "ci95_hi", "p", "p_holm", "verdict"]].round(3).to_string(index=False))
    print(json.dumps({k: meta[k] for k in ("excluded", "analysed_n", "rearing_all_seeds", "repeatability_sd_lines", "handicap_lines", "strong_levels", "weak_levels", "dose_linear_fit")}))


if __name__ == "__main__":
    main()
