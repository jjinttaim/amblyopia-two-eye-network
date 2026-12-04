"""Post hoc descriptive checks on the confirmatory outputs (added 2026-12-04, after the results were known).
    python posthoc_checks.py    (after run.py and analyze.py; reads the files in OUT)
Thresholds set to 1.45 by the reporting rule ("flagged"; key names keep the protocol's word "cens") and the sensitivity of the
affected numbers, flow of networks, fellow-eye losses in the covering conditions of every set, Welch intervals for tests 1.6 and 1.8.
Not part of the frozen analysis: the 19 pre-specified tests and their verdicts come from analyze.py only."""
import os, sys, json, glob
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analyze
from conditions import SETS, OUT, BLUR_LEVELS, S_OF, bname

V = {}

# ---- flow of networks and runs
inc = json.load(open(os.path.join(OUT, "included.json")))
V["reared_by_set"] = {s: len(SETS[s]["seeds"]) for s in SETS}
V["reared"] = sum(V["reared_by_set"].values())
V["excluded_by_set"] = {s: len(inc["sets"][s]["excluded"]) for s in SETS}
V["excluded"] = sum(V["excluded_by_set"].values())
V["treated_by_set"] = {s: len(inc["sets"][s]["included"]) for s in SETS}
V["treated"] = sum(V["treated_by_set"].values())
V["unused"] = V["reared"] - V["excluded"] - V["treated"]
for s in SETS:                                             # treated networks = the first n passing networks in seed order
    passed = [seed for seed in SETS[s]["seeds"] if seed not in inc["sets"][s]["excluded"]]
    assert inc["sets"][s]["included"] == passed[:SETS[s]["n"]], s
V["runs_formula"] = " + ".join(f"{V['treated_by_set'][s]} × {len(SETS[s]['branches'])}" for s in SETS)
V["runs"] = sum(V["treated_by_set"][s] * len(SETS[s]["branches"]) for s in SETS)

# ---- every threshold of every run, with its flag (threshold set to 1.45 by the reporting rule)
rows = []
files = sorted(glob.glob(os.path.join(OUT, "treat", "*.json")))
assert len(files) == V["runs"], (len(files), V["runs"])
for f in files:
    r = json.load(open(f))
    for day in ("day0", "day120", "day240"):
        for e in ("A", "F"):
            rows.append(dict(set=r["set"], seed=r["seed"], branch=r["branch"], day=day, eye=e, thr=r[day][e]["thr"],
                             cens=bool(r[day][e]["censored"]), accmax=max(r[day][e]["acc"])))
L = pd.DataFrame(rows)
c240 = L[(L.day == "day240") & L.cens]
V["n_thr240"] = int((L.day == "day240").sum())
V["cens240"] = [(int(a), b, c) for a, b, c in zip(c240.seed, c240.branch, c240.eye)]
V["cens0"] = int(L[(L.day == "day0")].cens.sum())
assert V["cens240"] == [(1002, "P4q0", "A"), (1025, "B250_12", "F")] and V["cens0"] == 0, V["cens240"]   # the text names these two
assert set(c240.set) == {"main"}
assert (L[L.cens].accmax < 0.625).all()                    # every flagged value is of the type "no tested size reached 62.5 %"; none is a fitted threshold >= 1.45
V["cens_F_branches"] = sorted(set(c240[c240.eye == "F"].branch))      # fellow-eye loss in these conditions includes a rule-assigned 1.45
V["cens_A_branches"] = sorted(set(c240[c240.eye == "A"].branch))      # gain in these conditions includes a rule-assigned 1.45

df = analyze.load()
gm = df[df.set == "main"].pivot(index="seed", columns="branch", values="gain")
fm = df[df.set == "main"].pivot(index="seed", columns="branch", values="dF")
V["c1002_acc"] = float(c240[c240.seed == 1002].accmax.iloc[0]) * 100
V["c1002_gain"] = float(gm.loc[1002, "P4q0"])
V["c1025_acc"] = float(c240[c240.seed == 1025].accmax.iloc[0]) * 100
V["c1025_loss"] = float(fm.loc[1025, "B250_12"])

# ---- handicap probe: how many blurred-fellow-eye thresholds were set to 1.45 by the rule at each blur level (main set, treated networks)
V["probe_cens"] = {sg: 0 for sg in BLUR_LEVELS}; probe = {sg: [] for sg in BLUR_LEVELS}
for seed in gm.index:
    r = json.load(open(os.path.join(OUT, "rear", f"main_{seed}.json")))
    for sg in BLUR_LEVELS:
        V["probe_cens"][sg] += bool(r["probe"][str(sg)]["censored"])
        assert (not r["probe"][str(sg)]["censored"]) or max(r["probe"][str(sg)]["acc"]) < 0.625
        probe[sg].append((r["probe"][str(sg)]["thr"], r["day0"]["A"]["thr"]))
assert [sg for sg in BLUR_LEVELS if V["probe_cens"][sg]] == [2.0, 2.5, 3.5], V["probe_cens"]               # the captions name these three

# ---- what changes without the affected networks (post hoc, descriptive)
conds = list(S_OF); s_ = np.array([S_OF[c] for c in conds])
V["r2_wo"] = float(np.corrcoef(s_, gm.drop(1002)[conds].mean().values)[0, 1] ** 2)
d35 = fm["B250_12"] - fm["P12"]
V["d35_wo"] = float(d35.drop(1025).mean())
V["d35_wo_p"] = float(stats.ttest_1samp(d35.drop(1025), 0.5, alternative="greater").pvalue)

# ---- sensitivity: 1.40 (the largest tested size) in place of the rule-assigned 1.45 (post hoc, descriptive)
SUB = 1.40
V["hand140"] = {sg: float(np.mean([(SUB if t >= 1.45 else t) - a for t, a in probe[sg]]) * 10) for sg in BLUR_LEVELS}
hand145 = {sg: float(np.mean([t - a for t, a in probe[sg]]) * 10) for sg in BLUR_LEVELS}
assert [sg for sg in BLUR_LEVELS if V["hand140"][sg] >= 2.0] == [sg for sg in BLUR_LEVELS if hand145[sg] >= 2.0]     # the "strong blur" group is the same
d2 = df[df.set == "main"].copy()
for c_ in ("A240", "F240"): d2.loc[d2[c_] >= 1.45, c_] = SUB
d2["gain"] = (d2.A0 - d2.A240) * 10; d2["dF"] = (d2.F240 - d2.F0) * 10
g2 = d2.pivot(index="seed", columns="branch", values="gain"); f2_ = d2.pivot(index="seed", columns="branch", values="dF")
x35 = f2_["B250_12"] - f2_["P12"]; x24 = g2["P4q0"] - g2["Gq033"]
V["d35_140"] = float(x35.mean()); V["d35_140_ci"] = tuple(float(v) for v in analyze.ci(x35)); V["d35_140_p"] = analyze.one_sided(x35, 0.5, "greater")
V["d24_140"] = float(x24.mean()); V["d24_140_p"] = analyze.tost(x24, 0.2)
V["gt1_B250_12_140"] = int((f2_["B250_12"] > 1).sum())
assert V["d35_140_p"] < 0.001 and V["d24_140_p"] > 0.05 and V["gt1_B250_12_140"] == int((fm["B250_12"] > 1).sum())   # no verdict or count changes

# ---- fellow-eye loss at the two measurement days (main set)
W = L[L.set == "main"].pivot_table(index=["seed", "branch"], columns=["day", "eye"], values="thr")
loss = {d: (W[(d, "F")] - W[("day0", "F")]) * 10 for d in ("day120", "day240")}
cov = sorted(b for b in gm.columns if b.startswith("P"))
V["cov_n"] = len(cov)
V["cov_max"] = max(float(loss[d][loss[d].index.get_level_values(1).isin(cov)].max()) for d in loss)
assert V["cov_max"] < 1.0                                   # "no main-experiment network lost more than one line in any covering condition"
V["x6_gt1"] = {d: int((loss[d].xs("X6", level=1) > 1).sum()) for d in loss}
V["n6_gt1"] = {d: int((loss[d].xs("N6", level=1) > 1).sum()) for d in loss}

# ---- fellow-eye loss in the covering conditions of EVERY set (the main set alone is not the whole picture)
WA = L.pivot_table(index=["set", "seed", "branch"], columns=["day", "eye"], values="thr"); V["cov_by_set"] = {}; over = []
for sname in SETS:
    cv = [b["name"] for b in SETS[sname]["branches"] if b["mode"] == "dark" and b["hours"] > 0]
    x = WA.loc[sname]; x = x[x.index.get_level_values(1).isin(cv)]
    l120 = (x[("day120", "F")] - x[("day0", "F")]) * 10; l240 = (x[("day240", "F")] - x[("day0", "F")]) * 10
    V["cov_by_set"][sname] = dict(runs=len(x), gt1_120=int((l120 > 1).sum()), gt1_240=int((l240 > 1).sum()), max=float(max(l120.max(), l240.max())))
    over += [(sname, int(k[0]), k[1], float(l120[k]), float(l240[k])) for k in x.index if l120[k] > 1 or l240[k] > 1]
V["cov_runs_all"] = sum(v["runs"] for v in V["cov_by_set"].values())
assert len(over) == 1 and over[0][:3] == ("sev10", 3011, "P6"), over          # the text names this one run
V["sev10_cov"] = dict(seed=over[0][1], branch=over[0][2], loss120=over[0][3], loss240=over[0][4], n=V["treated_by_set"]["sev10"])
assert not bool(json.load(open(os.path.join(OUT, "treat", "sev10_3011_P6.json")))["day240"]["F"]["censored"])   # a measured value

# ---- Welch 95 % intervals for the two between-set comparisons (tests 1.6 and 1.8; the frozen analysis stored no interval)
def welch_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    dfw = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); h = stats.t.ppf(0.975, dfw) * np.sqrt(va + vb)
    return float(a.mean() - b.mean() - h), float(a.mean() - b.mean() + h), float(a.mean() - b.mean())
gn = df[df.set == "normal"].pivot(index="seed", columns="branch", values="gain")
w16 = welch_ci(gm["P6"] - gm["G"], gn["P6"] - gn["G"])
w18 = welch_ci(df[(df.set == "sev25") & (df.branch == "P6")].gain, df[(df.set == "sev10") & (df.branch == "P6")].gain)
tt = pd.read_csv(os.path.join(OUT, "results_tests.csv"), dtype={"id": str}).set_index("id")
assert abs(w16[2] - tt.loc["1.6", "estimate"]) < 1e-9 and abs(w18[2] - tt.loc["1.8", "estimate"]) < 1e-9
V["welch_ci"] = {"1.6": w16[:2], "1.8": w18[:2]}
dn = gn["P6"] - gn["G"]; V["normal_p6_ci90"] = tuple(float(v) for v in analyze.ci(dn, 0.90))
V["normal_thr0"] = float(df[df.set == "normal"].groupby("seed")[["A0", "F0"]].first().values.mean())

# ---- equivalence margin relative to measurement repeatability
meta = json.load(open(os.path.join(OUT, "results_meta.json"))); rp = meta["repeatability_sd_lines"]
V["rep_p90"] = rp["p90"]; V["rep_ratio_med"] = 0.2 / rp["median"]; V["rep_ratio_p90"] = 0.2 / rp["p90"]

if __name__ == "__main__":
    for k, v in V.items():
        print(k, "=", v)
