"""Post hoc descriptive checks on the confirmatory outputs (added 2026-12-04, after the results were known).
    python posthoc_checks.py    (after run.py and analyze.py; reads the files in OUT)
Censoring counts, flow of networks, and what changes without the censored networks.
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

# ---- every threshold of every run, with its censoring flag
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
V["cens_F_branches"] = sorted(set(c240[c240.eye == "F"].branch))      # fellow-eye loss in these conditions is a lower bound
V["cens_A_branches"] = sorted(set(c240[c240.eye == "A"].branch))      # gain in these conditions is an upper bound

df = analyze.load()
gm = df[df.set == "main"].pivot(index="seed", columns="branch", values="gain")
fm = df[df.set == "main"].pivot(index="seed", columns="branch", values="dF")
V["c1002_acc"] = float(c240[c240.seed == 1002].accmax.iloc[0]) * 100
V["c1002_gain"] = float(gm.loc[1002, "P4q0"])
V["c1025_acc"] = float(c240[c240.seed == 1025].accmax.iloc[0]) * 100
V["c1025_loss"] = float(fm.loc[1025, "B250_12"])

# ---- handicap probe: how many blurred-fellow-eye thresholds were censored at each blur level (main set, treated networks)
V["probe_cens"] = {sg: 0 for sg in BLUR_LEVELS}
for seed in gm.index:
    r = json.load(open(os.path.join(OUT, "rear", f"main_{seed}.json")))
    for sg in BLUR_LEVELS:
        V["probe_cens"][sg] += bool(r["probe"][str(sg)]["censored"])
assert [sg for sg in BLUR_LEVELS if V["probe_cens"][sg]] == [2.0, 2.5, 3.5], V["probe_cens"]               # the captions name these three

# ---- what changes without the censored networks (post hoc, descriptive)
conds = list(S_OF); s_ = np.array([S_OF[c] for c in conds])
V["r2_wo"] = float(np.corrcoef(s_, gm.drop(1002)[conds].mean().values)[0, 1] ** 2)
d35 = fm["B250_12"] - fm["P12"]
V["d35_wo"] = float(d35.drop(1025).mean())
V["d35_wo_p"] = float(stats.ttest_1samp(d35.drop(1025), 0.5, alternative="greater").pvalue)

# ---- fellow-eye loss at the two measurement days
W = L[L.set == "main"].pivot_table(index=["seed", "branch"], columns=["day", "eye"], values="thr")
loss = {d: (W[(d, "F")] - W[("day0", "F")]) * 10 for d in ("day120", "day240")}
cov = sorted(b for b in gm.columns if b.startswith("P"))
V["cov_n"] = len(cov)
V["cov_max"] = max(float(loss[d][loss[d].index.get_level_values(1).isin(cov)].max()) for d in loss)
assert V["cov_max"] < 1.0                                   # "no network lost more than one line in any covering condition"
V["x6_gt1"] = {d: int((loss[d].xs("X6", level=1) > 1).sum()) for d in loss}
V["n6_gt1"] = {d: int((loss[d].xs("N6", level=1) > 1).sum()) for d in loss}

# ---- equivalence margin relative to measurement repeatability
meta = json.load(open(os.path.join(OUT, "results_meta.json"))); rp = meta["repeatability_sd_lines"]
V["rep_p90"] = rp["p90"]; V["rep_ratio_med"] = 0.2 / rp["median"]; V["rep_ratio_p90"] = 0.2 / rp["p90"]

if __name__ == "__main__":
    for k, v in V.items():
        print(k, "=", v)
