"""Descriptive figures (protocol step 11). Not part of the confirmatory analysis.
    python figs.py <prefix>   -> <prefix>_fig1_model.png, _fig2_dose.png, _fig3_mode.png
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from conditions import SETS, OUT, BLUR_LEVELS, S_OF, bname
import analyze

OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7", black="#000000")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
prefix = sys.argv[1] if len(sys.argv) > 1 else "confirm"
df = analyze.load()
W = {s: {v: df[df.set == s].pivot(index="seed", columns="branch", values=v) for v in ("gain", "dF", "A0", "F0")} for s in SETS}
g, f = W["main"]["gain"], W["main"]["dF"]; n = len(g)


def mci(x, level=0.95):
    x = np.asarray(x, float); h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h


def dots(ax, x, y, color, width=0.16, s=11, alpha=0.45):
    ax.scatter(x + np.linspace(-width, width, len(y)), y, color=color, s=s, alpha=alpha, zorder=2, linewidths=0)


def title(ax, t):
    ax.set_title(t, loc="left", fontsize=9.5)


# ---------------- Figure 1: the model reproduces amblyopia and its treatment
fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.1), constrained_layout=True)
ax = axs[0]
sets = [("normal", "Normal\nrearing"), ("sev10", "Blur 1.0 px"), ("main", "Blur 1.5 px"), ("sev25", "Blur 2.5 px")]
for j, (s, lab) in enumerate(sets):
    a0 = W[s]["A0"]["G"].values; f0 = W[s]["F0"]["G"].values
    dots(ax, j - 0.2, a0, OI["verm"], 0.1); dots(ax, j + 0.2, f0, OI["blue"], 0.1)
    ax.hlines([a0.mean(), f0.mean()], [j - 0.36, j + 0.04], [j - 0.04, j + 0.36], colors=[OI["verm"], OI["blue"]], lw=2, zorder=3)
ax.scatter([], [], color=OI["verm"], s=20, label="Eye blurred during rearing"); ax.scatter([], [], color=OI["blue"], s=20, label="Fellow eye")
ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in sets]); ax.set_ylabel("Acuity threshold before treatment (log10 px)")
ax.legend(frameon=False, loc="upper left", fontsize=8); title(ax, "A  Acuity after rearing (sharp test input)")
ax.text(0.03, 0.80, "0.1 log unit = 1 line; higher = worse", transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
ax = axs[1]
hrs = [0, 1, 2, 4, 6, 12]; cols = ["G", "P1", "P2", "P4", "P6", "P12"]; xs = np.arange(len(hrs))
for j, c in enumerate(cols):
    dots(ax, j, g[c].values, OI["verm"])
m = [mci(g[c])[0] for c in cols]; h = [mci(g[c])[1] for c in cols]
ax.errorbar(xs, m, yerr=h, fmt="-o", color=OI["verm"], ms=5, lw=1.6, elinewidth=1.1, zorder=3)
um, uh = mci(g["U"]); ax.axhline(um, color=OI["black"], lw=1.1, ls="--"); ax.text(len(hrs) - 0.55, um + 0.04, "Untreated", fontsize=8, ha="right", va="bottom")
nm = [mci(W["normal"]["gain"][c])[0] for c in ("G", "P6")]; nh = [mci(W["normal"]["gain"][c])[1] for c in ("G", "P6")]
ax.errorbar([0, 4], nm, yerr=nh, fmt="s", color=OI["black"], ms=5, elinewidth=1.1, zorder=3, label="Normally reared networks")
ax.set_xticks(xs); ax.set_xticklabels(hrs); ax.set_xlabel("Hours per 12-h day with the fellow eye covered"); ax.set_ylabel("Gain of the amblyopic eye after 240 days (lines)")
ax.legend(frameon=False, loc="upper left", fontsize=8); title(ax, "B  Gain grows with daily hours of covering")
ax.text(0.03, 0.86, f"dots: {n} networks; line: mean ± 95% CI", transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
ax = axs[2]
for j, (s, lab) in enumerate([("sev10", "1.0"), ("main", "1.5"), ("sev25", "2.5")]):
    for k, (c, al) in enumerate((("G", 0.35), ("P2", 0.65), ("P6", 1.0))):
        mm, hh = mci(W[s]["gain"][c]); ax.errorbar([j + (k - 1) * 0.22], [mm], yerr=[hh], fmt="o", color=OI["verm"], alpha=al, ms=5, elinewidth=1.1)
for k, (lab, al) in enumerate((("Glasses only", 0.35), ("Covered 2 h", 0.65), ("Covered 6 h", 1.0))):
    ax.scatter([], [], color=OI["verm"], alpha=al, s=22, label=lab)
ax.set_xticks(range(3)); ax.set_xticklabels(["1.0", "1.5", "2.5"]); ax.set_xlabel("Blur of the amblyopic eye during rearing (px)"); ax.set_ylabel("Gain of the amblyopic eye after 240 days (lines)")
ax.legend(frameon=False, loc="upper left", fontsize=8); title(ax, "C  Gain by depth of amblyopia")
ax.set_ylim(ax.get_ylim()[0] - 0.22, ax.get_ylim()[1] + 0.05)
ax.text(0.98, 0.03, "mean ± 95% CI; different networks per blur", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
fig.savefig(f"{prefix}_fig1_model.png", dpi=200); plt.close(fig)

# ---------------- Figure 2: dose
fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.3), constrained_layout=True, gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
conds = list(S_OF); s = np.array([S_OF[c] for c in conds]); means = g[conds].mean().values
fit = np.polyfit(s, means, 1); r2 = np.corrcoef(s, means)[0, 1] ** 2
xx = np.linspace(0, 1, 20); ax.plot(xx, fit[1] + fit[0] * xx, "-", color=OI["black"], lw=0.9)
for kind, col, mk, lab in (("G", OI["black"], "o", "Glasses only (spontaneous solo viewing varied)"), ("P", OI["verm"], "s", "Fellow eye covered 1-12 h/day")):
    cc = [c for c in conds if c.startswith(kind)]
    off = {"Gq033": -0.012, "P4q0": 0.0, "P2": 0.012, "Gq017": -0.006, "P2q0": 0.006}
    ax.errorbar([S_OF[c] + off.get(c, 0) for c in cc], [mci(g[c])[0] for c in cc], yerr=[mci(g[c])[1] for c in cc], fmt=mk, color=col, ms=5.5, elinewidth=1.0, lw=0, label=lab, zorder=3)
ax.set_xlabel("Fraction of viewing done by the amblyopic eye alone"); ax.set_ylabel("Gain of the amblyopic eye after 240 days (lines)")
ax.legend(frameon=False, loc="upper left", fontsize=8); title(ax, "A  Gain against solo-viewing fraction")
ax.text(0.98, 0.03, f"mean ± 95% CI, {n} networks\nline: linear fit to 12 condition means, R² = {r2:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
ax = axs[1]
comps = [("P2q0", "Gq017", "Covered 2 h vs\nmatched glasses"), ("P4q0", "Gq033", "Covered 4 h vs\nmatched glasses"), ("P6split", "P6", "Six 1-h sessions\nvs one block"), ("N6", "P6", "Noise vs\ncovered")]
for j, (a, b, lab) in enumerate(comps):
    d = (g[a] - g[b]).values; lowv = d[d < -1.0]; dots(ax, j, np.where(d < -1.0, np.nan, d), OI["verm"]); mm, hh = mci(d, 0.90)
    ax.errorbar([j], [mm], yerr=[hh], fmt="_", color=OI["black"], ms=20, mew=1.6, elinewidth=1.2, zorder=3)
    for v in lowv:                                          # off-scale network, drawn at the axis edge and labelled
        ax.scatter([j + 0.3], [-0.93], marker="v", color=OI["verm"], s=30, zorder=4)
        ax.text(j + 0.38, -0.93, f"1 network at {v:.1f}† (set by rule)", fontsize=7.5, va="center", ha="left")
ax.set_ylim(-1.0, 0.55)
ax.axhline(0, color=OI["black"], lw=0.7)
for y in (-0.2, 0.2):
    ax.axhline(y, color=OI["black"], lw=0.7, ls="--")
ax.set_xticks(range(len(comps))); ax.set_xticklabels([c[2] for c in comps], fontsize=8); ax.set_ylabel("Difference in gain (lines)")
title(ax, "B  Equivalence tests"); ax.text(0.98, 0.97, "bar: mean ± 90% CI (all 24 networks); dashed: ±0.2-line margin", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
fig.savefig(f"{prefix}_fig2_dose.png", dpi=200); plt.close(fig)

# ---------------- Figure 3: mode and cost
meta = json.load(open(os.path.join(OUT, "results_meta.json"))); hand = {float(k): v for k, v in meta["handicap_lines"].items()}
# number of networks whose blurred-fellow-eye probe threshold was set to 1.45 by the reporting rule (no tested size reached 62.5 %)
ncens = {sg: sum(bool(json.load(open(os.path.join(OUT, "rear", f"main_{seed}.json")))["probe"][str(sg)]["censored"]) for seed in g.index) for sg in BLUR_LEVELS}
fig, axs = plt.subplots(1, 3, figsize=(14.2, 4.3), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 0.8, 1.15]})
ax = axs[0]
pm, ph = mci(g["P6"]); gm, gh = mci(g["G"])
ax.axhline(pm, color=OI["black"], lw=1.2); ax.axhline(gm, color=OI["black"], lw=1.2, ls="--")
xpos = np.arange(len(BLUR_LEVELS))
for j, sg in enumerate(BLUR_LEVELS):
    dots(ax, j, g[bname(sg, 6)].values, OI["orange"])
ax.errorbar(xpos, [mci(g[bname(sg, 6)])[0] for sg in BLUR_LEVELS], yerr=[mci(g[bname(sg, 6)])[1] for sg in BLUR_LEVELS], fmt="-o", color=OI["orange"], ms=5, lw=1.6, elinewidth=1.1, zorder=3)
ymax = max(g[[bname(sg, 6) for sg in BLUR_LEVELS]].values.max(), pm) + 0.15
for j, sg in enumerate(BLUR_LEVELS):
    ax.text(j, ymax + 0.12, f"{hand[sg]:+.1f}" + ("†" if ncens[sg] else ""), ha="center", va="bottom", fontsize=8, color=OI["orange"])
ax.text(-0.4, ymax + 0.42, "Blurred fellow eye minus amblyopic eye before treatment (lines; + = fellow worse; † = set by rule)", ha="left", va="bottom", fontsize=7.5)
ax.text(len(BLUR_LEVELS) - 0.35, pm, "Fellow eye\ncovered 6 h", fontsize=8, ha="left", va="center", bbox=dict(fc="white", ec="none", pad=1.5))
ax.text(len(BLUR_LEVELS) - 0.35, gm, "Glasses only", fontsize=8, ha="left", va="center", bbox=dict(fc="white", ec="none", pad=1.5)); ax.set_xlim(-0.6, len(BLUR_LEVELS) + 1.25)
ax.set_ylim(min(0, g[[bname(sg, 6) for sg in BLUR_LEVELS]].values.min() - 0.1), ymax + 0.75); ax.set_xticks(xpos); ax.set_xticklabels(BLUR_LEVELS)
ax.set_xlabel("Blur applied to the fellow eye for 6 h per 12-h day (px)"); ax.set_ylabel("Gain of the amblyopic eye after 240 days (lines)")
title(ax, "A  Blurring the fellow eye"); ax.text(0.80, 0.02, f"dots: {n} networks; line: mean ± 95% CI", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
ax = axs[1]
comps = [("X6", "P6", "Unrelated\noptotype, 6 h", OI["purple"]), ("N6", "P6", "Noise,\n6 h", OI["sky"]), (bname(2.5, 12), "P12", "Blur 2.5 px,\n12 h", OI["orange"])]
for j, (a, b, lab, col) in enumerate(comps):
    d = (g[a] - g[b]).values; dots(ax, j, d, col); mm, hh = mci(d)
    ax.errorbar([j], [mm], yerr=[hh], fmt="_", color=OI["black"], ms=20, mew=1.6, elinewidth=1.2, zorder=3)
ax.axhline(0, color=OI["black"], lw=0.7)
ax.set_xticks(range(3)); ax.set_xticklabels([c[2] for c in comps], fontsize=8); ax.set_ylabel("Gain minus gain with fellow eye covered, same hours (lines)")
title(ax, "B  Gain relative to covering"); ax.text(0.98, 0.02, "bar: mean ± 95% CI", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
ax = axs[2]
modes = [("P6", "Covered\n6 h", OI["black"]), ("N6", "Noise\n6 h", OI["sky"]), (bname(2.5, 6), "Blur 2.5\n6 h", OI["orange"]), ("X6", "Unrelated\n6 h", OI["purple"]),
         ("P12", "Covered\n12 h", OI["black"]), (bname(2.5, 12), "Blur 2.5\n12 h", OI["orange"])]
for j, (c, lab, col) in enumerate(modes):
    dots(ax, j, f[c].values, col, alpha=0.55); mm, hh = mci(f[c])
    for seed in f.index:                                    # fellow-eye threshold set to 1.45 by the reporting rule at day 240: the plotted loss is not a measured value
        if json.load(open(os.path.join(OUT, "treat", f"main_{seed}_{c}.json")))["day240"]["F"]["censored"]:
            ax.text(j - 0.28, f.loc[seed, c], f"{f.loc[seed, c]:.1f}†\n(set by rule)", fontsize=7.5, ha="right", va="center")
    ax.errorbar([j], [mm], yerr=[hh], fmt="_", color=OI["black"], ms=20, mew=1.6, elinewidth=1.2, zorder=3)
ax.axhline(0, color=OI["black"], lw=0.7); ax.axvline(3.5, color=OI["black"], lw=0.5, ls=":")
ax.set_xticks(range(len(modes))); ax.set_xticklabels([m[1] for m in modes], fontsize=8); ax.set_ylabel("Change of the fellow eye after 240 days (lines; positive = worse)")
title(ax, "C  Cost to the fellow eye"); ax.text(0.02, 0.97, "bar: mean ± 95% CI", transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
fig.savefig(f"{prefix}_fig3_mode.png", dpi=200); plt.close(fig)
print("figures written")
