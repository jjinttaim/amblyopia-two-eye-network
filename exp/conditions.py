"""Network sets, seed lists and treatment conditions (protocol sections 5 and 6)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.environ.get("EXP_PROFILE", "main")            # "main" = confirmatory run, "validation" = pipeline check
OUT = os.environ.get("EXP_OUT", os.path.join(HERE, "out_" + PROFILE))

Q_BASE = 0.2                                               # each eye views alone on this fraction of samples
MAIN_SIGMA = 1.5                                           # rearing blur of the amblyopic eye (px)
BLUR_LEVELS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.5]   # blur applied to the fellow eye (px)
INCLUDE_MARGIN = 0.10                                      # inclusion: fellow-eye threshold <= R + 0.10 log units


def br(name, hours=0, mode="dark", q=Q_BASE, blur_a=0.0, fellow_blur=0.0, split=False):
    return dict(name=name, hours=hours, mode=mode, q=q, blur_a=blur_a, fellow_blur=fellow_blur, split=split)


def bname(sig, hours):
    return f"B{int(round(sig * 100)):03d}_{hours}"


MAIN = (
    [br("U", blur_a=MAIN_SIGMA),                           # untreated: the blur stays
     br("G"),                                              # glasses only
     br("P1", 1), br("P2", 2), br("P4", 4), br("P6", 6), br("P12", 12),            # fellow eye covered h hours/day
     br("Gq000", q=0.0), br("Gq010", q=0.1), br("Gq017", q=1 / 6), br("Gq033", q=1 / 3),   # glasses only, other solo fractions
     br("P2q0", 2, q=0.0), br("P4q0", 4, q=0.0),           # covering with no spontaneous solo viewing
     br("P6split", 6, split=True),                         # 6 one-hour sessions
     br("N6", 6, mode="noise"),                            # fellow eye sees noise only
     br("X6", 6, mode="unrelated")]                        # fellow eye sees an unrelated optotype
    + [br(bname(s, 6), 6, mode="blur", fellow_blur=s) for s in BLUR_LEVELS]        # fellow eye blurred
    + [br(bname(2.5, 12), 12, mode="blur", fellow_blur=2.5)]
)
NORMAL = [br("G"), br("P6", 6), br("X6", 6, mode="unrelated"), br(bname(2.5, 12), 12, mode="blur", fellow_blur=2.5)]
SEV = [br("G"), br("P2", 2), br("P6", 6)]

# Dark-cover conditions used for the dose analysis: fraction of samples seen by the amblyopic eye alone
S_OF = {"Gq000": 0.0, "Gq010": 0.1, "Gq017": 1 / 6, "P2q0": 1 / 6, "G": 0.2, "P1": 1 / 12 + 11 / 12 * 0.2,
        "Gq033": 1 / 3, "P4q0": 1 / 3, "P2": 2 / 12 + 10 / 12 * 0.2, "P4": 4 / 12 + 8 / 12 * 0.2,
        "P6": 6 / 12 + 6 / 12 * 0.2, "P12": 1.0}

if PROFILE == "main":
    SETS = {
        "main":   dict(sigma=MAIN_SIGMA, seeds=list(range(1001, 1031)), n=24, branches=MAIN),
        "normal": dict(sigma=0.0,        seeds=list(range(2001, 2021)), n=12, branches=NORMAL),
        "sev10":  dict(sigma=1.0,        seeds=list(range(3001, 3017)), n=12, branches=SEV),
        "sev25":  dict(sigma=2.5,        seeds=list(range(4001, 4017)), n=12, branches=SEV),
    }
else:                                                      # pipeline check on seeds that are never used again
    SETS = {
        "main":   dict(sigma=MAIN_SIGMA, seeds=list(range(9001, 9005)), n=3, branches=MAIN),
        "normal": dict(sigma=0.0,        seeds=list(range(9101, 9104)), n=2, branches=NORMAL),
        "sev10":  dict(sigma=1.0,        seeds=list(range(9201, 9203)), n=2, branches=SEV),
        "sev25":  dict(sigma=2.5,        seeds=list(range(9301, 9303)), n=2, branches=SEV),
    }
