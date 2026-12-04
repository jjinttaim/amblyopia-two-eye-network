"""Two-eye network model of amblyopia treatment: stimuli, network, training, acuity measurement.

All constants below are fixed by the protocol (section 4). Nothing here depends on results.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import least_squares

torch.set_num_threads(1)

IMG, SS = 32, 8                                            # image side (px), supersampling factor
LOGSIZES = np.round(np.arange(0.60, 1.4001, 0.05), 2)      # optotype size, log10 px (4.0 ... 25.1 px), 17 levels
NOISE_SD = 0.3                                             # pixel noise added independently to each eye
BS = 64                                                    # batch size
STEPS_PER_DAY = 12                                         # one step = one model "hour" of a 12-h day
REAR_STEPS, REAR_LR0, REAR_LR1 = 4000, 0.02, 0.002         # rearing: exponential decay of learning rate
TREAT_DAYS, TREAT_LR = 240, 0.002                          # treatment: constant learning rate
MOMENTUM, WD = 0.9, 5e-4
N_TEST = 400                                               # test trials per optotype size
CRIT = 0.625                                               # threshold criterion (midpoint of 25 % guess and 100 %)
THR_MIN, THR_MAX = 0.55, 1.45                              # reporting range of thresholds (log10 px)


def stream(seed, k):
    """Independent random stream k of network `seed`."""
    g = torch.Generator(); g.manual_seed(int(seed) * 1000 + k)
    return g


def _template():
    t = torch.zeros(5, 5)
    t[:, 0] = 1; t[0, :] = 1; t[2, :] = 1; t[4, :] = 1      # tumbling E, opening to the right
    return t


def make_bank(n_pos, np_seed):
    """Antialiased optotypes, shape (17 sizes, 4 orientations, n_pos positions, 32, 32)."""
    g = np.random.default_rng(np_seed)
    T = _template()
    bank = torch.zeros(len(LOGSIZES), 4, n_pos, IMG, IMG)
    for i, ls in enumerate(LOGSIZES):
        k = max(5, int(round(10 ** ls * SS)))
        e = F.interpolate(T[None, None], size=(k, k), mode="nearest")[0, 0]
        for o in range(4):
            eo = torch.rot90(e, o)
            for p in range(n_pos):
                x0 = g.integers(0, IMG * SS - k + 1); y0 = g.integers(0, IMG * SS - k + 1)
                c = torch.zeros(IMG * SS, IMG * SS)
                c[y0:y0 + k, x0:x0 + k] = eo
                bank[i, o, p] = F.avg_pool2d(c[None, None], SS)[0, 0]
    return bank


def blur(x, sigma):
    """Gaussian blur, SD = sigma px."""
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1).float()
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k /= k.sum()
    return F.conv2d(F.pad(x, (r, r, r, r), mode="replicate"), (k[:, None] * k[None, :])[None, None])


class World:
    """Stimulus banks of one network (training and test positions are different draws)."""
    def __init__(s, seed):
        s.seed = int(seed)
        s.train = make_bank(48, s.seed * 1000 + 1)
        s.test = make_bank(24, s.seed * 1000 + 2)

    @staticmethod
    def draw(g, n, bank, size_idx=None):
        ns, _, npos = bank.shape[:3]
        i = torch.randint(0, ns, (n,), generator=g) if size_idx is None else torch.full((n,), size_idx)
        o = torch.randint(0, 4, (n,), generator=g); p = torch.randint(0, npos, (n,), generator=g)
        c = 0.5 + 0.5 * torch.rand(n, generator=g)          # contrast 0.5 ... 1.0
        return (bank[i, o, p] * c[:, None, None])[:, None], o


def _cover(img, cover, fill=None):
    if cover is None:
        return img
    fill = torch.zeros_like(img) if fill is None else fill
    if cover is True:
        return fill
    return torch.where(cover.view(-1, 1, 1, 1), fill, img)


def eye_inputs(x, noise_a, noise_f, blur_a=0.0, blur_f=0.0, cover_a=None, cover_f=None, x_f=None, fill_f=None):
    """Images reaching the amblyopic (a) and fellow (f) eye.
    cover_*: None (open) | True (covered on all samples) | bool tensor (covered on those samples).
    x_f: a different scene for the fellow eye; fill_f: what a covered fellow eye sees instead of darkness."""
    xa = _cover(blur(x, blur_a) + noise_a, cover_a)
    xf = _cover(blur(x if x_f is None else x_f, blur_f) + noise_f, cover_f, fill_f)
    return xa, xf


class Eye(nn.Module):
    def __init__(s, width=16, feat=64):
        super().__init__()
        s.c1 = nn.Conv2d(1, width, 5, padding=2); s.c2 = nn.Conv2d(width, 2 * width, 3, padding=1)
        s.c3 = nn.Conv2d(2 * width, 2 * width, 3, padding=1); s.fc = nn.Linear(2 * width * 64, feat)

    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2); x = F.max_pool2d(F.relu(s.c2(x)), 2)
        return F.relu(s.fc(F.relu(s.c3(x)).flatten(1)))


class TwoEye(nn.Module):
    """Two monocular pathways (A = amblyopic eye, Fe = fellow eye) summed into a shared readout."""
    def __init__(s, width=16, feat=64):
        super().__init__()
        s.A = Eye(width, feat); s.Fe = Eye(width, feat)
        s.h = nn.Linear(feat, feat); s.out = nn.Linear(feat, 4)

    def forward(s, xa, xf):
        return s.out(F.relu(s.h(s.A(xa) + s.Fe(xf))))


def new_model(seed):
    torch.manual_seed(int(seed))
    m = TwoEye()
    m.Fe.load_state_dict(m.A.state_dict())                  # both eyes start from identical weights
    return m


def treat_steps(hours, split):
    """Which of the 12 daily steps are treatment steps: one block, or spread evenly over the day."""
    n = int(hours)
    return set(int(i * STEPS_PER_DAY / n) for i in range(n)) if (split and n) else set(range(n))


def train(model, world, steps, spec, gens, lr0, lr1=None, opt=None):
    """spec: dict(blur_a, hours, mode, fellow_blur, q, split). gens: (stimulus, noise, auxiliary) streams.
    Outside treatment steps each eye is covered on a fraction q of samples (never both)."""
    g_stim, g_noise, g_aux = gens
    if opt is None:
        opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=MOMENTUM, weight_decay=WD)
    ts = treat_steps(spec["hours"], spec["split"]); q = spec["q"]; mode = spec["mode"]
    for t in range(steps):
        if lr1 is not None:
            for pg in opt.param_groups:
                pg["lr"] = lr0 * (lr1 / lr0) ** (t / max(1, steps - 1))
        x, y = world.draw(g_stim, BS, world.train)
        na = NOISE_SD * torch.randn(x.shape, generator=g_noise); nf = NOISE_SD * torch.randn(x.shape, generator=g_noise)
        u = torch.rand(BS, generator=g_aux)
        if (t % STEPS_PER_DAY) in ts:
            if mode == "dark":
                xa, xf = eye_inputs(x, na, nf, blur_a=spec["blur_a"], cover_f=True)
            elif mode == "noise":
                xa, xf = eye_inputs(x, na, nf, blur_a=spec["blur_a"], cover_f=True, fill_f=nf)
            elif mode == "unrelated":
                x2, _ = world.draw(g_aux, BS, world.train)
                xa, xf = eye_inputs(x, na, nf, blur_a=spec["blur_a"], x_f=x2)
            elif mode == "blur":
                xa, xf = eye_inputs(x, na, nf, blur_a=spec["blur_a"], blur_f=spec["fellow_blur"])
            else:
                raise ValueError(mode)
        elif q > 0:
            xa, xf = eye_inputs(x, na, nf, blur_a=spec["blur_a"], cover_a=(u < q), cover_f=((u >= q) & (u < 2 * q)))
        else:
            xa, xf = eye_inputs(x, na, nf, blur_a=spec["blur_a"])
        loss = F.cross_entropy(model(xa, xf), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return opt


def fit_threshold(ls, acc):
    """4-alternative logistic psychometric fit. Returns (log10 size at CRIT correct, censored flag)."""
    acc = np.asarray(acc, float)
    if acc.max() < CRIT:
        return THR_MAX, True
    def res(p):
        x0, w, lapse = p
        return 0.25 + (0.75 - lapse) / (1 + np.exp(-(ls - x0) / w)) - acc
    best = None
    for x0 in (0.8, 1.0, 1.2):
        r = least_squares(res, [x0, 0.05, 0.02], bounds=([0.3, 0.005, 0.0], [1.8, 0.5, 0.3]))
        if best is None or r.cost < best.cost:
            best = r
    x0, w, lapse = best.x
    top = 0.75 - lapse
    if 0.25 + top <= CRIT:
        return THR_MAX, True
    thr = x0 - w * math.log(top / (CRIT - 0.25) - 1)
    return float(np.clip(thr, THR_MIN, THR_MAX)), bool(thr >= THR_MAX)


@torch.no_grad()
def acuity(model, world, k=6, blur_f=0.0, conds=("A", "F", "B")):
    """Monocular (A, F) and binocular (B) acuity with sharp input to the amblyopic eye.
    The test stream is re-created on every call, so every evaluation of a network uses identical trials.
    blur_f blurs the fellow eye's input (used only for the handicap probe)."""
    g = stream(world.seed, k)
    acc = {c: [] for c in conds}
    for i in range(len(LOGSIZES)):
        x, y = world.draw(g, N_TEST, world.test, size_idx=i)
        na = NOISE_SD * torch.randn(x.shape, generator=g); nf = NOISE_SD * torch.randn(x.shape, generator=g)
        for c in conds:
            if c == "A":
                xa, xf = eye_inputs(x, na, nf, cover_f=True)
            elif c == "F":
                xa, xf = eye_inputs(x, na, nf, blur_f=blur_f, cover_a=True)
            else:
                xa, xf = eye_inputs(x, na, nf, blur_f=blur_f)
            acc[c].append(float((model(xa, xf).argmax(1) == y).float().mean()))
    out = {}
    for c in conds:
        thr, cens = fit_threshold(LOGSIZES, acc[c])
        out[c] = dict(thr=round(thr, 4), censored=cens, acc=[round(a, 4) for a in acc[c]])
    return out
