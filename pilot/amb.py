"""Feasibility pilot (evaluator's check, not the entrant's model).
Two-eye network reading tumbling-E optotypes; one eye blurred during rearing;
patching = fellow-eye input blanked for a fraction of the batches of each 'day'.
Acuity = optotype size (log10 px) at 62.5 % correct (4-way task), per eye.
"""
import math, json, time, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import least_squares

IMG, SS = 32, 8
LOGSIZES = np.round(np.arange(0.60, 1.4001, 0.05), 2)      # 4.0 ... 25.1 px, 0.05 log steps


def _template():
    t = torch.zeros(5, 5)
    t[:, 0] = 1; t[0, :] = 1; t[2, :] = 1; t[4, :] = 1      # E opening to the right
    return t


def make_bank(n_pos, seed):
    """Antialiased optotypes: (n_sizes, 4 orientations, n_pos, 32, 32)."""
    g = np.random.default_rng(seed)
    T = _template()
    bank = torch.zeros(len(LOGSIZES), 4, n_pos, IMG, IMG)
    for i, ls in enumerate(LOGSIZES):
        k = max(5, int(round(10 ** ls * SS)))               # size on the supersampled canvas
        e = F.interpolate(T[None, None], size=(k, k), mode="nearest")[0, 0]
        for o in range(4):
            eo = torch.rot90(e, o)
            for p in range(n_pos):
                x0 = g.integers(0, IMG * SS - k + 1); y0 = g.integers(0, IMG * SS - k + 1)
                c = torch.zeros(IMG * SS, IMG * SS)
                c[y0:y0 + k, x0:x0 + k] = eo
                bank[i, o, p] = F.avg_pool2d(c[None, None], SS)[0, 0]
    return bank


def gauss_kernel(sigma):
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1).float()
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); k /= k.sum()
    return (k[:, None] * k[None, :])[None, None], r


def blur(x, sigma):
    if sigma <= 0:
        return x
    k, r = gauss_kernel(sigma)
    return F.conv2d(F.pad(x, (r, r, r, r), mode="replicate"), k)


class Eye(nn.Module):
    def __init__(s, width=16, feat=64):
        super().__init__()
        s.c1 = nn.Conv2d(1, width, 5, padding=2); s.c2 = nn.Conv2d(width, 2 * width, 3, padding=1)
        s.c3 = nn.Conv2d(2 * width, 2 * width, 3, padding=1); s.fc = nn.Linear(2 * width * 64, feat)

    def forward(s, x):
        x = F.max_pool2d(F.relu(s.c1(x)), 2); x = F.max_pool2d(F.relu(s.c2(x)), 2)
        x = F.relu(s.c3(x))
        return F.relu(s.fc(x.flatten(1)))


class TwoEye(nn.Module):
    def __init__(s, width=16, feat=64, fusion="add"):
        super().__init__()
        s.A = Eye(width, feat); s.Fe = Eye(width, feat)      # A = amblyopic eye, Fe = fellow eye
        s.h = nn.Linear(feat, feat); s.out = nn.Linear(feat, 4); s.fusion = fusion

    def forward(s, xa, xf):
        a, f = s.A(xa), s.Fe(xf)
        z = a + f if s.fusion == "add" else torch.maximum(a, f)   # "max": the stronger eye's signal wins (suppression)
        return s.out(F.relu(s.h(z)))


class World:
    """Stimulus generator shared by training and testing."""
    def __init__(s, seed, noise=0.15, n_pos_train=48, n_pos_test=24):
        s.train = make_bank(n_pos_train, 1000 + seed); s.test = make_bank(n_pos_test, 5000 + seed)
        s.noise = noise; s.g = torch.Generator().manual_seed(seed)

    def batch(s, n, bank, size_idx=None):
        ns, _, npos = bank.shape[:3]
        i = torch.randint(0, ns, (n,), generator=s.g) if size_idx is None else torch.full((n,), size_idx)
        o = torch.randint(0, 4, (n,), generator=s.g); p = torch.randint(0, npos, (n,), generator=s.g)
        c = 0.5 + 0.5 * torch.rand(n, generator=s.g)
        return (bank[i, o, p] * c[:, None, None])[:, None], o

    def eyes(s, x, blur_a=0.0, blur_f=0.0, occl_a=False, occl_f=False, occl_mode="dark"):
        """occl_a / occl_f: bool or per-sample bool tensor (True = that eye is covered)."""
        def one(sig, occl):
            img = blur(x, sig) + s.noise * torch.randn(x.shape, generator=s.g)
            if occl is False:
                return img
            cover = torch.zeros_like(x) if occl_mode == "dark" else s.noise * torch.randn(x.shape, generator=s.g)
            if occl is True:
                return cover
            m = occl.view(-1, 1, 1, 1)
            return torch.where(m, cover, img)
        return one(blur_a, occl_a), one(blur_f, occl_f)


def run_phase(model, world, steps, lr, blur_a=0.0, patch_frac=0.0, steps_per_day=12, bs=64,
              wd=5e-4, lr_end=None, occl_mode="dark", momentum=0.9, q=0.0, t0=0,
              fellow_mode="dark", fellow_blur=0.0, patch_split=False):
    """patch_frac: fraction of each day's batches with the fellow eye occluded (run as one block).
    q: outside patching, each eye is covered on a fraction q of samples (never both)."""
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    n_patch = int(round(patch_frac * steps_per_day))
    # which steps of the day are treatment steps: one block, or spread evenly over the day
    tsteps = set(int(i * steps_per_day / n_patch) for i in range(n_patch)) if (patch_split and n_patch) else set(range(n_patch))
    loss = torch.tensor(float("nan"))
    for t in range(steps):
        if lr_end is not None:
            for gph in opt.param_groups:
                gph["lr"] = lr * (lr_end / lr) ** (t / max(1, steps - 1))
        x, y = world.batch(bs, world.train)
        treat = ((t + t0) % steps_per_day) in tsteps
        if treat:
            occl_a, occl_f = False, fellow_mode in ("dark", "noise")
        elif q > 0:
            u = torch.rand(bs, generator=world.g)
            occl_a, occl_f = u < q, (u >= q) & (u < 2 * q)
        else:
            occl_a, occl_f = False, False
        if treat and fellow_mode == "unrelated":      # fellow eye open but looking at a different optotype
            x2, _ = world.batch(bs, world.train)
            xa, _ = world.eyes(x, blur_a=blur_a); _, xf = world.eyes(x2)
        elif treat and fellow_mode == "blur":         # fellow eye open, same image, optically blurred (penalisation)
            xa, xf = world.eyes(x, blur_a=blur_a, blur_f=fellow_blur)
        else:
            xa, xf = world.eyes(x, blur_a=blur_a, occl_a=occl_a, occl_f=occl_f,
                                occl_mode=("noise" if (treat and fellow_mode == "noise") else occl_mode))
        loss = F.cross_entropy(model(xa, xf), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return float(loss.detach())


def _fit_threshold(ls, acc, crit=0.625):
    """Logistic psychometric fit; returns log10 size at `crit` correct (censored if never reached)."""
    if acc.max() < crit:
        return float(ls.max() + 0.05), True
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
    if 0.25 + top <= crit:
        return float(ls.max() + 0.05), True
    thr = x0 - w * math.log(top / (crit - 0.25) - 1)
    return float(np.clip(thr, ls.min() - 0.05, ls.max() + 0.05)), False


@torch.no_grad()
def acuity(model, world, n=240, occl_mode="dark", blur_f=0.0):
    """Per-eye monocular and binocular acuity with sharp (corrected) input."""
    out = {}
    for name, kw in (("A", dict(occl_f=True)), ("F", dict(occl_a=True)), ("B", dict())):
        acc = []
        for i in range(len(LOGSIZES)):
            x, y = world.batch(n, world.test, size_idx=i)
            xa, xf = world.eyes(x, occl_mode=occl_mode, blur_f=blur_f, **kw)
            acc.append(float((model(xa, xf).argmax(1) == y).float().mean()))
        acc = np.array(acc)
        thr, cens = _fit_threshold(LOGSIZES, acc)
        out[name] = dict(thr=round(thr, 4), censored=cens, acc=[round(float(a), 3) for a in acc])
    return out


def rear(seed, blur_a, steps=3000, lr=0.02, lr_end=0.002, noise=0.15, sym_init=False, fusion="add", **kw):
    torch.manual_seed(seed)
    world = World(seed, noise=noise); model = TwoEye(fusion=fusion)
    if sym_init:                                   # both eyes start from identical weights
        model.Fe.load_state_dict(model.A.state_dict())
    run_phase(model, world, steps, lr, blur_a=blur_a, lr_end=lr_end, **kw)
    return model, world
