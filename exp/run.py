"""Runner. Stages, in this order:
    python run.py rear   [workers]   rear every network of every seed list; measure day-0 acuity
    python run.py select             apply the inclusion rule (protocol 5.3); write included.json
    python run.py treat  [workers]   run every treatment condition on every included network
Finished tasks are skipped, so an interrupted stage can be restarted.
"""
import sys, os, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from conditions import SETS, OUT, BLUR_LEVELS, INCLUDE_MARGIN


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def rear_paths(setname, seed):
    return os.path.join(OUT, "rear", f"{setname}_{seed}.json"), os.path.join(OUT, "rear", f"{setname}_{seed}.pt")


def do_rear(setname, seed):
    import torch, core
    pj, pp = rear_paths(setname, seed)
    t0 = time.time()
    sigma = SETS[setname]["sigma"]
    model = core.new_model(seed); world = core.World(seed)
    spec = dict(blur_a=sigma, hours=0, mode="dark", fellow_blur=0.0, q=0.2, split=False)
    core.train(model, world, core.REAR_STEPS, spec, tuple(core.stream(seed, k) for k in (3, 4, 5)), core.REAR_LR0, core.REAR_LR1)
    res = dict(set=setname, seed=seed, sigma=sigma, day0=core.acuity(model, world),
               repeats=[{c: v["thr"] for c, v in core.acuity(model, world, k=k, conds=("A", "F")).items()} for k in range(21, 26)],
               probe={str(s): core.acuity(model, world, blur_f=s, conds=("F",))["F"] for s in BLUR_LEVELS},
               seconds=round(time.time() - t0, 1))
    torch.save(model.state_dict(), pp)
    jdump(res, pj)


def do_branch(setname, seed, name):
    import torch, core
    spec = next(b for b in SETS[setname]["branches"] if b["name"] == name)
    pj, pp = rear_paths(setname, seed)
    t0 = time.time()
    rear = json.load(open(pj))
    model = core.new_model(seed); model.load_state_dict(torch.load(pp)); world = core.World(seed)
    gens = tuple(core.stream(seed, k) for k in (11, 12, 13))   # same streams for every condition of a network
    half = core.TREAT_DAYS // 2 * core.STEPS_PER_DAY
    opt = core.train(model, world, half, spec, gens, core.TREAT_LR)
    d120 = core.acuity(model, world)
    core.train(model, world, half, spec, gens, core.TREAT_LR, opt=opt)
    d240 = core.acuity(model, world)
    jdump(dict(set=setname, seed=seed, branch=name, spec=spec, day0=rear["day0"], day120=d120, day240=d240,
               seconds=round(time.time() - t0, 1)), os.path.join(OUT, "treat", f"{setname}_{seed}_{name}.json"))


def select():
    import numpy as np
    rear = {s: {seed: json.load(open(rear_paths(s, seed)[0])) for seed in SETS[s]["seeds"]} for s in SETS}
    ref = float(np.median([r["day0"][e]["thr"] for r in rear["normal"].values() for e in ("A", "F")]))
    inc = dict(reference=ref, limit=ref + INCLUDE_MARGIN, sets={})
    for s, cfg in SETS.items():
        status = {}
        for seed in cfg["seeds"]:
            d = rear[s][seed]["day0"]
            ok = d["F"]["thr"] <= ref + INCLUDE_MARGIN and (s != "normal" or d["A"]["thr"] <= ref + INCLUDE_MARGIN)
            status[seed] = bool(ok)
        passed = [seed for seed in cfg["seeds"] if status[seed]]
        inc["sets"][s] = dict(passed_rule={str(k): v for k, v in status.items()}, included=passed[:cfg["n"]],
                              excluded=[seed for seed in cfg["seeds"] if not status[seed]], spare=passed[cfg["n"]:])
    jdump(inc, os.path.join(OUT, "included.json"))
    for s in SETS:
        print(s, "included", len(inc["sets"][s]["included"]), "excluded", inc["sets"][s]["excluded"])


def launch(tasks, workers):
    t0 = time.time(); done = [0]
    def go(t):
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "task"] + [str(x) for x in t], capture_output=True, text=True)
        done[0] += 1
        if r.returncode:
            print("FAIL", t, r.stderr[-400:], flush=True)
        elif done[0] % 60 == 0:
            print(f"{done[0]}/{len(tasks)} tasks, {time.time() - t0:.0f} s", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, tasks))
    print(f"finished {len(tasks)} tasks in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    os.makedirs(os.path.join(OUT, "rear"), exist_ok=True); os.makedirs(os.path.join(OUT, "treat"), exist_ok=True)
    if stage == "task":
        if sys.argv[2] == "rear":
            do_rear(sys.argv[3], int(sys.argv[4]))
        else:
            do_branch(sys.argv[3], int(sys.argv[4]), sys.argv[5])
    elif stage == "rear":
        tasks = [("rear", s, seed) for s in SETS for seed in SETS[s]["seeds"] if not os.path.exists(rear_paths(s, seed)[0])]
        launch(tasks, int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    elif stage == "select":
        select()
    elif stage == "treat":
        inc = json.load(open(os.path.join(OUT, "included.json")))
        tasks = [("branch", s, seed, b["name"]) for s in SETS for seed in inc["sets"][s]["included"] for b in SETS[s]["branches"]
                 if not os.path.exists(os.path.join(OUT, "treat", f"{s}_{seed}_{b['name']}.json"))]
        tasks.sort(key=lambda t: (t[3], t[1], t[2]))          # interleave sets so partial runs stay balanced
        launch(tasks, int(sys.argv[2]) if len(sys.argv) > 2 else 16)
