"""Run one seed: rearing, then treatment branches from the same reared network.
usage: python job.py '<json config>'   -> writes pilot/out/<name>.json
"""
import sys, json, copy, time, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import amb

torch.set_num_threads(1)
cfg = json.loads(sys.argv[1])
t_start = time.time()
S = cfg.get("steps_per_day", 12)
q = cfg.get("q", 0.1)
model, world = amb.rear(cfg["seed"], blur_a=cfg["blur"], steps=cfg["rear_steps"], q=q,
                        lr=cfg.get("lr0", 0.02), lr_end=cfg.get("lr_end", 0.002), wd=cfg.get("wd", 5e-4),
                        noise=cfg.get("noise", 0.15), sym_init=cfg.get("sym_init", False), fusion=cfg.get("fusion", "add"))
res = dict(cfg=cfg, rear=amb.acuity(model, world), branches={})
res["rear_seconds"] = round(time.time() - t_start, 1)
# acuity of the fellow eye when its own input is blurred (how handicapped is it at each blur strength?)
res["probe"] = {str(s): amb.acuity(model, world, blur_f=s)["F"]["thr"] for s in cfg.get("probe_blur", [])}
for b in cfg.get("branches", []):
    m = copy.deepcopy(model)
    tb = time.time()
    every = b.get("eval_every", 20)
    track = [dict(day=0, **{k: v["thr"] for k, v in res["rear"].items()})]
    day = 0
    while day < b["days"]:
        n = min(every, b["days"] - day)
        lr_b = b.get("lr", cfg.get("lr_end", 0.002))
        if b.get("lr_half_days"):                      # plasticity declining with age (piecewise constant per chunk)
            lr_b = lr_b * 0.5 ** ((day + n / 2) / b["lr_half_days"])
        amb.run_phase(m, world, n * S, lr_b, blur_a=b.get("blur_a", 0.0),
                      patch_frac=b.get("patch_frac", 0.0), steps_per_day=S, q=b.get("q", q),
                      wd=b.get("wd", cfg.get("wd", 5e-4)), occl_mode=b.get("occl_mode", "dark"),
                      fellow_mode=b.get("fellow_mode", "dark"), fellow_blur=b.get("fellow_blur", 0.0),
                      patch_split=b.get("patch_split", False), t0=0)
        day += n
        a = amb.acuity(m, world)
        track.append(dict(day=day, **{k: v["thr"] for k, v in a.items()}))
    res["branches"][b["name"]] = dict(spec=b, track=track, final=a, seconds=round(time.time() - tb, 1))
res["total_seconds"] = round(time.time() - t_start, 1)
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"), exist_ok=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", cfg["name"] + ".json"), "w"))
print(cfg["name"], res["total_seconds"])
