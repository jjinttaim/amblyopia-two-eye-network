"""Re-run one network's treatment with an acuity test every few days (same seeds and code as the confirmatory run)."""
import sys, os, json, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp"))
import core, conditions
seed, name, every = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
spec = next(b for b in conditions.MAIN if b["name"] == name)
model = core.new_model(seed); model.load_state_dict(torch.load(f"exp/out_main/rear/main_{seed}.pt")); world = core.World(seed)
gens = tuple(core.stream(seed, k) for k in (11, 12, 13)); opt = None
out = [dict(day=0, **core.acuity(model, world, conds=("A", "F")))]
for day in range(every, core.TREAT_DAYS + 1, every):
    opt = core.train(model, world, every * core.STEPS_PER_DAY, spec, gens, core.TREAT_LR, opt=opt)
    out.append(dict(day=day, **core.acuity(model, world, conds=("A", "F"))))
json.dump(out, open(f"trace_{seed}_{name}.json", "w"))
