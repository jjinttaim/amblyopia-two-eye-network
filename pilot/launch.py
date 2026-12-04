"""Launch a list of job configs (JSON file) over N worker processes."""
import sys, json, subprocess, os
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__))
cfgs = json.load(open(sys.argv[1])); nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 14
def go(c):
    r = subprocess.run([sys.executable, os.path.join(here, "job.py"), json.dumps(c)], capture_output=True, text=True)
    return c["name"], r.returncode, r.stderr[-300:] if r.returncode else ""
with ThreadPoolExecutor(nproc) as ex:
    for name, rc, err in ex.map(go, cfgs):
        if rc: print("FAIL", name, err)
print("done", len(cfgs))
