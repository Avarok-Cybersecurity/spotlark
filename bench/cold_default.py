"""Cold start of the package after a plain `pip install`, by Python call and by its command line."""
import json
import os
import platform
import statistics
import subprocess
import sys
import time

from run import REPS, WORK, measure


def cli(drop):
    if drop:
        subprocess.run("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null", shell=True, check=True)
    start = time.perf_counter()
    subprocess.run([f"{WORK}/venv/ul/bin/yolo", "detect", "predict", f"model={WORK}/models/yolo26n.pt",
                    f"source={WORK}/data/one.jpg", f"project={WORK}/out"], check=True, cwd=WORK, capture_output=True)
    return {"wall_ms": (time.perf_counter() - start) * 1e3}


cli(False)
cells = {("ul", "cold"): lambda: measure("ul", "cold", 0), ("ul", "cold-disk"): lambda: measure("ul", "cold-disk", 0),
         ("ul-cli", "cold"): lambda: cli(False), ("ul-cli", "cold-disk"): lambda: cli(True)}
with open(sys.argv[1], "a") as out:
    for (engine, mode), work in cells.items():
        reps = [work() for _ in range(REPS)]
        middle = {k: round(statistics.median(r[k] for r in reps), 3) for k in reps[0]}
        line = {"engine": engine, "mode": mode, "install": "default", "arch": platform.machine(),
                "run": os.environ["GITHUB_RUN_ID"], "median": middle, "reps": reps}
        out.write(json.dumps(line) + "\n")
        print(engine, mode, middle, flush=True)
