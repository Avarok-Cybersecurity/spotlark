"""Parent process: starts each measured process, timestamps its marks, writes JSON lines."""
import json
import os
import platform
import statistics
import subprocess
import sys
import time

WORK = os.environ["WORK"]
HERE = os.path.dirname(os.path.abspath(__file__))
REPS = int(os.environ["REPS"])
OUT = sys.argv[1]
CELLS = {
    "cold": ["ort", "ov", "ov+cache", "torch", "torch-aot", "usls", "raw-yolo", "ul", "ul-onnx", "ul-ov"],
    "cold-disk": ["ort", "ov", "ov+cache", "torch", "torch-aot", "usls", "raw-yolo", "ul", "ul-onnx"],
    "steady": ["ort", "ov", "torch", "torch-aot", "usls", "raw-yolo", "ul", "ul-onnx", "ul-ov"],
    "folder": ["ort", "ort+par", "ov-tput", "torch", "torch-aot", "usls", "usls+par", "raw-yolo+par",
               "ul", "ul+b8", "ul-onnx", "ul-ov"],
    "photos": ["ort", "ort+par", "ort+par-dct", "ov-tput", "torch-aot", "usls", "raw-yolo+par",
               "raw-yolo+par-dct", "ul", "ul-onnx"],
    "video": ["ort", "ort+par", "ov-tput", "torch", "torch-aot", "usls", "raw-yolo+par", "ul", "ul-onnx", "ul-ov"],
}
if platform.machine() != "x86_64":
    # OpenVINO 2026.5.1 fails to compile this network on the Arm runner ("could not create a primitive
    # descriptor for the matmul primitive"), so its cells exist on x86 only.
    CELLS = {mode: [e for e in engines if "ov" not in e.replace("+", "-").split("-")] for mode, engines in CELLS.items()}
SOURCE = {"cold": "data/one.jpg", "cold-disk": "data/one.jpg", "steady": "data/images",
          "folder": "data/images", "photos": "data/photos", "video": "data/clip.mp4"}


def command(engine, mode, threads):
    base = engine.partition("+")[0]
    source = os.path.join(WORK, SOURCE[mode])
    mode = "cold" if mode == "cold-disk" else "folder" if mode == "photos" else mode
    if base == "usls":
        return [f"{WORK}/usls-bench", engine, mode, f"{WORK}/models/dfine-n.onnx", str(threads), source]
    env = {"ov-tput": "ov", "torch-aot": "torch", "raw-yolo": "ort", "ul-onnx": "ulx", "ul-ov": "ulx"}.get(base, base)
    model = {"raw-yolo": "yolo26n-e2e.onnx", "ul": "yolo26n.pt", "ul-onnx": "yolo26n.onnx",
             "ul-ov": "yolo26n_openvino_model", "torch-aot": "dfine-n.pt2"}.get(base, "dfine-n.onnx")
    name = "ov" if engine == "ov+cache" else engine
    return [f"{WORK}/venv/{env}/bin/python", f"{HERE}/child.py", name, mode, f"{WORK}/models/{model}",
            str(threads), source]


def measure(engine, mode, threads):
    env = dict(os.environ)
    if engine == "ov+cache":
        env["OV_CACHE"] = f"{WORK}/ovcache"
    if mode == "cold-disk":
        subprocess.run("sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null", shell=True, check=True)
    log = open(f"{WORK}/stderr.log", "w+")
    start = time.perf_counter()
    child = subprocess.Popen(command(engine, mode, threads), stdout=subprocess.PIPE, stderr=log,
                             text=True, env=env, cwd=WORK)
    row, tail = {}, None
    for line in child.stdout:
        if line.startswith("@"):
            row[line[1:].strip() + "_ms"] = (time.perf_counter() - start) * 1e3
        elif line.startswith("{"):
            tail = json.loads(line)
    _, status, usage = os.wait4(child.pid, 0)
    row["wall_ms"] = (time.perf_counter() - start) * 1e3
    if status or tail is None:
        log.seek(0)
        raise SystemExit(f"{engine}/{mode} failed ({status}):\n{log.read()[-3000:]}")
    return {**row, **tail, "peak_mb": usage.ru_maxrss / 1024}


def threads_for(engine):
    """Physical and logical core counts can differ; each engine gets the count that is faster."""
    logical = os.cpu_count()
    trial = {n: measure(engine, "steady", n)["total_ms"] for n in {max(1, logical // 2), logical}}
    best = min(trial, key=trial.get)
    print("threads", engine, trial, "->", best, flush=True)
    return best


def main():
    cpu = next((l.split(":", 1)[1].strip() for l in subprocess.check_output("lscpu", text=True).splitlines()
                if l.startswith("Model name")), "unknown")
    host = {"arch": platform.machine(), "cpu": cpu, "cores": os.cpu_count(), "run": os.environ["GITHUB_RUN_ID"]}
    threads = {e: threads_for(e) for e in ("ort", "torch", "torch-aot", "usls", "raw-yolo")}
    if "ov+cache" in CELLS["cold"]:
        measure("ov+cache", "cold", 1)
    with open(OUT, "w") as out:
        for mode, engines in CELLS.items():
            rows = {e: [] for e in engines}
            for _ in range(REPS):
                for engine in engines:
                    rows[engine].append(measure(engine, mode, threads.get(engine.partition("+")[0], 0)))
            for engine, reps in rows.items():
                middle = {k: round(statistics.median(r[k] for r in reps), 3) for k in reps[0]}
                line = {"engine": engine, "mode": mode, **host, "load": os.getloadavg()[0],
                        "threads": threads.get(engine.partition("+")[0]), "median": middle, "reps": reps}
                out.write(json.dumps(line) + "\n")
                out.flush()
                print(engine, mode, middle, flush=True)


if __name__ == "__main__":
    main()
