"""Renders the tables of one run from its JSON lines: table.py <run folder> <output.md>."""
import json
import pathlib
import sys

NAMES = {
    "ort": "ONNX Runtime", "ort+par": "ONNX Runtime, one image per core",
    "ort+par-dct": "same, reduced JPEG decode", "ov": "OpenVINO", "ov+cache": "OpenVINO, cached",
    "ov-tput": "OpenVINO, queue", "torch": "PyTorch (transformers)", "torch-aot": "PyTorch, compiled ahead",
    "usls": "usls (Rust)", "usls+par": "usls, one image per core",
    "raw-yolo": "YOLO26n in plain ONNX Runtime", "raw-yolo+par": "same, one image per core",
    "raw-yolo+par-dct": "same, reduced JPEG decode", "ul": "ultralytics, YOLO26n", "ul+b8": "same, batch 8",
    "ul-onnx": "ultralytics, YOLO26n as ONNX", "ul-ov": "ultralytics, YOLO26n as OpenVINO",
}
COLUMNS = [("cold", "first_ms", "Cold start, ms"), ("cold-disk", "first_ms", "Same, empty disk cache, ms"),
           ("steady", "total_ms", "Per image, ms"), ("folder", "wall_ms", "200 images, s"),
           ("photos", "wall_ms", "20 photos of 12 MP, s"), ("video", "wall_ms", "200 frames, s"),
           ("steady", "peak_mb", "Peak memory, MB")]
STAGES = ["decode_ms", "prepare_ms", "model_ms", "after_ms"]


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def row(cells):
    return "| " + " | ".join(cells) + " |"


def machine(path):
    data = lines(path)
    cells = {(d["engine"], d["mode"]): d["median"] for d in data}
    out = [f"## {data[0]['arch']}: {data[0]['cpu']}, {data[0]['cores']} logical cores", "",
           row(["Engine", *(c[2] for c in COLUMNS)]), "|---" * (len(COLUMNS) + 1) + "|"]
    engines = [e for e in NAMES if any(k[0] == e for k in cells)]
    for engine in engines:
        shown = [NAMES[engine]]
        for mode, key, title in COLUMNS:
            value = cells.get((engine, mode), {}).get(key)
            seconds = title.endswith(", s")
            shown.append("" if value is None else f"{value / 1000:.1f}" if seconds else f"{value:.0f}")
        out.append(row(shown))
    out += ["", row(["Per image, ms", "Decode", "Prepare", "Model", "After"]), "|---" * 5 + "|"]
    out += [row([NAMES[e], *(f"{cells[e, 'steady'][s]:.1f}" for s in STAGES)]) for e in engines if (e, "steady") in cells]
    return out


def main():
    run, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out = ["# Results", "", f"Made by `bench/table.py` from run {run.name}. Medians of 5 processes.",
           "Rows with YOLO26n are a different network with a different accuracy: not the same work as the others.", "",
           "## Accuracy, COCO val2017", "", row(["Engine", "mAP 50-95", "mAP 50"]), "|---" * 3 + "|"]
    out += [row([NAMES[d["engine"]], f"{d['map_50_95'] * 100:.1f}", f"{d['map_50'] * 100:.1f}"])
            for d in lines(run / "accuracy.jsonl")]
    for arch in ("x86_64", "aarch64"):
        out += ["", *machine(run / f"speed-{arch}.jsonl")]
    out += ["", "## Installed size, MB", "", row(["Environment", "Torch from", "x86_64", "aarch64"]), "|---" * 4 + "|"]
    sizes = {}
    for path in [*run.glob("size-*.jsonl"), *run.glob("default-*.jsonl")]:
        for d in lines(path):
            if d["mode"] == "size":
                sizes[d["engine"], d["install"], d["arch"]] = d["mb"]
    for engine, install in sorted({k[:2] for k in sizes}):
        source = "plain PyPI" if install == "default" else "CPU index" if engine in ("torch", "ul") else "not installed"
        out.append(row([NAMES[engine], source, *(str(sizes[engine, install, a]) for a in ("x86_64", "aarch64"))]))
    target.write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
